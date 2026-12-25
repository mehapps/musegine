"""Drafter r3 trainer (DRAFTER_PLAN.md): the DFlash-2 drafter plus per-layer context K / V projections (ctx_kv),
initialised exactly from the current checkpoint and trained on train/gen_data.py tap shards (Glimmer's own outputs).

    python train/train_drafter.py --data DIR --out DIR [--hours H] [--export DIR]    train (resumes from DIR/ckpt.pt)
    python train/train_drafter.py --out DIR --export DIR --export-only                 export the last checkpoint

What trains: every W4A16 linear of the attention path (q / k / v / o and the new ctx_k / ctx_v), the conv kernel
projections and bases, the norms, the selector (projection + both codebooks). Frozen: the MLPs (bf16 copies of the
NVFP4 weights), fc + hidden_norm (the shards hold the projected context rows c), the target's embed / lm_head.

Exactness. NVFP4 linears train in fp32 through a fake quantizer with the checkpoint's per-block e4m3 scales frozen:
fq(W) = (e2m1(W / (sc ws2)) sc) ws2, straight-through gradient. At init fq(W) = W bit for bit (W sits on the grid), so
step 0 is the shipped drafter, and export writes e2m1 codes of the trained W with the same sc / ws2: the exported
weights are exactly the ones the last training forward used. BF16 tensors train through a bf16 round (same idea). The
forward restates dflash2.Drafter (fp32 on the CPU: tests/test_train_drafter.py checks it against dflash2.Drafter and
the exported checkpoint); on the GPU the GEMMs and attention run in bf16 with fp32 residuals.

Loss per anchor block row j = 1..15 (weight exp(-(j - 1) / gamma), DFlash eq. 4; rows past the sequence end masked):
    ce   cross-entropy of the drafter's raw head logits vs the target's argmax at that position (greedy acceptance)
    kl   forward KL from the target's top-k distribution (renormalised; T = 1 acceptance)
    sel  path-listwise selector loss: softmax over row j's lattice scores S_j(y_(j-1), c), c in top-16 + the true token
         y_j, predecessor the true previous token (= the walk / best-first tree's ranking score on the true path)
    loss = ce + kl_w kl + sel_w sel

Data: DIR/tap/tap-*.pt in name order (lists of records, gen_data.py). Checkpoints (DIR/ckpt.pt, atomic) carry the
trainable params, AdamW state, step and the data cursor (shard, sequence, micro-batch: anchors are drawn from a
per-sequence seeded generator, so a resume replays the exact same stream). DIR/consumed.json lists the shards fully
inside the saved checkpoint; gen_data.py tap deletes those before writing more. Exit 0 at the deadline / SIGTERM (a
checkpoint first), 3 when no unconsumed shard is left (the window taps more, then calls again).
"""
import argparse
import json
import math
import os
import shutil
import signal
import sys
import time
import zlib

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import ref  # noqa: E402
from tests import kref  # noqa: E402

E2M1 = kref.E2M1
NEED_DATA = 3


def ckpt_files(d):
    """safetensors files of a checkpoint directory (index json, else model.safetensors)."""
    idx = os.path.join(d, 'model.safetensors.index.json')
    if os.path.exists(idx):
        with open(idx) as f:
            return sorted(os.path.join(d, x) for x in set(json.load(f)['weight_map'].values()))
    return [os.path.join(d, 'model.safetensors')]


def e2m1_value(q):
    """fp32 q -> the e2m1 value kref.e2m1_codes rounds it to (E2M1[code]), elementwise on any device."""
    a = q.abs()
    v = torch.zeros_like(a)
    for th, x, strict in ((0.25, 0.5, True), (0.75, 1.0, False), (1.25, 1.5, True), (1.75, 2.0, False),
                          (2.5, 3.0, True), (3.5, 4.0, False), (5.0, 6.0, True)):
        v = torch.where(a > th if strict else a >= th, x, v)
    return torch.where(torch.signbit(q), -v, v)


def nv_values(codes, sc):
    """(e2m1 x e4m3 scale) fp32 [out, in] of NVFP4 codes / scales (no ws2): exact, and exact in bf16."""
    v = E2M1.to(codes.device)[kref.unpack(codes).long()]
    return (v.view(v.shape[0], -1, 16) * sc.float()[..., None]).view(v.shape[0], -1)


def bf_ste(p):
    return p + (p.to(torch.bfloat16).float() - p).detach()


class _STE(torch.autograd.Function):
    """forward: the cached fake-quantized weight; backward: its gradient straight to the fp32 master."""

    @staticmethod
    def forward(ctx, w, fq):
        return fq.view_as(fq)

    @staticmethod
    def backward(ctx, g):
        return g.float(), None


class QLin:
    """A trained NVFP4 W4A16 linear: fp32 master w, frozen block scales sc and global ws2 (fake quant, module doc)."""

    def __init__(self, codes, sc, ws2, dev):
        self.cache = None  # fq(w) in the compute dtype, until the next optimizer step (TrainDrafter.invalidate)
        self.ws2_t = ws2.clone()
        self.ws2 = float(ws2.float().reshape(-1)[0])
        self.sc = sc.float().to(dev)
        self.w = torch.nn.Parameter(nv_values(codes, sc).to(dev) * self.ws2)  # dflash2.dq's order: (v * sc) * ws2

    def q(self, w):
        s = self.sc[..., None]
        wb = w.view(w.shape[0], -1, 16)
        return torch.where(s > 0, wb / torch.where(s > 0, s * self.ws2, 1.0), 0.0), s

    def weight(self, dt=torch.float32):
        if self.cache is None or self.cache.dtype != dt:
            with torch.no_grad():
                q, s = self.q(self.w)
                self.cache = ((e2m1_value(q) * s) * self.ws2).view(self.w.shape).to(dt)
        return _STE.apply(self.w, self.cache)

    def export(self):
        q, _ = self.q(self.w.detach())
        return kref.pack(kref.e2m1_codes(q.reshape(self.w.shape).cpu())), kref.e4m3(self.sc.cpu()), self.ws2_t


class TrainDrafter:
    """The drafter's forward (dflash2.Drafter's math, dims from config.json) over trainable / frozen tensors."""

    def __init__(self, base, target, dev='cpu', dt=torch.float32):
        with open(os.path.join(base, 'config.json')) as f:
            c = json.load(f)
        dc = c['dflash_config']
        self.cfg, self.base, self.dev, self.dt = c, base, torch.device(dev), dt
        self.H, self.nq, self.nkv, self.hd = c['hidden_size'], c['num_attention_heads'], c['num_key_value_heads'], \
            c['head_dim']
        self.L, self.eps = c['num_hidden_layers'], c['rms_norm_eps']
        self.theta, self.win = float(c['rope_parameters']['rope_theta']), c['sliding_window']
        self.block, self.mask_id, self.group = dc['block_size'], dc['mask_token_id'], dc['conv_group_size']
        self.K = dc.get('selector_top_k', 16)
        ck = ref.Checkpoint(ckpt_files(base))
        tk = ref.Checkpoint(ckpt_files(target))
        d = self.dev
        self.lin, self.par, self.frozen = {}, {}, {}  # prefix -> QLin, tensor name -> Parameter, prefix -> (W, ws2)
        for i in range(self.L):
            a, m = f'layers.{i}.self_attn.', f'layers.{i}.mlp.'
            for n in ('q_proj', 'k_proj', 'v_proj', 'o_proj'):
                self.lin[a + n] = QLin(ck.raw(a + n + '.weight'), ck.raw(a + n + '.weight_scale'),
                                       ck.raw(a + n + '.weight_scale_2'), d)
            for n in ('k_proj', 'v_proj'):  # ctx_kv: the checkpoint's own, else a copy of the block's (exact init)
                src = a + ('ctx_' if a + 'ctx_' + n + '.weight' in ck else '') + n
                self.lin[a + 'ctx_' + n] = QLin(ck.raw(src + '.weight'), ck.raw(src + '.weight_scale'),
                                                ck.raw(src + '.weight_scale_2'), d)
            for n in ('gate_proj', 'up_proj', 'down_proj'):
                ws2 = float(ck.f32(m + n + '.weight_scale_2').reshape(-1)[0])
                v = nv_values(ck.raw(m + n + '.weight'), ck.raw(m + n + '.weight_scale'))
                self.frozen[m + n] = (v * ws2).to(d, dt) if dt == torch.float32 else (v.to(d, dt), ws2)
            p = f'layers.{i}.'
            names = [p + n for n in ('input_layernorm.weight', 'post_attention_layernorm.weight',
                                     'self_attn.q_norm.weight', 'self_attn.k_norm.weight',
                                     'attention_conv.kernel_projection.weight', 'attention_conv.base_kernel',
                                     'mlp_conv.kernel_projection.weight', 'mlp_conv.base_kernel')]
            for n in names:
                self.par[n] = torch.nn.Parameter(ck.f32(n).to(d))
            kn = a + 'ctx_k_norm.weight'
            self.par[kn] = torch.nn.Parameter(ck.f32(kn if kn in ck else a + 'k_norm.weight').to(d))
        for n in ('norm.weight', 'candidate_selector.hidden_projection.weight',
                  'candidate_selector.predecessor_codebook', 'candidate_selector.successor_codebook'):
            self.par[n] = torch.nn.Parameter(ck.f32(n).to(d))
        # target tables (dflash2 TAP SPEC): raw embed rows, raw lm_head logits
        e = ref.LM + 'embed_tokens'
        self.emb = (tk.raw(e + '.weight').to(d), tk.raw(e + '.weight_scale').to(d),
                    float(tk.f32(e + '.weight_scale_2').reshape(-1)[0]))
        V = tk.raw('lm_head.weight').shape[0]
        hw, hs = tk.raw('lm_head.weight'), tk.raw('lm_head.weight_scale')
        self.head_w = torch.cat([nv_values(hw[r:r + 16384], hs[r:r + 16384]).to(torch.bfloat16)
                                 for r in range(0, V, 16384)]).to(d)  # exact (ref.nvfp4_scaled_bf16)
        self.head_s = float(tk.f32('lm_head.weight_scale_2').reshape(-1)[0])
        self.V = V
        self.e2m1 = E2M1.to(d)

    # --- parameters
    def named(self):
        out = [(k, q.w) for k, q in self.lin.items()]
        return out + list(self.par.items())

    def groups(self, lr, cb_mult):
        cb = [p for k, p in self.par.items() if k.endswith('_codebook')]
        rest = [p for k, p in self.named() if not k.endswith('_codebook')]
        return [dict(params=rest, lr=lr, base_lr=lr), dict(params=cb, lr=lr * cb_mult, base_lr=lr * cb_mult)]

    def W(self, name):
        return bf_ste(self.par[name])

    def rows(self, name, idx):
        return bf_ste(self.par[name][idx])  # (== W(name)[idx], without rounding the whole table)

    def invalidate(self):
        """After every change to the trained tensors (optimizer step, load): the fake-quant caches are stale."""
        for q in self.lin.values():
            q.cache = None

    # --- math
    def mm(self, x, w):
        return (x.to(self.dt) @ w.to(self.dt).T).float()

    def lin_(self, x, prefix):
        if prefix in self.lin:
            return self.mm(x, self.lin[prefix].weight(self.dt))
        w = self.frozen[prefix]
        if isinstance(w, tuple):
            return self.mm(x, w[0]) * w[1]
        return self.mm(x, w)

    def rms(self, x, w):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * w

    def rope(self, x, pos):
        hd = self.hd
        inv = self.theta ** (-torch.arange(0, hd, 2, dtype=torch.float32, device=x.device) / hd)
        f = pos.float()[..., None, None] * inv
        c, s = f.cos(), f.sin()
        a, b = x[..., : hd // 2], x[..., hd // 2:]
        return torch.cat((a * c - b * s, b * c + a * s), -1)

    def conv(self, y, coef, base):
        """dflash2.conv: y [n, H] in whole blocks, coef [n, 2 taps, NG], base [2 taps, H]."""
        G, B = self.group, self.block
        NG = self.H // G
        c = base.view(1, 2, NG, G) + coef[..., None]
        yb = y.view(-1, B, NG, G)
        prev = F.pad(yb[:, :-1], (0, 0, 0, 0, 1, 0))
        return (c[:, 0] * yb.reshape(-1, NG, G) + c[:, 1] * prev.reshape(-1, NG, G)).view(-1, self.H)

    def embed(self, ids):
        w, s, ws2 = self.emb
        v = self.e2m1[kref.unpack(w[ids]).long()]
        return (v.view(len(ids), -1, 16) * s[ids].float()[..., None]).view(len(ids), -1) * ws2

    def head(self, h, chunk=32768):
        """Raw logits (dflash2.Drafter.head): fp32 in vocab chunks on the CPU path, one bf16 GEMM on the GPU path."""
        if self.dt != torch.float32:
            return (h.to(self.dt) @ self.head_w.T).float() * self.head_s
        return torch.cat([h @ self.head_w[i:i + chunk].float().T for i in range(0, self.V, chunk)], -1) * self.head_s

    def _layer(self, i, X, res, cc, t, bpos, mask):
        p = f'layers.{i}.'
        a = p + 'self_attn.'
        NG = self.H // self.group
        res = X if res is None else X + res
        h = self.rms(res, self.W(p + 'input_layernorm.weight'))
        coef = self.mm(h, self.W(p + 'attention_conv.kernel_projection.weight')).view(-1, 2, 2, NG)
        base = self.W(p + 'attention_conv.base_kernel')
        x = self.conv(h, coef[:, 0], base[0])
        q = self.rms(self.lin_(x, a + 'q_proj').view(-1, self.nq, self.hd), self.W(a + 'q_norm.weight'))
        k = self.rms(self.lin_(x, a + 'k_proj').view(-1, self.nkv, self.hd), self.W(a + 'k_norm.weight'))
        v = self.lin_(x, a + 'v_proj').view(-1, self.nkv, self.hd)
        q, k = self.rope(q, bpos), self.rope(k, bpos)
        ck = self.rope(self.rms(self.lin_(cc, a + 'ctx_k_proj').view(-1, self.nkv, self.hd),
                                self.W(a + 'ctx_k_norm.weight')), t)
        cv = self.lin_(cc, a + 'ctx_v_proj').view(-1, self.nkv, self.hd)
        K_, V_ = torch.cat((ck, k)), torch.cat((cv, v))
        o = F.scaled_dot_product_attention(q.transpose(0, 1)[None].to(self.dt), K_.transpose(0, 1)[None].to(self.dt),
                                           V_.transpose(0, 1)[None].to(self.dt), attn_mask=mask, enable_gqa=True)
        o = self.lin_(o[0].transpose(0, 1).reshape(len(q), -1), a + 'o_proj')
        res = self.conv(o, coef[:, 1], base[1]) + res
        h = self.rms(res, self.W(p + 'post_attention_layernorm.weight'))
        coef = self.mm(h, self.W(p + 'mlp_conv.kernel_projection.weight')).view(-1, 2, 2, NG)
        base = self.W(p + 'mlp_conv.base_kernel')
        m = self.conv(h, coef[:, 0], base[0])
        m = self.lin_(F.silu(self.lin_(m, p + 'mlp.gate_proj')) * self.lin_(m, p + 'mlp.up_proj'), p + 'mlp.down_proj')
        return self.conv(m, coef[:, 1], base[1]), res

    def hidden(self, c, c0, pos, x0, ckpt=False):
        """c [n, H] context rows of positions c0.. (bf16 / fp32), pos [A] anchor positions (each needs rows
        max(0, p - win + 1) .. p - 1), x0 [A] anchor ids -> final normed block rows 1..15 [A, 15, H] fp32."""
        A, B, d = len(pos), self.block, self.dev
        pos = pos.to(d)
        X = self.embed(torch.stack([x0.to(d), torch.full_like(x0.to(d), self.mask_id)], 1)[:, [0] + [1] * (B - 1)]
                       .reshape(-1))
        lo, hi = max(0, int(pos.min()) - (self.win - 1)), int(pos.max())
        assert lo >= c0 and hi - c0 <= len(c), (lo, hi, c0, len(c))
        cc = c[lo - c0:hi - c0].to(d).float()
        t = torch.arange(lo, hi, device=d)
        bpos = (pos[:, None] + torch.arange(B, device=d)).reshape(-1)
        ap = pos.repeat_interleave(B)
        blk = torch.arange(A, device=d).repeat_interleave(B)
        mask = torch.cat(((t[None] < ap[:, None]) & (bpos[:, None] - t[None] <= self.win - 1), blk[:, None] == blk[None]),
                         1)
        res = None
        for i in range(self.L):
            if ckpt:
                X, res = checkpoint(self._layer, i, X, res, cc, t, bpos, mask, use_reentrant=False)
            else:
                X, res = self._layer(i, X, res, cc, t, bpos, mask)
        h = self.rms(X + res, self.W('norm.weight'))
        return h.view(A, B, self.H)[:, 1:]

    def lattice(self, rows, x0):
        """dflash2.Drafter.lattice (unary raw): rows [A, n, H], x0 [A] -> (cand [A, n, K], S [A, n, K, K])."""
        A_, n = rows.shape[:2]
        u, cand = self.head(rows.reshape(-1, self.H)).topk(self.K, -1)
        u, cand = u.view(A_, n, self.K), cand.view(A_, n, self.K)
        g = rows @ self.W('candidate_selector.hidden_projection.weight').T
        pred = torch.cat((x0.to(cand.device).view(-1, 1, 1).expand(-1, 1, self.K), cand[:, :-1]), 1)
        keys = self.rows('candidate_selector.successor_codebook', cand)
        prev = self.rows('candidate_selector.predecessor_codebook', pred)
        return cand, u[:, :, None] + torch.einsum('anpr,ancr->anpc', prev * g[:, :, None], keys)

    def _head_loss(self, rows, y, a, tki, tkl, pred, w, kl_w, sel_w):
        A, n = y.shape
        z = self.head(rows.reshape(-1, self.H)).view(A, n, -1)
        lz = torch.logsumexp(z, -1)
        ce = lz - z.gather(-1, a[..., None])[..., 0]
        pt = tkl.softmax(-1)
        kl = (pt * (pt.clamp_min(1e-30).log() - (z.gather(-1, tki) - lz[..., None]))).sum(-1)
        cand = z.detach().topk(self.K, -1).indices
        hit = cand == y[..., None]
        miss = ~hit.any(-1)
        c17 = torch.cat((cand, y[..., None]), -1)
        g = rows @ self.W('candidate_selector.hidden_projection.weight').T
        S = z.gather(-1, c17) + torch.einsum('ajr,ajcr->ajc', self.rows('candidate_selector.predecessor_codebook', pred) * g,
                                              self.rows('candidate_selector.successor_codebook', c17))
        S = S.masked_fill(torch.cat((torch.zeros_like(hit), ~miss[..., None]), -1), float('-inf'))
        tgt = torch.where(miss, self.K, hit.int().argmax(-1))
        sel = F.cross_entropy(S.reshape(-1, self.K + 1), tgt.reshape(-1), reduction='none').view(A, n)
        loss = (w * (ce + kl_w * kl + sel_w * sel)).sum()
        ok = (w > 0).float()
        acc = ((z.detach().argmax(-1) == a).float() * ok).sum()
        return loss, torch.stack([(w * ce).sum().detach(), (w * kl).sum().detach(), (w * sel).sum().detach(), acc,
                                  ((~miss).float() * ok).sum(), ok.sum()])

    def loss(self, rec, pos, gamma=7.0, kl_w=0.5, sel_w=1.0, ckpt=False):
        """One sequence's anchors pos [A] (each in [P, L - 2]) -> (weighted loss sum, weight sum, stats [6]: weighted
        ce / kl / sel sums, top-1 hits, top-16 hits (the true token), valid rows)."""
        d = self.dev
        ids = rec['ids'].to(d).long()
        L, P, B = len(ids), int(rec['P']), self.block
        pos = pos.to(d)
        x0 = ids[pos]
        rows = self.hidden(rec['c'], int(rec['c0']), pos, x0, ckpt=ckpt)
        qpos = pos[:, None] + torch.arange(1, B, device=d)
        valid = qpos < L
        qc = qpos.clamp(max=L - 1)
        y = ids[qc]
        tki = rec['tk_ids'].to(d)[qc - P].long()
        tkl = rec['tk_lp'].to(d)[qc - P].float()
        w = torch.exp(-torch.arange(B - 1, device=d, dtype=torch.float32) / gamma)[None] * valid
        pred = torch.cat((x0[:, None], y[:, :-1]), 1)
        args = (rows, y, tki[..., 0], tki, tkl, pred, w, kl_w, sel_w)
        loss, st = checkpoint(self._head_loss, *args, use_reentrant=False) if ckpt else self._head_loss(*args)
        return loss, w.sum(), st

    # --- export
    def export(self, out):
        """Write the trained drafter as a checkpoint directory dflash2 / the engine load (config + model.safetensors;
        the base's license files copied)."""
        from safetensors.torch import load_file, save_file
        os.makedirs(out, exist_ok=True)
        t = load_file(os.path.join(self.base, 'model.safetensors'))
        for k, q in self.lin.items():
            t[k + '.weight'], t[k + '.weight_scale'], t[k + '.weight_scale_2'] = q.export()
        for k, p in self.par.items():
            t[k] = p.detach().to(torch.bfloat16).cpu()
        save_file({k: v.contiguous() for k, v in t.items()}, os.path.join(out, 'model.safetensors.tmp'))
        os.replace(os.path.join(out, 'model.safetensors.tmp'), os.path.join(out, 'model.safetensors'))
        c = json.loads(json.dumps(self.cfg))
        c['dflash_config']['ctx_kv'] = True
        with open(os.path.join(out, 'config.json'), 'w') as f:
            json.dump(c, f, indent=2)
        for fn in ('LICENSE', 'USAGE_POLICY.md', 'README.md', 'hf_quant_config.json'):
            if os.path.exists(os.path.join(self.base, fn)):
                shutil.copy(os.path.join(self.base, fn), os.path.join(out, fn))
        return out


# -------------------------------------------------------------------------------------------------------- data
def shard_names(tap_dir):
    return sorted(f for f in os.listdir(tap_dir) if f.startswith('tap-') and f.endswith('.pt')) \
        if os.path.isdir(tap_dir) else []


def anchors(rec, name, si, frac, seed):
    """The anchors of one sequence this pass trains on: positions [P, L - 2], each kept with probability frac, from a
    generator seeded by (shard, sequence, seed) (a resume draws the same)."""
    P, L = int(rec['P']), len(rec['ids'])
    a = torch.arange(P, L - 1)
    g = torch.Generator().manual_seed(zlib.crc32(f'{name}:{si}:{seed}'.encode()))
    return a[torch.rand(len(a), generator=g) < frac]


def micro_batches(tap_dir, cursor, consumed, mb, frac, seed):
    """-> (shard, seq, micro index, record, anchors) from cursor (shard, seq, micro) on, unconsumed shards in name
    order; then ('end', shard) after each shard."""
    for name in shard_names(tap_dir):
        if name in consumed or (cursor and name < cursor[0]):
            continue
        recs = torch.load(os.path.join(tap_dir, name), mmap=True, weights_only=True)
        for si, rec in enumerate(recs):
            if cursor and (name, si) < tuple(cursor[:2]):
                continue
            pos = anchors(rec, name, si, frac, seed)
            for mi, a0 in enumerate(range(0, len(pos), mb)):
                if cursor and (name, si, mi) < tuple(cursor):
                    continue
                yield name, si, mi, rec, pos[a0:a0 + mb]
        yield 'end', name, None, None, None


# -------------------------------------------------------------------------------------------------------- training
def lr_at(step, total, warmup, floor=0.1):
    if step < warmup:
        return (step + 1) / warmup
    x = min(1.0, (step - warmup) / max(1, total - warmup))
    return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * x))


def save(path, model, opt, step, cursor, consumed, args):
    tmp = path + '.tmp'
    torch.save(dict(step=step, cursor=cursor, consumed=sorted(consumed), args=vars(args),
                    params={k: p.detach() for k, p in model.named()}, opt=opt.state_dict()), tmp)
    os.replace(tmp, path)
    with open(os.path.join(os.path.dirname(path), 'consumed.json.tmp'), 'w') as f:
        json.dump(sorted(consumed), f)
    os.replace(os.path.join(os.path.dirname(path), 'consumed.json.tmp'),
               os.path.join(os.path.dirname(path), 'consumed.json'))


def load_state(path, model, opt=None):
    st = torch.load(path, map_location=model.dev, weights_only=False)
    with torch.no_grad():
        for k, p in model.named():
            p.copy_(st['params'][k])
    if opt is not None:
        opt.load_state_dict(st['opt'])
    model.invalidate()
    return st


def train(a):
    dev = 'cuda' if torch.cuda.is_available() and not a.cpu else 'cpu'
    dt = torch.bfloat16 if dev == 'cuda' else torch.float32
    torch.manual_seed(a.seed)
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    deadline = t0 + a.hours * 3600 - a.margin_s if a.hours else float('inf')
    model = TrainDrafter(a.base, a.target, dev, dt)
    opt = torch.optim.AdamW(model.groups(a.lr, a.cb_lr_mult), betas=(0.9, 0.95), eps=1e-8, weight_decay=0.0)
    path = os.path.join(a.out, 'ckpt.pt')
    step, cursor, consumed = 0, None, set()
    if os.path.exists(path):
        st = load_state(path, model, opt)
        step, cursor, consumed = st['step'], st['cursor'], set(st['consumed'])
        print(f'resumed step {step}, cursor {cursor}, {len(consumed)} shards consumed', flush=True)
    stop = {'sig': False}
    signal.signal(signal.SIGTERM, lambda *_: stop.update(sig=True))
    params = [p for _, p in model.named()]
    log = open(os.path.join(a.out, 'train_log.jsonl'), 'a')
    tap = os.path.join(a.data, 'tap')
    acc_n, acc_st, acc_w, t_ck, t_log, n_since = 0, torch.zeros(6), 0.0, time.time(), time.time(), 0
    done_shards, last, bstart, code = set(), cursor, cursor, 0
    for name, si, mi, rec, pos in micro_batches(tap, cursor, consumed, a.micro, a.anchor_frac, a.seed):
        if name == 'end':
            done_shards.add(si)
            continue
        if acc_n == 0:
            bstart = (name, si, mi)  # (where an unfinished batch restarts)
        gamma = a.gamma + (a.gamma_end - a.gamma) * min(1.0, step / max(1, a.total_steps))
        loss, wsum, st = model.loss(rec, pos, gamma, a.kl_w, a.sel_w, ckpt=dev == 'cuda')
        norm = a.batch * float(sum(math.exp(-j / gamma) for j in range(model.block - 1)))
        (loss / norm).backward()
        acc_n += len(pos)
        acc_st += st.float().cpu()
        acc_w += float(wsum)
        n_since += len(pos)
        last = (name, si, mi + 1)
        if acc_n < a.batch:
            continue
        torch.nn.utils.clip_grad_norm_(params, a.clip)
        f = lr_at(step, a.total_steps, a.warmup)
        for g in opt.param_groups:
            g['lr'] = g['base_lr'] * f
        opt.step()
        opt.zero_grad(set_to_none=True)
        model.invalidate()
        step += 1
        consumed |= done_shards
        done_shards = set()
        if step % a.log_every == 0:
            dtm = time.time() - t_log
            rec_ = dict(step=step, lr=a.lr * f, gamma=gamma, ce=float(acc_st[0] / acc_w), kl=float(acc_st[1] / acc_w),
                        sel=float(acc_st[2] / acc_w), top1=float(acc_st[3] / acc_st[5]),
                        top16=float(acc_st[4] / acc_st[5]), anchors_s=n_since / dtm, t=time.time() - t0)
            print(json.dumps(rec_), flush=True)
            log.write(json.dumps(rec_) + '\n')
            log.flush()
            t_log, n_since = time.time(), 0
        acc_n, acc_st, acc_w = 0, torch.zeros(6), 0.0
        if time.time() - t_ck > a.ckpt_min * 60 or time.time() > deadline or stop['sig'] or step >= a.max_steps:
            save(path, model, opt, step, last, consumed, a)
            t_ck = time.time()
            print(f'checkpoint step {step} at {time.time() - t0:.0f} s', flush=True)
            if time.time() > deadline or stop['sig'] or step >= a.max_steps:
                break
    else:
        code = NEED_DATA  # (the stream ran dry: the window taps more shards, then calls again)
        if acc_n:  # an unfinished batch: its gradients are dropped and it reruns from bstart after the resume
            consumed |= {x for x in done_shards if x < bstart[0]}
            last = bstart
        else:
            consumed |= done_shards
        if step:
            save(path, model, opt, step, last, consumed, a)
    if a.export and step:
        model.export(a.export)
        print(f'exported {a.export}', flush=True)
    return code


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', default=os.environ.get('MG_TRAIN_DIR', os.path.expanduser('~/llm/drafter_train')))
    ap.add_argument('--out', default=None, help='checkpoint dir (default DATA/run)')
    ap.add_argument('--base', default=os.environ.get('MG_DRAFTER', os.path.expanduser(
        '~/llm/models/Muse-Glimmer-1.5-30B-NVFP4-assistant')))
    ap.add_argument('--target', default=os.environ.get('MG_MODEL', os.path.expanduser(
        '~/llm/models/Muse-Glimmer-1.5-30B-NVFP4')))
    ap.add_argument('--export', default=None)
    ap.add_argument('--export-only', action='store_true')
    ap.add_argument('--hours', type=float, default=0.0)
    ap.add_argument('--margin-s', type=float, default=600, help='stop this long before --hours (checkpoint + export)')
    ap.add_argument('--ckpt-min', type=float, default=20)
    ap.add_argument('--lr', type=float, default=2e-5)
    ap.add_argument('--cb-lr-mult', type=float, default=3.0)
    ap.add_argument('--warmup', type=int, default=300)
    ap.add_argument('--total-steps', type=int, default=20000)  # (~10M anchors / 512: DRAFTER_PLAN.md §3)
    ap.add_argument('--max-steps', type=int, default=1 << 62)
    ap.add_argument('--batch', type=int, default=512, help='anchors per optimizer step')
    ap.add_argument('--micro', type=int, default=64, help='anchors per forward (one sequence)')
    ap.add_argument('--anchor-frac', type=float, default=0.5)
    ap.add_argument('--gamma', type=float, default=7.0)
    ap.add_argument('--gamma-end', type=float, default=7.0)
    ap.add_argument('--kl-w', type=float, default=0.5)
    ap.add_argument('--sel-w', type=float, default=1.0)
    ap.add_argument('--clip', type=float, default=1.0)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--log-every', type=int, default=20)
    ap.add_argument('--cpu', action='store_true')
    a = ap.parse_args(argv)
    a.out = a.out or os.path.join(a.data, 'run')
    if a.export_only:
        dev = 'cuda' if torch.cuda.is_available() and not a.cpu else 'cpu'
        model = TrainDrafter(a.base, a.target, dev)
        load_state(os.path.join(a.out, 'ckpt.pt'), model)
        print(model.export(a.export))
        return 0
    return train(a)


if __name__ == '__main__':
    sys.exit(main())
