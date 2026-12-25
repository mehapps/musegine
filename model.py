"""Muse Glimmer 1.5 forward as the engine runs it: one mixed step over row groups of several sequences, paged NVFP4
global KV (kvpool), private BF16 sliding rings, the fused edit, the ViT. Built only from the kernel references in
tests/kref.py (ARCHITECTURE §6), so this torch path is the CUDA path's arithmetic; on the GPU each kref call becomes
its kernel. Weights stay NVFP4/MXFP8 on disk (read per use with pread: no mmap pages count toward RSS, no fp32 copy of
the model is held); a step dequantizes each matrix in row chunks inside its GEMM.

    m = Model(model_dir, edit=ref.load_edit(path))     # dims from config.json (the real model, or a tiny test one)
    s = m.seq(pool)                                    # a running sequence: page table + sliding ring
    out = m.forward([Rows(s, pos0, ids, logits='last', media=(mask, feats))], taps=True)
    out[i].logits fp32 [k, V]; out[i].taps fp32 [n, 5, H]: the residual stream after target layers TAP_LAYERS, both
    writers and the edit included (the DFlash-2 taps, = HF hidden_states[L + 1]; dflash2.py's TAP SPEC). CUDA path with
    the drafter attached: bf16 views of the tap buffer, valid until the next forward (cuda drafter)
    m.embed_raw(ids), m.head_raw(h): the target tables lent to the drafter (no embedding norm; raw logits, top 16)
    m.vision(pixels, grid, video) -> fp32 LM rows for one media item

CUDA path (ARCHITECTURE §6 "cuda wiring"): Model(dir, edit, device='cuda') loads the weights onto the GPU, repacked
into the MMA tile orders (csrc/index.h), and forward() runs class Cuda: the same forward with every kref call
dispatched to its musegine_ext op over preallocated workspaces (engine attaches the pool / rings / decode buffers),
one CUDA graph per decode bucket. device='emu' runs that path on the CPU through tests/kemu.py (kref-emulated ops).
The DFlash-2 drafter runs there too (ARCHITECTURE §6 "cuda drafter": Cuda.load_drafter / attach_drafter,
dflash2.CudaDrafter).
"""
import json
import os
import time
from dataclasses import dataclass
from functools import partial

import numpy as np
import torch

import kvpool
import mega
import ref
import sparse
import spec
from tests import kref

LM, VT = 'model.language_model.', 'model.vision_tower.'
TAP_LAYERS = (1, 13, 25, 37, 49)  # DFlash-2 dflash_config.target_layer_ids
R = 2112                          # sliding ring rows: window 2048 + 64 verify rows (§3.5)
BF = torch.bfloat16
U8 = torch.uint8


@dataclass
class Dims:
    H: int
    layers: int
    nh: int
    nkv: int
    hd: int
    ffn: int
    vocab: int
    window: int
    qk_scale: float
    eps: float
    post_eps: float
    out_mult: float
    softcap: float
    theta: float
    glob: tuple
    VW: int
    VL: int
    VH: int
    VFFN: int
    vfull: frozenset

    @classmethod
    def from_dir(cls, d):
        with open(os.path.join(d, 'config.json')) as f:
            c = json.load(f)
        t, v = c['text_config'], c['vision_config']
        glob = tuple(x == 'full_attention' for x in t['layer_types'])
        thetas = [x for x, g in zip(t['layer_rope_theta'], glob) if not g]
        assert all(th == 0 for th, g in zip(t['layer_rope_theta'], glob) if g) and len(set(thetas)) == 1
        dims = cls(t['hidden_size'], t['num_hidden_layers'], t['num_attention_heads'], t['num_key_value_heads'],
                   t['head_dim'], t['intermediate_size'], t['vocab_size'], t['sliding_window'], t['qk_scale_factor'],
                   t['rms_norm_eps'], t['post_norm_eps'], t['output_multiplier'], t['final_logit_softcapping'],
                   float(thetas[0]), glob, v['hidden_size'], v['num_hidden_layers'], v['num_attention_heads'],
                   v['intermediate_size'],
                   frozenset(i for i, x in enumerate(v['layer_types']) if x == 'full_attention'))
        # the pool / snapshot layout is fixed (kvpool FORMAT): 13 global + 39 sliding layers, 2 KV heads x 128, W 2048
        assert (sum(glob), len(glob) - sum(glob), dims.nkv, dims.hd, dims.window, dims.vocab) == \
            (kvpool.G, kvpool.SW, kvpool.NKV, kvpool.HD, kvpool.W, kvpool.VOCAB), dims
        return dims


class Weights:
    """Tensors by name from the safetensors files of one directory; get() copies the bytes (pread), rows() gathers
    rows through a memmap (only those pages are touched)."""

    def __init__(self, d):
        idx = os.path.join(d, 'model.safetensors.index.json')
        if os.path.exists(idx):
            with open(idx) as f:
                files = sorted(set(json.load(f)['weight_map'].values()))
        else:  # (one file: the drafter)
            files = ['model.safetensors']
        self.loc, self.maps = {}, {}
        for fn in files:
            path = os.path.join(d, fn)
            header, base = ref.read_header(path)
            for name, meta in header.items():
                self.loc[name] = (path, base, meta)

    def __contains__(self, name):
        return name in self.loc

    def _meta(self, name):
        path, base, meta = self.loc[name]
        np_dt, dt = ref._DTYPES[meta['dtype']]
        a, b = meta['data_offsets']
        return path, base + a, b - a, np_dt, dt, meta['shape']

    def get(self, name):
        path, off, n, np_dt, dt, shape = self._meta(name)
        a = np.fromfile(path, dtype=np.uint8, count=n, offset=off)
        return torch.from_numpy(a).view(dt).reshape(shape)

    def rows(self, name, idx):
        path, off, n, np_dt, dt, shape = self._meta(name)
        if path not in self.maps:
            self.maps[path] = np.memmap(path, np.uint8, 'r')
        row = n // shape[0]
        mm = self.maps[path][off:off + n].reshape(shape[0], row)
        return torch.from_numpy(np.ascontiguousarray(mm[np.asarray(idx)])).view(dt).reshape(len(idx), *shape[1:])

    def f32(self, name):
        return self.get(name).float()


@dataclass
class Rows:
    """One sequence's rows in a step: tokens ids at positions pos0.. (prefill chunk, or decode/verify rows).
    media: (mask bool [n], feats fp32 [mask.sum(), H]) for media pads. logits: None | 'last' | 'all' | 'hidden' (the
    final residual rows instead). ids: a list or an int64 tensor (phase 4: a view of the engine's decode buffer).
    tap: fill .taps for this group even when forward(taps=False) (phase 3: only speculating sequences need them).
    seq: anything with .pool, .tbl.t (page table) and .ring: a Seq, or a decode-buffer view of one (phase 4).
    tree: (depth [n], ancestor mask [n]) of the rows (tree spec, CUDA decode block only; index.h tree_key): row r sits at
    position pos0 + depth[r], its K / V at pos0 + r; None: rows at pos0, pos0 + 1, ..."""
    seq: object
    pos0: int
    ids: list
    logits: str = None
    media: tuple = None
    out: object = None
    taps: object = None
    tap: bool = False
    tree: tuple = None


class Seq:
    """A running sequence's device state: page table into the global pool + its sliding ring
    bf16 [R, 39, 2 (K post-RoPE, V), 2, 128] + (speculating, phase 3) its drafter ring bf16 [R, 5, 2, 8, 128]
    (dflash2.RingDrafter; positions [dlo, dn) hold valid drafter K/V). ring / dring: views of the engine's per-slot
    buffers (fixed addresses for CUDA graphs, phase 4), else allocated here."""

    def __init__(self, pool, ring=None, dring=None):
        self.pool, self.tbl = pool, pool.new_table()
        self.ring = torch.zeros(R, kvpool.SW, 2, kvpool.NKV, kvpool.HD, dtype=BF) if ring is None else ring
        self.dring, self.dlo, self.dn = dring, 0, 0

    def state(self, P, dwin=True):
        """Window snapshot at P (kvpool state 'win'; + 'dwin' when asked and the drafter ring holds all its rows)."""
        st = {'win': _snap(self.ring, P)}
        if dwin and self.dring is not None and self.dn == P and self.dlo <= P - min(P, kvpool.W):
            st['dwin'] = _snap(self.dring, P)
        return st

    def load(self, state, P):
        _restore(self.ring, state['win'], P)
        self.dlo = self.dn = P  # (no drafter window: the drafter's context restarts at P)
        if self.dring is not None and 'dwin' in state:
            _restore(self.dring, state['dwin'], P)
            self.dlo = P - len(state['dwin'])


def _snap(ring, P):
    """kref.snapshot_copy; on the GPU the ring_window_copy op."""
    if not ring.is_cuda:
        return kref.snapshot_copy(ring, P, kvpool.W)
    import musegine_ext as me
    win = torch.empty(min(P, kvpool.W), *ring.shape[1:], dtype=ring.dtype, device=ring.device)
    me.ops.ring_window_copy(ring, win, P, 0)
    return win


def _restore(ring, win, P):
    if not ring.is_cuda:
        return kref.snapshot_restore(ring, win, P)
    import musegine_ext as me
    me.ops.ring_window_copy(ring, win.contiguous(), P, 1)


def _tile_starts(d):
    """First score tile of every unit row of a descriptor block, skipped rows (0 candidates) included: the kernel's
    binary search needs them nondecreasing."""
    t = -(-d[:, sparse.SD_NC] // sparse.PT)
    d[:, sparse.SD_T0] = np.cumsum(t) - t


def sparse_units(g, ps, cf, kmax=None):
    """Sparse global attention units of a row group (ARCHITECTURE §6 "sparse global attention", sparse.py):
    [((r0, r1), Plan or None)] over its rows, or None when no unit is sparse (the dense path, untouched). A decode
    group (buffered) has a unit per row (positions ps; its rows read keys up to kmax, default the last position); a
    prefill group QB-row units cut at absolute positions, its chunk starting at ps[0]."""
    if not cf.on:
        return None
    p = [int(v) for v in ps]
    km = p[-1] if kmax is None else kmax
    if getattr(g, 'buffered', False):
        out = [((r, r + 1), sparse.plan(v, v, v, km, cf)) for r, v in enumerate(p)]
    else:
        out = [((a, b), sparse.plan(p[a], p[b - 1], p[0], p[b - 1], cf))
               for a, b in sparse.eager_units(p[0], len(p), cf.qb)]
    return out if any(pl is not None for _, pl in out) else None


def tree_move(seq, p0, moves):
    """Tree spec, after acceptance: the kept rows' K / V from their storage positions to their path positions, moves
    [(src offset, dst offset)] from p0 (src > dst, each dst below every later src, so one gather then one scatter per
    tensor is safe): the sliding ring rows (every sliding layer) and the global page slots (every global layer)."""
    if not moves:
        return
    src = torch.tensor([p0 + a for a, _ in moves])
    dst = torch.tensor([p0 + b for _, b in moves])
    ring = seq.ring
    ring[(dst % ring.shape[0]).to(ring.device)] = ring[(src % ring.shape[0]).to(ring.device)]
    pool, t = seq.pool, seq.tbl.t
    dev = t.device
    src, dst = src.to(dev), dst.to(dev)
    ss = t[src // kvpool.PAGE] * kvpool.PAGE + src % kvpool.PAGE
    ds = t[dst // kvpool.PAGE] * kvpool.PAGE + dst % kvpool.PAGE
    for n in ('k', 'ks', 'v', 'vs'):
        pool.set_slot_rows(n, ds, pool.slot_rows(n, ss))
    if getattr(pool, 'on_pages', None) and getattr(seq.tbl, 'pages', None) is not None:  # sparse: moved-into pages
        lo, hi = p0 + min(b for _, b in moves), p0 + max(b for _, b in moves) + 1
        pool.on_pages([(seq.tbl.pages[i], nv) for i, nv in sparse.touched(lo, hi - lo)])


class Model:
    def __init__(self, model_dir, edit=None, device='cpu'):
        """device 'cpu': the kref torch path; 'cuda[:n]': the CUDA path (class Cuda; weights go to the GPU here);
        'emu': the CUDA path on the CPU with tests/kemu.py's kref-emulated ops (wiring tests)."""
        self.d = d = Dims.from_dir(model_dir)
        self.w = Weights(model_dir)
        self.edit = edit or {}
        self.sliding = {i: n for n, i in enumerate(i for i in range(d.layers) if not d.glob[i])}
        self.gidx = {i: n for n, i in enumerate(i for i in range(d.layers) if d.glob[i])}
        self.gain = {}
        for i in range(d.layers):  # fp32(1 + w), once (kref.prenorm)
            for n in ('input_layernorm', 'post_attention_layernorm', 'pre_feedforward_layernorm',
                      'post_feedforward_layernorm'):
                self.gain[i, n] = 1 + self.w.f32(f'{LM}layers.{i}.{n}.weight')
        self.final = self.w.f32(LM + 'norm.weight')
        self.ws2 = {n[:-len('.weight_scale_2')]: float(self.w.f32(n))
                    for n in self.w.loc if n.endswith('weight_scale_2')}
        for i in range(d.layers):  # the fused GEMMs need one ws2 per group (§2: shared in the package)
            p = f'{LM}layers.{i}.'
            assert len({self.ws2[p + 'self_attn.' + n] for n in ('q_proj', 'k_proj', 'v_proj', 'gate_proj')}) == 1
            assert self.ws2[p + 'mlp.gate_proj'] == self.ws2[p + 'mlp.up_proj']
        self.cuda = None
        if str(device) != 'cpu':
            if device == 'emu':
                from tests.kemu import Emu
                self.cuda = Cuda(self, torch.device('cpu'), Emu())
            else:
                import musegine_ext as me
                self.cuda = Cuda(self, torch.device(device), me.ops)

    def seq(self, pool):
        return Seq(pool)

    # ------------------------------------------------------------------------------------------------ weights
    def _nv(self, *names):
        """NVFP4 codes + scales of one or several linears, rows concatenated (one fused GEMM), and their shared ws2."""
        w = torch.cat([self.w.get(n + '.weight') for n in names])
        s = torch.cat([self.w.get(n + '.weight_scale') for n in names])
        return w, s, self.ws2[names[0]]

    # ------------------------------------------------------------------------------------------------ text
    def embed(self, ids):
        w = self.w.rows(LM + 'embed_tokens.weight', ids)
        s = self.w.rows(LM + 'embed_tokens.weight_scale', ids)
        return kref.embed_rows(w, s, self.ws2[LM + 'embed_tokens'], self.d.eps)

    def embed_raw(self, ids):
        """The drafter's embedding table: embed_tokens rows as stored, no RMSNorm (kref.drafter_embed)."""
        return kref.drafter_embed(self.w.rows(LM + 'embed_tokens.weight', ids),
                                  self.w.rows(LM + 'embed_tokens.weight_scale', ids), self.ws2[LM + 'embed_tokens'])

    def head_raw(self, h):
        """The drafter's head: raw h @ lm_head^T (no multiplier, no softcap), top 16 -> (u [B, 16], ids [B, 16])."""
        return kref.drafter_head(h, *self._nv('lm_head'))

    def forward(self, groups, taps=False):
        """One step over the row groups (each a Rows of a different sequence). Writes their K/V (pages, rings), fills
        g.out (logits as asked) and g.taps. Rows are independent of each other, bit for bit (kref.mm)."""
        if self.cuda is not None:
            return self.cuda.forward(groups, taps)
        d = self.d
        xs = []
        for g in groups:
            ids = torch.as_tensor(g.ids, dtype=torch.long)
            mm = g.media[0] if g.media is not None else torch.zeros(len(ids), dtype=torch.bool)
            x = self.embed(torch.where(mm, 0, ids).tolist())
            if g.media is not None:
                x[mm] = g.media[1]
            xs.append(x)
            if taps or g.tap:
                g.taps = torch.empty(len(ids), len(TAP_LAYERS), d.H)
        x = torch.cat(xs)
        sl = []
        o = 0
        for g in groups:
            sl.append(slice(o, o + len(g.ids)))
            o += len(g.ids)
        pos = [torch.arange(g.pos0, g.pos0 + len(g.ids)) for g in groups]
        cs = [kref.rope_tables(p, d.hd, d.theta) for p in pos]
        for i in range(d.layers):
            self._layer(i, x, groups, sl, pos, cs)
            if i in TAP_LAYERS:
                for g, s in zip(groups, sl):
                    if g.taps is not None:
                        g.taps[:, TAP_LAYERS.index(i)] = x[s]
        for g, s in zip(groups, sl):
            if g.logits == 'hidden':  # the final residual rows (pre-norm), for callers that make logits themselves
                g.out = x[s].clone()
        want = [(g, s) for g, s in zip(groups, sl) if g.logits in ('last', 'all')]
        if want:
            rows = torch.cat([torch.arange(s.start, s.stop)[-1 if g.logits == 'last' else 0:] for g, s in want])
            lg = self.logits(x[rows])
            o = 0
            for g, s in want:
                n = 1 if g.logits == 'last' else s.stop - s.start
                g.out = lg[o:o + n]
                o += n
        return groups

    def logits(self, x):
        if self.cuda is not None:
            return self.cuda.logits(x)
        h = kref.prenorm(x, self.final, self.d.eps)
        w, s, ws2 = self._nv('lm_head')
        return kref.lm_head_softcap(h, w, s, ws2, self.d.out_mult, self.d.softcap)

    def _layer(self, i, x, groups, sl, pos, cs):
        d, p = self.d, f'{LM}layers.{i}.'
        glob = d.glob[i]
        h = kref.prenorm(x, self.gain[i, 'input_layernorm'], d.eps)
        qkvg = (p + 'self_attn.' + n for n in ('q_proj', 'k_proj', 'v_proj', 'gate_proj'))
        acc = kref.gemm_w4a16(h, *self._nv(*qkvg))
        del h
        att = torch.empty(len(x), d.nh * d.hd, dtype=BF)
        sp = sparse.cfg() if glob else None
        for g, s, ps, (cos, sin) in zip(groups, sl, pos, cs):
            q, k, v, gate = kref.qkvg_epilogue(acc[s], d.nh, d.nkv, d.hd, d.qk_scale, d.eps,
                                               None if glob else cos, None if glob else sin)
            if glob:
                kk, vv, kp = self._global_kv(g.seq, self.gidx[i], ps, k, v)
                win = None
            else:
                kk, vv, kp = self._sliding_kv(g.seq, self.sliding[i], ps, k, v)
                win = d.window
            f8 = kref.attn_fp8_mode() if glob and not getattr(g, 'buffered', False) else 0  # (the CUDA eager rows)
            if glob and (units := sparse_units(g, ps, sp)) is not None:  # sparse global attention
                km = kref.sparse_summary(kk[:max(pl.rs for _, pl in units if pl) * sparse.PAGE])
                for (r0, r1), pl in units:
                    qr, pr, gr = q[r0:r1], ps[r0:r1], gate[r0:r1]
                    if pl is None:
                        kx, vx, kq = kk, vv, kp
                    else:
                        qv = kref.sparse_pool(qr, sparse.sub_rows(r1 - r0, sp))
                        ub = kref.sparse_scores(qv, km[pl.ns:pl.rs], sp.score)
                        if sp.heads:  # (sparse r3: each kv head its own pages, the same key count)
                            idx = kref.sparse_pick(ub, pl.k, d.nkv)
                            ix = torch.stack([torch.cat([torch.arange(a, b) for a, b in
                                                         sparse.key_index(pl, idx[h], int(pr[-1]))])
                                              for h in range(d.nkv)], 1)
                            hh = torch.arange(d.nkv)
                            kx, vx = kk[ix, hh], vv[ix, hh]
                        else:
                            idx = kref.sparse_pick(ub, pl.k)
                            ix = torch.cat([torch.arange(a, b) for a, b in sparse.key_index(pl, idx, int(pr[-1]))])
                            kx, vx = kk[ix], vv[ix]
                        kq, pr = torch.arange(len(ix)), pr - pl.D
                    if f8:
                        o = kref.attn_prefill_fp8(qr, pr, kx.to(BF), vx.to(BF), kq, gate=gr, G=G_GLOBAL, qk8=f8 == 1,
                                                  fast=kref.attn_fp8_fast(), i8=kref.attn_fp8_i8(),
                                                  fast_pv=kref.attn_fp8_fast_pv(), poly=kref.attn_fp8_poly(),
                                                  cr=kref.attn_fp8_cr())
                    else:
                        o = kref.attention(qr, pr, kx, vx, kq, gate=gr)
                    att[s][r0:r1] = o.reshape(r1 - r0, -1)
                continue
            if not glob and kref.attn_slide8() and not getattr(g, 'buffered', False):  # cold prefill r11
                att[s] = kref.attn_prefill_fp8(q, ps, kk.to(BF), vv.to(BF), kp, gate=gate, G=G_SLIDING, fast=True,
                                               window=win).reshape(len(ps), -1)
                continue
            if f8:
                att[s] = kref.attn_prefill_fp8(q, ps, kk.to(BF), vv.to(BF), kp, gate=gate, G=G_GLOBAL, qk8=f8 == 1,
                                               fast=kref.attn_fp8_fast(), i8=kref.attn_fp8_i8(),
                                               fast_pv=kref.attn_fp8_fast_pv(), poly=kref.attn_fp8_poly(),
                                               cr=kref.attn_fp8_cr()).reshape(len(ps), -1)
                continue
            att[s] = kref.attention(q, ps, kk, vv, kp, window=win, gate=gate).reshape(len(ps), -1)
        del acc
        self._writer(i, 'attn', x, kref.gemm_w4a16(att, *self._nv(p + 'self_attn.o_proj')),
                     self.gain[i, 'post_attention_layernorm'])
        del att
        a, as_, gs = kref.prenorm_quant(x, self.gain[i, 'pre_feedforward_layernorm'], d.eps)
        gu = kref.gemm_w4a4(a, as_, gs, *self._nv(p + 'mlp.gate_proj', p + 'mlp.up_proj'))
        m, amax = kref.swiglu_epilogue(gu, d.ffn)
        del gu
        a, as_, gs = kref.down_act_quant(m, amax)
        del m
        self._writer(i, 'mlp', x, kref.gemm_w4a4(a, as_, gs, *self._nv(p + 'mlp.down_proj')),
                     self.gain[i, 'post_feedforward_layernorm'])

    def _writer(self, i, kind, x, y, gain):
        e = self.edit.get((i, kind))
        parts = kref.edit_partials(y, e[0]) if e is not None else None
        kref.post_edit_residual(x, y, parts, e[0] if e else None, e[1] if e else 0.0, gain, self.d.post_eps)

    def _global_kv(self, seq, gi, ps, k, v):
        """Write the rows' NVFP4 K/V into the pool (this layer), read back every key [0, end) dequantized."""
        pool, tbl = seq.pool, seq.tbl
        rows = kref.kv_page_write(k, v)
        slots = tbl.t[ps // kvpool.PAGE] * kvpool.PAGE + ps % kvpool.PAGE
        for n, val in rows.items():
            pool.set_slot_layer(n, slots, gi, kvpool._u8(val))
        end = int(ps[-1]) + 1
        allp = torch.arange(end)
        slots = tbl.t[allp // kvpool.PAGE] * kvpool.PAGE + allp % kvpool.PAGE
        got = {n: pool.slot_rows(n, slots)[:, gi].view(pool.t[n].dtype) for n in rows}
        kk, vv = kref.kv_page_read(got)
        return kk, vv, allp

    def _sliding_kv(self, seq, li, ps, k, v):
        """Keys for the rows' window: ring positions [lo, pos0) + the rows' own (bf16), then the rows go to the ring."""
        p0 = int(ps[0])
        lo = max(0, p0 - (self.d.window - 1))
        old = torch.arange(lo, p0)
        rk = seq.ring[kref.ring_slot(old, R), li]                    # [n_old, 2, nkv, hd]
        kk = torch.cat([rk[:, 0].float(), kref.bf(k)])
        vv = torch.cat([rk[:, 1].float(), kref.bf(v)])
        kref.kv_ring_write(seq.ring, li, ps, k, v)
        return kk, vv, torch.cat([old, ps])

    # ------------------------------------------------------------------------------------------------ vision
    def _vit_w(self, prefix):
        """Exact dequantized ViT weight as bf16 [N, K] and its epilogue ws2 (NVFP4 only)."""
        if prefix + '.weight_scale_2' in self.w:
            return kref.nvfp4_dequant(self.w.get(prefix + '.weight'), self.w.get(prefix + '.weight_scale')).to(BF), \
                self.ws2[prefix]
        if prefix + '.weight_scale_inv' in self.w:
            w = kref.mxfp8_dequant(self.w.get(prefix + '.weight'), self.w.get(prefix + '.weight_scale_inv'))
            return w.to(BF), None
        return self.w.get(prefix + '.weight'), None

    def _vlin(self, x, prefix, bias=True):
        w, ws2 = self._vit_w(prefix)
        b = self.w.f32(prefix + '.bias') if bias else torch.zeros(w.shape[0])
        return kref.vit_linear(x, w, b, ws2)

    def vision(self, pixels, grid, video):
        """LM rows fp32 [tokens, H] for one image (grid (1, h, w)) or video (grid (pairs, h, w)) from the processor's
        pixel values [t h w, 1176]. Frame pairs attend only within themselves (window / full layers as configured)."""
        if self.cuda is not None:
            return self.cuda.vision(pixels, grid, video)
        d = self.d
        t, h, w = grid
        hw = h * w
        idx, wt = ref.pos_embed_taps(h, w)
        pe = self.w.f32(VT + 'patch_embedder.patch_embedding.weight')
        table = self.w.f32(VT + 'patch_embedder.position_embedding_table.weight')
        x = torch.cat([kref.patch_embed(pixels[j * hw:(j + 1) * hw], pe, table, idx, wt) for j in range(t)])
        x = kref.layer_norm(x, self.w.f32(VT + 'ln_pre.weight'), self.w.f32(VT + 'ln_pre.bias'))
        cos, sin = ref.vision_rope(h, w)
        hd = d.VW // d.VH
        wins = ref.vision_windows(h, w)
        for i in range(d.VL):
            p = f'{VT}layers.{i}.'
            n = kref.layer_norm(x, self.w.f32(p + 'norm1.weight'), self.w.f32(p + 'norm1.bias')).to(BF)
            q, k, v = (self._vlin(n, p + 'attn.' + m).view(-1, d.VH, hd) for m in ('q_proj', 'k_proj', 'v_proj'))
            a = torch.empty(len(x), d.VH, hd, dtype=BF)
            sets = [torch.arange(hw)] if i in d.vfull else wins
            for j in range(t):
                for sel in sets:
                    r = j * hw + sel
                    qq = kref.rope(q[r], cos[sel], sin[sel]).to(BF)
                    kk = kref.rope(k[r], cos[sel], sin[sel]).to(BF)
                    a[r] = kref.attention(qq, None, kk, v[r].to(BF), torch.arange(len(sel)), causal=False)
            x = x + self._vlin(a.view(len(x), -1), p + 'attn.proj')
            n = kref.layer_norm(x, self.w.f32(p + 'norm2.weight'), self.w.f32(p + 'norm2.bias')).to(BF)
            m = kref.gelu(self._vlin(n, p + 'mlp.fc1')).to(BF)
            x = x + self._vlin(m, p + 'mlp.fc2')
        x = kref.layer_norm(x, self.w.f32(VT + 'ln_post.weight'), self.w.f32(VT + 'ln_post.bias'))
        if video:
            x = kref.video_pool(x, t, h, w)
            h, w = h // 2, w // 2
        x = torch.cat([kref.pixel_shuffle(x[j * h * w:(j + 1) * h * w], h, w) for j in range(t)])
        x = kref.gelu(self._vlin(x.to(BF), 'model.vision_adapter.fc1', bias=False)).to(BF)
        x = kref.gelu(self._vlin(x, 'model.vision_adapter.fc2', bias=False)).to(BF)
        x = self._vlin(x, 'model.vision_projection', bias=False)
        return x * kref.rms_rsqrt(x, d.eps)[:, None]


# ==================================================================================================== CUDA backend
# codes shared with musegine_ext / csrc (tests/test_cuda_wiring.py checks they match)
EPI_PLAIN, EPI_SWIGLU, EPI_SOFTCAP = 0, 1, 2
GEMM_AUTO, GEMM_DECODE, GEMM_CUDA_CORE, GEMM_PREFILL = 0, 1, 2, 3
GEMM_PF_DEEP = 128                         # variant bit: deep L2 prefetch (perf round 2)
GEMM_WS = 256                              # variant bit: warp-specialized W4A16 decode kernel, T <= 16 (decode r4)
GEMM_WS_ON = 512                           # variant bit (with GEMM_WS): that kernel whatever MG_GEMM_WS (drafter r2)
GEMM_SKINNY = 4                            # variant kind: skinny-M decode kernels at any T <= 64 (spec r8)
REPACK_W4A4, REPACK_W4A16 = 0, 2           # (+ 1: their scales)
ROWS_PLAIN, ROWS_SWIGLU = 0, 1
ATTN_GLOBAL, ATTN_SLIDING, ATTN_VIT, ATTN_DRAFTER = 0, 1, 2, 3
G_GLOBAL, G_SLIDING, G_VIT = 8, 1, 1      # splits per attention group: global 4,096 keys (window A perf: 16,384 left
#                                           most decode CTAs idle below 1M), = csrc/index.h
# cold prefill r13 (MG_ATTN_FP8X=18): eager rows a step needs for the 12-row global CTA table (smaller steps keep the
# 8-row table: csrc runs 10's key-split kernel for the short calls that would split)
G12_MIN = int(os.environ.get('MG_G12_MIN', 1024))
VE_F32, VE_RESID, VE_GELU_BF16, VE_F32_DEC = 0, 1, 2, 3  # (DEC: few-row kernel, spec perf)
VIT_PATCHES = 16384                         # ViT rows per pass (a max image; videos run in chunks of frame pairs, §4)
BUCKETS_B = (1, 2, 3, 4, 6, 8)              # decode graph buckets (§3.1): requests x verify width
BUCKETS_W = (1, 16, 32, 64)
# spec r8: the 64-row verify bucket exists for B = 1 only (63-node trees of a lone request; model.Cuda.wide), when
# MG_TREE >= 63 or MG_WIDE=1 (benches); every other bucket keeps W <= the engine's DecodeBuf.W (32)
WIDE_W = 64


def wide_on():
    return os.environ.get('MG_WIDE', '1' if spec.TREE >= WIDE_W - 1 else '0') != '0'
# spec perf: rows per decode-attention CTA in W > 1 (verify) buckets. 1 (default): one CTA per row, i.e. a verify
# row runs exactly as a W = 1 row (the coop / coop2 kernels, same key range: verify == single by construction), W
# rows' CTAs run in parallel and share K / V through L2 (consecutive CTAs); 4: attn_kernel, one pass of 4 rows; 0:
# one CTA of all W rows (before spec perf: W / 4 serial passes on nkv x J CTAs, 1.8x a W = 1 step at W = 16).
VERIFY_CTA = int(os.environ.get('MG_VERIFY_CTA', 1))


def verify_rows(W):
    """Rows per decode-attention CTA in a bucket of width W (VERIFY_CTA; W = 1: one row)."""
    if W <= 1:  # (W = 0: no decode block this step)
        return 1
    r = W if VERIFY_CTA <= 0 else min(VERIFY_CTA, W)
    assert W % r == 0, (W, r)
    return r


J_SLIDING = 6                               # key groups a sliding decode CTA spans: 2047 + 31 keys over 512-key splits
SP_NCMAX = 8192                              # candidate pages a sparse unit may score (csrc/sparse.cuh SP_NCMAX)
J_DENSE = 64                                # global key groups per row the decode partials hold at a full bucket
#                                           (256k keys); a step with a longer row attends one request at a time
NT_BUCKETS = (8, 16, 32, 64)                # decode GEMM n-tile buckets (csrc/ops_gemm.cu nt_of)
GEMMS = ('qkvg', 'o', 'gu', 'down', 'lm_head')
VARIANTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'gemm_variants.json')
# drafter r2: the drafter round's W4A16 GEMMs per matrix ('dqkv' / 'do' / 'dgu' / 'ddown' / 'dlm' (raw lm_head) : n-tile
# bucket), written by
# tests/gpu_kernels.py --bench-drafter (merged into the table; window A's sweep rewrites gemm_variants.json alone)
DRAFTER_VARIANTS = os.path.join(os.path.dirname(VARIANTS), 'drafter_variants.json')
DRAFTER_GEMMS = ('dqkv', 'do', 'dgu', 'ddown', 'dlm', 'dfc', 'dkv')  # (+ spec r6: the extend's fc / k|v)


def dr2(piece):
    """drafter r2 switch (ARCHITECTURE §8 "drafter r2"): MG_DR2_<piece> (GLUE / WALK / TOPK / GEMM; csrc also reads
    MG_DR2_ATTN / MG_DR2_TOPK), default MG_DRAFTER_R2 (1); 0 = the old path, same drafts. Read per call, so an eager
    round follows the environment and a captured graph keeps what it captured."""
    return int(os.environ.get(f'MG_DR2_{piece}', os.environ.get('MG_DRAFTER_R2', '1')))
# kref function -> the op that runs it on the GPU (the dispatch table; every op must exist in musegine_ext)
DISPATCH = {
    'embed_rows': 'embed_rows', 'prenorm': 'prenorm', 'prenorm_quant': 'prenorm', 'gemm_w4a16': 'gemm_w4a16',
    'qkvg_epilogue': 'qkvg_post', 'kv_page_write': 'qkvg_post', 'kv_ring_write': 'scratch_to_ring',
    'rope_tables': 'qkvg_post', 'attention': 'attention', 'edit_partials': 'post_edit_residual',
    'post_edit_residual': 'post_edit_residual', 'gemm_w4a4': 'gemm_w4a4', 'swiglu_epilogue': 'gemm_w4a4',
    'down_act_quant': 'down_act_quant', 'lm_head_softcap': 'gemm_w4a16', 'snapshot_copy': 'ring_window_copy',
    'snapshot_restore': 'ring_window_copy', 'process_logits': 'sample', 'sample_threshold': 'sample',
    'sample_pick': 'sample', 'logprobs': 'sample', 'repack': 'repack',
    'mxfp8_dequant': 'dequant_mxfp8', 'nvfp4_dequant': 'dequant_nvfp4', 'vit_linear': 'vit_gemm',
    'patch_embed': 'patch_embed', 'layer_norm': 'layer_norm', 'rope': 'vit_qkv_post', 'video_pool': 'video_pool',
    'pixel_shuffle': 'pixel_shuffle', 'gelu': 'vit_gemm', 'rms_rsqrt': 'prenorm',
    # cuda drafter (#11)
    'drafter_embed': 'drafter_embed', 'drafter_residual_norm': 'prenorm', 'drafter_conv': 'drafter_conv',
    'drafter_qk': 'head_norm_rope', 'drafter_swiglu': 'swiglu_bf16', 'drafter_head': 'gemm_w4a16',
    'selector_top': 'topk_rows', 'codebook_scores': 'codebook_scores',
    # drafter r2 (fused round pieces; the drafter_residual_norm / drafter_qk / walk arithmetic above)
    'drafter_walk': 'drafter_walk', 'drafter_residual_norm+copy': 'drafter_resnorm', 'drafter_qk x3': 'drafter_qkv_post',
    # sparse global attention (MG_SPARSE)
    'sparse_summary': 'kv_summary', 'sparse_pool+scores+pick': 'sparse_select',
}


def dispatch_table(ops):
    """{kref name: bound op} for every entry of DISPATCH; a missing op fails here, at startup, by name."""
    out, missing = {}, []
    for k, name in DISPATCH.items():
        try:
            out[k] = getattr(ops, name)
        except (AttributeError, RuntimeError):
            missing.append(name)
    if missing:
        raise RuntimeError(f'musegine_ext lacks ops {sorted(set(missing))} (rebuild: python setup.py build_ext '
                           f'--inplace)')
    return out


def nt_bucket(T):
    return next(b for b in NT_BUCKETS if T <= b)


def load_variants(path=VARIANTS, drafter=DRAFTER_VARIANTS):
    """Decode GEMM variant table {'<gemm>:<n-tile bucket>': variant} written by window A's sweep
    (tests/gpu_window_a_engine.py), + the drafter round's per-matrix entries (drafter r2, --bench-drafter); missing
    entries use the MMA decode default."""
    out = {}
    for p in (path, drafter):
        try:
            with open(p) as f:
                out.update({k: int(v) for k, v in json.load(f).get('variants', {}).items()})
        except (OSError, ValueError, TypeError):
            pass
    return out


ATTN_VARIANTS = os.path.join(os.path.dirname(VARIANTS), 'attn_variants.json')
COOP2_DEFAULT = {1: 1 << 19, 2: 1 << 17}   # perf round 3, before a measurement: coop2 at >= 512k keys at B = 1, at
#                                           >= 128k from B = 2 (window P2's four points); never = 2^31 - 1
COOP2_NEVER = (1 << 31) - 1


def load_attn_variants(path=ATTN_VARIANTS):
    """perf round 3: global decode attention crossover {B: keys from which coop2 beats coop} (W = 1 buckets),
    written by tests/gpu_kernels.py --bench ('coop2_from', null = never); missing / unreadable: COOP2_DEFAULT."""
    try:
        with open(path) as f:
            t = json.load(f)['coop2_from']
        return {int(b): COOP2_NEVER if v is None else int(v) for b, v in t.items()} or dict(COOP2_DEFAULT)
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return dict(COOP2_DEFAULT)


def load_verify_mma_from(path=os.environ.get('MG_VERIFY_COST') or os.path.join(os.path.dirname(VARIANTS), 'verify_cost.json')):
    """spec perf: the context (keys) from which a verify group's global decode attention runs on the 8-warp verify
    kernel (attn_prefill_kernel<KS_PAGES, true>) instead of one coop CTA per row: MG_VERIFY_MMA_FROM, else
    'mma_from' of data/verify_cost.json (tests/gpu_profile.py -k verify measures the crossover; null = never), else
    32,768 [e]. Both give the same bits (the kernel matrix checks it), so this is speed only."""
    if os.environ.get('MG_VERIFY_MMA_FROM'):
        return int(os.environ['MG_VERIFY_MMA_FROM'])
    try:
        with open(path) as f:
            v = json.load(f)['mma_from']
        return COOP2_NEVER if v is None else int(v)
    except (OSError, ValueError, KeyError, TypeError):
        return 1 << 15


def attn_sel(c2, W, vfrom):
    """attention's coop2_from argument: the coop / coop2 crossover c2, plus (bits 32+) the verify-kernel context
    vfrom for the per-row CTAs of W = 16 / 32 buckets (csrc/ops_attn.cu)."""
    return c2 | (vfrom << 32) if W % 8 == 0 and verify_rows(W) == 1 else c2


def coop2_from(table, B):
    """The crossover of the largest measured B <= B (the smallest measured one below it)."""
    return table[max((b for b in table if b <= B), default=min(table))]


def part_slots(tdec, W, jg):
    """(row, key group) slots of the decode attention partials: every row of a full bucket at J_DENSE groups, one
    request (W rows) at the longest context (jg groups), the sliding layers' J_SLIDING."""
    return max(tdec * min(jg, J_DENSE), W * jg, tdec * J_SLIDING)


def workspace_bytes(d, tmax, tdec, jg, W=32):
    """Bytes of Cuda's step workspaces (ARCHITECTURE §4 'prefill workspace' + the decode attention partials): per row
    the fp32 residual / GEMM outputs, bf16 activations, NVFP4 activation codes, the SwiGLU bf16 m; the decode
    attention group partials [nh, hd] fp32 + (m, l) per part_slots slot."""
    H, F, nq = d.H, d.ffn, d.nh * d.hd
    nqkvg = (2 * d.nh + 2 * d.nkv) * d.hd
    row = (4 * H                      # x  residual fp32
           + 2 * H                    # h  bf16 pre-norm output
           + 4 * nqkvg                # acc fp32 q|k|v|gate
           + 3 * 2 * nq               # q / gate / attention out bf16
           + 4 * H                    # y  writer output fp32
           + H // 2 + H // 16 + 4     # NVFP4 activations (codes, scales, gs) for gate|up
           + 2 * F + 4 * (F // 128)   # m bf16 + amax partials (#1, phase 2)
           + F // 2 + F // 16 + 4     # NVFP4 activations for down
           + 2 * 2 * d.nkv * d.hd)    # sliding K / V scratch bf16
    part = part_slots(tdec, W, jg) * d.nh * (d.hd + 2) * 4
    return {'rows': tmax * row, 'part': part, 'per_row': row}


def drafter_bytes(dr, slots, tmax, bmax):
    """Device bytes of the cuda drafter besides its weights (VRAM plan): drafter rings [slots + 1, R, 5, 2, 8, 128]
    bf16 (§4 'drafter ring'), the tap buffer bf16 [tmax, 5, H] + extend K|V fp32 [tmax, 2 kv heads 128], the round's
    workspaces for bmax requests (16 rows each, 17 for the attention; gate|up fp32 dominates)."""
    H, F, nq, kv = dr.H, dr.ffn, dr.nq * dr.hd, dr.nkv * dr.hd
    n16, n17 = 16 * bmax, 17 * bmax
    work = n16 * (4 * H * 5 + 2 * H * 2 + 4 * 4 * H // dr.group + 4 * (nq + 2 * kv) + 2 * (nq + 2 * kv) + 2 * nq
                  + 4 * 2 * F + 2 * F) + n17 * (2 * (nq + 2 * kv) + 2 * nq + 4 * dr.nq * J_SLIDING * (dr.hd + 2)) \
        + 15 * bmax * (2 * H + 16 * (4 + 8 + 8) + 4 * 256 + 4 * 256 + 4 * 64 * 2 * 16)  # (+ drafter r2's top-16 scratch)
    return {'rings': (slots + 1) * R * dr.L * 2 * kv * 2, 'taps': tmax * (len(TAP_LAYERS) * H * 2 + 4 * 2 * kv),
            'work': work}


class Cuda:
    """Model.forward on the GPU: the kref calls of the torch path, each as its musegine_ext op (DISPATCH), over
    workspaces allocated once (attach) so a step allocates nothing, and one CUDA graph per decode bucket (B, W).

    Row layout of a step: [eager rows | decode block]. Eager rows are prefill chunks and decode groups without a
    decode-buffer row: per group consecutive rows, attention in direct mode on CTAs of 4 rows, sliding K/V through
    the scratch (ring after the attention: scratch_to_ring, the last min(n, R) rows). The decode block holds the
    engine's buffered groups (engine.DecodeBuf row j = request j) at rows [j W, j W + W): real rows write their ring
    row in qkvg_post (row_flags bit 0) and attend in decode mode (one CTA per request, J key groups + combine);
    padding rows (to W, and whole requests up to the bucket B) repeat the last real position, write no ring row and
    put their page writes in the trash slot (page-table row `trash` = all page 0, the pool's zero page; ring
    `trash`), so they never touch a live position and the real rows' results don't depend on them. A pure decode
    step with no taps / media replays the bucket's graph; everything it reads comes from the fixed meta buffer, filled
    on the host (pinned) and copied in one H2D before the replay."""

    META = ('ids', 'pos', 'rsr', 'rst', 'flg', 'rcta', 'tmk', 'tmh')  # int32 rows: token, position, ring slot, table
    E = 4                    # row, flags, (decode rows) CTA, tree ancestor mask (spec r8: int64 over tmk + tmh); eager
    #                          page-table rows

    def __init__(self, m, dev, ops):
        self.m, self.d, self.dev, self.ops = m, m.d, dev, ops
        self.gpu = dev.type == 'cuda'
        self.table = dispatch_table(ops)
        self.variants = load_variants()
        self.vmma = load_verify_mma_from()  # spec perf: verify groups' global attention on the 8-warp kernel from here
        self.c2 = load_attn_variants()  # perf round 3: coop2_from per B (a per-bucket constant: graph-safe)
        # tree spec: the tree's nodes (spec.TREE, MG_TREE=0 off); verify rows of a draft tree attend through per-row
        # ancestor masks, which the coop / coop2 kernels apply (one CTA per decode row)
        self.tree = spec.TREE if VERIFY_CTA == 1 and os.environ.get('MG_ATTN_COOP', '3') != '0' else 0
        self.fqkvg = os.environ.get('MG_QKVG_FUSE', '0') != '0'  # decode r5: one q|k|v|gate GEMM + epilogue op
        self.cc = os.environ.get('MG_GEMM_CC', '0') == '1'   # CUDA-core W4A4 at T <= 4 (not bit-equal to the MMA
        self.use_graphs = os.environ.get('MG_GRAPHS', '1') != '0'  # path: batched == alone needs it off)
        # perf round 2: eager (direct-mode) attention CTAs of 8 rows on the 8-warp kernel, row states in the dead
        # q|k|v|gate GEMM output; MG_ATTN_PREFILL_V2=0: 4-row CTAs on attn_kernel (round 1)
        self.prow = 8 if os.environ.get('MG_ATTN_PREFILL_V2', '1') != '0' else 4
        # cold prefill r13 (MG_ATTN_FP8X=18, fp8 mode 1): the global layers' eager attention takes 12-row CTAs (the
        # 3-warpgroup kernel, one warp a row) when the step has >= G12_MIN eager rows; sliding layers keep prow
        self.g12 = self.prow == 8 and os.environ.get('MG_ATTN_FP8', '0') == '1' and \
            os.environ.get('MG_ATTN_FP8X') == '18'
        self.n12 = 0
        self.graphs, self.sgraphs, self.failed, self.ws = {}, {}, {}, None
        self.sp = self.sp_dec = False
        self.sp_calls = None
        self.replays = self.eager = 0  # (counters: graph replays / eager steps)
        self.dr = self.dtaps = None    # (the DFlash-2 drafter, when attached: load_drafter / attach_drafter)
        self.dgraphs, self.egraphs = {}, {}
        self.dreplays = self.deager = self.ereplays = 0
        self.mega, self.mreplays = None, 0  # decode megakernel (mega.py, MG_MEGA=1): bucket (1, 1) below MG_MEGA_CTX
        self.prof = None  # spec perf: [(tag, CUDA event | perf_counter)] of a step (engine MG_SPEC_STATS), else None
        self.attached = False
        t0 = time.time()
        self._load()
        self.load_s = time.time() - t0

    def mark(self, tag):
        """Spec perf stats: a timing point on the compute stream (CUDA event; perf_counter on the CPU paths)."""
        if self.prof is not None:
            if self.gpu:
                e = torch.cuda.Event(enable_timing=True)
                e.record()
            else:
                e = time.perf_counter()
            self.prof.append((tag, e))

    # ---------------------------------------------------------------------------------------------- weights
    def _put(self, t):
        return t.contiguous().to(self.dev)

    def _nv(self, names, a4, swiglu=False, src=None):
        """NVFP4 linear(s) (rows concatenated) -> (codes, scales) repacked into the A4 / A16 tile order on the device,
        ws2. The source copy is freed after the repack (peak = one extra matrix). src: whose weights (default the
        target; the drafter's RingDrafter)."""
        w, s, ws2 = (src or self.m)._nv(*names)
        K = w.shape[1] * 2
        wd, sd = self._put(w), self._put(s.view(U8))
        pw, ps = torch.empty_like(wd), torch.empty_like(sd)
        kind = REPACK_W4A4 if a4 else REPACK_W4A16
        mp, half = (ROWS_SWIGLU, w.shape[0] // 2) if swiglu else (ROWS_PLAIN, 0)
        self.ops.repack(wd, pw, kind, K, mp, half)
        self.ops.repack(sd, ps, kind + 1, K, mp, half)
        if src is None and os.environ.get('MG_SCALE4', '0') != '0':
            self._scale4(names, pw, ps, a4, K)
        return pw, ps, float(ws2)

    def _scale4(self, names, pw, ps, a4, K):
        """scale4 (MG_SCALE4=1, ARCHITECTURE §7 "scale4"): link this decode matrix's compact scales from the sidecar
        (scale4.py) once the device has checked every record against the repacked scales ps; a missing, stale or
        foreign sidecar links nothing (the full scales stay in use). The decode GEMMs then read 36 B per tile step
        instead of 64, same bits; ps stays for prefill and the overflow records."""
        import scale4
        if not hasattr(self, 's4'):
            path = scale4.default_path(os.path.dirname(next(iter(self.m.w.loc.values()))[0]))
            self.s4, self.s4_keep, self.s4_bad = (scale4.Sidecar(path) if os.path.exists(path) else None), [], []
            if self.s4 is None:
                import warnings
                warnings.warn(f'MG_SCALE4=1 but no scale4 sidecar at {path} (scale4.py): full scales', stacklevel=2)
        got = self.s4.get('+'.join(names)) if self.s4 is not None else None
        if got is None:
            return
        rec, base = (self._put(torch.from_numpy(x)) for x in got)
        if rec.numel() != ps.numel() // 64 * 36 or base.numel() * K // 16 != ps.numel():
            self.s4_bad.append('+'.join(names))
            return
        bad = torch.zeros(1, dtype=torch.int32, device=self.dev)
        if self.gpu:
            torch.cuda.synchronize(self.dev)  # (the repack of ps finished: the check reads it)
        self.ops.scale4_check(rec, base, ps, int(a4), K, bad)
        if int(bad.item()) != 0:
            import warnings
            warnings.warn(f'scale4: sidecar records of {names[0]} do not match the checkpoint: not linked', stacklevel=2)
            self.s4_bad.append('+'.join(names))
            return
        self.ops.scale4_link(pw, ps, rec, base, int(a4), K)
        self.s4_keep.append((rec, base))  # (the extension keeps raw pointers)

    def _load(self):
        m, d = self.m, self.d
        self.L = []
        try:
            self.ops.scale4_clear()  # (scale4: a previous model's links in this process point at freed weights)
        except (AttributeError, RuntimeError):  # (an extension built before scale4)
            pass
        for i in range(d.layers):
            p = f'{LM}layers.{i}.'
            self.L.append(dict(
                qkvg=self._nv([p + 'self_attn.' + n for n in ('q_proj', 'k_proj', 'v_proj', 'gate_proj')], False),
                o=self._nv([p + 'self_attn.o_proj'], False),
                gu=self._nv([p + 'mlp.gate_proj', p + 'mlp.up_proj'], True, swiglu=True),
                down=self._nv([p + 'mlp.down_proj'], True)))
            if self.gpu:
                torch.cuda.synchronize(self.dev)  # (repack -> GEMM needs a sync between them: ops_gemm.cu)
        # prefill perf r3 (MG_PROJ_FP8): each W4A16 projection's e4m3 range shift (q|k|v|gate, o_proj)
        self.w8 = [tuple(kref.w8_shift(L[n][1].view(torch.float8_e4m3fn)) for n in ('qkvg', 'o')) for L in self.L]
        self.gain = {k: self._put(v) for k, v in m.gain.items()}
        self.final = self._put(m.final)
        self.edit = {k: (self._put(v), float(s)) for k, (v, s) in m.edit.items()}
        self.emb = (self._put(m.w.get(LM + 'embed_tokens.weight')),
                    self._put(m.w.get(LM + 'embed_tokens.weight_scale').view(U8)), float(m.ws2[LM + 'embed_tokens']))
        w, s, ws2 = self._nv(['lm_head'], False)
        self.lm = (w, s, float(kref.f32(float(ws2) * d.out_mult / d.softcap)))  # kref.lm_head_softcap's c
        self.inv = self._put(1.0 / d.theta ** (torch.arange(0, d.hd, 2, dtype=torch.float32) / d.hd))
        self.scale = float(kref.f32(d.hd ** -0.5))
        self._load_vit()
        self._xpf_links()
        if self.gpu:
            torch.cuda.synchronize(self.dev)
            torch.cuda.empty_cache()  # (repack sources: give their blocks back before the pool is sized)

    def _xpf_links(self):
        """decode r6 (csrc ops_gemm.cu xpf_link, MG_XPF read at launch: 0 off, 1 pre-wait links, 2 + tail links): each
        decode GEMM L2-prefetches the first MB of the next GEMM's weights. o_proj (before its wait = during the
        attention, when DRAM idles) all of its own weights + gate|up's first MG_XPF_GU_MB; tail links: gate|up ->
        down, down -> the next layer's q|k|v|gate (the last layer: lm_head). Hints only: same bits."""
        o, H, F = self.ops, self.d.H, self.d.ffn
        mb = lambda k, v: int(os.environ.get(k, v))  # noqa: E731
        o.xpf_clear()
        nxt = [L['qkvg'] for L in self.L[1:]] + [self.lm]
        for L, q in zip(self.L, nxt):
            o.xpf_link(L['o'][0], L['gu'][0], L['gu'][1], H, 1, mb('MG_XPF_GU_MB', 12), 0, mb('MG_XPF_O_MB', 16))
            o.xpf_link(L['gu'][0], L['down'][0], L['down'][1], F, 1, mb('MG_XPF_DOWN_MB', 8), 1, 0)
            o.xpf_link(L['down'][0], q[0], q[1], H, 0, mb('MG_XPF_QKVG_MB', 32), 1, 0)

    # ---------------------------------------------------------------------------------------------- attach
    def attach(self, pool, rings, slots, tmax, logits, W, max_ctx):
        """Engine-owned state: pool (pages), rings [slots + 1, R, ...] (the last = trash), decode logits buffer
        [>= Bmax W, V]; allocates the workspaces for tmax rows and the page-table rows. -> tbl32 [slots, pages] (the
        decode buffer's page tables, int32 as the kernels read them)."""
        d, dev = self.d, self.dev
        self.pool, self.rings, self.slots, self.W = pool, rings, slots, W
        self.trash = slots
        self.bmax = next((b for b in BUCKETS_B if b >= slots), slots)
        self.buckets = [b for b in BUCKETS_B if b < self.bmax] + [self.bmax]
        self.wide = WIDE_W if wide_on() and self.tree and W < WIDE_W else 0  # spec r8: (1, 64) bucket
        self.tdec = max(self.bmax * W, self.wide)
        self.tmax = max(tmax, self.tdec)
        self.jg = (max_ctx + W) // (kref.SPLIT * G_GLOBAL) + 1
        # decode partials: J key groups per row for bucket (B, W) (graphs capture it); a row needing more attends
        # alone (_fill / _run), so a step never writes past the slots
        self.pcap = part_slots(self.tdec, max(W, self.wide), self.jg)
        self.jb = {(b, w): min(self.jg, self.pcap // (b * w)) for b, w in self.bucket_list()}
        assert rings.shape[0] == slots + 1 and logits.shape[0] >= self.tdec
        self.logits_buf = logits
        T, H, F, nq = self.tmax, d.H, d.ffn, d.nh * d.hd
        z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=dev)  # noqa: E731
        self.ws = dict(x=z(T, H), h=z(T, H, dt=BF), acc=z(T, (2 * d.nh + 2 * d.nkv) * d.hd), q=z(T, d.nh, d.hd, dt=BF),
                       gate=z(T, nq, dt=BF), att=z(T, nq, dt=BF), y=z(T, H), a=z(T, H // 2, dt=U8),
                       as_=z(T, H // 16, dt=U8), gs=z(T), m=z(T, F, dt=BF), amax=z(T, F // 128),
                       dc=z(T, F // 2, dt=U8), ds=z(T, F // 16, dt=U8), dg=z(T), ks=z(T, d.nkv, d.hd, dt=BF),
                       vs=z(T, d.nkv, d.hd, dt=BF),
                       po=z(self.pcap * d.nh * d.hd), pm=z(self.pcap * d.nh * 2))
        self.cta1 = {w: torch.tensor([[r, r + verify_rows(w), 0, w] for r in range(0, w, verify_rows(w))],
                                     dtype=torch.int32, device=dev)
                     for w in BUCKETS_W if w <= W or w == self.wide}  # one request's decode CTAs (the per-request path)
        self.rc0 = {w: torch.arange(w, dtype=torch.int32, device=dev) // verify_rows(w) for w in self.cta1}
        # page tables: [0, slots) decode buffer rows, slots = trash (zeros: page 0), then E eager rows
        # sparse global attention (MG_SPARSE at load; sparse.py): + virtual table rows (decode rows, then eager units)
        self.sp = sparse.cfg().on
        self.nue = T // 8 + 2 * self.E if self.sp else 0  # eager units (MG_SPARSE_QB >= 8)
        self.vt0 = slots + 1 + self.E
        self.tbl32 = z(slots + 1 + self.E + (2 * (self.tdec + self.nue) if self.sp else 0), pool.n, dt=torch.int32)  # (2 a
        # unit: one per kv head under MG_SPARSE_HEADS)
        if self.sp:
            self.nsum = 2 * self.bmax + T // kvpool.PAGE + 2 * self.E + 2  # pages a step writes (summary list)
            self.km = z(pool.n, kvpool.G, d.nkv, 2, d.hd, dt=BF)  # per-page K min / max (kv_summary)
            nq = self.tdec + sparse.SUBMAX * self.nue  # pooled-query slots: a decode row each, <= SUBMAX an eager unit
            self.sp_qv = z(nq, d.nh, d.hd)
            self.sp_hm = z(nq, d.nh, dt=torch.int32)
            wd = max(W, self.wide)
            # candidate scores: decode block, eager units (decode rows past it stay dense: shared-prefix rows can score
            # more than the pool's pages)
            self.sp_sc = (z(4 * wd * pool.n), z(2 * self.nue * pool.n))  # (x 2: per-kv-head scores)
            pool.on_pages = self.summarize
        # (decode attn r7: a layer-major pool goes to the ops as [pages, G, PAGE, NKV, b]: the 5-d shape selects it)
        self.pages = tuple(kvpool._u8(pool.t[n]) if pool.lmaj else
                           kvpool._u8(pool.t[n]).view(-1, kvpool.G, kvpool.NKV, pool.t[n].shape[-1])
                           for n in ('k', 'ks', 'v', 'vs'))
        self.ncp = T // 4 + 8 + self.E                     # eager CTAs (4 or 8 rows each: self.prow)
        if self.g12:
            self.ncp += T // 12 + 1 + self.E               # (+ the 12-row global table behind them, r13)
        self.ndec = max(self.bmax * max(w for w in BUCKETS_W if w <= W), self.wide)  # decode CTAs (<= one per row)
        self.META = Cuda.META + (('vpos', 'vrst') if self.sp else ())
        n = self._views(None)
        self.h_meta = torch.zeros(n, dtype=torch.int32, pin_memory=self.gpu)
        self.d_meta = torch.zeros(n, dtype=torch.int32, device=dev)
        self.hm, self.dm = self._views(self.h_meta.numpy()), self._views(self.d_meta)
        self.meta_ev = torch.cuda.Event() if self.gpu else None  # the last meta H2D (staging reuse waits on it)
        self.attached = True
        return self.tbl32[:slots]

    def _views(self, a):
        """Named views of the meta buffer a (None: its size in int32). Regions after the per-row arrays start on 16
        bytes: the attention kernels read CTA tables as int4 (window sparse r2: a 14-int descriptor block put the
        sparse calls' CTA table 8 bytes off and every sparse prefill call faulted)."""
        T, k = self.tmax, len(self.META)
        al = lambda x: -(-x // 4) * 4  # noqa: E731
        regs, o = [('cta_pre', 4 * self.ncp, (self.ncp, 4)), ('cta_dec', 4 * self.ndec, (self.ndec, 4))], k * T
        if self.sp:  # sparse: unit descriptors (decode rows | eager units, each block + its tile-count row), the
            nd, ne, SD = self.tdec + 1, self.nue + 1, sparse.SD  # summary list, the eager sparse calls' CTA tables
            regs += [('sdd', SD * nd, (nd, SD)), ('sde', SD * ne, (ne, SD)), ('sum', 2 * self.nsum, (self.nsum, 2)),
                     ('csp', 4 * self.ncp, (self.ncp, 4))]
        at = {}
        for name, cnt, shape in regs:
            o = al(o)
            at[name] = (o, cnt, shape)
            o += cnt
        if a is None:
            return al(o)
        v = {n: a[i * T:(i + 1) * T] for i, n in enumerate(self.META)}
        i = self.META.index('tmk')  # spec r8: 64-bit ancestor masks (64-row trees) over the tmk + tmh rows
        assert self.META[i + 1] == 'tmh' and (i * T) % 2 == 0
        tm = a[i * T:(i + 2) * T]
        v['tmk'] = tm.view(np.int64) if isinstance(tm, np.ndarray) else tm.view(torch.int64)
        del v['tmh']
        for name, (o, cnt, shape) in at.items():
            v[name] = a[o:o + cnt].reshape(shape)
        return v

    def bytes(self):
        """Device bytes of this backend: weights, workspaces, tables (VRAM accounting)."""
        ts = [t for L in self.L for v in L.values() for t in v[:2]] + list(self.gain.values()) + \
            [self.final, *self.emb[:2], *self.lm[:2], self.inv] + [v for v, _ in self.edit.values()]
        out = {'weights': sum(t.numel() * t.element_size() for t in ts), 'drafter': self.drafter_weight_bytes()}
        if self.ws is not None:
            out['workspace'] = sum(t.numel() * t.element_size() for t in self.ws.values())
            out['tables'] = self.tbl32.numel() * 4 + self.d_meta.numel() * 4
        return out

    # ---------------------------------------------------------------------------------------------- per step
    def _ring_slot(self, ring):
        r = self.rings
        off = ring.data_ptr() - r.data_ptr()
        per = r.stride(0) * r.element_size()
        if not (0 <= off < r.shape[0] * per and off % per == 0):
            raise RuntimeError('CUDA path: every sequence needs an engine ring slot (Seq(pool, engine.rings[slot]))')
        return off // per

    def bucket(self, dg):
        if not dg:
            return 0, 0
        n = max(len(g.hids) for g in dg)
        B = next((b for b in self.buckets if b >= len(dg)), None)
        W = next((w for w in BUCKETS_W if w >= n and (B, w) in self.jb), None)
        if W is None or B is None:
            raise RuntimeError(f'decode block: {len(dg)} requests x {n} rows exceeds {self.bmax} x {self.W}'
                               f'{" (64 rows: one request)" if self.wide else ""}')
        return B, W

    def bucket_list(self):
        """Every decode bucket (B, W): W <= self.W for each B, plus (1, 64) when the wide bucket is on (spec r8)."""
        out = [(b, w) for w in BUCKETS_W if w <= self.W for b in self.buckets]
        return out + ([(1, self.wide)] if self.wide else [])

    def _fill(self, eg, dg, B, W):
        """Host meta of the step (numpy views of the pinned staging): eager rows, then the decode block. -> (off,
        eager CTAs, eager row ranges, split: a decode row needs more global key groups than the bucket holds)."""
        hm, d = self.hm, self.d
        if self.meta_ev is not None:  # a step without a readback (mid-prompt chunk) may still have its copy queued
            self.meta_ev.synchronize()
        o, ctas, spans = 0, [], []
        for e, g in enumerate(eg):
            if e >= self.E:
                raise RuntimeError(f'CUDA path: more than {self.E} eager row groups in one step')
            ids = g.ids.tolist() if isinstance(g.ids, torch.Tensor) else list(g.ids)
            n = len(ids)
            row = self.slots + 1 + e
            self.tbl32[row].copy_(g.seq.tbl.t)
            hm['ids'][o:o + n] = ids
            hm['pos'][o:o + n] = np.arange(g.pos0, g.pos0 + n)
            hm['rsr'][o:o + n] = self._ring_slot(g.seq.ring)
            hm['rst'][o:o + n] = row
            hm['flg'][o:o + n] = 0
            hm['flg'][o + max(0, n - R):o + n] = 2      # the last min(n, R) rows reach the ring (scratch_to_ring)
            ctas += [(t, min(t + self.prow, o + n), o, o + n) for t in range(o, o + n, self.prow)]
            spans.append((o, n))
            o += n
        c12 = [(t, min(t + 12, a + n), a, a + n) for a, n in spans for t in range(a, a + n, 12)] \
            if self.g12 and o >= G12_MIN else []
        self.n12 = len(c12)
        if len(ctas) + len(c12) > self.ncp:
            raise RuntimeError('CUDA path: eager CTA table full')
        if ctas:
            hm['cta_pre'][:len(ctas)] = ctas
        if c12:
            hm['cta_pre'][len(ctas):len(ctas) + len(c12)] = c12
        # cold prefill: (first row, keys) of every eager group, the fp8 v2 kernel's K / V scratch table (host side)
        self.kvs = torch.tensor([(o_, g.pos0 + n_) for g, (o_, n_) in zip(eg, spans)], dtype=torch.int32) \
            if eg else None
        off = o
        need = max((g.pos0 + len(g.hids) - 1) // (kref.SPLIT * G_GLOBAL) + 1 for g in dg) if dg else 0
        split = need > self.jb.get((B, W), self.jg)
        if off + B * W > self.tmax:
            raise RuntimeError(f'step of {off + B * W} rows > workspace {self.tmax}')
        for j in range(B):
            s = slice(off + j * W, off + (j + 1) * W)
            if j < len(dg):
                g = dg[j]
                assert g.brow == j, (g.brow, j)
                n, p0 = len(g.hids), g.pos0
                hm['ids'][s] = 0
                hm['ids'][off + j * W:off + j * W + n] = g.hids
                hm['pos'][s] = p0 + n - 1
                hm['pos'][off + j * W:off + j * W + n] = np.arange(p0, p0 + n)
                hm['rsr'][s] = self._ring_slot(g.seq.ring)
                hm['rst'][s] = self.trash
                hm['rst'][off + j * W:off + j * W + n] = j
                hm['flg'][s] = 0
                hm['flg'][off + j * W:off + j * W + n] = 1
                hm['tmk'][s] = 0
                if g.tree is not None:  # tree spec: position pos0 + depth, K / V at pos0 + row (flags bits 8-13)
                    dep, msk = g.tree
                    r = np.arange(n)
                    hm['pos'][off + j * W:off + j * W + n] = p0 + np.asarray(dep)
                    hm['flg'][off + j * W:off + j * W + n] = 1 | ((r - np.asarray(dep)) << 8)
                    hm['tmk'][off + j * W:off + j * W + n] = np.asarray(msk, dtype=np.uint64).view(np.int64)
            else:
                hm['ids'][s], hm['pos'][s], hm['rsr'][s], hm['rst'][s], hm['flg'][s] = 0, 0, self.trash, self.trash, 0
                hm['tmk'][s] = 0
            rr = verify_rows(W)
            if rr == 1 and j < len(dg):  # padding rows own their CTAs: position 0 = one key, not a full row's work
                hm['pos'][off + j * W + n:off + (j + 1) * W] = 0
            k0 = j * (W // rr)
            hm['rcta'][s] = k0 + np.arange(W) // rr
            hm['cta_dec'][k0:k0 + W // rr] = [(j * W + r, j * W + r + rr, j * W, (j + 1) * W)
                                              for r in range(0, W, rr)]
        if self.sp:
            self._sp_fill(eg, dg, spans, off, B, W)
        self.d_meta.copy_(self.h_meta, non_blocking=True)
        if self.meta_ev is not None:
            self.meta_ev.record()
        return off, len(ctas), spans, split

    def summarize(self, items):
        """kvpool.on_pages: page summaries of pages written outside a step (SSD loads, tree moves), items [(page id,
        valid slots from the page start)]."""
        items = [(int(p), int(n)) for p, n in items if p > 0 and n > 0]
        if items:
            ids = torch.tensor(items, dtype=torch.int32).to(self.dev)
            self.ops.kv_summary(self.pages[0], self.pages[1], ids, self.km)

    def _sp_fill(self, eg, dg, spans, off, B, W):
        """Sparse global attention meta (sparse.py; ARCHITECTURE §6 "sparse global attention"): virtual positions /
        table rows of every row (vpos / vrst: the real ones for dense rows), unit descriptors of the decode block (a
        row each, fixed slots: graph-safe) and of the eager units, the eager rows' attention calls (<= 4 units a call:
        the fp8 kernel's kvs table), and the pages this step writes (kv_summary after the step)."""
        hm, cf = self.hm, sparse.cfg()
        T = off + B * W
        hm['vpos'][:T] = hm['pos'][:T]
        hm['vrst'][:T] = hm['rst'][:T]
        sm, ns = hm['sum'], 0
        sm[:] = 0

        def pages_of(g, p0, n):
            nonlocal ns
            pg = getattr(g.seq.tbl, 'pages', None)  # (synthetic timing groups carry only a device table)
            for i, nv in sparse.touched(p0, n) if pg is not None else ():
                if ns < self.nsum and i < len(pg):
                    sm[ns] = (pg[i], nv)
                    ns += 1

        def unit(desc, u, r0, n, trow, pl, out, slot, soff, cap):  # (first tiles: _tile_starts below)
            if pl is None or pl.nc > SP_NCMAX or soff + (1 + cf.heads) * pl.nc > cap:  # (dense: real table / positions)
                return None
            desc[u] = (r0, n, trow, pl.ns, pl.nc, pl.k, pl.rs, pl.re, out, soff, 0, slot, sparse.sub_rows(n, cf),
                       cf.score, int(cf.heads))
            hm['vpos'][r0:r0 + n] -= pl.D
            hm['vrst'][r0:r0 + n] = ~out if cf.heads else out  # (per kv head: rows out, out + 1; index.h tbl_row)
            return pl

        dd, de = hm['sdd'], hm['sde']
        dd[:] = 0
        soff, self.sp_dec = 0, False
        for j, g in enumerate(dg):
            n, p0 = len(g.hids), g.pos0
            pages_of(g, p0, n)
            if not cf.on or p0 + n < cf.frm or verify_rows(W) != 1:  # (multi-row CTAs read their first row's table)
                continue
            for r in range(n):
                row = off + j * W + r
                p = int(hm['pos'][row])
                pl = unit(dd, j * W + r, row, 1, j, sparse.plan(p, p, p, p0 + n - 1, cf), self.vt0 + 2 * (j * W + r),
                          j * W + r, soff, len(self.sp_sc[0]))
                if pl is not None:
                    soff, self.sp_dec = soff + (1 + cf.heads) * pl.nc, True
        _tile_starts(dd[:B * W])
        dd[B * W, 0] = -(-dd[:B * W, sparse.SD_NC] // sparse.PT).sum()  # (the bucket's block: B W rows + tiles)
        de[:] = 0
        self.sp_calls, units, soff, nu, qs = None, [], 0, 0, self.tdec
        for e, (g, (o, n)) in enumerate(zip(eg, spans)):
            pages_of(g, g.pos0, n)
            for r0, r1 in sparse.eager_units(g.pos0, n, cf.qb) if cf.on else ():  # (all groups: calls cover all rows)
                pl = sparse.plan(g.pos0 + r0, g.pos0 + r1 - 1, g.pos0, g.pos0 + r1 - 1, cf) if nu < self.nue else None
                pl = unit(de, nu, o + r0, r1 - r0, self.slots + 1 + e, pl, self.vt0 + 2 * (self.tdec + nu), qs, soff,
                          len(self.sp_sc[1]))
                if pl is not None:
                    soff, nu, qs = soff + (1 + cf.heads) * pl.nc, nu + 1, qs + -(-(r1 - r0) // sparse.sub_rows(r1 - r0, cf))
                units.append((o + r0, o + r1, g.pos0 + r1 - (pl.D if pl else 0)))
        self.sp_nue = nu
        _tile_starts(de[:nu])
        de[nu, 0] = -(-de[:nu, sparse.SD_NC] // sparse.PT).sum()
        if nu:  # eager calls: consecutive units, <= 4 a call (kvs), CTAs of prow rows rebased to the call's first row
            self.sp_calls, c = [], 0
            for k in range(0, len(units), 4):
                grp = units[k:k + 4]
                a, b = grp[0][0], grp[-1][1]
                c0 = c
                for u0, u1, _ in grp:
                    for t in range(u0, u1, self.prow):
                        hm['csp'][c] = (t - a, min(t + self.prow, u1) - a, u0 - a, u1 - a)
                        c += 1
                kvs = torch.tensor([(u0 - a, keys) for u0, _, keys in grp], dtype=torch.int32)
                self.sp_calls.append((a, b, c0, c, kvs))

    def _var(self, name, T):
        if T > 64:
            return GEMM_AUTO
        if self.cc and T <= 4 and name in ('gu', 'down'):
            return GEMM_CUDA_CORE
        v = self.variants.get(f'{name}:{nt_bucket(T)}', GEMM_DECODE)
        if name in DRAFTER_GEMMS and f'{name}:{nt_bucket(T)}' not in self.variants:  # (unmeasured: the old config)
            v = self.variants.get(f'{"lm_head" if name == "dlm" else "drafter"}:{nt_bucket(T)}', GEMM_DECODE)
        # decode r4: q|k|v|gate, o_proj and the drafter's W4A16 GEMMs (16-row rounds) take the warp-specialized
        # kernel (csrc ignores the bit above 16 rows and under MG_GEMM_WS=0; same bits either way)
        if name in ('qkvg', 'o', 'drafter') + DRAFTER_GEMMS and (v & 15) == GEMM_DECODE:
            v |= GEMM_WS
        # perf round 2: o_proj and gate|up follow the longest latency-bound kernels (attention, post-attention glue)
        return v | GEMM_PF_DEEP if name in ('o', 'gu') else v

    def _proj8(self, L, wsh, x, out, off, T, name):
        """prefill perf r3, MG_PROJ_FP8=1: the eager rows [0, off) of a W4A16 projection (q|k|v|gate, o_proj) with e4m3
        activations (act_quant8 + gemm_w4a16_x8: kref.gemm_w4a16_x8 numerics); the decode block keeps W4A16 (its
        bits as without the flag). Scratch: dc / dg, dead from the previous layer's down GEMM to this layer's
        down_act_quant."""
        o, K = self.ops, x.shape[1]
        x8, g8 = self.ws['dc'].view(-1)[:off * K].view(off, K), self.ws['dg'][:off]
        o.act_quant8(x[:off], x8, g8)
        o.gemm_w4a16_x8(L[0], L[1], x8, g8, L[2], wsh, out[:off])
        if T > off:
            o.gemm_w4a16(L[0], L[1], x[off:T], L[2], 0.0, EPI_PLAIN, None, out[off:T], self._var(name, T - off))

    def forward(self, groups, taps=False):
        assert self.attached, 'Cuda.attach (the engine) first'
        eg = [g for g in groups if not getattr(g, 'buffered', False)]
        dg = sorted((g for g in groups if getattr(g, 'buffered', False)), key=lambda g: g.brow)
        B, W = self.bucket(dg)
        off, nctap, spans, split = self._fill(eg, dg, B, W)
        T = off + B * W
        want_taps = [g for g in groups if taps or g.tap]
        ext = None
        own = self.dtaps is None  # (drafter attached: every step writes its taps into dtaps, graphs included)
        if eg or (want_taps and own) or any(g.media is not None or g.logits == 'hidden' for g in groups):
            rows = {id(g): (o, len(g.ids)) for g, (o, _) in zip(eg, spans)}
            rows.update({id(g): (off + g.brow * W, len(g.hids)) for g in dg})
            ext = dict(rows=rows, taps=want_taps if own else [], groups=groups,
                       media=[(rows[id(g)][0], g.media) for g in eg if g.media is not None])
        self.last, self.last_T = (B, W, off), T
        sp = self.sp and self.sp_dec  # (sparse decode rows: the bucket's sparse graph)
        g_ = (self.sgraphs if sp else self.graphs).get((B, W)) if not eg and ext is None and not split else None
        mg = self.mega if g_ is not None and not sp and (B, W) == (1, 1) and mega.fits(dg) else None
        self.mark('v0')
        if mg is not None:  # (the megakernel step: the same ops, bit for bit, as one persistent kernel)
            mg.graph.replay() if mg.graph is not None else mg.step()
            self.mreplays += 1
        elif g_ is not None:
            g_.replay()
            self.replays += 1
        else:
            self._run(T, off, B, W, nctap, ext, split, sp)
            self.eager += 1
        self.mark('v1')
        if not own:  # taps = views of the tap buffer rows (the drafter's extend reads them in place)
            wt = {id(g) for g in want_taps}
            for g, (o, _) in zip(eg, spans):
                if id(g) in wt:
                    g.taps = self.dtaps[o:o + len(g.ids)]
            for g in dg:
                if id(g) in wt:
                    g.taps = self.dtaps[off + g.brow * W:off + g.brow * W + len(g.hids)]
        for g in dg:
            n = len(g.hids)
            i0 = n - 1 if g.logits == 'last' else 0
            if g.logits in ('last', 'all'):
                g.out = self.logits_buf[g.brow * W + i0:g.brow * W + n]
        return groups

    def logits(self, x):
        """lm_head + softcap of final residual rows x fp32 [n, H] (eager; kl gates)."""
        x = x.to(self.dev).float().contiguous()
        h = torch.empty(len(x), self.d.H, dtype=BF, device=self.dev)
        self.ops.prenorm(x, self.final, self.d.eps, 1, h, None, None, None)
        out = torch.empty(len(x), self.d.vocab, device=self.dev)
        self.ops.gemm_w4a16(*self.lm[:2], h, self.lm[2], self.d.softcap, EPI_SOFTCAP, None, out,
                            self._var('lm_head', len(x)))
        return out

    def _run(self, T, off, B, W, nctap, ext, split=False, sp=False):
        """The step's ops (graph-capturable when ext is None: shapes and buffers depend only on (T, off, B, W)).
        split: the decode block's global attention runs one request at a time with all jg key groups (eager).
        sp: the decode block's global attention goes through its sparse selection (virtual tables / positions)."""
        o, d, ws = self.ops, self.d, self.ws
        ids, pos, rsr, rst, flg = (self.dm[k][:T] for k in ('ids', 'pos', 'rsr', 'rst', 'flg'))
        # (decode block rows only: tmk[s]; W = 1 buckets never hold a tree, so their attention keeps the plain kernels)
        # (+ only on the per-row layout: the profiler's VERIFY_CTA 0 / 4 rows, flipped after load, carry no tree)
        tmk = self.dm['tmk'][:T] if self.tree and W > 1 and verify_rows(W) == 1 else None
        x, h, acc, q, gate, att, y = (ws[k][:T] for k in ('x', 'h', 'acc', 'q', 'gate', 'att', 'y'))
        a, as_, gs, mm, amax, dc, ds, dgs = (ws[k][:T] for k in ('a', 'as_', 'gs', 'm', 'amax', 'dc', 'ds', 'dg'))
        ks, vs = ws['ks'][:T], ws['vs'][:T]
        BW = B * W
        s = slice(off, T)
        cta_p, cta_d, rc = self.dm['cta_pre'][:nctap], self.dm['cta_dec'][:B * (W // verify_rows(W))], \
            self.dm['rcta'][off:T]
        po_s = ws['po'][:BW * d.nh * J_SLIDING * d.hd].view(BW, d.nh, J_SLIDING, d.hd)
        rws = acc[:off] if self.prow == 8 else None  # eager attention row states (acc is dead after qkvg_post)
        pm_s = ws['pm'][:BW * d.nh * J_SLIDING * 2].view(BW, d.nh, J_SLIDING, 2)
        pk, pks, pv, pvs = self.pages
        tbl, rings = self.tbl32, self.rings
        o.embed_rows(ids, self.emb[0], self.emb[1], self.emb[2], d.eps, x)
        if ext:
            for r0, (mask, feats) in ext['media']:
                idx = (torch.nonzero(mask)[:, 0] + r0).to(self.dev)
                x.index_copy_(0, idx, feats.to(self.dev, torch.float32))
        o.prenorm(x, self.gain[0, 'input_layernorm'], d.eps, 1, h, None, None, None)
        p8 = off and os.environ.get('MG_PROJ_FP8', '0') != '0'  # prefill perf r3 (default off: new numerics)
        for i in range(d.layers):
            Li = self.L[i]
            # decode r5: q|k|v|gate GEMM + qkvg_post as one op (fused in csrc at decode sizes, same bits);
            # MG_QKVG_FUSE=0 keeps the two ops
            fq = self.fqkvg and not p8
            if p8:
                self._proj8(Li['qkvg'], self.w8[i][0], h, acc, off, T, 'qkvg')
            elif not fq:
                o.gemm_w4a16(Li['qkvg'][0], Li['qkvg'][1], h, Li['qkvg'][2], 0.0, EPI_PLAIN, None, acc,
                             self._var('qkvg', T))
            qpost = (partial(o.qkvg_gemm, Li['qkvg'][0], Li['qkvg'][1], h, Li['qkvg'][2], self._var('qkvg', T))
                     if fq else o.qkvg_post)
            if d.glob[i]:
                gi = self.m.gidx[i]
                qpost(acc, d.nh, d.nkv, d.qk_scale, d.eps, None, pos, rst, flg, q, gate, None, 0, pk, pks, pv,
                      pvs, tbl, gi, None, None, None, None, None, None, None, None)
                self._gattn(gi, T, off, B, W, nctap, split, sp, tmk)
            else:
                li = self.m.sliding[i]
                qpost(acc, d.nh, d.nkv, d.qk_scale, d.eps, self.inv, pos, rsr, flg, q, gate, rings, li, None,
                      None, None, None, None, 0, None, None, ks if off else None, vs if off else None, None,
                      None, None, None)
                if off:
                    o.attention(q[:off], gate[:off], att[:off], pos[:off], rsr[:off], cta_p, d.nkv, self.scale,
                                d.window, G_SLIDING, ATTN_SLIDING, None, None, None, None, None, 0, rings, li,
                                ks[:off], vs[:off], None, None, None, None, None, None, rws, 0, None,
                                self.kvs if rws is not None else None)  # (kvs: MG_ATTN_SLIDE8's scratch table)
                if B:
                    o.attention(q[s], gate[s], att[s], pos[s], rsr[s], cta_d, d.nkv, self.scale, d.window,
                                G_SLIDING, ATTN_SLIDING, None, None, None, None, None, 0, rings, li, None, None,
                                None, None, None, po_s, pm_s, rc, None, 0, tmk[s] if tmk is not None else None)
                if off:  # after the chunk's attention (its rows may still read the ring slots they land on)
                    o.scratch_to_ring(ks[:off], vs[:off], pos[:off], rsr[:off], flg[:off], rings, li)
            if p8:
                self._proj8(Li['o'], self.w8[i][1], att, y, off, T, 'o')
            else:
                o.gemm_w4a16(Li['o'][0], Li['o'][1], att, Li['o'][2], 0.0, EPI_PLAIN, None, y, self._var('o', T))
            v, sc = self.edit.get((i, 'attn'), (None, 0.0))
            o.post_edit_residual(x, y, v, None, sc, self.gain[i, 'post_attention_layernorm'], d.post_eps, None, 2,
                                 self.gain[i, 'pre_feedforward_layernorm'], d.eps, None, a, as_, gs)
            o.gemm_w4a4(Li['gu'][0], Li['gu'][1], a, as_, gs, Li['gu'][2], EPI_SWIGLU, mm, amax, self._var('gu', T))
            o.down_act_quant(mm, amax, dc, ds, dgs)
            o.gemm_w4a4(Li['down'][0], Li['down'][1], dc, ds, dgs, Li['down'][2], EPI_PLAIN, y, None,
                        self._var('down', T))
            v, sc = self.edit.get((i, 'mlp'), (None, 0.0))
            nxt = self.gain[i + 1, 'input_layernorm'] if i + 1 < d.layers else self.final
            o.post_edit_residual(x, y, v, None, sc, self.gain[i, 'post_feedforward_layernorm'], d.post_eps, None, 1,
                                 nxt, d.eps, h, None, None, None)
            if self.dtaps is not None and i in TAP_LAYERS:  # bf16 taps of every row (the drafter's fc input)
                o.head_norm_rope(x.view(T, d.H // 128, 128), None, 0.0, None, pos, self.dtaps[:T, TAP_LAYERS.index(i)]
                                 .view(T, d.H // 128, 128), None, None, 0, 0, None)
            if ext and i in TAP_LAYERS:
                for g in ext['taps']:
                    r0, n = ext['rows'][id(g)]
                    if g.taps is None or g.taps.shape[0] != n:
                        g.taps = torch.empty(n, len(TAP_LAYERS), d.H, device=self.dev)
                    g.taps[:, TAP_LAYERS.index(i)] = x[r0:r0 + n]
        if self.sp:  # sparse: summaries of the pages this step wrote (every global layer), for later selections
            o.kv_summary(pk, pks, self.dm['sum'], self.km)
        if B:  # h = final norm of every row (fused into the last post-norm): the decode block's logits
            o.gemm_w4a16(self.lm[0], self.lm[1], h[s], self.lm[2], d.softcap, EPI_SOFTCAP, None,
                         self.logits_buf[:BW], self._var('lm_head', BW))
        if ext:
            sel, want = [], []
            for g in ext['groups']:
                if getattr(g, 'buffered', False) and g.logits != 'hidden':
                    continue
                r0, n = ext['rows'][id(g)]
                if g.logits == 'hidden':
                    g.out = x[r0:r0 + n].clone()
                elif g.logits in ('last', 'all'):
                    k = 1 if g.logits == 'last' else n
                    want.append((g, len(sel), k))
                    sel += range(r0 + n - k, r0 + n)
            if sel:
                hs = h[torch.tensor(sel, device=self.dev)]
                lg = torch.empty(len(sel), d.vocab, device=self.dev)
                o.gemm_w4a16(self.lm[0], self.lm[1], hs, self.lm[2], d.softcap, EPI_SOFTCAP, None, lg,
                             self._var('lm_head', len(sel)))
                for g, a0, k in want:
                    g.out = lg[a0:a0 + k]

    # ---------------------------------------------------------------------------------------------- graphs
    def _gattn(self, gi, T, off, B, W, nctap, split, sp, tmk):
        """One global layer's attention of the step (after its qkvg_post): the eager rows (dense, or the sparse units'
        selection + calls), then the decode block (sparse: its selection on virtual tables / positions; split: one
        request at a time). Its own method so the matrix drives it on a real attached backend (tests/gpu_kernels.py
        'sparse engine shapes')."""
        o, d, ws = self.ops, self.d, self.ws
        pos, rst = self.dm['pos'][:T], self.dm['rst'][:T]
        gpos, grst = (self.dm['vpos'][:T], self.dm['vrst'][:T]) if sp else (pos, rst)
        q, gate, att, acc = (ws[k][:T] for k in ('q', 'gate', 'att', 'acc'))
        s, BW = slice(off, T), B * W
        cta_p, cta_d, rc = self.dm['cta_pre'][:nctap], self.dm['cta_dec'][:B * (W // verify_rows(W))], \
            self.dm['rcta'][off:T]
        cta_g = self.dm['cta_pre'][nctap:nctap + self.n12] if self.n12 else cta_p  # (r13: 12-row global CTAs)
        J = self.jg if split else self.jb.get((B, W), self.jg)
        R_ = W if split else BW  # rows per global decode attention call
        po_g = ws['po'][:R_ * d.nh * J * d.hd].view(R_, d.nh, J, d.hd)
        pm_g = ws['pm'][:R_ * d.nh * J * 2].view(R_, d.nh, J, 2)
        rws = acc[:off] if self.prow == 8 else None  # eager attention row states (acc is dead after qkvg_post)
        pk, pks, pv, pvs = self.pages
        tbl = self.tbl32
        if off and self.sp and self.sp_calls:  # sparse eager units (_sp_fill)
            vpos, vrst = self.dm['vpos'][:T], self.dm['vrst'][:T]
            o.sparse_select(q, self.dm['sde'][:self.sp_nue + 1], tbl, self.km, gi, self.sp_qv, self.sp_hm,
                            self.sp_sc[1], 0)
            for a_, b_, c0, c1, kvs in self.sp_calls:
                o.attention(q[a_:b_], gate[a_:b_], att[a_:b_], vpos[a_:b_], vrst[a_:b_], self.dm['csp'][c0:c1], d.nkv,
                            self.scale, 0, G_GLOBAL, ATTN_GLOBAL, pk, pks, pv, pvs, tbl, gi, None, 0, None, None, None,
                            None, None, None, None, None, rws[a_:b_] if rws is not None else None, 0, None,
                            kvs if rws is not None else None)
        elif off:
            o.attention(q[:off], gate[:off], att[:off], pos[:off], rst[:off], cta_g, d.nkv, self.scale, 0, G_GLOBAL,
                        ATTN_GLOBAL, pk, pks, pv, pvs, tbl, gi, None, 0, None, None, None, None, None, None, None,
                        None, rws, 0, None, self.kvs if rws is not None else None)
        if B and sp:  # (verify kernel off: its 8-row groups share one table row; one-row units: no pool launch)
            o.sparse_select(q, self.dm['sdd'][:BW + 1], tbl, self.km, gi, self.sp_qv, self.sp_hm, self.sp_sc[0], 1)
        vm = 0 if sp else self.vmma
        if B and not split:
            o.attention(q[s], gate[s], att[s], gpos[s], grst[s], cta_d, d.nkv, self.scale, 0, G_GLOBAL, ATTN_GLOBAL,
                        pk, pks, pv, pvs, tbl, gi, None, 0, None, None, None, None, None, po_g, pm_g, rc, None,
                        attn_sel(coop2_from(self.c2, B * (W // verify_rows(W))), W, vm),
                        tmk[s] if tmk is not None else None)
        for j in range(B if split else 0):  # (rows are independent: same bits as the batched call)
            r = slice(off + j * W, off + (j + 1) * W)
            o.attention(q[r], gate[r], att[r], gpos[r], grst[r], self.cta1[W], d.nkv, self.scale, 0, G_GLOBAL,
                        ATTN_GLOBAL, pk, pks, pv, pvs, tbl, gi, None, 0, None, None, None, None, None, po_g, pm_g,
                        self.rc0[W], None, attn_sel(coop2_from(self.c2, W // verify_rows(W)), W, vm),
                        tmk[r] if tmk is not None else None)

    def pad_meta(self, B, W):
        """Meta of an all-padding decode block (trash slots) at rows [0, B W): capture / warm-up inputs."""
        self._fill([], [], B, W)

    def capture_all(self, log=print):
        """Warm-up + capture of every decode bucket (startup, lesson 10). A failed capture leaves that bucket eager
        (logged, never an error). -> {(B, W): seconds}."""
        out = {}
        if not self.use_graphs:
            return out
        for B, W in self.bucket_list():
            t0 = time.time()
            self.pad_meta(B, W)
            fn = lambda B=B, W=W: self._run(B * W, 0, B, W, 0, None)  # noqa: E731
            try:
                fn()  # warm (eager): first-use attributes (smem opt-in) are set outside the capture
                self.graphs[B, W] = self._capture(fn)
                if self.sp:  # sparse global attention: the bucket's sparse-decode graph (same buffers)
                    fs = lambda B=B, W=W: self._run(B * W, 0, B, W, 0, None, sp=True)  # noqa: E731
                    fs()
                    self.sgraphs[B, W] = self._capture(fs)
                out[B, W] = time.time() - t0
            except Exception as e:  # (stream capture invalidated, OOM, ...): this bucket runs eager
                self.graphs.pop((B, W), None)
                self.sgraphs.pop((B, W), None)
                self.failed[B, W] = f'{type(e).__name__}: {e}'
                log(f'graph capture failed for bucket B={B} W={W}, running it eager: {e}'[:300])
                if self.gpu:
                    torch.cuda.synchronize(self.dev)
        if mega.on() and (1, 1) in self.graphs:  # decode megakernel (MG_MEGA=1): bucket (1, 1), its own graph
            t0 = time.time()
            try:
                self.mega = mega.Mega(self)
                self.pad_meta(1, 1)
                self.mega.step()  # (warm: first-use attributes outside the capture)
                self.mega.graph = self._capture(self.mega.step)
                out['mega'] = time.time() - t0
            except (mega.Unsupported, RuntimeError) as e:  # (the graph path keeps the bucket)
                self.mega = None
                self.failed['mega'] = f'{type(e).__name__}: {e}'
                log(f'megakernel unavailable, bucket (1, 1) stays on its graph: {e}'[:300])
                if self.gpu:
                    torch.cuda.synchronize(self.dev)
        if self.dr is not None:  # cuda drafter: one graph per drafter-round bucket A, one extend graph per (B, W)
            jobs = [(('draft', A), self.dgraphs, A, lambda A=A: self._dfill([], A),
                     lambda A=A: (self._draft_run(A), self.gpu and self._walk_run(A))) for A in self.buckets]
            jobs += [(('extend', B, W), self.egraphs, (B, W), lambda B=B, W=W: self._efill([], B * W),
                      lambda B=B, W=W: self._extend_run(B * W)) for B, W in list(self.graphs) + list(self.failed)]
            for key, store, k, prep, fn in jobs:
                t0 = time.time()
                try:
                    prep()
                    fn()
                    store[k] = self._capture(fn)
                    out[key] = time.time() - t0
                except Exception as e:
                    store.pop(k, None)
                    self.failed[key] = f'{type(e).__name__}: {e}'
                    log(f'graph capture failed for {key}, running it eager: {e}'[:300])
                    if self.gpu:
                        torch.cuda.synchronize(self.dev)
        return out

    def _capture(self, fn):
        if not self.gpu:
            return self.ops.capture(fn)
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream(self.dev)
        s.wait_stream(torch.cuda.current_stream(self.dev))
        with torch.cuda.graph(g, stream=s, capture_error_mode='thread_local'):
            fn()
        torch.cuda.current_stream(self.dev).wait_stream(s)
        return g

    # ---------------------------------------------------------------------------------------------- drafter (#11)
    # cuda drafter (ARCHITECTURE §8): dflash2.RingDrafter's round, op for op (kref #11 arithmetic), on the device.
    # Weights repacked at load (load_drafter); attach_drafter adds the drafter rings [slots + 1, R, 5, 2, 8, 128] (the
    # last = trash), the tap buffer every forward writes (bf16 [tmax, 5, H]: the fc input, as RingDrafter rounds the
    # taps), the round's workspaces for bmax requests. A round of A requests runs rows [16 j, 16 j + 16) per request;
    # its attention runs rows [17 j, 17 j + 17): one leading dummy row whose position (lo + 2047) puts the CTA's first
    # key at lo = max(dlo, p - 2047), the context RingDrafter sees (a restore without 'dwin' leaves stale ring rows
    # below dlo). Draft selection (the walk, coupled Gumbel at T > 0) runs on the device in the same graph.

    def _copy(self, dst, src):
        (dst.copy_(src) if self.gpu else self.ops.copy_(dst, src))  # (emulated: recorded inside fake graphs)

    def _add(self, dst, src):
        (dst.add_(src) if self.gpu else self.ops.add_(dst, src))

    def _parts(self, src, names):
        """W4A16 linear(s) of src -> [(codes, scales, ws2, n)]: one fused GEMM if they share ws2, else one each."""
        if len({src.ws2[n] for n in names}) == 1:
            w, s, ws2 = self._nv(names, False, src=src)
            return [(w, s, ws2, w.shape[0])]
        return [(*self._nv([n], False, src=src), int(src.w.loc[n + '.weight'][2]['shape'][0])) for n in names]

    def _gemm(self, parts, x, out, name='drafter'):
        T = x.shape[0]
        name = name if dr2('GEMM') else 'drafter'  # (drafter r2: per-matrix variants of the round's GEMMs)
        if len(parts) == 1:
            w, s, ws2, _ = parts[0]
            self.ops.gemm_w4a16(w, s, x, ws2, 0.0, EPI_PLAIN, None, out, self._var(name, T))
            return
        c0 = 0
        for w, s, ws2, n in parts:  # (tiny test drafters: per-tensor ws2) one GEMM each, copied into the columns
            tmp = self.dscr[:T * n].view(T, n)
            self.ops.gemm_w4a16(w, s, x, ws2, 0.0, EPI_PLAIN, None, tmp, self._var(name, T))
            self._copy(out[:, c0:c0 + n], tmp)
            c0 += n

    def load_drafter(self, dr):
        """dr: dflash2.CudaDrafter (config + host weights). Drafter weights on the device (§7 ~1.74 GB): NVFP4 linears
        repacked A16 (q|k|v, gate|up fused when they share ws2), conv / selector BF16 as stored, norms fp32."""
        self.dr = dr
        nq, hd = dr.nq * dr.hd, dr.hd
        f = lambda n: self._put(dr.w.f32(n))  # noqa: E731
        b = lambda n: self._put(dr.w.get(n))  # noqa: E731
        self.DL = []
        for i in range(dr.L):
            p = f'layers.{i}.'
            qkv = self._parts(dr, [p + 'self_attn.' + n for n in ('q_proj', 'k_proj', 'v_proj')])
            kv = [(w[nq:], s[nq:], ws2, n - nq) for w, s, ws2, n in qkv] if len(qkv) == 1 else qkv[1:]
            if dr.ctx:  # drafter r3: the extend's K | V from the context's own projections (the round keeps q|k|v)
                kv = self._parts(dr, [p + 'self_attn.ctx_k_proj', p + 'self_attn.ctx_v_proj'])
            self.DL.append(dict(
                qkv=qkv, kv=kv, o=self._parts(dr, [p + 'self_attn.o_proj']),
                gu=self._parts(dr, [p + 'mlp.gate_proj', p + 'mlp.up_proj']),
                down=self._parts(dr, [p + 'mlp.down_proj']),
                ap=b(p + 'attention_conv.kernel_projection.weight'), ab=f(p + 'attention_conv.base_kernel'),
                mp=b(p + 'mlp_conv.kernel_projection.weight'), mb=f(p + 'mlp_conv.base_kernel'),
                n1=f(p + 'input_layernorm.weight'), n2=f(p + 'post_attention_layernorm.weight'),
                qn=f(p + 'self_attn.q_norm.weight'), kn=f(p + 'self_attn.k_norm.weight'),
                ckn=f(p + 'self_attn.ctx_k_norm.weight') if dr.ctx else None))
            if self.gpu:
                torch.cuda.synchronize(self.dev)
        self.dfc = self._parts(dr, ['fc'])
        self.dnorm, self.dhn = f('norm.weight'), f('hidden_norm.weight')
        self.dP = b('candidate_selector.hidden_projection.weight')
        self.dpcb, self.dscb = b('candidate_selector.predecessor_codebook'), b('candidate_selector.successor_codebook')
        self.dinv = self._put(1.0 / dr.theta ** (torch.arange(0, hd, 2, dtype=torch.float32) / hd))
        self.lm_raw = float(self.m.ws2['lm_head'])  # (drafter_head: raw logits, no multiplier / softcap)
        self.dmax_part = max([n for L in self.DL for k in ('qkv', 'gu') if len(L[k]) > 1 for *_, n in L[k]], default=0)
        if self.gpu:
            torch.cuda.synchronize(self.dev)
            torch.cuda.empty_cache()

    def drafter_weight_bytes(self):
        if self.dr is None:
            return 0
        ts = [self.dnorm, self.dhn, self.dP, self.dpcb, self.dscb] + [x for p in self.dfc for x in p[:2]]
        for L in self.DL:
            for k, v in L.items():
                if v is not None and (k != 'kv' or self.dr.ctx):  # (kv: views of q|k|v's tiles unless ctx_kv)
                    ts += [x for p in v for x in p[:2]] if isinstance(v, list) else [v]
        return sum(t.numel() * t.element_size() for t in ts)

    def attach_drafter(self, drings):
        """After attach(): the drafter rings (engine-owned), the tap buffer, the round's buffers (see above)."""
        dr, dev = self.dr, self.dev
        assert self.attached and drings.shape[0] == self.slots + 1 and drings.shape[1] == R
        assert self.logits_buf.shape[0] >= (dr.block - 1) * self.bmax  # (the round's raw head logits live there)
        self.drings = drings
        A, H, nq, nkv, hd = self.bmax, dr.H, dr.nq, dr.nkv, dr.hd
        n16, n17, n15 = 16 * A, 17 * A, 15 * A
        z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=dev)  # noqa: E731
        self.dtaps = z(self.tmax, len(TAP_LAYERS), H, dt=BF)
        self.dws = dict(X=z(n16, H), res=z(n16, H), h=z(n16, H, dt=BF), hf=z(n16, H), a=z(n16, H), abf=z(n16, H, dt=BF),
                        coef=z(n16, 4 * (H // dr.group)), qkv=z(n16, (nq + 2 * nkv) * hd), qb=z(n16, nq, hd, dt=BF),
                        kb=z(n16, nkv, hd, dt=BF), vb=z(n16, nkv, hd, dt=BF), qa=z(n17, nq, hd, dt=BF),
                        ka=z(n17, nkv, hd, dt=BF), va=z(n17, nkv, hd, dt=BF), atta=z(n17, nq * hd, dt=BF),
                        att=z(n16, nq * hd, dt=BF), o=z(n16, H), gu=z(n16, 2 * dr.ffn), m=z(n16, dr.ffn, dt=BF),
                        rows=z(n15, H, dt=BF), u=z(n15 * 16), cand=z(n15 * 16, dt=torch.int64),
                        g=z(n15, self.dP.shape[0]), pred=z(n15 * 16, dt=torch.int64), S=z(n15 * 256),
                        po=z(n17, nq, J_SLIDING, hd), pm=z(n17, nq, J_SLIDING, 2),
                        ids_out=z(A, 15, dt=torch.int64), conf_out=z(A, 15), jj=torch.arange(15, device=dev),
                        Z=z(n15 * 256), tk=z(n15 * 64 * 2 * 16))  # (tk: drafter r2's two-stage top-16, <= 64 chunks)
        self.dkv = z(self.tmax, 2 * nkv * hd)
        self.dscr = z(max(self.tmax, n16) * self.dmax_part) if self.dmax_part else None
        # meta: int32 rows (ids, block positions, attention positions / ring slots / CTA of row, CTAs), int64 (x0,
        # seed, step), fp32 (temperature); extend: the ring slot of each row of the last forward (trash: not kept)
        pin = self.gpu
        self.dmi = (torch.zeros(2 * n16 + 3 * n17 + 4 * A, dtype=torch.int32, pin_memory=pin),
                    z(2 * n16 + 3 * n17 + 4 * A, dt=torch.int32))
        self.dml = (torch.zeros(3, A, dtype=torch.int64, pin_memory=pin), z(3, A, dt=torch.int64))
        self.dmf = (torch.zeros(A, pin_memory=pin), z(A))
        self.dme = (torch.zeros(self.tmax, dtype=torch.int32, pin_memory=pin), z(self.tmax, dt=torch.int32))

        def views(a):
            cut = np.cumsum([0, n16, n16, n17, n17, n17, 4 * A])
            v = dict(zip(('ids', 'bpos', 'apos', 'aslot', 'rcta', 'cta'), (a[cut[i]:cut[i + 1]] for i in range(6))))
            v['cta'] = v['cta'].reshape(A, 4)
            return v
        self.dhv, self.ddv = views(self.dmi[0].numpy()), views(self.dmi[1])
        self.hread = (torch.zeros(A, 15, dtype=torch.int64, pin_memory=pin), torch.zeros(A, 15, pin_memory=pin),
                      torch.zeros(n15 * 16, dtype=torch.int64, pin_memory=pin), torch.zeros(n15 * 256, pin_memory=pin))
        self.dev_ev = torch.cuda.Event() if self.gpu else None   # (the last drafter meta H2D: staging reuse waits)
        self.ext_ev = torch.cuda.Event() if self.gpu else None

    def dring_slot(self, ring):
        """Row of self.drings that ring is (a sequence's drafter ring), or None (a standalone ring)."""
        r = getattr(self, 'drings', None)
        if r is None or ring is None or ring.device != r.device:
            return None
        off, per = ring.data_ptr() - r.data_ptr(), r.stride(0) * r.element_size()
        return off // per if 0 <= off < r.shape[0] * per and off % per == 0 else None

    def tap_rows(self, t):
        """First row of the last forward's tap buffer that t (a group's taps) views, or None."""
        b = self.dtaps
        if b is None or t.untyped_storage().data_ptr() != b.untyped_storage().data_ptr():
            return None
        return (t.data_ptr() - b.data_ptr()) // (b.stride(0) * b.element_size())

    # --- extend: the context K / V of the last forward's rows that stay (the rest go to the trash ring)
    def _efill(self, items, T):
        if self.ext_ev is not None:
            self.ext_ev.synchronize()
        es = self.dme[0].numpy()
        es[:T] = self.slots
        for s, _, r0, n in items:
            if isinstance(n, list):  # tree spec: the kept rows (offsets from r0)
                assert r0 + max(n) < T, (r0, n, T)
                es[[r0 + k for k in n]] = self.dring_slot(s.dring)
                continue
            assert r0 + n <= T and n <= R, (r0, n, T)
            es[r0:r0 + n] = self.dring_slot(s.dring)
        self.dme[1].copy_(self.dme[0], non_blocking=True)
        if self.ext_ev is not None:
            self.ext_ev.record()

    def drafter_extend(self, items):
        """items [(seq, pos0, first tap row, n | kept row offsets)] of the last forward (positions = its rows' pos
        meta)."""
        T = self.last_T
        self._efill(items, T)
        B, W, off = self.last
        g = self.egraphs.get((B, W)) if off == 0 and B else None
        self.mark('e0')
        if g is not None:
            g.replay()
            self.ereplays += 1
        else:
            self._extend_run(T)
        self.mark('e1')

    def _extend_run(self, T):
        """RingDrafter.extend over rows [0, T) (graph-capturable for T = B W)."""
        o, ws, dr = self.ops, self.ws, self.dr
        nkv = dr.nkv * dr.hd
        x, c = ws['x'][:T], ws['h'][:T]
        kv = self.dkv[:T]
        pos, es = self.dm['pos'][:T], self.dme[1][:T]
        self._gemm(self.dfc, self.dtaps[:T].view(T, -1), x, 'dfc')
        o.prenorm(x, self.dhn, dr.eps, 1, c, None, None, None)
        for i, L in enumerate(self.DL):
            self._gemm(L['kv'], c, kv, 'dkv')
            o.head_norm_rope(kv[:, :nkv].view(T, dr.nkv, dr.hd), L['ckn'] if dr.ctx else L['kn'], dr.eps, self.dinv,
                             pos, None, None, self.drings, i, 0, es)
            o.head_norm_rope(kv[:, nkv:].view(T, dr.nkv, dr.hd), None, dr.eps, None, pos, None, None, self.drings, i,
                             1, es)

    # --- a round
    def _dfill(self, items, A):
        """Host meta of a round of A (bucket) requests: items [(seq, x0, temperature, seed, step)], padding after."""
        if self.dev_ev is not None:
            self.dev_ev.synchronize()
        v, dr = self.dhv, self.dr
        il, fl = self.dml[0].numpy(), self.dmf[0].numpy()
        for j in range(A):
            if j < len(items):
                s, x0, t, seed, step = items[j]
                P, slot, lo = s.dn, self.dring_slot(s.dring), max(s.dlo, s.dn - (dr.win - 1), 0)
            else:
                x0, t, seed, step, P, slot, lo = 0, 0.0, 0, 0, 0, self.slots, 0
            a, b = 16 * j, 17 * j
            v['ids'][a:a + 16] = dr.mask
            v['ids'][a] = x0
            v['bpos'][a:a + 16] = np.arange(P, P + 16)
            v['apos'][b] = lo + dr.win - 1
            v['apos'][b + 1:b + 17] = np.arange(P, P + 16)
            v['aslot'][b:b + 17] = slot
            v['rcta'][b:b + 17] = j
            v['cta'][j] = (b, b + 17, b + 1, b + 17)
            il[:, j] = (x0, seed & 0xFFFFFFFF, step)
            fl[j] = t
        for h, dv in (self.dmi, self.dml, self.dmf):
            dv.copy_(h, non_blocking=True)
        if self.dev_ev is not None:
            self.dev_ev.record()

    def drafter_round(self, items, k):
        """One round for items [(seq, x0, temperature, seed, step)] (anchor x0 at seq.dn) -> [Draft] (dflash2)."""
        import dflash2
        A = next(b for b in self.buckets if b >= len(items))
        self._dfill(items, A)
        g = self.dgraphs.get(A)
        self.mark('d0')
        if g is not None:
            g.replay()
            self.dreplays += 1
        else:
            self._draft_run(A)
            self.deager += 1
        if g is None or not self.gpu:  # (the walk is torch ops: inside the CUDA graph, eager when emulated)
            self._walk_run(A)
        self.mark('d1')
        hi, hc, hcand, hz = self.hread
        dw, n = self.dws, 15 * 16 * A
        hi[:A].copy_(dw['ids_out'][:A], non_blocking=True)
        hc[:A].copy_(dw['conf_out'][:A], non_blocking=True)
        hcand[:n].copy_(dw['cand'][:n], non_blocking=True)
        if self.tree:  # tree spec: the walk's lattice scores (spec.tree)
            hz[:n * 16].copy_(dw['Z'][:n * 16], non_blocking=True)
        if self.gpu:
            torch.cuda.current_stream(self.dev).synchronize()
        cv, zv = hcand[:n].view(A, 15, 16), hz[:n * 16].view(A, 15, 16, 16)
        return [dflash2.Draft(hi[j, :k].tolist(), cv[j, :k].clone(), None, hc[j, :k].tolist(),
                              zv[j, :k].clone() if self.tree else None) for j in range(len(items))]

    def _draft_run(self, A):
        """RingDrafter.draft's ops for a bucket of A requests up to the codebook scores (graph-capturable). drafter r2
        (dr2 'GLUE', default on; same bits): fused residual add + norm (+ its fp32 copy), conv with a bf16 output, the
        q|k|v epilogue straight into the attention's 17-row groups, the anchor-row-free attention pass (csrc), at A = 1
        views instead of the attention-output / head-row copies, predecessor ids built in codebook_scores; 'TOPK' the
        two-stage top-16; 'GEMM' per-matrix decode variants."""
        o, dr, dw, v = self.ops, self.dr, self.dws, self.ddv
        n16, n17, n15 = 16 * A, 17 * A, 15 * A
        H, nq, nkv, hd, eps = dr.H, dr.nq * dr.hd, dr.nkv * dr.hd, dr.hd, dr.eps
        g2 = dr2('GLUE')
        X, res, h, hf, a, abf, ob = (dw[k][:n16] for k in ('X', 'res', 'h', 'hf', 'a', 'abf', 'o'))
        coef, qkv, gu, mm, att = (dw[k][:n16] for k in ('coef', 'qkv', 'gu', 'm', 'att'))
        cf = coef.view(n16, 2, 2, -1)
        qb, kb, vb = (dw[k][:n16] for k in ('qb', 'kb', 'vb'))
        qa, ka, va, atta = (dw[k][:n17] for k in ('qa', 'ka', 'va', 'atta'))
        po, pm = dw['po'][:n17], dw['pm'][:n17]
        bpos = v['bpos'][:n16]

        def resnorm(x, gain, first, out_f):  # drafter_residual_norm: res' = x + res (x itself first), h = norm(res')
            if g2:
                o.drafter_resnorm(x, res, gain, eps, int(first), h, out_f)
                return
            (self._copy if first else self._add)(res, x)
            o.prenorm(res, gain, eps, 1, h, None, None, None)
            if out_f is not None:
                self._copy(out_f, h)

        def conv_bf(src, c, base):  # conv -> the next GEMM's bf16 input (abf)
            if g2:
                o.drafter_conv(src, c, base, None, abf)
            else:
                o.drafter_conv(src, c, base, a)
                self._copy(abf, a)

        o.drafter_embed(v['ids'][:n16], self.emb[0], self.emb[1], self.emb[2], X)
        for i, L in enumerate(self.DL):
            resnorm(X, L['n1'], i == 0, hf)
            o.vit_gemm(h, L['ap'], None, 1.0, VE_F32_DEC, coef, None)
            conv_bf(hf, cf[:, 0], L['ab'][0])
            self._gemm(L['qkv'], abf, qkv, 'dqkv')
            if g2:
                o.drafter_qkv_post(qkv, L['qn'], L['kn'], eps, self.dinv, bpos, dr.nq, dr.nkv, qa, ka, va)
            else:
                o.head_norm_rope(qkv[:, :nq].view(n16, dr.nq, hd), L['qn'], eps, self.dinv, bpos, qb, None, None, 0, 0,
                                 None)
                o.head_norm_rope(qkv[:, nq:nq + nkv].view(n16, dr.nkv, hd), L['kn'], eps, self.dinv, bpos, kb, None,
                                 None, 0, 0, None)
                o.head_norm_rope(qkv[:, nq + nkv:].view(n16, dr.nkv, hd), None, eps, None, bpos, vb, None, None, 0, 0,
                                 None)
                for dst, src in ((qa, qb), (ka, kb), (va, vb)):
                    self._copy(dst.view(A, 17, -1)[:, 1:], src.view(A, 16, -1))
            o.attention(qa, None, atta, v['apos'][:n17], v['aslot'][:n17], v['cta'][:A], dr.nkv, self.scale, dr.win,
                        G_SLIDING, ATTN_DRAFTER, None, None, None, None, None, 0, self.drings, i, ka, va, None, None,
                        None, po, pm, v['rcta'][:n17], None, 0)
            if g2 and A == 1:  # (rows 1..16 of one group are contiguous: the o GEMM reads them in place)
                att_in = atta.view(17, -1)[1:]
            else:
                att_in = att
                self._copy(att.view(A, 16, -1), atta.view(A, 17, -1)[:, 1:])
            self._gemm(L['o'], att_in, ob, 'do')
            o.drafter_conv(ob, cf[:, 1], L['ab'][1], a)
            resnorm(a, L['n2'], False, hf)
            o.vit_gemm(h, L['mp'], None, 1.0, VE_F32_DEC, coef, None)
            conv_bf(hf, cf[:, 0], L['mb'][0])
            self._gemm(L['gu'], abf, gu, 'dgu')
            o.swiglu_bf16(gu, mm)
            self._gemm(L['down'], mm, ob, 'ddown')
            o.drafter_conv(ob, cf[:, 1], L['mb'][1], X)
        resnorm(X, self.dnorm, False, None)
        if g2 and A == 1:
            rows = h.view(16, H)[1:]
        else:
            rows = dw['rows'][:n15]
            self._copy(rows.view(A, 15, H), h.view(A, 16, H)[:, 1:])
        lg, u, cand = self.logits_buf[:n15], dw['u'][:n15 * 16], dw['cand'][:n15 * 16]
        o.gemm_w4a16(self.lm[0], self.lm[1], rows, self.lm_raw, 0.0, EPI_PLAIN, None, lg,
                     self._var('dlm' if dr2('GEMM') else 'lm_head', n15))
        o.topk_rows(lg, 16, u, cand, dw['tk'] if dr2('TOPK') else None)
        g, pred = dw['g'][:n15], dw['pred'][:n15 * 16]
        o.vit_gemm(rows, self.dP, None, 1.0, VE_F32_DEC, g, None)
        if g2:
            o.codebook_scores(u.view(n15, 16), g, self.dpcb, self.dscb, pred, cand, dw["S"][:n15 * 256],
                              self.dml[1][0, :A])
            return
        self._copy(pred.view(A, 15, 16)[:, 0], self.dml[1][0, :A].view(A, 1))
        self._copy(pred.view(A, 15, 16)[:, 1:], cand.view(A, 15, 16)[:, :-1])
        o.codebook_scores(u.view(n15, 16), g, self.dpcb, self.dscb, pred, cand, dw["S"][:n15 * 256])

    def _walk_run(self, A):
        """dflash2.RingDrafter._walk for A requests at once, torch ops on the device: row j = S[j, prev]; conf = its
        max softmax; greedy argmax, or at T > 0 argmax(row / T - log(-log(u))) with the target sampler's uniforms of
        (seed, step + j) at the candidates (dflash2.coupled_u)."""
        dw = self.dws
        S = dw['S'][:A * 15 * 256].view(A, 15, 16, 16)
        cand = dw['cand'][:A * 15 * 16].view(A, 15, 16)
        seed, step, t = self.dml[1][1, :A], self.dml[1][2, :A], self.dmf[1][:A]
        Z = dw['Z'][:A * 15 * 256].view(A, 15, 16, 16) if self.tree else None
        if dr2('WALK'):  # drafter r2: these torch ops as one kernel (csrc/drafter.cuh drafter_walk_kernel, same bits)
            self.ops.drafter_walk(S, cand, seed, step, t, dw['ids_out'][:A], dw['conf_out'][:A], Z)
            return
        kref.drafter_walk(S, cand, seed, step, t, dw['jj'], dw['ids_out'][:A], dw['conf_out'][:A], Z)

    # ---------------------------------------------------------------------------------------------- vision (#10)
    def _vlin(self, prefix, bias=True):
        """A ViT linear as stored (device): ('nv', codes, scales) / ('mx', e4m3 bytes, e8m0) / ('bf', bf16), its ws2
        (NVFP4: the epilogue's; else 1.0) and its fp32 bias (or None). Dequantized per use into a bf16 scratch."""
        m = self.m
        if prefix + '.weight_scale_2' in m.w:
            w = ('nv', self._put(m.w.get(prefix + '.weight')), self._put(m.w.get(prefix + '.weight_scale').view(U8)))
            ws2 = float(m.ws2[prefix])
        elif prefix + '.weight_scale_inv' in m.w:
            w = ('mx', self._put(m.w.get(prefix + '.weight').view(U8)), self._put(m.w.get(prefix + '.weight_scale_inv')))
            ws2 = 1.0
        else:
            w, ws2 = ('bf', self._put(m.w.get(prefix + '.weight'))), 1.0
        return w, ws2, (self._put(m.w.f32(prefix + '.bias')) if bias else None)

    def _load_vit(self):
        m, d = self.m, self.d
        f = lambda n: self._put(m.w.f32(VT + n))  # noqa: E731
        self.vit = []
        for i in range(d.VL):
            p = f'layers.{i}.'
            q, k, v = (self._vlin(f'{VT}{p}attn.{n}') for n in ('q_proj', 'k_proj', 'v_proj'))
            assert q[1] == k[1] == v[1] == 1.0, 'q / k / v share one GEMM: no per-tensor ws2'
            self.vit.append(dict(qkv=(q[0], k[0], v[0]), bqkv=torch.cat([q[2], k[2], v[2]]),
                                 proj=self._vlin(f'{VT}{p}attn.proj'), fc1=self._vlin(f'{VT}{p}mlp.fc1'),
                                 fc2=self._vlin(f'{VT}{p}mlp.fc2'), n1=(f(p + 'norm1.weight'), f(p + 'norm1.bias')),
                                 n2=(f(p + 'norm2.weight'), f(p + 'norm2.bias'))))
        self.vtop = dict(pe=f('patch_embedder.patch_embedding.weight'),
                         table=f('patch_embedder.position_embedding_table.weight'),
                         pre=(f('ln_pre.weight'), f('ln_pre.bias')), post=(f('ln_post.weight'), f('ln_post.bias')),
                         ad1=self._vlin('model.vision_adapter.fc1', False), ad2=self._vlin('model.vision_adapter.fc2', False),
                         proj=self._vlin('model.vision_projection', False), ones=self._put(torch.ones(d.H)))
        nk = lambda w: w[1].shape[0] * w[1].shape[1] * (2 if w[0] == 'nv' else 1)  # noqa: E731
        big = max([3 * d.VW * d.VW, d.VFFN * d.VW] + [nk(self.vtop[n][0]) for n in ('ad1', 'ad2', 'proj')
                                                         if self.vtop[n][0][0] != 'bf'])
        self.vbuf = torch.empty(big, dtype=BF, device=self.dev)  # (one layer's weight, dequantized)

    def _deq(self, w, out):
        if w[0] == 'nv':
            self.ops.dequant_nvfp4(w[1], w[2], out)
        elif w[0] == 'mx':
            self.ops.dequant_mxfp8(w[1], w[2], out)
        else:
            return w[1]
        return out

    def _wv(self, lin):
        """Dequantized bf16 [N, K] of a linear (a view of the scratch; BF16 weights are used as stored)."""
        w = lin[0]
        if w[0] == 'bf':
            return w[1]
        N, K = w[1].shape[0], w[1].shape[1] * (2 if w[0] == 'nv' else 1)
        return self._deq(w, self.vbuf[:N * K].view(N, K))

    def vision(self, pixels, grid, video):
        """Model.vision on the GPU (kref arithmetic of #10, ops as dispatched), in passes of <= VIT_PATCHES rows of
        whole frame pairs (rows are independent across pairs). -> fp32 [tokens, H] on the device."""
        t, h, w = grid
        per = max(1, VIT_PATCHES // (h * w))
        return torch.cat([self._vision(pixels[j * h * w:min(t, j + per) * h * w], (min(t, j + per) - j, h, w), video)
                          for j in range(0, t, per)])

    def _vision(self, pixels, grid, video):
        o, d, dev, V = self.ops, self.d, self.dev, self.vtop
        t, h, w = grid
        hw, n, hd = h * w, grid[0] * h * w, d.VW // d.VH
        e = lambda *s, dt=torch.float32: torch.empty(*s, dtype=dt, device=dev)  # noqa: E731
        idx, wt = ref.pos_embed_taps(h, w)
        x = e(n, d.VW)
        o.patch_embed(self._put(pixels.float()), V['pe'], V['table'], self._put(idx.int()), self._put(wt), hw, x)
        o.layer_norm(x.clone(), *V['pre'], 1e-5, x, None)
        cos, sin = (self._put(c) for c in ref.vision_rope(h, w))
        sets = {}
        for kind, sel in (('win', ref.vision_windows(h, w)), ('full', [torch.arange(hw)])):
            ix, cta, off = [], [], 0
            for j in range(t):
                for s_ in sel:
                    ix.append(j * hw + s_)
                    cta += [(off + a, off + min(a + 64, len(s_)), off, off + len(s_)) for a in range(0, len(s_), 64)]
                    off += len(s_)
            sets[kind] = (self._put(torch.cat(ix).int()), self._put(torch.tensor(cta, dtype=torch.int32)))
        nb, qkv, a, mb = e(n, d.VW, dt=BF), e(n, 3 * d.VW), e(n, d.VW, dt=BF), e(n, d.VFFN, dt=BF)
        q, k, v = (e(n, d.VH, hd, dt=BF) for _ in range(3))
        sc = float(kref.f32(hd ** -0.5))
        for i in range(d.VL):
            L = self.vit[i]
            o.layer_norm(x, *L['n1'], 1e-5, None, nb)
            wq = self.vbuf[:3 * d.VW * d.VW].view(3 * d.VW, d.VW)
            for j, wj in enumerate(L['qkv']):
                r = wq[j * d.VW:(j + 1) * d.VW]
                src = self._deq(wj, r)
                if src is not r:
                    r.copy_(src)
            o.vit_gemm(nb, wq, L['bqkv'], 1.0, VE_F32, qkv, None)
            o.vit_qkv_post(qkv, cos, sin, hw, q, k, v)
            ix, cta = sets['full' if i in d.vfull else 'win']
            o.attention(q, None, a, None, None, cta, d.VH, sc, 0, G_VIT, ATTN_VIT, None, None, None, None, None, 0, None,
                        0, None, None, k, v, ix, None, None, None, None, 0)
            o.vit_gemm(a, self._wv(L['proj']), L['proj'][2], L['proj'][1], VE_RESID, x, None)
            o.layer_norm(x, *L['n2'], 1e-5, None, nb)
            o.vit_gemm(nb, self._wv(L['fc1']), L['fc1'][2], L['fc1'][1], VE_GELU_BF16, None, mb)
            o.vit_gemm(mb, self._wv(L['fc2']), L['fc2'][2], L['fc2'][1], VE_RESID, x, None)
        o.layer_norm(x.clone(), *V['post'], 1e-5, x, None)
        if video:
            xp = e(t * (h // 2) * (w // 2), d.VW)
            o.video_pool(x, t, h, w, xp)
            x, h, w = xp, h // 2, w // 2
        rows = t * (h // 2) * (w // 2)
        y = e(rows, 4 * d.VW, dt=BF)
        o.pixel_shuffle(x, t, h, w, y)
        for name in ('ad1', 'ad2'):
            lin = V[name]
            wa = self._wv(lin)
            z = e(rows, wa.shape[0], dt=BF)
            o.vit_gemm(y, wa, None, lin[1], VE_GELU_BF16, None, z)
            y = z
        wp = self._wv(V['proj'])
        z = e(rows, d.H)
        o.vit_gemm(y, wp, None, V['proj'][1], VE_F32, z, None)
        out = e(rows, d.H)
        o.prenorm(z, V['ones'], d.eps, 3, out, None, None, None)  # weightless RMSNorm: (x r) * 1
        return out
