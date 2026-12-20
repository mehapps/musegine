"""Muse Glimmer 1.5 forward as the engine runs it: one mixed step over row groups of several sequences, paged NVFP4
global KV (kvpool), private BF16 sliding rings, the fused edit, the ViT. Built only from the kernel references in
tests/kref.py (ARCHITECTURE §6), so this torch path is the CUDA path's arithmetic; on the GPU each kref call becomes
its kernel. Weights stay NVFP4/MXFP8 on disk (read per use with pread: no mmap pages count toward RSS, no fp32 copy of
the model is held); a step dequantizes each matrix in row chunks inside its GEMM.

    m = Model(model_dir, edit=ref.load_edit(path))     # dims from config.json (the real model, or a tiny test one)
    s = m.seq(pool)                                    # a running sequence: page table + sliding ring
    out = m.forward([Rows(s, pos0, ids, logits='last', media=(mask, feats))], taps=True)
    out[i].logits fp32 [k, V]; out[i].taps fp32 [n, 5, H]: the residual stream after target layers TAP_LAYERS, both
    writers and the edit included (the DFlash-2 taps, = HF hidden_states[L + 1]; dflash2.py's TAP SPEC)
    m.embed_raw(ids), m.head_raw(h): the target tables lent to the drafter (no embedding norm; raw logits, top 16)
    m.vision(pixels, grid, video) -> fp32 LM rows for one media item
"""
import json
import os
from dataclasses import dataclass

import numpy as np
import torch

import kvpool
import ref
from tests import kref

LM, VT = 'model.language_model.', 'model.vision_tower.'
TAP_LAYERS = (1, 13, 25, 37, 49)  # DFlash-2 dflash_config.target_layer_ids
R = 2112                          # sliding ring rows: window 2048 + 64 verify rows (§3.5)
BF = torch.bfloat16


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
        with open(os.path.join(d, 'model.safetensors.index.json')) as f:
            files = sorted(set(json.load(f)['weight_map'].values()))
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
    final residual rows instead)."""
    seq: object
    pos0: int
    ids: list
    logits: str = None
    media: tuple = None
    out: object = None
    taps: object = None


class Seq:
    """A running sequence's device state: page table into the global pool + its sliding ring
    bf16 [R, 39, 2 (K post-RoPE, V), 2, 128]."""

    def __init__(self, pool):
        self.pool, self.tbl = pool, pool.new_table()
        self.ring = torch.zeros(R, kvpool.SW, 2, kvpool.NKV, kvpool.HD, dtype=BF)

    def state(self, P):
        """Window snapshot at P (kvpool state 'win')."""
        return {'win': kref.snapshot_copy(self.ring, P, kvpool.W)}

    def load(self, state, P):
        kref.snapshot_restore(self.ring, state['win'], P)


class Model:
    def __init__(self, model_dir, edit=None):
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
        d = self.d
        xs = []
        for g in groups:
            ids = torch.tensor(g.ids, dtype=torch.long)
            mm = g.media[0] if g.media is not None else torch.zeros(len(ids), dtype=torch.bool)
            x = self.embed(torch.where(mm, 0, ids).tolist())
            if g.media is not None:
                x[mm] = g.media[1]
            xs.append(x)
            if taps:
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
            if taps and i in TAP_LAYERS:
                for g, s in zip(groups, sl):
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
        for g, s, ps, (cos, sin) in zip(groups, sl, pos, cs):
            q, k, v, gate = kref.qkvg_epilogue(acc[s], d.nh, d.nkv, d.hd, d.qk_scale, d.eps,
                                               None if glob else cos, None if glob else sin)
            if glob:
                kk, vv, kp = self._global_kv(g.seq, self.gidx[i], ps, k, v)
                win = None
            else:
                kk, vv, kp = self._sliding_kv(g.seq, self.sliding[i], ps, k, v)
                win = d.window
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
            t = kvpool._u8(pool.t[n]).view(-1, *pool.t[n].shape[2:])
            t[slots, gi] = kvpool._u8(val)
        end = int(ps[-1]) + 1
        allp = torch.arange(end)
        slots = tbl.t[allp // kvpool.PAGE] * kvpool.PAGE + allp % kvpool.PAGE
        got = {n: kvpool._u8(pool.t[n]).view(-1, *pool.t[n].shape[2:])[slots, gi].view(pool.t[n].dtype)
               for n in rows}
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
