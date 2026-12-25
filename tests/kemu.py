"""CPU emulation of torch.ops.musegine (csrc/reg.cpp) built from tests/kref.py, so model.py's CUDA backend can run end
to end without a GPU (ARCHITECTURE §6 "cuda wiring"): every call is checked against its reg.cpp schema (argument
count, Tensor / int / float kinds) and the host-side TORCH_CHECKs that matter for wiring (contiguity, int32 index
tensors, the dtypes ops.h checks); the op's semantics (repacked tile orders, cta tables, row slots, row flags, page /
ring addressing, scratch rows, decode workspaces, sampler pointer arrays) are then emulated with the kref function
whose arithmetic the kernel implements, so the emulated CUDA path equals the kref torch path bit for bit wherever
model.py's torch path is bit-exact.

    ops = Emu()                      # same names and argument order as torch.ops.musegine
    g = ops.capture(fn)              # FakeGraph: records fn's op calls without running them, replay() re-issues them
                                     # with the same tensors (values baked at capture stay baked, as in a CUDA graph)
    repack_index(n, kind, K, map, half)  # the repack gather (csrc/index.h *_src) as int64 source offsets

Kernel-level arithmetic (MMA order, online softmax) is window A's to check (tests/gpu_kernels.py); this file checks
the wiring around it."""
import os
import re

import numpy as np
import torch

from tests import kref

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
F8, BF, U8 = torch.float8_e4m3fn, torch.bfloat16, torch.uint8
EPI_PLAIN, EPI_SWIGLU, EPI_SOFTCAP, EPI_BIAS = 0, 1, 2, 3
VE_F32, VE_RESID, VE_GELU_BF16, VE_F32_DEC = 0, 1, 2, 3
LP_MAX = 20


def schemas():
    """{op: [(name, kind)]} from csrc/reg.cpp, kind in Tensor / Tensor? / int / float."""
    src = open(os.path.join(ROOT, 'csrc', 'reg.cpp')).read()
    out = {}
    for name, args in re.findall(r'm\.def\("(\w+)\((.*?)\) -> \(\)"', re.sub(r'"\s*\n\s*"', '', src), re.S):
        out[name] = []
        for a in filter(str.strip, args.split(',')):  # (xpf_clear: no arguments)
            a, dflt = (a.split('=') + [None])[:2]  # (trailing '=None' defaults: callers may leave them out)
            typ, nm = a.strip().rsplit(' ', 1)
            typ = re.sub(r'\([a-z]!\)', '', typ)
            out[name].append((nm, typ) if dflt is None else (nm, typ, dflt.strip()))
    return out


# ------------------------------------------------------------------------------------------------ repack (index.h)
def _logical_row(prow, mp, half):
    if mp == 0:
        return prow
    nb, p = prow // 16, prow % 16
    return np.where(p < 8, 8 * nb + p, half + 8 * nb + (p - 8))


def repack_index(n, kind, K, mp, half, rb, lo=0, hi=None):
    """Source byte offset of every repacked byte i in [lo, hi) (csrc/index.h w4a4_* / w4a16_* _src; rb = source row
    bytes): dst[i] = src.flat[off[i]]."""
    i = np.arange(lo, n if hi is None else hi, dtype=np.int64)
    if kind == 0:
        tile, inn, KB = i // 512, i % 512, K // 64
        L, r, b = inn // 16, (inn % 16) // 4, inn % 4
        nb, kb = tile // KB, tile % KB
        row = _logical_row(nb * 16 + L // 4 + 8 * (r & 1), mp, half)
        byte = (kb * 64 + 8 * (L % 4) + 32 * (r >> 1) + 2 * b) // 2
    elif kind == 1:
        tile, inn, KB = i // 64, i % 64, K // 64
        nb, kb = tile // KB, tile % KB
        row = _logical_row(nb * 16 + inn // 4, mp, half)
        byte = kb * 4 + inn % 4
    elif kind == 2:
        tile, inn, KB = i // 512, i % 512, K // 64
        L, j = inn // 16, inn % 16
        nb, kb = tile // KB, tile % KB
        row = nb * 16 + L // 4 + 8 * (j // 8)
        byte = (kb * 64 + 16 * (L % 4)) // 2 + j % 8
    else:
        unit, inn, KQ = i // 256, i % 256, K // 256
        L, c, h = inn // 8, (inn % 8) // 2, inn % 2
        nb, kq = unit // KQ, unit % KQ
        row = nb * 16 + L // 4 + 8 * h
        byte = kq * 16 + 4 * c + L % 4
    return row * rb + byte


def repack_np(src, kind, K, mp=0, half=0, chunk=1 << 24):
    """numpy repack of a u8 [N, row bytes] array (what the repack kernel writes), in chunks (bounded memory)."""
    flat, n = src.reshape(-1), src.size
    out = np.empty(n, np.uint8)
    for lo in range(0, n, chunk):
        out[lo:lo + chunk] = flat[repack_index(n, kind, K, mp, half, src.shape[1], lo, min(n, lo + chunk))]
    return out.reshape(src.shape)


# ------------------------------------------------------------------------------------------------ fake graph
class FakeGraph:
    """What torch.cuda.CUDAGraph does to Python: the captured op calls replay with the tensors (addresses) and scalars
    of capture time; nothing computed on the host during capture is re-run."""

    def __init__(self, ops, calls):
        self.ops, self.calls = ops, calls

    def replay(self):
        for name, args in self.calls:
            getattr(self.ops, '_' + name)(*args)


class Emu:
    def __init__(self):
        self.sch = schemas()
        self.calls = {}         # op -> count (tests check what ran)
        self._rec = None
        self._unrep = {}        # (data_ptr, nbytes, kind, K, map) -> un-repacked tensor (weights are fixed)
        self._mem = []          # tensors a sampler pointer may point into (register())

    def __getattr__(self, name):
        if name.startswith('_') or name not in self.sch:
            raise AttributeError(name)
        impl = getattr(self, '_' + name)

        def call(*args):
            # (trailing schema defaults: None, or an int / float literal)
            args = args + tuple(None if len(a) < 3 or a[2] == 'None' else (float(a[2]) if '.' in a[2] else int(a[2]))
                                for a in self.sch[name][len(args):])
            self._check(name, args)
            self.calls[name] = self.calls.get(name, 0) + 1
            if self._rec is not None:
                self._rec.append((name, args))
            else:
                impl(*args)
        return call

    # -------------------------------------------------------------------- checks
    def _check(self, name, args):
        sch = self.sch[name]
        assert len(args) == len(sch), f'{name}: {len(args)} args, schema has {len(sch)}'
        for (an, typ, *_), v in zip(sch, args):
            where = f'{name}({an})'
            if typ == 'Tensor':
                assert isinstance(v, torch.Tensor), f'{where}: Tensor expected, got {type(v).__name__}'
            elif typ == 'Tensor?':
                assert v is None or isinstance(v, torch.Tensor), f'{where}: Tensor? expected, got {type(v).__name__}'
            elif typ == 'int':
                assert isinstance(v, int) and not isinstance(v, bool), f'{where}: int expected, got {v!r}'
            elif typ == 'float':
                assert isinstance(v, (int, float)) and not isinstance(v, bool), f'{where}: float expected, got {v!r}'
            if isinstance(v, torch.Tensor) and name in ('head_norm_rope', 'mega_rec_head_norm_rope') and \
                    an in ('x', 'out'):
                assert v.dim() == 3 and v.shape[2] == 128 and v.stride(2) == 1 and v.stride(1) == 128, \
                    f'{where}: [T, heads, 128], rows may be strided'
            elif isinstance(v, torch.Tensor) and name != 'drafter_conv':
                assert v.is_contiguous(), f'{where}: must be contiguous (MG_CHECK_CUDA)'
        a = dict(zip([n for n, *_ in sch], args))
        for k in ('ids', 'pos', 'row_slot', 'row_flags', 'tbl', 'cta', 'row_cta', 'idx', 'top_k', 'ban', 'lp_k',
                  'token'):
            if a.get(k) is not None and not (name in ('topk_rows', 'drafter_walk') and k == 'ids'):  # (int64 ids)
                assert a[k].dtype == torch.int32, f'{name}({k}): int32 expected, got {a[k].dtype}'
        if name == 'attention' and a.get('tmask') is not None:  # spec r8: 64-bit ancestor masks
            assert a['tmask'].dtype == torch.int64, f'attention(tmask): int64 expected, got {a["tmask"].dtype}'
        for k in ('seed', 'step', 'bias', 'counts', 'seen', 'bits') if name == 'sample' else ():
            if a.get(k) is not None:
                assert a[k].dtype == torch.int64, f'sample({k}): int64 expected'

    def capture(self, fn):
        self._rec = []
        try:
            fn()
            return FakeGraph(self, self._rec)
        finally:
            self._rec = None

    def register(self, t):
        """A tensor sampler pointer arrays may point into (bias / counts / seen / bits buffers)."""
        self._mem.append(t)

    def _deref(self, p, n, dt):
        for t in self._mem:
            a, nb = t.data_ptr(), t.untyped_storage().nbytes()
            if a <= p < a + nb:
                off = (p - a) // dt.itemsize
                return t.view(-1).view(dt)[off:off + n] if t.dtype != dt else t.view(-1)[off:off + n]
        raise AssertionError(f'sampler pointer {p:#x} is in no registered buffer')

    # ------------------------------------------------------------- decode r6: L2 prefetch links (hints, no effect)
    def _xpf_link(self, w, nw, nws, K, a4, mb, tail, own_mb):
        assert nw is None or (nws is not None and nws.numel() * 8 == nw.numel() and K % 256 == 0 and
                              nw.numel() % (K // 2) == 0), 'xpf_link: shapes'

    def _xpf_clear(self):
        pass

    # -------------------------------------------------------------------- weights
    def _unpack(self, t, kind, K, mp, half):
        key = (t.data_ptr(), t.untyped_storage().nbytes(), kind, K, mp)
        if key not in self._unrep:
            rb = K // 2 if kind in (0, 2) else K // 16
            n = t.numel()
            src = np.empty(n, np.uint8)
            src[repack_index(n, kind, K, mp, half, rb)] = t.contiguous().view(U8).reshape(-1).numpy()
            self._unrep[key] = torch.from_numpy(src).view(n // rb, rb)
        return self._unrep[key]

    def _w4(self, w, ws, K, a4, swiglu=False):
        """repacked (codes, scales) -> logical codes u8 [N, K/2], scales e4m3 [N, K/16]."""
        N = w.numel() // (K // 2)
        mp, half = (1, N // 2) if swiglu else (0, 0)
        c = self._unpack(w, 0 if a4 else 2, K, mp, half)
        s = self._unpack(ws, 1 if a4 else 3, K, mp, half)
        return c, s.view(F8)

    def _repack(self, src, dst, kind, K, mp, half):
        assert src.numel() == dst.numel() and src.dim() == 2 and src.shape[0] % 16 == 0
        assert K % (256 if kind >= 2 else 64) == 0
        out = repack_np(src.view(U8).numpy(), kind, K, mp, half)
        dst.view(U8).copy_(torch.from_numpy(out).view(dst.shape))

    # -------------------------------------------------------------------- GEMMs
    def _gemm_w4a4(self, w, ws, a, as_, gs, ws2, epi, out, amax, variant):
        T, K = a.shape[0], a.shape[1] * 2
        assert gs.dtype == torch.float32 and K % 64 == 0
        assert (variant & 15) != 1 or T <= 64, 'gemm_w4a4 decode: T <= 64'
        assert (variant & 15) != 2 or T <= 4, 'gemm_w4a4 CUDA-core: T <= 4'
        c, s = self._w4(w, ws, K, True, epi == EPI_SWIGLU)
        gu = kref.gemm_w4a4(a, as_.view(F8), gs, c, s, ws2)
        if epi == EPI_SWIGLU:
            assert out.dtype == BF and amax is not None
            m, am = kref.swiglu_epilogue(gu, gu.shape[1] // 2)
            out.view(m.shape).copy_(m)
            amax.view(am.shape).copy_(am)
        else:
            assert epi == EPI_PLAIN and out.dtype == torch.float32
            out.view(gu.shape).copy_(gu)

    def _gemm_w4a16(self, w, ws, x, ws2, softcap, epi, bias, out, variant):
        T, K = x.shape
        assert x.dtype == BF and out.dtype == torch.float32 and K % 256 == 0
        assert (variant & 15) != 1 or T <= 64, 'gemm_w4a16 decode: T <= 64'
        c, s = self._w4(w, ws, K, False)
        if epi == EPI_SOFTCAP:  # ws2 = fp32(ws2 * out_mult / softcap), kref.lm_head_softcap's c
            y = kref.f32(softcap) * torch.tanh(kref.gemm_w4a16(x, c, s, 1.0) * kref.f32(ws2))
        else:
            y = kref.gemm_w4a16(x, c, s, ws2)
            if epi == EPI_BIAS:
                y = y + bias
        out.view(y.shape).copy_(y)

    def _act_quant8(self, x, x8, gs):
        assert x.dtype == BF and gs.dtype == torch.float32 and x.shape[1] % 8 == 0 and x8.numel() == x.numel()
        q, g = kref.act_quant8(x)
        x8.view(F8).view(q.shape).copy_(q)
        gs.copy_(g)

    def _gemm_w4a16_x8(self, w, ws, x8, gs, ws2, wsh, out):
        T, K = x8.shape
        assert out.dtype == torch.float32 and gs.dtype == torch.float32 and K % 256 == 0 and 0 <= wsh <= 3
        c, s = self._w4(w, ws, K, False)
        y = kref.gemm_w4a16_x8(x8.view(F8), gs, c, s, ws2, wsh)
        out.view(y.shape).copy_(y)

    # -------------------------------------------------------------------- glue
    def _embed_rows(self, ids, codes, scales, ws2, eps, x):
        i = ids.long()
        x.copy_(kref.embed_rows(codes[i], scales.view(F8)[i], ws2, eps))

    def _norm_out(self, x, gain, eps, mode, h, codes, scales, gs):
        if mode == 1:
            assert h.dtype == BF
            h.copy_(kref.prenorm(x, gain, eps))
        elif mode == 2:
            c, s, g = kref.prenorm_quant(x, gain, eps)
            codes.copy_(c)
            scales.view(F8).copy_(s) if scales.dtype == U8 else scales.copy_(s)
            gs.copy_(g)
        else:
            assert h.dtype == torch.float32
            h.copy_((x * kref.rms_rsqrt(x, eps)[:, None]) * gain)

    def _prenorm(self, x, gain, eps, mode, h, codes, scales, gs):
        assert x.dtype == torch.float32 and 1 <= mode <= 3
        self._norm_out(x, gain, eps, mode, h, codes, scales, gs)

    def _post_edit_residual(self, x, y, v, cparts, s, gain, eps, z, nxt, gain2, eps2, h, codes, scales, gs):
        assert x.dtype == torch.float32 and y.dtype == torch.float32 and y.shape == x.shape
        parts = cparts if cparts is not None else (kref.edit_partials(y, v) if v is not None else None)
        _, zz = kref.post_edit_residual(x, y, parts, v, s, gain, eps)
        if z is not None:
            z.copy_(zz)
        if nxt:
            self._norm_out(x, gain2, eps2, nxt, h, codes, scales, gs)

    def _edit_partials(self, y, v, parts):
        parts.copy_(kref.edit_partials(y, v))

    def _down_act_quant(self, m, amax, codes, scales, gs):
        assert m.dtype == BF
        c, s, g = kref.down_act_quant(m, amax)
        codes.copy_(c)
        scales.view(F8).copy_(s)
        gs.copy_(g)

    def _qkvg_post(self, acc, nh, nkv, qk_scale, eps, inv, pos, row_slot, row_flags, q, gate, ring, layer, pk, pks, pv,
                   pvs, tbl, glayer, k_out, v_out, k_scr, v_scr, kq, kqs, vq, vqs):
        assert acc.dtype == torch.float32 and acc.shape[1] == (2 * nh + 2 * nkv) * 128
        p = pos.long()
        wp = p + ((row_flags.long() >> 8) & 63 if row_flags is not None else 0)  # tree spec: K / V write position
        cos = sin = None
        if inv is not None:
            a = p.float()[:, None] * inv
            a = torch.cat([a, a], -1)
            cos, sin = a.cos(), a.sin()
        qq, k, v, g = kref.qkvg_epilogue(acc, nh, nkv, 128, qk_scale, eps, cos, sin)
        q.view(qq.shape).copy_(qq)
        gate.view(g.shape).copy_(g)
        if ring is not None:
            assert ring.dim() == 6 and row_slot is not None
            w = torch.ones(len(p), dtype=torch.bool) if row_flags is None else (row_flags & 1).bool()
            rs, sl = row_slot.long()[w], wp[w] % ring.shape[1]
            ring[rs, sl, layer, 0] = k[w].to(BF)
            ring[rs, sl, layer, 1] = v[w].to(BF)
        if pk is not None or kq is not None:
            rows = kref.kv_page_write(k, v)
            if pk is not None:
                assert tbl is not None and row_slot is not None and tbl.dtype == torch.int32
                slot = tbl.long()[row_slot.long(), wp // kref_page()] * kref_page() + wp % kref_page()
                for t, n in ((pk, 'k'), (pks, 'ks'), (pv, 'v'), (pvs, 'vs')):
                    if t.dim() == 5:  # (decode attn r7: layer-major pool)
                        t.view(U8)[slot // kref_page(), glayer, slot % kref_page()] = rows[n].view(U8)
                    else:
                        t.view(U8)[slot, glayer] = rows[n].view(U8)
            if kq is not None:
                for t, n in ((kq, 'k'), (kqs, 'ks'), (vq, 'v'), (vqs, 'vs')):
                    t.view(U8).copy_(rows[n].view(U8).view(t.shape))
        if k_out is not None:
            k_out.copy_(k)
            v_out.copy_(v)
        if k_scr is not None:
            k_scr.copy_(k.to(BF))
            v_scr.copy_(v.to(BF))

    def _qkvg_gemm(self, w, ws, x, ws2, variant, acc, nh, nkv, qk_scale, eps, inv, pos, row_slot, row_flags, q, gate,
                   ring, layer, pk, pks, pv, pvs, tbl, glayer, k_out, v_out, k_scr, v_scr, kq, kqs, vq, vqs):
        # decode r5: the q|k|v|gate GEMM + qkvg_post as one op (fused in csrc at decode sizes; same bits)
        self._gemm_w4a16(w, ws, x, ws2, 0.0, EPI_PLAIN, None, acc, variant)
        self._qkvg_post(acc, nh, nkv, qk_scale, eps, inv, pos, row_slot, row_flags, q, gate, ring, layer, pk, pks, pv,
                        pvs, tbl, glayer, k_out, v_out, k_scr, v_scr, kq, kqs, vq, vqs)

    def _scratch_to_ring(self, k_scr, v_scr, pos, row_slot, row_flags, ring, layer):
        w = (row_flags & 2).bool()
        rs, sl = row_slot.long()[w], pos.long()[w] % ring.shape[1]
        ring[rs, sl, layer, 0] = k_scr[w]
        ring[rs, sl, layer, 1] = v_scr[w]

    def _kv_quant_rows(self, k, v, kc, ks, vc, vs):
        r = kref.kv_page_write(k, v)
        for t, n in ((kc, 'k'), (ks, 'ks'), (vc, 'v'), (vs, 'vs')):
            t.view(U8).copy_(r[n].view(U8).view(t.shape))

    def _ring_window_copy(self, ring, win, P, dirn):
        rows = win.shape[0]
        assert rows <= P
        sl = torch.arange(P - rows, P) % ring.shape[0]
        if dirn == 0:
            win.copy_(ring[sl])
        else:
            ring[sl] = win

    # -------------------------------------------------------------------- attention
    def _attention(self, q, gate, out, pos, row_slot, cta, nkv, scale, window, G, kind, pk, pks, pv, pvs, tbl,
                   glayer, ring, layer, k_scr, v_scr, kg, vg, idx, part_o, part_ml, row_cta, row_ws, coop2_from,
                   tmask=None, kvs=None):
        """kref.attention per sequence (consecutive CTAs with the same (z, w) are one call over their rows: kref's
        grouping, and the kernel's result doesn't depend on how rows split into CTAs). row_ws (perf round 2: the
        8-warp prefill kernel's row states) is overwritten with NaN, as the kernel overwrites it, so a caller that
        reads its scratch buffer afterwards fails the bit-equality tests."""
        assert q.dtype == BF and out.dtype == BF and cta.dim() == 2 and cta.shape[1] == 4
        nh, D = q.shape[1], q.shape[2]
        if row_ws is not None:
            n = q.shape[0] * nh * (D + 2)
            assert row_ws.dtype == torch.float32 and row_ws.is_contiguous() and part_o is None and kind in (0, 1), \
                'attention: row_ws is fp32 direct-mode scratch (global / sliding)'
            assert row_ws.numel() >= n, f'attention: row_ws {row_ws.numel()} < T nh (D + 2) = {n} floats'
            row_ws.view(-1)[:n].fill_(float('nan'))
        if kvs is not None:  # cold prefill (fp8 v2 scratch table): host (first row, keys) per sequence; same bits
            assert kvs.device.type == 'cpu' and kvs.dtype == torch.int32 and kvs.dim() == 2 and kvs.shape[1] == 2 \
                and 1 <= kvs.shape[0] <= 4 and kind in (0, 1) and row_ws is not None and part_o is None, \
                'attention: kvs is a CPU int32 [1..4, 2] table of direct-mode global / sliding rows'
            seqs = {int(z): int(pos[w - 1]) + 1 for _, _, z, w in self._seqs(cta)}
            assert {int(a): int(b) for a, b in kvs.tolist()} == seqs, f'attention: kvs {kvs.tolist()} != {seqs}'
        if kind == 2:  # ViT: gathered sets
            ix = idx.long()
            for x0, x1, z, w in self._seqs(cta):
                sel = ix[z:w]
                o = kref.attention(q[ix[x0:x1]], None, kg[sel], vg[sel], torch.arange(w - z), causal=False,
                                   scale=scale)
                out.view(-1, nh, D)[ix[x0:x1]] = o
            return
        if kind == 3:
            return self._attention_drafter(q, out, pos, row_slot, cta, scale, window, ring, layer, k_scr, v_scr,
                                           part_o)
        assert kind in (0, 1) and pos is not None and row_slot is not None
        p = pos.long()
        if part_o is not None:
            assert part_ml is not None and row_cta is not None and part_o.shape[0] == q.shape[0]
        if tmask is not None:
            assert part_o is not None and kind in (0, 1) and len(tmask) == q.shape[0] == cta.shape[0] and \
                k_scr is None, 'attention: tmask needs decode rows with one CTA each'
            assert tmask.dtype == torch.int64, 'attention: tmask int64 (spec r8: 64-row trees)'
            tm = [int(v) & ((1 << 64) - 1) for v in tmask.tolist()]
        for x0, x1, z, w in self._seqs(cta, row_slot):
            if tmask is not None and any(tm[x0:x1]):  # tree rows: one kref call per row
                for r in range(x0, x1):
                    self._attn_rows(q, gate, out, p, row_slot, r, r + 1, z, window, G, kind, pk, pks, pv, pvs, tbl,
                                    glayer, ring, layer, None, None, part_o, row_ws, scale, int(tm[r]))
                continue
            self._attn_rows(q, gate, out, p, row_slot, x0, x1, z, window, G, kind, pk, pks, pv, pvs, tbl, glayer,
                            ring, layer, k_scr, v_scr, part_o, row_ws, scale, 0,
                            kvs is not None and _slide8_fits(kvs, q.shape[0], window, nkv))

    def _attn_rows(self, q, gate, out, p, row_slot, x0, x1, z, window, G, kind, pk, pks, pv, pvs, tbl, glayer, ring,
                   layer, k_scr, v_scr, part_o, row_ws, scale, tm, kvs=False):
        """Rows [x0, x1) of one sequence; tm != 0: one tree row whose keys from its anchor on are read at
        index.h tree_key's positions (the logical key positions, hence kref's splits / masks, are unchanged)."""
        J = part_o.shape[2] if part_o is not None else 0
        qp = p[x0:x1]
        first = max(0, int(p[x0]) - (window - 1)) if window > 0 else 0
        last = int(qp.max())
        if part_o is not None:  # decode: the workspace must hold every key group of the CTA's range
            grp = kref.SPLIT * G
            need = last // grp - first // grp + 1
            assert need <= J, f'attention decode: {need} key groups > J = {J} (workspace too small)'
        kpos = torch.arange(first, last + 1)
        spos = kpos.clone()  # storage positions
        if tm:
            bits = [i for i in range(64) if (tm >> i) & 1]
            anchor = int(p[x0]) - (len(bits) - 1)
            own = kpos >= anchor
            spos[own] = anchor + torch.tensor(bits)[kpos[own] - anchor]
        rs = int(row_slot[x0])
        if kind == 0:
            pg = kref_page()  # (decode attn r7: a 5-d pool is layer-major [pages, G, PAGE, NKV, b])
            # sparse r3: row slot < 0 = kv head h's table in row ~rs + h (index.h tbl_row); slots [n, nkv]
            trows = [rs] * pk.shape[-2] if rs >= 0 else [~rs + h for h in range(pk.shape[-2])]
            sl = torch.stack([tbl.long()[r, spos // pg] * pg + spos % pg for r in trows], 1)
            hh = torch.arange(len(trows))
            rows = {n: (t.view(U8)[sl // pg, glayer, sl % pg, hh] if t.dim() == 5 else t.view(U8)[sl, glayer, hh])
                    for t, n in ((pk, 'k'), (pks, 'ks'), (pv, 'v'), (pvs, 'vs'))}
            rows['ks'], rows['vs'] = rows['ks'].view(F8), rows['vs'].view(F8)
            k, v = kref.kv_page_read(rows)
            k, v = k.to(BF), v.to(BF)
            win = None
        else:
            kv = ring[rs, spos % ring.shape[1], layer]
            k, v = kv[:, 0].clone(), kv[:, 1].clone()
            if k_scr is not None:
                ps0 = int(p[z])
                own = kpos >= ps0
                k[own] = k_scr[z + (kpos[own] - ps0)]
                v[own] = v_scr[z + (kpos[own] - ps0)]
            win = window
        f8 = kref.attn_fp8_mode() if kind == 0 and row_ws is not None else 0  # (ops_attn.cu: the 8-warp kernel)
        if kind == 1 and row_ws is not None and kvs and G == 1 and window > 0 and kref.attn_slide8():  # (run_slide8)
            o = kref.attn_prefill_fp8(q[x0:x1], qp, k, v, kpos, gate=gate[x0:x1] if gate is not None else None,
                                      scale=scale, G=1, fast=True, window=window)
        elif f8:
            o = kref.attn_prefill_fp8(q[x0:x1], qp, k, v, kpos, gate=gate[x0:x1] if gate is not None else None,
                                      scale=scale, G=G, qk8=f8 == 1, fast=kref.attn_fp8_fast(),
                                      i8=kref.attn_fp8_i8(), fast_pv=kref.attn_fp8_fast_pv(),
                                      poly=kref.attn_fp8_poly(), cr=kref.attn_fp8_cr())
        else:
            o = kref.attention(q[x0:x1], qp, k, v, kpos, window=win,
                               gate=gate[x0:x1] if gate is not None else None, scale=scale)
        out[x0:x1] = o.reshape(x1 - x0, -1)

    def _attention_drafter(self, q, out, pos, row_slot, cta, scale, window, ring, layer, k_scr, v_scr, part_o):
        """kind 3 (attn.cuh block mode) per CTA (x, y, z, w): keys [first_key(pos[x]), pos[w - 1]], the block's own
        (positions >= pos[z]) from the scratch rows z.., older ones from ring row_slot[x]; a key is visible to row r if
        visible(pos[r], key, window) or key >= pos[z]. Rows are independent: the rows of [z, w) are one kref call."""
        assert ring is not None and ring.dim() == 6 and k_scr is not None and pos is not None
        p = pos.long()
        for x0, x1, z, w in cta.tolist():
            first, last, ps0 = max(0, int(p[x0]) - (window - 1)), int(p[w - 1]), int(p[z])
            if part_o is not None:
                assert last // kref.SPLIT - first // kref.SPLIT + 1 <= part_o.shape[2], 'attention decode: J'
            kpos = torch.arange(first, last + 1)
            own = kpos >= ps0
            k = ring[int(row_slot[x0]), kpos % ring.shape[1], layer, 0].clone()
            v = ring[int(row_slot[x0]), kpos % ring.shape[1], layer, 1].clone()
            k[own], v[own] = k_scr[z + (kpos[own] - ps0)], v_scr[z + (kpos[own] - ps0)]
            a, b = max(x0, z), min(x1, w)
            for r0, r1 in ((x0, min(x1, a)), (a, b), (max(x0, b), x1)):
                if r1 > r0:
                    o = kref.attention(q[r0:r1], p[r0:r1], k, v, kpos, window=window, scale=scale, block=ps0)
                    out[r0:r1] = o.reshape(r1 - r0, -1)

    # -------------------------------------------------------------------- sparse global attention (sparse.cuh)
    def _kv_summary(self, pk, pks, ids, km):
        """kref.sparse_summary of slots [0, valid) of each listed page (page 0 / 0 slots: skipped), every layer."""
        assert ids.dtype == torch.int32 and ids.dim() == 2 and ids.shape[1] == 2 and km.dtype == BF and km.dim() == 5
        for page, nv in ids.tolist():
            if page <= 0 or nv <= 0:
                continue
            if pk.dim() == 5:  # layer-major [pages, G, 256, nkv, b]
                c, sc = pk.view(U8)[page, :, :nv], pks.view(U8)[page, :, :nv]
            else:  # token-major [slots, G, nkv, b]
                c, sc = pk.view(U8)[page * 256:page * 256 + nv].transpose(0, 1), \
                    pks.view(U8)[page * 256:page * 256 + nv].transpose(0, 1)
            k = kref.nvfp4_dequant(c, sc.view(F8))  # [G, nv, nkv, hd]
            km[page] = (torch.stack([k.amin(1), k.amax(1)], 2) + 0.0).to(BF)

    def _sparse_select(self, q, desc, tbl, km, glayer, qv, hmax, sc, inrow):
        """Per unit of the descriptor block (sparse.py SD_*; rows 0: skipped): kref.sparse_pool -> sparse_scores
        over the candidates' summaries of this layer -> sparse_pick -> the virtual table row (sparse.vtable)."""
        import sparse
        assert desc.dtype == torch.int32 and desc.dim() == 2 and desc.shape[1] == sparse.SD and tbl.dtype == torch.int32
        nu = desc.shape[0] - 1
        tiles = 0
        for u in range(nu):
            r0, n, trow, ns, nc, k, rs, re, out, soff, t0, slot, sub, score, heads = desc[u].tolist()
            assert t0 == tiles, f'sparse_select: unit {u} first tile {t0} != {tiles} (nondecreasing, skipped rows too)'
            if n <= 0:
                continue
            assert 0 < k <= nc <= 8192 and score in (0, 1) and -(-n // max(sub, 1)) <= sparse.SUBMAX and \
                (not inrow or n == 1), f'sparse_select: unit {u} {desc[u].tolist()}'
            tiles += -(-nc // sparse.PT)
            pages = tbl[trow].long()
            ub = kref.sparse_scores(kref.sparse_pool(q[r0:r0 + n], max(sub, 1)), km[pages[ns:ns + nc], glayer].float(),
                                    score)
            pl = sparse.Plan(ns, nc, k, rs, re, 0)
            for h, ix in enumerate(kref.sparse_pick(ub, k, 2) if heads else [kref.sparse_pick(ub, k)]):
                v = sparse.vtable(pages.tolist(), pl, ix.tolist())  # (per kv head: rows out, out + 1)
                tbl[out + h, :len(v)] = torch.tensor(v, dtype=torch.int32)
        assert int(desc[nu, 0]) == tiles, f'sparse_select: tile count {int(desc[nu, 0])} != {tiles}'

    @staticmethod
    def _seqs(cta, row_slot=None):
        """Consecutive CTAs of one sequence (same (z, w)) as one row range; with row_slot, also the same table / ring
        row (a CTA reads row_slot[its first row] for all its rows: sparse global attention's per-unit virtual tables)."""
        out, rs = [], None if row_slot is None else row_slot.tolist()
        for x0, x1, z, w in cta.tolist():
            if out and out[-1][2:4] == [z, w] and out[-1][1] == x0 and (rs is None or rs[out[-1][0]] == rs[x0]):
                out[-1][1] = x1
            else:
                out.append([x0, x1, z, w])
        return [o for o in out if o[1] > o[0]]

    # -------------------------------------------------------------------- sampler
    def _sample(self, logits, temp, top_p, top_k, min_p, rep, freq, pres, seed, step, bias, counts, seen, bits, ban,
                lp_k, token, thr, lp_tok, lp_ids, lp_val, ws=None, mode=0):
        V = logits.shape[1]
        if ws is not None:  # (spec r6: the multi-CTA passes, same token / thr / logprobs; mode = rows' needs)
            assert ws.numel() * ws.element_size() >= logits.shape[0] * 13000, 'sample: ws too small'
            t, tp, tk = temp.float(), top_p.float(), top_k.long()
            need = (int((t > 0).any()) | 2 * int(((t > 0) & (((tk > 0) & (tk < V)) | (tp < 1))).any())
                    | 4 * int(((t > 0) & (tp < 1)).any()))
            assert mode & need == need, f'sample: mode {mode} lacks {need}'  # (the host's flags cover every row)
        for r in range(logits.shape[0]):
            def ptr(t, n, dt):
                return None if t is None or int(t[r]) == 0 else self._deref(int(t[r]), n, dt)
            b, c, s = ptr(bias, V, torch.float32), ptr(counts, V, torch.int32), ptr(seen, V, U8)
            bt = ptr(bits, (V + 31) // 32, torch.int32)
            bn = tuple(int(i) for i in ban[r].tolist() if i >= 0) if ban is not None else ()
            tp, tk, mp = float(temp[r]), int(top_k[r]), float(min_p[r])
            xp = kref.process_logits(logits[r], b, c, s.bool() if s is not None else None, float(rep[r]),
                                     float(freq[r]), float(pres[r]), bn, bt)
            th = kref.sample_threshold(xp, tp, float(top_p[r]), tk, mp) if tp > 0 else kref.f32(float('-inf'))
            t = kref.sample_pick(xp, tp, th, int(seed[r]), int(step[r]))
            logits[r] = xp
            token[r] = t
            if thr is not None:
                thr[r] = th
            if lp_k is not None and int(lp_k[r]) >= 0:
                lt, top = kref.logprobs(xp, t, min(int(lp_k[r]), LP_MAX))
                lp_tok[r] = lt
                for j, (i, val) in enumerate(top):
                    lp_ids[r, j], lp_val[r, j] = i, val

    # -------------------------------------------------------------------- ViT (#10)
    def _dequant_mxfp8(self, w, e8, out):
        out.copy_(kref.mxfp8_dequant(w.view(F8), e8).to(BF))

    def _dequant_nvfp4(self, c, s, out):
        out.copy_(kref.nvfp4_dequant(c, s.view(F8)).to(BF).view(out.shape))

    def _vit_gemm(self, a, b, bias, ws2, epi, out, out_bf):
        y = kref.vit_linear(a, b, bias if bias is not None else torch.zeros(b.shape[0]), ws2 if ws2 != 1.0 else None)
        if epi in (VE_F32, VE_F32_DEC):  # (DEC: another accumulation order, same contract)
            out.copy_(y)
        elif epi == VE_RESID:
            out.add_(y)
        else:
            out_bf.copy_(kref.gelu(y).to(BF))

    def _patch_embed(self, px, w, table, idx, wt, hw, out):
        n = px.shape[0]
        rows = torch.arange(n) % hw
        out.copy_(kref.patch_embed(px, w, table, idx.long()[rows], wt[rows]))

    def _layer_norm(self, x, w, b, eps, out, out_bf):
        y = kref.layer_norm(x, w, b, eps)
        (out_bf if out_bf is not None else out).copy_(y)

    def _vit_qkv_post(self, qkv, cos_t, sin_t, hw, q, k, v):
        n = q.shape[0]
        t = qkv.view(n, 3, q.shape[1], q.shape[2])
        rows = torch.arange(n) % hw
        q.copy_(kref.rope(t[:, 0], cos_t[rows], sin_t[rows]).to(BF))
        k.copy_(kref.rope(t[:, 1], cos_t[rows], sin_t[rows]).to(BF))
        v.copy_(t[:, 2].to(BF))

    def _video_pool(self, x, t, h, w, out):
        out.copy_(kref.video_pool(x, t, h, w))

    def _pixel_shuffle(self, x, t, h, w, out):
        hw = h * w
        out.copy_(torch.cat([kref.pixel_shuffle(x[j * hw:(j + 1) * hw], h, w) for j in range(t)]).to(BF))

    # -------------------------------------------------------------------- #11 drafter
    def _drafter_conv(self, y, delta, base, out, out_bf=None):
        assert out is not None or out_bf is not None, 'drafter_conv: out and / or out_bf'
        assert y.is_contiguous() and y.dtype == delta.dtype == base.dtype == torch.float32
        r = kref.drafter_conv(y, delta, base)
        if out is not None:
            assert out.is_contiguous() and out.dtype == torch.float32
            out.copy_(r)
        if out_bf is not None:  # (drafter r2: the conv's bf16 copy, the next GEMM's input)
            assert out_bf.is_contiguous() and out_bf.dtype == BF
            out_bf.copy_(r.to(BF))

    def _head_norm_rope(self, x, w, eps, inv, pos, out, out_f, ring, layer, kv, row_slot):
        """kref.drafter_qk (w, inv given; either may be absent: then that step is skipped) -> bf16 out / fp32 out_f /
        ring rows (slot pos % R of ring row_slot[row], index kv)."""
        assert x.dtype == torch.float32
        e = x
        if w is not None:
            e = (e * kref.rms_rsqrt(e, eps)[..., None]) * w
        if inv is not None:
            a = pos.long().float()[:, None] * inv
            a = torch.cat([a, a], -1)
            e = kref.rope(e, a.cos(), a.sin())
        if out is not None:
            out.copy_(e.to(BF))
        if out_f is not None:
            out_f.view(e.shape).copy_(e)
        if ring is not None:
            assert ring.dim() == 6 and row_slot is not None
            ring[row_slot.long(), pos.long() % ring.shape[1], layer, kv] = e.to(BF)

    def _drafter_embed(self, ids, codes, scales, ws2, x):
        i = ids.long()
        x.copy_(kref.drafter_embed(codes[i], scales.view(F8)[i], ws2))

    def _swiglu_bf16(self, gu, m):
        assert gu.dtype == torch.float32 and m.dtype == BF
        m.view(gu.shape[0], -1).copy_(kref.drafter_swiglu(gu, gu.shape[1] // 2))

    def _topk_rows(self, logits, k, vals, ids, scratch=None):
        assert ids.dtype == torch.int64
        if scratch is not None:  # (drafter r2: the two-stage kernels' workspace, >= B C 2 k u32, C <= 64 chunks)
            assert scratch.numel() * scratch.element_size() >= logits.shape[0] * min(64, max(1, logits.shape[1] // 1024)) \
                * 2 * k * 4, 'topk_rows: scratch too small'
        v, i = kref.selector_top(logits, k)
        vals.view(v.shape).copy_(v)
        ids.view(i.shape).copy_(i)

    def _codebook_scores(self, u, g, pred_cb, succ_cb, pred_ids, cand_ids, S, x0=None):
        B, R = u.shape[0], g.shape[1]
        assert pred_cb.dtype == succ_cb.dtype == BF and pred_ids.dtype == cand_ids.dtype == torch.int64
        if x0 is not None:  # (drafter r2: predecessors from x0 / the previous row's candidates; pred_ids not read)
            assert x0.dtype == torch.int64 and B % 15 == 0 and x0.numel() >= B // 15
            cv = cand_ids.view(B // 15, 15, 16)
            pred_ids = torch.cat([x0[:B // 15].view(-1, 1, 1).expand(-1, 1, 16), cv[:, :-1]], 1).reshape(-1)
        S.view(B, 16, 16).copy_(kref.codebook_scores(u.view(B, 16), g, pred_cb[pred_ids.view(-1)].view(B, 16, R),
                                                     succ_cb[cand_ids.view(-1)].view(B, 16, R)))

    def _drafter_walk(self, S, cand, seed, step, temp, ids, conf, Z):
        A = ids.shape[0]
        assert S.dtype == temp.dtype == conf.dtype == torch.float32 and ids.shape == (A, 15) and \
            cand.dtype == seed.dtype == step.dtype == ids.dtype == torch.int64
        kref.drafter_walk(S.view(A, 15, 16, 16), cand.view(A, 15, 16), seed, step, temp,
                          torch.arange(15, device=S.device), ids, conf.view(A, 15),
                          None if Z is None else Z.view(A, 15, 16, 16))

    def _drafter_resnorm(self, x, res, gain, eps, first, h, hf):
        assert x.dtype == res.dtype == gain.dtype == torch.float32 and h.dtype == BF
        r, hh = kref.drafter_residual_norm(x, None if first else res, gain, eps)
        res.copy_(r)
        h.copy_(hh)
        if hf is not None:
            hf.copy_(hh.float())

    def _drafter_qkv_post(self, qkv, qn, kn, eps, inv, pos, nq, nkv, qa, ka, va):
        """head_norm_rope x 3 (q_norm + RoPE, k_norm + RoPE, plain cast) into the attention's 17-row groups."""
        n = qkv.shape[0]
        assert n % 16 == 0 and qkv.dtype == torch.float32 and pos.dtype == torch.int32
        dst = torch.arange(n) + torch.arange(n) // 16 + 1
        x = qkv.view(n, nq + 2 * nkv, 128)
        for lo, hi, w, rot, out in ((0, nq, qn, True, qa), (nq, nq + nkv, kn, True, ka), (nq + nkv, nq + 2 * nkv, None,
                                                                                         False, va)):
            o = torch.empty(n, hi - lo, 128, dtype=BF)
            self._head_norm_rope(x[:, lo:hi], w, eps, inv if rot else None, pos[:n], o, None, None, 0, 0, None)
            out.view(-1, hi - lo, 128)[dst] = o

    # -------------------------------------------------------------------- pseudo-ops: device copy / add in a graph
    def copy_(self, dst, src):
        if self._rec is not None:
            self._rec.append(('copy_raw', (dst, src)))
        else:
            dst.copy_(src)

    def _copy_raw(self, dst, src):
        dst.copy_(src)

    def add_(self, dst, src):
        if self._rec is not None:
            self._rec.append(('add_raw', (dst, src)))
        else:
            dst.add_(src)

    def _add_raw(self, dst, src):
        dst.add_(src)


def _slide8_fits(kvs, T, window, nkv):
    """ops_attn.cu run_slide8's size test: one piece per sequence (whole 512-key splits from first_key(pos0) down to
    a split boundary, to its last key) within MG_KV8_MB, else the bf16 PF kernel runs."""
    if window <= 0:
        return False
    t, P = kvs.tolist(), 0
    for j, (r0, keys) in enumerate(t):
        rows = (t[j + 1][0] if j + 1 < len(t) else T) - r0
        s0 = max(0, keys - rows - (window - 1)) // kref.SPLIT * kref.SPLIT
        P = max(P, -(-(keys - s0) // kref.SPLIT) * kref.SPLIT)
    return P * len(t) * nkv * 256 <= max(int(os.environ.get('MG_KV8_MB', '64') or 64), 0) << 20


def kref_page():
    return 256


from tests import kemu_mega  # noqa: E402  (the decode megakernel's ops)
kemu_mega.install(Emu)
from tests import kemu_scale4  # noqa: E402  (scale4's ops)
kemu_scale4.install(Emu)
