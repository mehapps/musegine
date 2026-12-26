"""The engine: engine_api.Engine over model.py, the kvpool prefix cache and the device sampler (ARCHITECTURE §5, §6).

Runs on the torch path (CPU; model.py is built from tests/kref.py), end to end behind server.py: text, image and video
prompts, chunked prefill that ends on snapshot positions, decode / verify rows riding along in the same step, GPU
parks at prompt end (with logits) and at the end of a kept generation, SSD window snapshots inside long kept prompts,
restores from either (a disk state at the prompt end has no logits: position S - 1 is re-run), preemption by park, and
the kref sampler (seeded Gumbel noise: reproducible per request, independent of batching).

Phase 3, speculative decoding (§8): every speculating request (`spec` on, MG_SPEC != 0) has a spec.Spec policy (copy
hybrid over prompt + prediction + output, width gate) and, with the DFlash-2 drafter loaded (`<model>-assistant` or
MG_DRAFTER), a drafter ring (dflash2.RingDrafter: per-layer K/V of its context, extended from the target's taps of
every row whose K/V stays, prompt rows included). A step drafts for all of them in one drafter round, verifies anchor
+ drafts as one row group per request inside the same mixed forward, then samples the rows in order with the
request's own sampler state (penalties, grammar mask, min_tokens, logprobs, the noise of that output step) and keeps
drafts while the sample equals the draft. So every emitted token is exactly the token plain decoding emits, greedy or
seeded (§10.5 "spec on == off"), and grammar / host-side constraints need no rollback. Rejected rows' K/V are simply
overwritten later (no recurrent state; the ring margin R - 2048 = 64 covers 64 verify rows: W + 2047 <= R). Window snapshots of
parks and end-of-generation states carry the drafter window ('dwin'); mid-prompt SSD snapshots don't (§5), and a
restore without one restarts the drafter's context there (drafts only get worse, output is unchanged).

Phase 3, OOM recovery (lesson 4): a CUDA OOM in a step pushes every parked state out and empties the allocator; the
prefill chunk (which rewrote ring rows it reads) restarts from its best restore point once, then fails with
OutOfMemory alone; the decode / verify rows (which write only their own positions) are re-run once, then
OutOfMemory fails the step. An OOM in a drafter round makes that step plain; in a park, the park is skipped.

Phase 4, CUDA-graph readiness (§3.1): the sliding and drafter rings are rows of per-slot buffers allocated once, and
a decode step's per-step values (ids, positions, row counts, ring slots, page tables, sampler settings, the logits it
samples from) go through DecodeBuf: fixed host-staging / device buffers written in place, no torch allocation in the
step's preparation. The torch path reads the decode rows from those buffers; the CUDA path will replay one graph per
bucket over them (window B).

CUDA wiring (ARCHITECTURE §6 "cuda wiring"): device 'cuda' (MG_DEVICE; 'auto' = cuda when musegine_ext and an
sm_120 GPU are there) runs model.Cuda: startup checks (extension, sm_120, VRAM for weights + pool), the pool sized
from free VRAM, pinned exact-size host I/O for kvpool (CudaHostIO), one CUDA graph per decode bucket captured at
startup, and device sampling of the decode / verify rows (#9) with grammar masks computed up front for the draft
path (host sampling per row where that isn't possible: penalties, > 6 stop ids, > 20 logprobs, a grammar state
change inside the drafts). cuda drafter (§8): the DFlash-2 drafter runs on the device too (dflash2.CudaDrafter):
device drafter rings, the target forward writes every row's taps into a device buffer, the round, its draft
selection and the context extend are graphed per bucket.

    eng = Engine()   # env: MG_MODEL, MG_EDIT, MG_DRAFTER, MG_SPEC, MG_CACHE_DIR, MG_POOL_TOKENS, MG_SLOTS, MG_THREADS,
                     #      MG_CHUNK, MG_MIX_CHUNK, MG_DEVICE, MG_GRAPHS, MG_VRAM_MARGIN_GB, MG_GEMM_CC, MG_PDL
"""
import ctypes
import os
import tempfile
import threading
import time
import warnings
import weakref
from types import SimpleNamespace

import numpy as np
import torch

import dflash2
import engine_api as ea
import grammar
import kvpool
import media
import ref
import spec
from chat.tok import EOS, EOT, Tok
import model
from model import BF, R, Model, Rows, Seq
from tests import kref

MODEL_DIR = os.environ.get('MG_MODEL', os.path.expanduser('~/llm/models/Muse-Glimmer-1.5-30B-NVFP4'))
SPEC = os.environ.get('MG_SPEC', '1') != '0'
DEVICE = os.environ.get('MG_DEVICE', 'auto')
CHUNK = int(os.environ.get('MG_CHUNK', 2040))  # window P3: prefill attention 1.29-1.31x vs 2048 (3 full waves on 170 SMs)
MIX_CHUNK = int(os.environ.get('MG_MIX_CHUNK', 680))  # rows while decodes ride along: 1 attention wave (sched.MIX_MS)
POOL_DEFAULT = 1 << 21                                  # 2M tokens (§4) when MG_POOL_TOKENS is unset on the GPU
VRAM_MARGIN = float(os.environ.get('MG_VRAM_MARGIN_GB', 2.0)) * 2 ** 30   # left free after the pool (§4 headroom:
#                                                         parks, allocator slack; qwengine runs with >= 2 GiB free)
PARK_FREE = float(os.environ.get('MG_PARK_FREE_GB', 1.5)) * 2 ** 30   # GPU parks are capped at the VRAM free after
#                                                         startup minus this (perf round 1: LRU parks out past it)
GRAPH_RESERVE = 256 << 20                               # CUDA graph objects + context growth after startup (§4)
MIN_POOL = 1 << 16                                      # fewer pool tokens than this = misconfigured, fail fast
NBAN = 8                                                # device-sampled ban list width: EOS, EOT + 6 stop ids
LP_MAX = 20


# ------------------------------------------------------------------------------------------------ device / startup
def resolve_device(dev):
    if dev != 'auto':
        return dev
    try:
        import musegine_ext as me
        return 'cuda' if me.available() and torch.cuda.get_device_capability() == (12, 0) else 'cpu'
    except Exception:
        return 'cpu'


def check_device(load_error, available, capability):
    """Fail fast (startup check 5) with what to fix: the extension, the GPU, the architecture."""
    if load_error is not None:
        raise RuntimeError(f'musegine CUDA extension did not load: {load_error} (build it: python setup.py build_ext '
                           f'--inplace)')
    if not available:
        raise RuntimeError('no CUDA device visible (CUDA_VISIBLE_DEVICES, driver); MG_DEVICE=cpu runs the torch path')
    if tuple(capability) != (12, 0):
        raise RuntimeError(f'GPU is sm_{capability[0]}{capability[1]}; musegine_ext is built for sm_120a only '
                           f'(RTX 5090)')


def weight_bytes(m, drafter=None):
    """Bytes the CUDA path places on the GPU (§7, from the safetensors headers): text layers, embed_tokens, lm_head,
    norms, vision tower + adapter + projection, + the DFlash-2 drafter's file (directory `drafter`)."""
    n = 0
    locs = list(m.w.loc.values())
    if drafter:
        from model import Weights
        locs += list(Weights(drafter).loc.values())
    for _, _, meta in locs:
        a, b = meta['data_offsets']
        n += b - a
    return n


def size_pool(free, reserve, want=None, margin=VRAM_MARGIN, minimum=MIN_POOL):
    """Pool tokens (multiple of a page) from free VRAM after the weights (§4): want (MG_POOL_TOKENS, default 2M) capped
    by (free - reserve - margin) / 3,744 B; RuntimeError if fewer than `minimum` fit."""
    fit = int(max(0, free - reserve - margin) // kvpool.KV_BYTES) // kvpool.PAGE * kvpool.PAGE
    n = min(want or POOL_DEFAULT, fit)
    if n < minimum:
        raise RuntimeError(f'not enough VRAM for the KV pool: {free / 2**30:.2f} GiB free after the weights, '
                           f'{reserve / 2**30:.2f} GiB of workspaces / rings / buffers, {margin / 2**30:.2f} GiB margin '
                           f'-> {fit} tokens (< {minimum}); lower MG_SLOTS / MG_VRAM_MARGIN_GB or free the GPU')
    return n


# ------------------------------------------------------------------------------------------------ pinned host I/O
_CUDART = None


def _cudart():
    """libcudart through ctypes (cudaHostAlloc / cudaFreeHost: torch's pinned allocator rounds to powers of two)."""
    global _CUDART
    if _CUDART is None:
        _CUDART = False
        for name in ('libcudart.so.13', 'libcudart.so', 'libcudart.so.12'):
            try:
                lib = ctypes.CDLL(name)
            except OSError:
                continue
            lib.cudaHostAlloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t, ctypes.c_uint]
            lib.cudaHostAlloc.restype = ctypes.c_int
            lib.cudaFreeHost.argtypes = [ctypes.c_void_p]
            lib.cudaFreeHost.restype = ctypes.c_int
            _CUDART = lib
            break
    return _CUDART or None


class CudaHostIO(kvpool.HostIO):
    """kvpool's host <-> device copies on the GPU (lesson 7): exact-size page-locked buffers (cudaHostAlloc, freed by
    cudaFreeHost when the last view of the buffer dies: weakref.finalize on the ctypes array the storage holds), D2H /
    H2D on a side stream ordered after / before the compute stream, ready(block) = event query / synchronize, and a
    to_device source kept alive until its copy has landed. Called on the engine thread only; the disk writer / reader
    threads never touch CUDA: a buffer whose last reference dies on another thread has its cudaFreeHost deferred to
    the engine thread's next call (poll). alloc / free / stream are injectable (CPU tests)."""

    def __init__(self, dev='cuda', alloc=None, free=None, stream=None, event=None):
        self.dev = torch.device(dev)
        self._alloc, self._free = alloc, free
        self.stream = stream if stream is not None else torch.cuda.Stream(self.dev)
        self._event = event or (lambda: torch.cuda.Event())
        self.owner = threading.get_ident()
        self.deferred, self.lock = [], threading.Lock()
        self.inflight = []                          # (event, source) of to_device copies not known to have landed
        if alloc is None:
            lib = _cudart()
            if lib is None:
                raise RuntimeError('libcudart not found (needed for exact-size pinned buffers)')

            def _a(nb):
                p = ctypes.c_void_p()
                if lib.cudaHostAlloc(ctypes.byref(p), ctypes.c_size_t(nb), ctypes.c_uint(0)) != 0 or not p.value:
                    raise RuntimeError(f'cudaHostAlloc of {nb} bytes failed')
                return int(p.value)
            self._alloc, self._free = _a, lambda p: lib.cudaFreeHost(ctypes.c_void_p(p))

    def _release(self, ptr):
        if threading.get_ident() == self.owner:
            self._free(ptr)
        else:
            with self.lock:
                self.deferred.append(ptr)

    def poll(self):
        """Engine thread: deferred frees, landed to_device sources dropped."""
        with self.lock:
            ptrs, self.deferred = self.deferred, []
        for p in ptrs:
            self._free(p)
        self.inflight = [(e, s) for e, s in self.inflight if not e.query()]

    def empty(self, nbytes):
        self.poll()
        if nbytes <= 0:
            return torch.empty(0, dtype=torch.uint8)
        ptr = self._alloc(nbytes)
        try:
            arr = (ctypes.c_uint8 * nbytes).from_address(ptr)
            weakref.finalize(arr, self._release, ptr).atexit = False
            with warnings.catch_warnings():
                warnings.simplefilter('ignore', UserWarning)  # (frombuffer on a writable ctypes array)
                return torch.frombuffer(arr, dtype=torch.uint8)
        except Exception:
            self._free(ptr)
            raise

    def to_host(self, tensors):
        buf, out, o = self.empty(sum(kvpool._pad(kvpool._nb(v)) for v in tensors.values())), {}, 0
        cur = torch.cuda.current_stream(self.dev) if self.dev.type == 'cuda' else None
        if cur is not None:
            self.stream.wait_stream(cur)
        with torch.cuda.stream(self.stream) if cur is not None else _null():
            for k, v in tensors.items():
                out[k] = buf[o:o + kvpool._nb(v)].view(v.dtype).view(v.shape)
                out[k].copy_(v, non_blocking=True)
                if v.is_cuda:
                    v.record_stream(self.stream)  # (the allocator keeps v's memory until the copy is done)
                o += kvpool._pad(kvpool._nb(v))
            ev = self._event()
            ev.record(self.stream) if cur is not None else None

        def ready(block=False):
            if block:
                ev.synchronize()
                return True
            return ev.query()
        return out, ready

    def to_device(self, dst, src):
        cur = torch.cuda.current_stream(self.dev) if self.dev.type == 'cuda' else None
        if cur is None:
            return dst.copy_(src)
        self.stream.wait_stream(cur)                  # dst may still be read by earlier compute
        with torch.cuda.stream(self.stream):
            dst.copy_(src, non_blocking=True)
            dst.record_stream(self.stream)
            ev = self._event()
            ev.record(self.stream)
        cur.wait_stream(self.stream)                  # compute after this sees the bytes
        self.inflight.append((ev, src))


class _null:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class DecodeBuf:
    """Per-step values of the decode / verify rows in fixed buffers (phase 4; ARCHITECTURE §3.1): host staging (pinned
    on CUDA; filled through numpy views, so no torch allocation) and its device copy, both written in place every step.
    Row j of a bucket = the j-th decoding request: ints (pos0, rows, ring slot, output step, seed, top_k, ids[W]),
    floats (temperature, top_p, min_p), page table [pool pages], logits [W rows, V] the sampler reads. A bucket of B
    requests is the prefix [:B], so every bucket shares the same addresses."""
    W = spec.COPY_K + 1            # verify rows per request: anchor + up to 31 copied drafts (ring margin 64)
    WIDE = spec.TREE_MAX + 1       # spec r8: a lone request's 63-node tree (the B = 1, 64-row bucket: model.Cuda.wide)
    POS, ROWS, SLOT, STEP, SEED, TOPK, IDS = range(7)

    def __init__(self, slots, pages, V, dev, tbl=None, rows=None):
        """tbl: the page tables (CUDA path: int32 rows of model.Cuda's table); rows: logits rows (CUDA path: the
        bucket-padded decode block, >= slots W)."""
        pin = dev.type == 'cuda'
        self.hi = torch.zeros(slots, self.IDS + self.WIDE, dtype=torch.long, pin_memory=pin)
        self.hf = torch.zeros(slots, 3, pin_memory=pin)
        self.ni, self.nf = self.hi.numpy(), self.hf.numpy()
        self.di, self.df = torch.zeros_like(self.hi, device=dev), torch.zeros_like(self.hf, device=dev)
        self.tbl = torch.zeros(slots, pages, dtype=torch.long, device=dev) if tbl is None else tbl
        self.logits = torch.empty(rows or slots * self.W, V, device=dev)
        self.held = [None] * slots  # (kvpool Table, pages) each page-table row holds (Engine._prep)

    def tensors(self):
        return {'hi': self.hi, 'hf': self.hf, 'di': self.di, 'df': self.df, 'tbl': self.tbl, 'logits': self.logits}


class DevSampler:
    """Device sampling (#9) of the decode block (CUDA path): per-row parameters in fixed host-staging (pinned) and
    device buffers, one sampler launch over the bucket's B W rows of the decode logits, one readback. Row j of a
    request (anchor + drafts) is sampled with the state the rows before it assume: output step len(out) + j,
    min_tokens ban by that step, and the grammar mask after drafts d[:j], computed up front on a copy of the request's
    constraint (a forked xgrammar matcher; the request's own state is untouched). Requests the device can't sample
    exactly get None and are sampled on the host from their unprocessed rows: penalties (per-row counts), more than
    NBAN - 2 stop ids, more than LP_MAX logprobs, a constraint that can't be copied. Logit bias: a dense row per
    decode slot, rebuilt when the slot changes hands."""

    def __init__(self, eng, dev, rows):
        self.eng, self.dev, self.n = eng, dev, rows
        V = self.V = eng.m.d.vocab
        self.words = (V + 31) // 32
        pin = dev.type == 'cuda'

        def pair(*s, dt):
            h = torch.zeros(*s, dtype=dt, pin_memory=pin)
            return h, h.numpy(), torch.zeros(*s, dtype=dt, device=dev)
        self.hf, self.nf, self.df = pair(6, rows, dt=torch.float32)     # temp, top_p, min_p, rep, freq, pres
        self.hk, self.nk, self.dk = pair(2, rows, dt=torch.int32)       # top_k, logprobs k (-1: none)
        self.hl, self.nl, self.dl = pair(4, rows, dt=torch.int64)       # seed, step, bias ptr, bits ptr
        self.hb, self.nb, self.db = pair(rows, NBAN, dt=torch.int32)    # ban ids (-1: none)
        self.hm, self.nm, self.dm = pair(rows, self.words, dt=torch.int32)  # grammar bitmasks
        self.bias = torch.zeros(eng.slots, V, device=dev)
        self.owner = [None] * eng.slots
        self.tok, self.lpt = torch.zeros(rows, dtype=torch.int32, device=dev), torch.zeros(rows, device=dev)
        self.lpi = torch.zeros(rows, LP_MAX, dtype=torch.int32, device=dev)
        self.lpv = torch.zeros(rows, LP_MAX, device=dev)
        self.sws = torch.zeros(rows * 16384, dtype=torch.uint8, device=dev)  # (spec r6: the multi-CTA sampler's workspace)
        self.htok = torch.zeros(rows, dtype=torch.int32, pin_memory=pin)
        self.hlp = (torch.zeros(rows, pin_memory=pin), torch.zeros(rows, LP_MAX, dtype=torch.int32, pin_memory=pin),
                    torch.zeros(rows, LP_MAX, pin_memory=pin))
        self.ops = eng.m.cuda.ops
        if hasattr(self.ops, 'register'):  # (emulated ops resolve the pointer arrays through these)
            self.ops.register(self.bias)
            self.ops.register(self.dm)
        self.host = self.rows = 0  # (counters: requests sampled on the host / device rows)

    def masks(self, r, d):
        """Grammar bitmask per row of anchor + drafts d (None = unconstrained), or False (not computable): the state
        after each row's own path (tree spec: the tree's node states, spec.tree with grammar; linear: d[:j]), on forks
        of the request's constraint (grammar.Drafts; this round's from Engine._propose when it made one)."""
        c0 = r.cons
        if c0 is None:
            return [None] * (len(d) + 1)
        try:
            if not d:
                m = c0.mask()
                return [None if m is None else m.clone()]
            sp = r._sp
            g = sp.gram if sp is not None and sp.gram is not None else grammar.Drafts(c0)
            if sp is not None and sp.tree is not None:
                states = g.states
                assert len(states) == len(d) + 1
            else:
                states, st = [g.root], g.root
                for t in d:
                    st = g.child(st, t)
                    if st is None:
                        break  # row j can't sample d[j]: the rows after it are never used
                    states.append(st)
            out = [g.mask(st) for st in states]
            return out + [out[-1]] * (len(d) + 1 - len(out))
        except Exception:
            return False

    def run(self, rows):
        """-> per row group [(token, logprob info or None)] for its anchor + drafts, None where the host samples."""
        c = self.eng.m.cuda
        B, W, _ = c.last
        if not B:
            return None
        n = B * W
        nf, nk, nl, nb = self.nf, self.nk, self.nl, self.nb
        nf[0, :n], nf[1, :n], nf[2:, :n] = 0.0, 1.0, 0.0
        nf[3, :n] = 1.0
        nk[0, :n], nk[1, :n] = 0, -1
        nl[:, :n] = 0
        nb[:n] = -1
        plan, any_m, any_lp = [], False, False
        for gi, (r, d, ids, g) in enumerate(rows):
            if not getattr(g, 'buffered', False):
                continue
            sp = r.sp
            ban = (EOS, EOT) + tuple(sorted(r.stop_ids))
            lp = sp.logprobs
            if sp.repetition != 1.0 or sp.frequency or sp.presence or len(ban) > NBAN or (lp or 0) > LP_MAX:
                self.host += 1
                continue
            ms = self.masks(r, d)
            if ms is False:
                self.host += 1
                continue
            bp = 0
            if sp.bias:
                if self.owner[r.slot] is not r:
                    row = torch.zeros(self.V)
                    for k, v in sp.bias.items():
                        row[int(k)] = float(v)
                    self.bias[r.slot].copy_(row)
                    self.owner[r.slot] = r
                bp = self.bias[r.slot].data_ptr()
            k = len(d) + 1
            base = g.brow * W + len(ids) - k
            rs = slice(base, base + k)  # (host + tools spec: one slice write per field, not per row)
            step = len(r.out) + (np.asarray(g.tree[0]) if g.tree is not None else np.arange(k))  # tree: out + depth
            nf[0, rs], nf[1, rs], nf[2, rs] = sp.temperature, sp.top_p, sp.min_p
            nk[0, rs], nk[1, rs] = sp.top_k, -1 if lp is None else lp
            nl[0, rs], nl[1, rs], nl[2, rs] = sp.seed & ((1 << 63) - 1), step, bp
            if len(r.out) < sp.min_tokens:
                nb[base + np.flatnonzero(step < sp.min_tokens), :len(ban)] = ban
            for j, m in enumerate(ms):
                if m is not None:
                    i = base + j
                    self.nm[i] = m.numpy()
                    nl[3, i] = self.dm.data_ptr() + i * self.words * 4
                    any_m = True
            any_lp |= lp is not None
            plan.append((gi, base, len(d) + 1, lp))
        if not plan:
            return None
        nb_ = (torch.cuda.current_stream(self.dev) if self.dev.type == 'cuda' else None)
        for h, dv in ((self.hf, self.df), (self.hk, self.dk), (self.hl, self.dl), (self.hb, self.db)):
            dv.copy_(h, non_blocking=True)
        if any_m:
            self.dm[:n].copy_(self.hm[:n], non_blocking=True)
        L = c.logits_buf[:n]
        df, dk, dl = self.df, self.dk, self.dl
        # spec r6: the multi-CTA sampler (same tokens / logprobs); mode = what this step's rows need
        t, tp, tk = nf[0, :n], nf[1, :n], nk[0, :n]
        hot = t > 0
        mode = (int(hot.any()) | 2 * int((hot & (((tk > 0) & (tk < self.V)) | (tp < 1))).any())
                | 4 * int((hot & (tp < 1)).any()))
        c.mark('s0')
        self.ops.sample(L, df[0, :n], df[1, :n], dk[0, :n], df[2, :n], df[3, :n], df[4, :n], df[5, :n], dl[0, :n],
                        dl[1, :n], dl[2, :n], None, None, dl[3, :n], self.db[:n], dk[1, :n] if any_lp else None,
                        self.tok[:n], None, self.lpt[:n], self.lpi[:n], self.lpv[:n], self.sws, mode)
        c.mark('s1')
        self.htok[:n].copy_(self.tok[:n], non_blocking=True)
        if any_lp:
            for h, dv in zip(self.hlp, (self.lpt, self.lpi, self.lpv)):
                h[:n].copy_(dv[:n], non_blocking=True)
        self.eng._mark('stage')
        if nb_ is not None:
            nb_.synchronize()
        self.eng._mark('wait')
        tok = self.htok.numpy()
        out = [None] * len(rows)
        for gi, base, k, lp in plan:
            if lp is None:
                res = [(t, None) for t in tok[base:base + k].tolist()]
            else:  # (one tolist per block, not two per row: spec perf, host time)
                lt, li, lv = (self.hlp[0][base:base + k].tolist(), self.hlp[1][base:base + k, :lp].tolist(),
                              self.hlp[2][base:base + k, :lp].tolist())
                res = [(int(tok[base + j]), (lt[j], list(zip(li[j], lv[j])))) for j in range(k)]
            out[gi] = res
            self.rows += k
        return out


def spec_summary(entries, gap_max=0.05):
    """Per-round accounting of Engine.sstats (decode steps without a prefill riding along), by step kind: 'draft'
    (a drafter round ran), 'copy' (copied drafts only), 'jump' (grammar-forced drafts only), 'plain'. Per kind:
    steps, emitted tokens per step, drafts verified per request round (m) and kept, verify bucket W, and ms per step:
    drafter round (d), verify forward (v), sampler (s), drafter extend (e) as GPU spans (CUDA events; host wall on
    the CPU paths), wall = Engine.step, gap = scheduler time to the next step (<= gap_max s), host = wall + gap -
    (d + v + s + e) (the GPU idles or the host waits on it). tok_s = emitted tokens / (wall + gap) over all steps."""
    def span(marks, a, b):
        t = dict(marks)
        if a not in t or b not in t:
            return 0.0
        x, y = t[a], t[b]
        return x.elapsed_time(y) if hasattr(x, 'elapsed_time') else (y - x) * 1e3

    rows = [e for e in entries if not e['pf']]
    kinds, tot_t, tot_ms = {}, 0, 0.0
    for i, e in enumerate(rows):
        gap = rows[i + 1]['t0'] - e['t1'] if i + 1 < len(rows) else 0.0
        gap = gap if 0 <= gap <= gap_max else 0.0
        kind = 'draft' if any(t == 'd0' for t, _ in e['marks']) else \
            'copy' if any(k == 'copy' for k, _, _ in e['reqs']) else \
            'jump' if any(k == 'jump' for k, _, _ in e['reqs']) else 'plain'
        k = kinds.setdefault(kind, dict(steps=0, tok=0, req=0, m=0, kept=0, W=0, d=0.0, v=0.0, s=0.0, e=0.0,
                                        wall=0.0, gap=0.0))
        ms = {x: span(e['marks'], x + '0', x + '1') for x in 'dvse'}
        k['steps'] += 1
        k['W'] += e['W']
        k['wall'] += (e['t1'] - e['t0']) * 1e3
        k['gap'] += gap * 1e3
        for x in 'dvse':
            k[x] += ms[x]
        for _, m, n in e['reqs']:
            k['tok'] += n
            k['req'] += 1
            k['m'] += m
            k['kept'] += max(0, n - 1) if m else 0
        tot_t += sum(n for _, _, n in e['reqs'])
        tot_ms += (e['t1'] - e['t0']) * 1e3 + gap * 1e3
    out = dict(steps=len(rows), tokens=tot_t, tok_s=round(tot_t / tot_ms * 1e3, 1) if tot_ms else 0.0)
    for kind, k in kinds.items():
        n, rq = k['steps'], max(k['req'], 1)
        r = dict(steps=n, tok_per_step=round(k['tok'] / n, 2), m=round(k['m'] / rq, 2),
                 kept=round(k['kept'] / rq, 2), W=round(k['W'] / n, 1))
        r.update({x + '_ms': round(k[x] / n, 3) for x in ('d', 'v', 's', 'e', 'wall', 'gap')})
        r['host_ms'] = round((k['wall'] + k['gap'] - k['d'] - k['v'] - k['s'] - k['e']) / n, 3)
        out[kind] = r
    return out


def fmt_spec(s):
    """One log line per step kind of a spec_summary."""
    lines = [f"{s['steps']} steps, {s['tokens']} tokens, {s['tok_s']} tok/s (wall + gap)"]
    for kind in ('draft', 'copy', 'jump', 'plain'):
        if kind in s:
            r = s[kind]
            lines.append(f"{kind}: {r['steps']} steps, {r['tok_per_step']} tok/step, m {r['m']} kept {r['kept']} "
                         f"W {r['W']}; ms/step d {r['d_ms']} v {r['v_ms']} s {r['s_ms']} e {r['e_ms']} "
                         f"host {r['host_ms']} (wall {r['wall_ms']} + gap {r['gap_ms']})")
    return lines


STEP_PHASES = ('propose', 'prep', 'launch', 'stage', 'wait', 'feed', 'extend', 'poll')


def step_summary(entries, gap_max=0.05):
    """Per-step host accounting of Engine.tstats (MG_STEP_STATS; host + tools spec, ARCHITECTURE §8), by (prefill
    riding along or not, decoding requests B). Engine.step's phases, in order, as host wall ms (perf_counter marks):
    propose (drafter round incl. its readback, copies, trees), prep (decode buffers), launch (model forward: meta fill
    + graph replay / eager launches; CPU paths: the whole forward), stage (sampler staging + launch), wait (the
    sampler's synchronize: the GPU still running the step), feed (Request.feed per token, acceptance, tree moves),
    extend (drafter extend launch), poll (kvpool / host I/O); gap = scheduler time to the next step (<= gap_max s).
    host = wall + gap - wait: the time the GPU sits idle on the host (on the CUDA path the forward is async, so
    everything but wait). tok_s = emitted tokens / (wall + gap)."""
    out = {}
    for i, e in enumerate(entries):
        nx = entries[i + 1] if i + 1 < len(entries) else None
        gap = nx['t0'] - e['t1'] if nx is not None else 0.0
        gap = gap if 0 <= gap <= gap_max else 0.0
        k = out.setdefault(('pf' if e['pf'] else 'dec', e['B']), dict(steps=0, tok=0, wall=0.0, gap=0.0, W=0,
                                                                        **{p: 0.0 for p in STEP_PHASES}))
        k['steps'] += 1
        k['tok'] += e['tok']
        k['W'] += e['W']
        k['wall'] += (e['t1'] - e['t0']) * 1e3
        k['gap'] += gap * 1e3
        t = e['t0']
        for tag, x in e['ph']:
            k[tag] += (x - t) * 1e3
            t = x
    res = {}
    for (kind, B), k in sorted(out.items()):
        n = k['steps']
        r = dict(steps=n, tok_per_step=round(k['tok'] / n, 2), W=round(k['W'] / n, 1),
                 tok_s=round(k['tok'] / (k['wall'] + k['gap']) * 1e3, 1) if k['wall'] + k['gap'] else 0.0)
        r.update({p: round(k[p] / n, 3) for p in STEP_PHASES + ('wall', 'gap')})
        r['host'] = round((k['wall'] + k['gap'] - k['wait']) / n, 3)
        res[f'{kind} B={B}'] = r
    return res


def fmt_steps(s):
    """One log line per (kind, B) of a step_summary."""
    return [f"{key}: {r['steps']} steps, {r['tok_per_step']} tok/step, W {r['W']}, {r['tok_s']} tok/s; ms/step "
            + ' '.join(f"{p} {r[p]}" for p in STEP_PHASES) + f" | wall {r['wall']} + gap {r['gap']}, host {r['host']}"
            for key, r in s.items()]


EARLY_EXTEND = os.environ.get('MG_EARLY_EXTEND', '0') != '0'  # spec r6 (Engine._early_extend); 0 = extend after the feed  (window spec6b: no gain, off)
SPEC_MAXB = int(os.environ.get('MG_SPEC_MAXB', '0'))  # 0 = always; N = plain decode when >= N rows decode (plain B8 693 vs spec ~600 tok/s)


def _ext_key(items):
    """Comparable form of drafter extend items (sequence, first position, rows / kept rows)."""
    return [(id(it[0]), it[1], tuple(it[3]) if len(it) > 3 else len(it[2])) for it in items]


class Engine(ea.Engine):
    def __init__(self, model_dir=MODEL_DIR, edit=None, pool_tokens=None, slots=None, cache_dir=kvpool.CACHE_DIR,
                 chunk=None, mix_chunk=None, snap_min=kvpool.SNAP_MIN, snap_every=kvpool.SNAP_EVERY, threads=None,
                 drafter=None, spec=None, device=None):
        """drafter: the DFlash-2 directory (default MG_DRAFTER, else `<model_dir>-assistant` if it exists; '' = none:
        copy drafts only). spec: speculate at all (default MG_SPEC). device: 'cpu' (the kref torch path), 'cuda',
        'emu' (the CUDA path on the CPU with emulated ops: wiring tests), 'auto' (default MG_DEVICE)."""
        torch.set_num_threads(threads or int(os.environ.get('MG_THREADS', 4)))
        edit = os.environ.get('MG_EDIT') if edit is None else edit
        self.device = resolve_device(DEVICE if device is None else device)
        cuda = self.device != 'cpu'
        if cuda and self.device != 'emu':
            import musegine_ext as me
            check_device(me.load_error(), torch.cuda.is_available(),
                         torch.cuda.get_device_capability() if torch.cuda.is_available() else (0, 0))
        self.tok = Tok(model_dir)
        self.slots = slots or int(os.environ.get('MG_SLOTS', 4))
        self.spec = SPEC if spec is None else spec
        self.sstats = [] if os.environ.get('MG_SPEC_STATS', '0') != '0' else None  # spec perf: per-step records
        self.tstats = [] if os.environ.get('MG_STEP_STATS', '0') != '0' else None  # host phases per step
        self.early = [0, 0]  # spec r6: early extends launched, re-extended after the feed kept fewer rows
        self._ph = None
        dpath = os.environ.get('MG_DRAFTER', model_dir + '-assistant') if drafter is None else drafter
        dpath = dpath if self.spec and dpath and os.path.isdir(dpath) else None
        if cuda and self.device != 'emu':  # weights + the smallest pool must fit before anything is loaded
            probe = Model.__new__(Model)
            from model import Weights
            probe.w = Weights(model_dir)
            need, total = weight_bytes(probe, dpath), torch.cuda.mem_get_info()[1]
            if need + MIN_POOL * kvpool.KV_BYTES + VRAM_MARGIN > total:
                raise RuntimeError(f'GPU has {total / 2**30:.2f} GiB; the weights alone need {need / 2**30:.2f} GiB '
                                   f'(+ pool + {VRAM_MARGIN / 2**30:.1f} GiB margin)')
        self.m = Model(model_dir, ref.load_edit(edit) if edit else {}, device=self.device if cuda else 'cpu')
        # (CUDA path: the drafter's weights go to the device now, before the pool is sized; cuda drafter, §8)
        self.dr = (dflash2.CudaDrafter if cuda else dflash2.RingDrafter)(dpath, self.m) if dpath else None
        wid = kvpool.weights_id([model_dir] + ([dpath] if dpath else []), cache_dir) if cache_dir else 'no-cache'
        # prefill chunk rows (MG_CHUNK; perf round 3: 2,040 = 510 attention CTAs = 3 full waves on 170 SMs, window P3
        # measures it vs 2,048 = 3.01 waves); nothing assumes a page multiple (chunks start at any cached prefix)
        chunk, mix_chunk = chunk or CHUNK, mix_chunk or MIX_CHUNK
        self.chunk, self.mix_chunk = chunk, mix_chunk
        W = DecodeBuf.W
        wide = DecodeBuf.WIDE if self.m.cuda is not None and self.m.cuda.tree and model.wide_on() else 0
        tmax = max(chunk, mix_chunk) + max(self.slots * W, wide)
        if cuda:
            dev = torch.device('cpu') if self.device == 'emu' else torch.device(self.device)
            c = self.m.cuda
            n = pool_tokens or int(os.environ.get('MG_POOL_TOKENS', 0)) or None
            if dev.type == 'cuda':
                from model import G_GLOBAL, workspace_bytes
                torch.cuda.synchronize(dev)
                free = torch.cuda.mem_get_info(dev)[0]
                ring_b = (self.slots + 1) * R * kvpool.SW * 2 * kvpool.NKV * kvpool.HD * 2
                bmax = next((b for b in (1, 2, 3, 4, 6, 8) if b >= self.slots), self.slots)
                rows = max(bmax * W, wide)  # (spec r8: >= the 64-row bucket)
                wsb = workspace_bytes(self.m.d, max(tmax, rows), rows,
                                      (min(1 << 20, n or POOL_DEFAULT) + W) // (kref.SPLIT * G_GLOBAL) + 1,
                                      max(W, wide))
                self.reserve = dict(rings=ring_b, workspace=wsb['rows'] + wsb['part'],
                                    logits=rows * self.m.d.vocab * 4, graphs=GRAPH_RESERVE)
                if self.dr is not None:
                    from model import drafter_bytes
                    db = drafter_bytes(self.dr, self.slots, max(tmax, rows), bmax)
                    self.reserve['drafter'] = sum(db.values())
                n = size_pool(free, sum(self.reserve.values()), n)
            n = n or 65536
            self.pool = kvpool.KVPool(n, dev, wid=wid, edit=kvpool.edit_id(edit), cache_dir=cache_dir,
                                      io=CudaHostIO(dev) if dev.type == 'cuda' else None)
            self.max_ctx = min(1 << 20, n)
            rings = torch.zeros(self.slots + 1, R, kvpool.SW, 2, kvpool.NKV, kvpool.HD, dtype=BF, device=dev)
            self.rings = rings[:self.slots]  # (+ the trash ring: padding rows of the decode block)
            bmax = next((b for b in (1, 2, 3, 4, 6, 8) if b >= self.slots), self.slots)
            rows = max(bmax * W, wide)
            self.buf = DecodeBuf(self.slots, self.pool.n, self.m.d.vocab, dev, rows=rows,
                                 tbl=torch.zeros(1, dtype=torch.int32))
            self.buf.tbl = c.attach(self.pool, rings, self.slots, tmax, self.buf.logits, W, self.max_ctx)
            if self.dr is not None:  # drafter rings: per-slot rows + the trash row of the decode block's padding
                dr = self.dr
                drings = torch.zeros(self.slots + 1, R, dr.L, 2, dr.nkv, dr.hd, dtype=BF, device=dev)
                self.dr.attach(drings)
                self.drings = drings[:self.slots]
            self.samp = DevSampler(self, dev, rows)
            self.graph_s = c.capture_all()  # (decode buckets <= 256 rows get v1 + OCC2 by T in ops_gemm.cu: prefill perf r3)
            if dev.type == 'cuda':  # (bytes parks may hold: what is free now, less MG_PARK_FREE_GB)
                torch.cuda.synchronize(dev)
                self.park_cap = max(0, torch.cuda.mem_get_info(dev)[0] - int(PARK_FREE))
        else:
            n = pool_tokens or int(os.environ.get('MG_POOL_TOKENS', 65536))
            self.pool = kvpool.KVPool(n, 'cpu', wid=wid, edit=kvpool.edit_id(edit), cache_dir=cache_dir)
            self.max_ctx = min(1 << 20, n)
            dev = self.pool.dev
            self.rings = torch.zeros(self.slots, R, kvpool.SW, 2, kvpool.NKV, kvpool.HD, dtype=BF, device=dev)
            self.buf = DecodeBuf(self.slots, self.pool.n, self.m.d.vocab, dev)
            self.samp = None
        self.snap_min, self.snap_every = snap_min, snap_every
        if not hasattr(self, 'park_cap'):
            self.park_cap = None  # (no cap off the GPU; tests set one)
        self.on_launch = None  # (the scheduler sets Outbox.flush)
        self._snap_at = None
        if not cuda:
            self.drings = torch.stack([self.dr.ring() for _ in range(self.slots)]) if self.dr else None
        elif self.dr is None:
            self.drings = None
        self.ooms = 0

    @property
    def parked(self):
        return self.pool.parks

    def close(self):
        """Shutdown (scheduler thread stopped): kept parks and their pages to SSD, every queued write lands."""
        self.pool.close()

    # ------------------------------------------------------------------------------------------------ admission
    def can_start(self, r):
        return self.pool.can_admit(r.need())

    @staticmethod
    def _ckeys(r):
        if getattr(r, '_ck', None) is None or len(r._ck) != len(r.prompt.ids):
            r._ck = ea.cache_keys(r.prompt)
        return r._ck

    def uncached(self, r):
        """Started: exact. Waiting: the prompt minus kvpool.restore_point's deepest restore point, GPU park or SSD
        state (index only; a state at the prompt end without logits re-runs its last position). Memoized while the
        pool's parks / states don't change (the scheduler asks every iteration)."""
        if getattr(r, '_s', None) is not None:
            return len(r.ids) - r.a
        memo = (len(r.ids), self.pool.clock, len(self.pool.parks), sum(map(len, self.pool.states.values())))
        if getattr(r, '_unc', (None,))[0] != memo:
            S, src = self.pool.restore_point(self._ckeys(r))
            if S == len(r.ids) and not (isinstance(src, kvpool.Park) and 'logits' in src.state):
                S -= 1
            r._unc = (memo, len(r.ids) - S)
        return r._unc[1]

    def _spec_on(self, r):
        return self.spec and r.spec

    def start(self, r):
        keys = self._ckeys(r)
        d0 = self.pool.restores['disk']
        tbl, S, st = self.pool.restore(keys)
        r.stats.setdefault('src', 'cold' if not S else 'disk' if self.pool.restores['disk'] > d0 else 'gpu')
        if tbl is None:
            tbl, S = self.pool.new_table(), 0
        if not self.pool.reserve(tbl, r.need()):
            self.pool.release(tbl)
            raise ea.NoRoom(f'{-(-r.need() // kvpool.PAGE)} pages')
        sp, slot = self._spec_on(r), r.slot
        dring = None
        if sp and self.dr is not None:
            dring = self.drings[slot] if slot is not None and slot < self.slots else self.dr.ring()
        s = Seq(self.pool, self.rings[slot] if slot is not None and slot < self.slots else None, dring)
        s.tbl = tbl
        if S:
            s.load(st, S)
        r._s, r._keys, r._feats, r._hist, r._logits = s, keys, {}, [], None
        r._sp = spec.Spec(self.dr, r.ids + list(r.prediction or ()), stop=(EOS, EOT, *sorted(r.stop_ids))) \
            if sp else None
        r._last = self.pool.deepest(keys, len(keys)) if self.pool.dir else 0
        if S == len(r.ids) and st.get('logits') is not None:
            r._logits = st['logits'].clone()
        elif S == len(r.ids):
            S -= 1  # a disk state has no logits: re-run position S - 1 (its window is all in the snapshot; rewriting
            #        its K/V gives the same bits)
        r.a = r.cached = r._n = S
        self.drop_parked(r)  # (a resumed preemption: its park did its job; qwengine's rule)

    # ------------------------------------------------------------------------------------------------ steps
    def _mark(self, tag):
        """MG_STEP_STATS: the end of a host phase of this step (step_summary)."""
        if self._ph is not None:
            self._ph.append((tag, time.perf_counter()))

    def step(self, prefill, n, decode):
        if self.tstats is not None:
            t_in, self._ph = time.perf_counter(), []
            n_out = sum(len(r.out) for r in decode) + (len(prefill.out) if prefill is not None else 0)
        if decode and self.on_launch is not None:
            self.on_launch()
        pf = None
        if prefill is not None:
            r = prefill
            if r._logits is not None and r.a >= len(r.ids):
                lg, r._logits = r._logits, None
                self._take(r, lg)
            else:
                end = self._chunk_end(r, n)
                pf = Rows(r._s, r.a, r.ids[r.a:end], logits='last' if end == len(r.ids) else None,
                          media=self._media_rows(r, r.a, end), tap=r._s.dring is not None)
        for r in decode:  # an injected tool-search output may outgrow the pages reserved at start
            if not r.done and not self.pool.reserve(r._s.tbl, r._n + len(r.pending)):
                r.err, r.done = ea.OutOfMemory('KV pool full: no pages for the injected tool output'), True
        dec = [r for r in decode if not r.done]
        cu = self.m.cuda
        rec = [] if self.sstats is not None and dec else None
        if rec is not None:
            t0 = time.perf_counter()
            if cu is not None:
                cu.prof = []
        drafts = self._propose(dec)
        self._mark('propose')
        rows = self._prep(dec, drafts)
        self._mark('prep')
        pf = self._forward(prefill, pf, [g for *_, g in rows])
        self._mark('launch')
        # decode / verify rows: sample in order, keep drafts while the sample equals the draft
        dev = self.samp.run(rows) if self.samp is not None and rows else None
        early = self._early_extend(rows, dev) if pf is None else None
        ext, o = [], 0
        for gi, (r, d, ids, g) in enumerate(rows):
            n0, k0 = r._n, len(r.out)
            if getattr(g, 'tree', None) is not None:  # tree spec: kept rows = a path; their K / V move to it
                if dev is not None and dev[gi] is not None:
                    res = dev[gi]
                    kept = self._take_tree(r, d, r._sp.tree[0], lambda j: self._feed(r, *res[j]))
                else:  # (host sampling: the request's state advances along the path, as on the device)
                    kept = self._take_tree(r, d, r._sp.tree[0], lambda j: self._take(r, g.out[j]))
                model.tree_move(r._s, n0, [(a, b) for b, a in enumerate(kept) if a != b])
                r._hist += [ids[j] for j in kept]
                r._n += len(kept)
                if g.taps is not None:
                    ext.append((r._s, n0, g.taps, kept))
                if rec is not None:
                    rec.append(('draft', len(d), len(r.out) - k0))
                if len(r.out) > k0:
                    r._sp.commit(None, d, r.out[k0:])
                continue
            if dev is not None and dev[gi] is not None:  # (CUDA path: sampled on the device, rows in order)
                k = len(ids) - len(d) - 1 + self._take_dev(r, d, dev[gi])
            else:
                lg = g.out
                if g.buffered and self.samp is None:
                    lg = self.buf.logits[o:o + len(g.out)]
                    lg.copy_(g.out)
                    o += len(g.out)
                k = len(ids) - len(d) - 1 + self._take_rows(r, lg, d)  # (pending rows before the anchor all stay)
            r._hist += ids[:k]
            r._n += k
            if g.taps is not None:
                ext.append((r._s, n0, g.taps[:k]))
            if rec is not None:
                last = r._sp.last if r._sp is not None else None
                kind = last[0] if d and last and last[0] in ('copy', 'jump') else 'draft' if d else 'plain'
                rec.append((kind, len(d), len(r.out) - k0))
            if r._sp is not None and len(r.out) > k0:
                r._sp.commit(None, d, r.out[k0:])
        self._mark('feed')
        if pf is not None and pf.taps is not None:
            ext.append((prefill._s, pf.pos0, pf.taps))
        if early is not None and _ext_key(early) == _ext_key(ext):
            self.dr.grow(ext)  # (launched before the feed: the rows the feed kept are the predicted ones)
        else:  # (a request stopped / changed inside its rows: extend the kept rows again; the early rows past them
            self.early[1] += early is not None  # lie beyond the context end, >= R - 2048 - 32 slots from any row read)
            self._extend(ext)
        self._mark('extend')
        if rec is not None:
            self.sstats.append(dict(t0=t0, t1=time.perf_counter(), pf=pf is not None, reqs=rec,
                                    W=cu.last[1] if cu is not None else 0, marks=cu.prof if cu is not None else []))
            if cu is not None:
                cu.prof = None
            del self.sstats[:-100000]
        if pf is not None:
            r, end = prefill, prefill.a + len(pf.ids)
            r.a = r._n = end
            if self._snap_at == end:
                self._save(r, end)
            if end == len(r.ids):
                r._feats = {}
                if end >= self.snap_min:
                    self._park(r._s.tbl, r._keys, lambda: dict(r._s.state(end), logits=pf.out[-1].clone()),
                               r.prompt.keep, pe=True)
                self._take(r, pf.out[-1])
        self.pool.poll()
        if isinstance(self.pool.io, CudaHostIO):
            self.pool.io.poll()
        if self._ph is not None:
            self._mark('poll')
            n_out = sum(len(r.out) for r in decode) + (len(prefill.out) if prefill is not None else 0) - n_out
            self.tstats.append(dict(t0=t_in, t1=self._ph[-1][1], pf=prefill is not None, B=len(dec), tok=n_out,
                                    W=self.m.cuda.last[1] if self.m.cuda is not None and dec else 0, ph=self._ph))
            self._ph = None
            del self.tstats[:-100000]

    def step_report(self, reset=True):
        """MG_STEP_STATS: step_summary of the steps recorded since the last reset (None when stats are off)."""
        if self.tstats is None:
            return None
        out = step_summary(self.tstats)
        if reset:
            self.tstats = []
        return out

    def _forward(self, prefill, pf, dg):
        """The step's forward; CUDA OOM recovery (module doc). -> pf, or None if the prefill was restarted."""
        groups = ([pf] if pf is not None else []) + dg
        if not groups:
            return None
        try:
            self.m.forward(groups)
            return pf
        except torch.OutOfMemoryError as e:
            self.ooms += 1
            self._free_vram()
            if pf is not None:
                self._restart(prefill, e)
            if dg:
                try:
                    self.m.forward(dg)
                except torch.OutOfMemoryError as e2:
                    self.ooms += 1
                    self._free_vram()
                    raise ea.OutOfMemory('out of GPU memory during decode') from e2
            return None

    def _free_vram(self):
        self.pool.release_parked()
        if self.pool.dev.type == 'cuda':
            torch.cuda.empty_cache()

    def _restart(self, r, e):
        """A prefill chunk hit OOM: restart the prompt once from its best restore point; twice, or no room, fails r."""
        self._release(r)
        if getattr(r, '_oomed', False):
            r.err, r.done = ea.OutOfMemory(f'out of GPU memory (prompt {len(r.ids)} tokens)'), True
            return
        r._oomed = True
        print(f'prefill OOM ({len(r.ids)} tokens), parked states pushed out, restarting once: {e}'[:300], flush=True)
        try:
            self.start(r)
        except Exception as e2:
            r.err, r.done = ea.OutOfMemory(f'out of GPU memory (prompt {len(r.ids)} tokens): {e2}'), True

    def _park(self, tbl, keys, state, keep, pe=False):
        """pool.park(state()) unless the state's copy hits OOM (near the limit a park is skipped, nothing fails)."""
        try:
            pk = self.pool.park(tbl, keys, state(), keep=keep, pe=pe)
        except torch.OutOfMemoryError:
            print(f'park skipped at {len(keys)} tokens: CUDA OOM', flush=True)
            return None
        # perf round 1: parks past park_cap bytes go, least recently used first (kept ones to SSD), so free VRAM
        # doesn't erode on a long-running server (before, only page pressure or an OOM freed them)
        over = self.pool.parked_bytes() - self.park_cap if self.park_cap is not None else 0
        if over > 0:
            self.pool.release_parked(over)
        return pk if pk in self.pool.parks else None

    # ------------------------------------------------------------------------------------------------ speculation
    def spec_report(self, reset=True):
        """MG_SPEC_STATS: spec_summary of the steps recorded since the last reset (None when stats are off)."""
        if self.sstats is None:
            return None
        if self.m.cuda is not None and self.m.cuda.gpu:
            torch.cuda.synchronize(self.m.cuda.dev)
        out = spec_summary(self.sstats)
        if reset:
            self.sstats = []
        return out

    def _propose(self, dec):
        """-> drafts [ids] per decoding request: one batched drafter round for those whose policy wants it, copies
        for the rest (spec.Spec.prep / take), [] when not speculating."""
        plans, want = [], []
        for r in dec:
            sp, plan = r._sp, None
            if sp is not None and len(r.pending) == 1 and not (SPEC_MAXB and len(dec) >= SPEC_MAXB):
                left = min(r.max_tokens - len(r.out), len(r._s.tbl.pages) * kvpool.PAGE - r._n)
                sp.ctx = r._n  # (verify costs grow with context: spec.verify_cost)
                # decode r4: 31 nodes at B = 1 while the 32-row verify is cheap enough, else 15 (spec.tree_size)
                # spec r5 (MG_SPEC_ADAPT=1): greedy trees take calibrated values, and a lone one a per-round 15 / 31 cut
                tok = self._tree_ok(r)
                # spec r7 (MG_SPEC_ADAPT_T=1): sampled requests take the cut too, on uncalibrated values
                sp.cal = r.sp.temperature <= 0
                sp.adapt = spec.ADAPT and tok and (sp.cal or spec.ADAPT_T)
                sp.tree_n = spec.tree_size(len(dec), r._n, self.m.cuda.tree, sp.adapt, bool(self.m.cuda.wide)) \
                    if tok else 0  # (spec r8: 63 nodes for a lone adaptive request with the 64-row bucket)
                # host + tools spec: grammar states of this round's draft rows (tree pruning, forced runs, row masks)
                sp.gram = grammar.Drafts(r.cons) if hasattr(r.cons, 'fork') else None
                go, plan = sp.prep(r.pending[0], left)
                s = r._s
                if go and s.dring is not None and s.dn == r._n:
                    want.append((len(plans), (s, r.pending[0], r.sp.temperature, r.sp.seed, len(r.out))))
            elif sp is not None:  # (an injected tool-search output runs first, or MG_SPEC_MAXB: no drafts this step)
                sp.look.extend(r.pending)
                sp.last = sp.tree = sp.gram = None
            plans.append(plan)
        drafts = [None] * len(dec)
        if want:
            try:
                k = min(spec.DRAFT_K, max(plans[i][0] for i, _ in want))
                for (i, _), d in zip(want, self.dr.draft([it for _, it in want], k)):
                    drafts[i] = d
            except torch.OutOfMemoryError:
                self._free_vram()
                drafts = [None] * len(dec)
        return [(r._sp.take(d, p)[0] if p is not None else []) for r, d, p in zip(dec, drafts, plans)]

    def _tree_ok(self, r):
        """Tree spec: this request's drafts may form a tree (ARCHITECTURE §8 "tree spec"): the CUDA decode block with
        per-row ancestor masks, a decode-buffer slot, and rows the device samples with no state carried between them
        but the grammar's (no penalties; DevSampler.run). A grammar request's tree is built over its grammar states,
        each row masked by its own path's state (host + tools spec). Others verify linear drafts."""
        c, sp = self.m.cuda, r.sp
        return (c is not None and c.tree and self.samp is not None and r.slot is not None and r.slot < self.slots
                and r._n < spec.TREE_CTX
                and (r.cons is None or hasattr(r.cons, 'fork')) and sp.repetition == 1.0 and not sp.frequency
                and not sp.presence and len(r.stop_ids) + 2 <= NBAN and (sp.logprobs or 0) <= LP_MAX)

    def _take_tree(self, r, d, par, sample):
        """Acceptance over a tree (anchor = row 0, drafts d[i] = row i + 1 with parents par): from the anchor, sample
        the current node's row (sample(row) -> (token, alive), the request's state advancing with each kept token,
        so a node at depth k is sampled at output step len(out) + k: plain decoding's sample of that path) and keep
        the child equal to it. -> kept rows (anchor first)."""
        kids = {}
        for i, p in enumerate(par):
            kids.setdefault(p, {})[d[i]] = i
        node, rows = -1, [0]
        while True:
            t, alive = sample(node + 1)
            nxt = kids.get(node, {}).get(t)
            if not alive or nxt is None or len(r.pending) != 1:
                return rows
            rows.append(nxt + 1)
            node = nxt

    def _take_rows(self, r, lg, d):
        """Sample the rows of anchor + drafts d in order -> rows whose K/V stay (= tokens fed)."""
        for j in range(len(d) + 1):
            t, alive = self._take(r, lg[j])
            if not alive or j == len(d) or t != d[j] or len(r.pending) != 1:
                return j + 1
        return len(d) + 1

    def _take_dev(self, r, d, res):
        """_take_rows over device-sampled rows res [(token, logprob info)] (anchor + drafts, sampled with the state
        the rows before assume, so a row past the first mismatch is never used)."""
        for j, (t, info) in enumerate(res):
            t, alive = self._feed(r, t, info)
            if not alive or j == len(d) or t != d[j] or len(r.pending) != 1:
                return j + 1
        return len(d) + 1

    def _early_extend(self, rows, dev):
        """spec r6: the drafter extend of the rows the device-sampled tokens keep (equality with the drafts / tree
        path), launched before the host feeds them, so feed / acceptance time hides under the extend and the next
        drafter round. Exact: the feed can only keep these rows or fewer (a stop / end / injected output); the step
        re-extends the kept rows when it kept fewer (Engine.step). -> the launched items, or None (not launched)."""
        if dev is None or self.dr is None or not hasattr(self.dr, 'extend_dev') or not EARLY_EXTEND:
            return None
        items = []
        for gi, (r, d, ids, g) in enumerate(rows):
            if g.taps is None:
                continue
            if dev[gi] is None or len(ids) != len(d) + 1:
                return None
            toks = [t for t, _ in dev[gi]]
            if getattr(g, 'tree', None) is not None:
                kids = {}
                for i, p in enumerate(r._sp.tree[0]):
                    kids.setdefault(p, {})[d[i]] = i
                node, kept = -1, [0]
                while (nxt := kids.get(node, {}).get(toks[node + 1])) is not None:
                    kept.append(nxt + 1)
                    node = nxt
                items.append((r._s, r._n, g.taps, kept))
            else:
                k = next((j + 1 for j in range(len(d)) if toks[j] != d[j]), len(d) + 1)
                items.append((r._s, r._n, g.taps[:k]))
        try:
            if items and self.dr.extend_dev(items):
                self.early[0] += 1
                return items
            return None
        except torch.OutOfMemoryError:
            self._free_vram()
            return None

    def _extend(self, items):
        """Drafter context += the target's taps of rows whose K/V stayed. OOM: those contexts restart after them."""
        if not items or self.dr is None:
            return
        try:
            self.dr.extend(items)
        except torch.OutOfMemoryError:
            self._free_vram()
            for s, p, t, *kept in items:
                s.dlo = s.dn = p + (len(kept[0]) if kept else len(t))

    # ------------------------------------------------------------------------------------------------ decode buffers
    def _prep(self, dec, drafts):
        """Decode / verify row groups for this step. Their per-step values go through self.buf (in place: numpy writes
        into the host staging, one copy_ to the device buffer, page-table rows copied, no torch allocation); the
        groups read ids / positions / ring slots / page tables back from the device buffer. A request without a decode
        slot, or with more than W rows (a long injected tool-search output), gets an eager group instead.
        -> [(request, drafts, row ids, Rows)]; Rows.buffered marks the buffer's groups (in buffer row order)."""
        b, out, j = self.buf, [], 0
        for r, d in zip(dec, drafts):
            ids = r.pending + d
            wide = self.m.cuda is not None and self.m.cuda.wide and len(dec) == 1  # (spec r8: (1, 64) bucket)
            if r.slot is None or r.slot >= self.slots or len(ids) > (b.WIDE if wide else b.W):
                assert not (d and r._sp is not None and r._sp.tree), 'tree drafts need a decode-buffer slot'
                g = Rows(r._s, r._n, ids, logits='all' if d else 'last', tap=r._s.dring is not None)
                g.buffered = False
                out.append((r, d, ids, g))
                continue
            h, sp = b.ni[j], r.sp
            h[b.POS], h[b.ROWS], h[b.SLOT], h[b.STEP], h[b.SEED], h[b.TOPK] = \
                r._n, len(ids), r.slot, len(r.out), sp.seed & ((1 << 63) - 1), sp.top_k
            h[b.IDS:b.IDS + len(ids)] = ids
            b.nf[j] = (sp.temperature, sp.top_p, sp.min_p)
            out.append((r, d, ids, j))
            j += 1
        if j and self.samp is None:  # (the CUDA path reads host ids / positions: model.Cuda._fill)
            b.di[:j].copy_(b.hi[:j], non_blocking=True)
            b.df[:j].copy_(b.hf[:j], non_blocking=True)
        for i, (r, d, ids, g) in enumerate(out):
            if isinstance(g, Rows):
                continue
            np_ = len(r._s.tbl.pages)
            if b.held[g] != (r._s.tbl, np_):  # (a table only grows: rows unchanged since the last step stay)
                b.tbl[g, :np_].copy_(r._s.tbl.t[:np_])
                b.held[g] = (r._s.tbl, np_)
            n, slot, p0 = int(b.ni[g, b.ROWS]), int(b.ni[g, b.SLOT]), int(b.ni[g, b.POS])  # (host staging: no sync)
            seq = SimpleNamespace(pool=self.pool, tbl=SimpleNamespace(t=b.tbl[g]), ring=self.rings[slot])
            rows = Rows(seq, p0, b.di[g, b.IDS:b.IDS + n], logits='all' if d else 'last', tap=r._s.dring is not None)
            rows.buffered, rows.brow, rows.hids = True, g, ids  # (decode-block row + host ids: the CUDA path)
            tr = r._sp.tree if r._sp is not None and d else None
            if tr is not None:  # tree spec: row depths and ancestor masks (model.Rows.tree)
                par, dep = tr
                msk = [1]
                for k, p in enumerate(par):
                    msk.append(msk[p + 1] | (1 << (k + 1)))
                rows.tree = ([0] + [x + 1 for x in dep], msk)
            out[i] = (r, d, ids, rows)
        return out

    def _chunk_end(self, r, n):
        """The chunk's end: n rows, the prompt end, or the next snapshot position (kept chats only, §5)."""
        if self.samp is not None:  # (CUDA path: the workspaces hold max(chunk, mix_chunk) eager rows)
            n = min(n, max(self.chunk, self.mix_chunk))
        L, end = len(r.ids), min(len(r.ids), r.a + n)
        self._snap_at = None
        if r.prompt.keep and self.pool.dir:
            while True:
                p = kvpool.snap_next(L, r.cached, r.a, r._last, r.prompt.newest, self.snap_every, r.prompt.hints,
                                     self.snap_min)
                if p is None or p > r.a:
                    break
                self._save(r, p)  # (p == r.a: the state is the current one)
            if p is not None and p <= end:
                end = self._snap_at = p
        return end

    def _save(self, r, p):
        self.pool.save_state(r._s.tbl, r._keys[:p], r._s.state(p, dwin=False))  # (no drafter window mid-prompt, §5)
        r._last = p  # even when the write was skipped (lesson 2)

    def _media_rows(self, r, a, b):
        """(mask [b - a], feats) for the media pads in [a, b): each media item's ViT runs once, when first needed."""
        mask = torch.zeros(b - a, dtype=torch.bool)
        feats = []
        for mi, m in enumerate(r.prompt.media):
            o = 0
            for s, k in m.spans:
                lo, hi = max(a, s), min(b, s + k)
                if lo < hi:
                    if mi not in r._feats:
                        r._feats[mi] = self._vision(m)
                    mask[lo - a:hi - a] = True
                    feats.append(r._feats[mi][o + lo - s:o + hi - s])
                o += k
        return (mask, torch.cat(feats)) if feats else None

    def _vision(self, m):
        if m.kind == 'image':
            px, grid = media.preprocess_image(media.decode_image(m.data))
            return self.m.vision(px, grid, False)
        lay = m.layout
        with tempfile.NamedTemporaryFile(suffix='.vid') as f:
            f.write(m.data)
            f.flush()
            pr = media.probe(f.name)
            frames = media.decode_frames(f.name, lay['indices'], pr['width'], pr['height'])
        px, grid = media.preprocess_video(frames, lay['size'])
        assert tuple(grid) == tuple(lay['grid']), (grid, lay['grid'])
        return self.m.vision(px, grid, True)

    # ------------------------------------------------------------------------------------------------ sampling
    def _take(self, r, x):
        """Sample one row for r and feed it. -> (token, r still running); a failure fails r alone."""
        try:
            t, info = self.sample(r, x)
            return t, r.feed(t, info)
        except Exception as e:  # (only this request fails)
            r.err, r.done = e, True
            return None, False

    @staticmethod
    def _feed(r, t, info):
        try:
            return t, r.feed(t, info)
        except Exception as e:
            r.err, r.done = e, True
            return None, False

    @staticmethod
    def sample(r, x):
        """kref sampler on one logits row for request r: -> (token, logprob info or None)."""
        if x.is_cuda:  # (CUDA path: a prompt's first token, or a row the device sampler hands back)
            x = x.cpu()
        sp, V = r.sp, x.shape[0]
        counts = seen = bias = None
        if sp.repetition != 1.0 or sp.frequency or sp.presence:
            counts = torch.bincount(torch.tensor(r.out, dtype=torch.long), minlength=V)[:V] if r.out else \
                torch.zeros(V, dtype=torch.long)
            seen = torch.zeros(V, dtype=torch.bool)
            seen[torch.tensor(r.prompt.ids, dtype=torch.long)] = True
        if sp.bias:
            bias = torch.zeros(V)
            for k, v in sp.bias.items():
                bias[int(k)] = float(v)
        xp = kref.process_logits(x, bias, counts, seen, sp.repetition, sp.frequency, sp.presence, r.ban(), r.mask())
        thr = kref.sample_threshold(xp, sp.temperature, sp.top_p, sp.top_k, sp.min_p) if sp.temperature > 0 else None
        t = kref.sample_pick(xp, sp.temperature, thr, sp.seed, len(r.out))
        return t, (kref.logprobs(xp, t, sp.logprobs) if sp.logprobs is not None else None)

    # ------------------------------------------------------------------------------------------------ ends
    def preempt(self, r):
        if r.a > 0:
            r._ppark = self._park(r._s.tbl, r._keys[:r.a], lambda: r._s.state(r.a), False)
        self._release(r)

    def finish(self, r):
        s = getattr(r, '_s', None)
        if s is None:
            return
        if r.err is None and r.stats.get('finish_reason') == 'stop' and r.prompt.keep and r._hist:
            P = r._n  # the last sampled token has no K/V yet: the next turn's prompt re-renders it
            self._park(s.tbl, r._keys + r._hist[:P - len(r.ids)], lambda: s.state(P), True)
        self._release(r)

    def _release(self, r):
        self.pool.release(r._s.tbl)
        r._s = r._feats = r._sp = None

    def drop_parked(self, r):
        """r's preemption park (if still held): dropped once r resumed from it (start) or was cancelled waiting."""
        pk, r._ppark = getattr(r, '_ppark', None), None
        if pk is not None and pk in self.pool.parks:
            self.pool._drop_park(pk)
