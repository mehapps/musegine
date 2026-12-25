"""Window A, engine part (ARCHITECTURE §13 row A, §10.4): the real engine on the CUDA path (model.Cuda), after the
kernel matrix (tests/gpu_kernels.py). Steps, in order (stop at the first failure unless --keep-going):

  load      Engine(device='cuda') with the default 2M-token pool: startup checks, weights + repack, decode graphs
            (every bucket captured, none failed), VRAM: >= 1.5 GiB free with the 2M pool
  sweep     decode GEMM variant sweep on layer 0 / lm_head weights (T 1..64 x MMA configs, CUDA-core T <= 4 for the
            W4A4 GEMMs): fills data/gemm_variants.json, then the graphs are recaptured with the table
  kl        engine vs ref.py, the §10.4 noise-band rule (tests/kl_gate.py's cached ref logits and seed band)
  tokens    CUDA path vs the CPU kref path: greedy tokens on short prompts (reference: --prepare, before the window)
  batched   batched == alone (greedy + seeded, device sampling, graphs) and copy-draft spec == plain
  drafter   DFlash-2 on the GPU (cuda drafter) == the CPU drafter's drafts on 2 prompts fed the same taps (near-ties
            aside; reference: --prepare-drafter, before the window); spec tok/s for code at B = 1 (== spec off)
  decode    tok/s at B = 1 / 2 / 4 x context short / 128k / 1M (synthetic KV: random pool pages)
  prefill   tok/s of 2,048-row chunks at context 0 / 32k / 128k (synthetic KV) and a cold 8k prompt
  vision    a max image (16,384 patches) through the GPU ViT: seconds and its VRAM transient
  needle    a 256k-token haystack, 2 needles at different depths (greedy, effort low): the answer has the number
  vram      lowest free VRAM seen across the steps (>= 1.5 GiB), allocator peak; every step's result also carries
            free_gib (after it) and peak_gib (allocator peak during it)
  kl8       fp8 prefill attention gate: MG_ATTN_FP8 = 0 / 1 / 2 vs ref.py on the short prompts (CPU band)
  kl8long   fp8x 3 / 7 / 8 vs the bf16 GPU engine on long16k / frozen ~64k / ~128k (tail 2,048), band = bf16 with
            +-1-ulp nudges x 8
  copy      ~60k-token verbatim copy, fp8 vs bf16 (the fp8 window; needle there runs with MG_ATTN_FP8=1)

    python tests/gpu_window_a_engine.py --list              # CPU: the steps and their estimated durations
    python tests/gpu_window_a_engine.py --prepare           # CPU, before the window: kref reference tokens (~20 min)
    python tests/gpu_window_a_engine.py --prepare-drafter   # CPU, before the window: drafter reference (~10 min)
    python tests/gpu_window_a_engine.py [-k step ...] [--keep-going]   # GPU (window A)
    MG_ATTN_FP8=1 python tests/gpu_window_a_engine.py -k kl8 needle copy prefill   # GPU (window_fp8.sh; kl8 / copy
                                                            # run only when named)
    python tests/gpu_window_a_engine.py --tiny DIR          # CPU dry run of every step at toy sizes (tiny model,
                                                            # emulated CUDA path: device='emu')
Results: data/window_a_engine.json (tiny: <DIR>/window_a_engine.json). Not part of the CPU suite."""
import argparse
import json
import os
import sys
import time
import traceback

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

REF_DIR = os.path.join(ROOT, 'data', 'gpu_ref')
TOKENS_REF = os.path.join(REF_DIR, 'engine_tokens.pt')
DRAFTER_REF = os.path.join(REF_DIR, 'drafter_ref.pt')
DRAFT_EQ = 0.6      # drafter: share of draft tokens equal to the CPU drafter's (same taps; a near-tie that flips
DRAFT_CONF = 0.9    # changes the rest of its round's walk), and no round's first difference at a CPU conf >= this
CODE = 'Write a Python function that merges overlapping intervals, with type hints and a docstring.'
GAP = 0.25          # tokens: a divergence where the CPU path's top-2 logit gap is below this is noise (W4A4 rounding)
FREE_MIN = 1.5 * 2 ** 30
STEPS = [('load', 120), ('sweep', 60), ('kl', 150), ('tokens', 10), ('batched', 30), ('drafter', 20), ('decode', 40),
         ('prefill', 60), ('vision', 10), ('needle', 240), ('vram', 1),
         ('kl8', 60), ('kl8long', 900), ('copy', 60)]  # (name, est. GPU seconds); kl8 / kl8long / copy: window_fp8.sh
OPT_IN = ('kl8', 'kl8long', 'copy')  # only with -k (the fp8 window)
SHORT = ['Write a haiku about the sea.', 'What is 17 * 23? Answer briefly.', 'List three prime numbers.']


class Ctx:
    def __init__(self, tiny):
        self.tiny, self.res, self.eng, self.free_min, self.peak = tiny, {}, None, None, 0
        self.gpu = tiny is None

    def free(self):
        if not self.gpu:
            return None
        torch.cuda.synchronize()
        f = torch.cuda.mem_get_info()[0]
        self.free_min = f if self.free_min is None else min(self.free_min, f)
        return f


def model_dir(c):
    if c.tiny:
        return c.tiny
    from engine import MODEL_DIR
    return MODEL_DIR


def edit_path(c):
    if c.tiny:
        return os.path.join(c.tiny, 'edit.safetensors')
    from tests.kl_gate import EDIT
    return EDIT


def make_engine(c, device=None, **kw):
    from engine import Engine
    if c.tiny:
        kw = dict(dict(pool_tokens=1 << 15, slots=4), **kw)
    return Engine(model_dir(c), edit=edit_path(c), cache_dir=None,
                  device=device or ('cuda' if c.gpu else 'emu'), **kw)  # (the drafter: MG_DRAFTER / <model>-assistant)


def prompt_ids(tok, text, effort='low'):
    from chat import render
    return tok.encode(render.render([{'role': 'user', 'content': text}], add_generation_prompt=True,
                                    reasoning_effort=effort))


def request(eng, ids, max_tokens, raw=False, keep=False, **sp):
    from engine_api import Prompt, Request, Sampling
    r = Request(Prompt(list(ids), keep=keep), eng.tok, max_tokens=max_tokens, sp=Sampling(**dict(dict(seed=7), **sp)),
                raw=raw)
    r.text = []
    r.emit = lambda k, ev, r=r: r.text.append(ev[2]) if k == 'event' and ev[0] == 'text' and ev[1] == 'answer' else None
    return r


def drive(eng, reqs, chunk=2048):
    """sched.Scheduler's step pattern (tests/test_phase2_engine.run without the sampler spy)."""
    for i, r in enumerate(reqs):
        r.slot = i
        eng.start(r)
    todo, dec = list(reqs), []
    while todo or dec:
        pf = todo[0] if todo else None
        eng.step(pf, chunk, [r for r in dec if not r.done])
        if pf is not None and (pf.a >= len(pf.ids) or pf.done):
            todo.pop(0)
            dec.append(pf)
        dec = [r for r in dec if not r.done]
    for r in reqs:
        assert r.err is None, r.err
        eng.finish(r)
    return reqs


def sync(c):
    if c.gpu:
        torch.cuda.synchronize()


# ------------------------------------------------------------------------------------------------ steps
def step_load(c):
    """Engine(device='cuda'), default pool: startup checks, weights, every decode graph captured, >= 1.5 GiB free."""
    t0 = time.time()
    e = c.eng = make_engine(c)
    cu = e.m.cuda
    r = dict(seconds=round(time.time() - t0, 1), weights_s=round(cu.load_s, 1), pool_tokens=e.pool.n * 256 - 256,
             graphs=len(cu.graphs), failed=cu.failed, capture_s=round(sum(e.graph_s.values()), 1), bytes=cu.bytes())
    want = len(cu.bucket_list())  # (spec r8: + the B = 1, 64-row bucket under MG_TREE=63 / MG_WIDE=1)
    r.update(drafter=type(e.dr).__name__, drafter_graphs=len(cu.dgraphs), extend_graphs=len(cu.egraphs))
    why = []  # (every failed condition, printed with the step)
    if cu.failed:
        why.append(f'graph captures failed: {cu.failed}')
    if len(cu.graphs) != want:
        why.append(f'{len(cu.graphs)} decode graphs, want {want} ({cu.bucket_list()})')
    if r['drafter'] != 'CudaDrafter':
        why.append(f'drafter {r["drafter"]}')
    if len(cu.dgraphs) != len(cu.buckets):
        why.append(f'{len(cu.dgraphs)} drafter graphs, want {len(cu.buckets)}')
    if len(cu.egraphs) != want:
        why.append(f'{len(cu.egraphs)} extend graphs, want {want}')
    e.spec = False  # (the other steps decode plain, as before the drafter; step_drafter turns it on)
    if c.gpu:
        f = c.free()
        r.update(free_gib=round(f / 2 ** 30, 2), allocated_gib=round(torch.cuda.memory_allocated() / 2 ** 30, 2),
                 reserve=getattr(e, 'reserve', None))
        if f < FREE_MIN:
            why.append(f'free {f / 2 ** 30:.2f} GiB < {FREE_MIN / 2 ** 30:.2f}')
        if r['pool_tokens'] < (1 << 21) - 256:
            why.append(f'pool {r["pool_tokens"]} tokens < 2M')
    if why:
        r['why'] = why
    return not why, r


def _bench(c, fn, reps):
    if c.gpu:
        for _ in range(3):
            fn()
        torch.cuda.synchronize()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            fn()
        b.record()
        torch.cuda.synchronize()
        return a.elapsed_time(b) / reps * 1e3  # us
    t0 = time.time()
    fn()
    return (time.time() - t0) * 1e6


def step_sweep(c):
    """Every decode GEMM of layer 0 + lm_head at T in 1..64 over the MMA decode configs (warps x prefetch) and the
    CUDA-core variant (T <= 4, W4A4); the fastest MMA config per (gemm, n-tile bucket) goes into the table. MMA
    configs must agree bit for bit (same per-element chain); CUDA-core is reported, never picked (not bit-equal)."""
    import model
    cu = c.eng.m.cuda
    o, d, dev = cu.ops, cu.d, cu.dev
    Ts = (1, 2, 4, 8, 16, 32, 64) if c.gpu else (1, 8)
    cfgs = [1, 1 | 16, 1 | 32, 1 | 64, 1 | 16 | 64, 1 | 32 | 64]
    L0 = cu.L[0]
    table, timing, cc, bad = {}, {}, {}, []
    for name in model.GEMMS:
        w, s, ws2 = (cu.lm if name == 'lm_head' else L0[name])
        for T in Ts:
            if name in ('qkvg', 'lm_head'):
                K = d.H
            elif name == 'o':
                K = d.nh * d.hd
            elif name == 'gu':
                K = d.H
            else:
                K = d.ffn
            a4 = name in ('gu', 'down')
            N = w.numel() // (K // 2)
            g = torch.Generator(device='cpu').manual_seed(T)
            if a4:
                x = torch.randn(T, K, generator=g).to(dev)
                ac = torch.empty(T, K // 2, dtype=torch.uint8, device=dev)
                asc = torch.empty(T, K // 16, dtype=torch.uint8, device=dev)
                gs = torch.empty(T, device=dev)
                if name == 'gu':
                    o.prenorm(x, torch.ones(K, device=dev), 1e-5, 2, None, ac, asc, gs)
                else:  # prenorm is compiled for H only; the down input comes from the SwiGLU act-quant
                    mb = x.to(torch.bfloat16)
                    o.down_act_quant(mb, mb.float().abs().view(T, K // 128, 128).amax(-1), ac, asc, gs)
                if name == 'gu':
                    out = torch.empty(T, N // 2, dtype=torch.bfloat16, device=dev)
                    amax = torch.empty(T, N // 256, device=dev)
                    call = lambda v: o.gemm_w4a4(w, s, ac, asc, gs, ws2, model.EPI_SWIGLU, out, amax, v)  # noqa
                else:
                    out, amax = torch.empty(T, N, device=dev), None
                    call = lambda v: o.gemm_w4a4(w, s, ac, asc, gs, ws2, model.EPI_PLAIN, out, None, v)  # noqa
            else:
                x = torch.randn(T, K, generator=g).to(dev, torch.bfloat16)
                out = torch.empty(T, N, device=dev)
                epi, sc = (model.EPI_SOFTCAP, d.softcap) if name == 'lm_head' else (model.EPI_PLAIN, 0.0)
                call = lambda v: o.gemm_w4a16(w, s, x, ws2, sc, epi, None, out, v)  # noqa
            best, ref = None, None
            for v in cfgs:
                try:
                    us = _bench(c, lambda: call(v), 20)
                except RuntimeError as e:  # (a config the shape doesn't allow: prefetch must divide K / 64)
                    timing[f'{name}:{T}:{v}'] = str(e)[:80]
                    continue
                timing[f'{name}:{T}:{v}'] = round(us, 1)
                got = out.clone()
                if ref is None:
                    ref = got
                elif not torch.equal(got, ref):
                    bad.append(f'{name} T={T} variant {v} != variant {cfgs[0]}')
                if best is None or us < best[0]:
                    best = (us, v)
            if a4 and T <= 4:
                cc[f'{name}:{T}'] = round(_bench(c, lambda: call(model.GEMM_CUDA_CORE), 20), 1)
            b = model.nt_bucket(T)
            key = f'{name}:{b}'
            if best and (key not in table or T == b):  # (the bucket's top T decides: it has the most n-tiles)
                table[key] = best[1]
    path = model.VARIANTS if c.gpu else os.path.join(c.tiny, 'gemm_variants.json')
    with open(path, 'w') as f:
        json.dump(dict(variants=table, timing_us=timing, cuda_core_us=cc, at=time.strftime('%Y-%m-%d %H:%M')), f,
                  indent=1)
    cu.variants = model.load_variants(path)
    cu.graphs.clear()
    cu.failed.clear()
    t0 = time.time()
    cu.capture_all()
    return not bad and not cu.failed, dict(table=table, mismatches=bad, cuda_core_us=cc, recapture_s=round(time.time() - t0, 1),
                                           path=os.path.relpath(path, ROOT))


def step_kl(c):
    """The engine's logits (CUDA path, all rows of each prompt, chunks of 512) vs ref.py's cached logits, the §10.4
    band. Media rows use the CPU engine's cached ViT features (data/kl_eng_edit.pt; the ViT kernels are the kernel
    matrix's) or ref's."""
    from tests import kl_gate
    import model
    e = c.eng
    if c.tiny:  # dry run: emu vs the CPU torch path on two random prompts (expected KL 0)
        cpu = model.Model(c.tiny, e.m.edit)
        from tests.test_phase2_engine import ids
        out = {}
        for n, p in (('a', ids(300, 1)), ('b', ids(700, 2))):
            le = _all_logits(c, torch.tensor(p))
            s = cpu.seq(__import__('kvpool').KVPool(1024, 'cpu', wid='x', cache_dir=None))
            assert s.pool.reserve(s.tbl, len(p))
            g = model.Rows(s, 0, p, logits='hidden')
            cpu.forward([g])
            k, t1 = kl_gate.kl_top1(cpu.logits(g.out), le)
            out[n] = dict(mean_kl=k.mean().item(), top1=t1.mean().item())
        return all(v['mean_kl'] < 1e-6 for v in out.values()), out
    prompts = [p for p in torch.load(os.path.join(ROOT, 'data/prompts.pt'), weights_only=False) if len(p['ids']) <= 2048]
    npath = os.path.join(ROOT, 'data', 'kl_noise_edit.json')
    if not os.path.exists(npath):
        return False, dict(error='no ref band (run tests/kl_gate.py first: data/kl_noise_edit.json)')
    noise = json.load(open(npath))
    epath = os.path.join(ROOT, 'data', 'kl_eng_edit.pt')
    engf = torch.load(epath) if os.path.exists(epath) else {}
    report, ok = {}, True
    for p in prompts:
        n = p['name']
        rp = os.path.join(ROOT, 'data', f'kl_ref_{n}_edit.pt')
        if not os.path.exists(rp) or n not in noise:
            report[n] = 'missing ref'
            ok = False
            continue
        rd = torch.load(rp)
        feats = (engf.get(n) or {}).get('feats')
        feats = feats if feats is not None else rd['feats']
        le = _all_logits(c, p['ids'], feats)
        keep = kl_gate.text_positions(p['ids'])
        k, t1 = kl_gate.kl_top1(rd['logits'], le)  # (CPU: [n, V] fp32 temporaries don't fit next to the pool)
        k, t1 = k[keep], t1[keep]
        band = list(noise[n].values())
        r = dict(mean_kl=k.mean().item(), max_kl=k.max().item(), top1=t1.mean().item(),
                 noise_mean_kl=max(b['mean_kl'] for b in band), noise_max_kl=max(b['max_kl'] for b in band),
                 noise_top1=min(b['top1'] for b in band))
        r['pass'] = (r['mean_kl'] <= kl_gate.MEAN_X * r['noise_mean_kl']  # max KL: informational (one position, too noisy)
                     and r['top1'] >= r['noise_top1'] - kl_gate.TOP1_PTS)
        ok &= r['pass']
        report[n] = r
        del rd, le
    return ok, report


def _all_logits(c, ids, feats=None, keep_from=0, nudge_seed=None, chunk=512):
    """Teacher-forced logits [n - keep_from, V] of a prompt (rows from keep_from) through the engine's CUDA forward
    (ring slot 0, chunks of `chunk`). nudge_seed (text prompts): every row's embedding replaced by Model.embed's
    (== the embed_rows op, bit-exact) nudged +-1 bf16 ulp (kl_gate.nudge), through the media path."""
    import model
    import ref
    e = c.eng
    s = model.Seq(e.pool, e.rings[0])
    assert e.pool.reserve(s.tbl, len(ids))
    out = []
    pads = (ids == ref.IMAGE_PAD) | (ids == ref.VIDEO_PAD)
    try:
        for a in range(0, len(ids), chunk):
            b = min(len(ids), a + chunk)
            media = None
            if nudge_seed is not None:
                from tests.kl_gate import nudge
                x = e.m.embed(ids[a:b].tolist())
                media = (torch.ones(b - a, dtype=torch.bool), nudge(x, nudge_seed * 7919 + a))
            elif feats is not None and pads[a:b].any():
                off = int(pads[:a].sum())
                media = (pads[a:b], feats[off:off + int(pads[a:b].sum())])
            g = model.Rows(s, a, ids[a:b].tolist(), logits='all' if b > keep_from else None, media=media)
            e.m.forward([g])
            if b > keep_from:
                out.append(g.out[max(0, keep_from - a):].float().cpu())
        return torch.cat(out)
    finally:
        e.pool.release(s.tbl)


def _env(**kv):
    from tests.gpu_kernels import env
    return env(**kv)


def _fp8_mode():
    return int(os.environ.get('MG_ATTN_FP8') or 1)  # (the fp8 window sets MG_ATTN_FP8=1 for the whole run)


def step_kl8(c):
    """fp8 prefill attention accuracy gate (§10.4 band, edit on; ARCHITECTURE §6 "fp8 prefill attention"): the
    engine's teacher-forced logits with MG_ATTN_FP8 = 0 (bf16), 1 (QK^T + P V in e4m3) and 2 (P V only) vs ref.py on
    the short prompts and long16k (16.5k tokens, scored on its last kl_gate.TAIL positions; ref + band before the
    window: `tests/kl_gate.py long16k --ref-only`). Pass: mode 1 within the band on every prompt (0 / 2 reported)."""
    from tests import kl_gate
    import model
    e = c.eng
    if c.tiny:  # dry run: the emulated CUDA path == the CPU torch path with fp8 on (both kref.attn_prefill_fp8)
        cpu = model.Model(c.tiny, e.m.edit)
        from tests.test_phase2_engine import ids
        out = {}
        for mode in (1, 2):
            with _env(MG_ATTN_FP8=mode):
                p = ids(700, mode)
                le = _all_logits(c, torch.tensor(p))
                s = cpu.seq(__import__('kvpool').KVPool(1024, 'cpu', wid='x', cache_dir=None))
                assert s.pool.reserve(s.tbl, len(p))
                g = model.Rows(s, 0, p, logits='hidden')
                cpu.forward([g])
                k, t1 = kl_gate.kl_top1(cpu.logits(g.out), le)
            out[mode] = dict(mean_kl=k.mean().item(), top1=t1.mean().item())
        return all(v['mean_kl'] < 1e-6 for v in out.values()), out
    prompts = [p for p in torch.load(os.path.join(ROOT, 'data/prompts.pt'), weights_only=False)
               if len(p['ids']) <= 2048]  # (long context: step kl8long, a GPU band)
    noise = json.load(open(os.path.join(ROOT, 'data', 'kl_noise_edit.json')))
    epath = os.path.join(ROOT, 'data', 'kl_eng_edit.pt')
    engf = torch.load(epath) if os.path.exists(epath) else {}
    report, ok = {}, True
    for p in prompts:
        n = p['name']
        rp = os.path.join(ROOT, 'data', f'kl_ref_{n}_edit.pt')
        if not os.path.exists(rp) or n not in noise or len(noise[n]) < len(kl_gate.SEEDS):
            report[n] = 'missing ref / band (tests/kl_gate.py %s --ref-only)' % n
            ok = False
            continue
        rd = torch.load(rp)
        t0 = rd.get('tail', 0)
        assert t0 == kl_gate.tail_from(p) and len(rd['logits']) == len(p['ids']) - t0
        feats = (engf.get(n) or {}).get('feats')
        feats = feats if feats is not None else rd['feats']
        keep = kl_gate.text_positions(p['ids'])[t0:]
        band = list(noise[n].values())
        r = dict(tokens=len(p['ids']), scored=int(keep.sum()), noise_mean_kl=max(b['mean_kl'] for b in band),
                 noise_top1=min(b['top1'] for b in band))
        for mode in (0, 1, 2):
            with _env(MG_ATTN_FP8=mode):
                le = _all_logits(c, p['ids'], feats, keep_from=t0)
            k, t1 = kl_gate.kl_top1(rd['logits'], le)
            k, t1 = k[keep], t1[keep]
            m = dict(mean_kl=k.mean().item(), max_kl=k.max().item(), top1=t1.mean().item(),
                     mean_pct=100 * sum(b['mean_kl'] < k.mean().item() for b in band) / len(band))
            m['pass'] = (m['mean_kl'] <= kl_gate.MEAN_X * r['noise_mean_kl']
                         and m['top1'] >= r['noise_top1'] - kl_gate.TOP1_PTS)
            r[f'mode{mode}'] = m
            del le
        ok &= r['mode1']['pass']
        report[n] = r
        print(n, json.dumps(r, default=lambda x: round(x, 5)), flush=True)
        del rd
    return ok, report


LONG_TAIL, LONG_SEEDS = 2048, tuple(range(1, 9))  # (8 seeds, as the CPU short-prompt band)
# window r7b: the ~64k / ~128k texts are frozen here (the repo's own source, which kept changing: the 64k band read
# 0.136 / 0.0876 / 0.0531 in three windows). Built once by _long_docs from the tree, then always loaded (gitignored).
LONG_DOCS = os.path.join(ROOT, 'data', 'kl8long_docs.json')
LONG_Q = '\n\nWhich file above defines the attention kernels, and what do they do?'


def _long_docs(tok, sizes, more=False):
    """{name: document} for (name, target tokens) in sizes: sorted source files concatenated to ~target tokens (more:
    then CUTLASS's headers under third_party/cutlass/include, for the ~1M doc: the tree alone is ~650k tokens)."""
    files = sorted(os.path.join(dp, f) for dp, _, fs in os.walk(ROOT) for f in fs
                   if f.endswith(('.py', '.cuh', '.md'))
                   and not any(x in dp for x in ('third_party', '.venv', 'build', 'logs')))
    if more:
        inc = os.path.join(ROOT, 'third_party', 'cutlass', 'include')
        files += sorted(os.path.join(dp, f) for dp, _, fs in os.walk(inc) for f in fs if f.endswith(('.h', '.hpp')))
    docs = {}
    for name, target in sizes:
        parts, n = [], 0
        for f in files:
            t = open(f, errors='replace').read()
            parts.append(f'=== {os.path.relpath(f, ROOT)} ===\n{t}')
            n += len(tok.encode(t)) + 8
            if n >= target:
                break
        doc = '\n\n'.join(parts)
        docs[name] = doc[:int(len(doc) * min(1.0, target / n))]  # (~target tokens: cut the text, keep the question)
    return docs


BOOK_DIR = os.environ.get('MG_KL8LONG_BOOKS', os.path.join(ROOT, 'data', 'books'))
# Project Gutenberg plain texts (public domain in the US; the PG header / license footer stripped, as the PG license
# allows for texts used without the trademark): Pride and Prejudice (1342) is the anchor, the rest fill.
BOOKS = (1342, 2701, 1400, 98, 766, 145, 2600, 1399)
BOOK_Q = '\n\nWho does Elizabeth Bennet marry at the end of the first novel above, and why did she first refuse him?'


def _pg_text(i):
    t = open(os.path.join(BOOK_DIR, f'pg{i}.txt'), encoding='utf-8', errors='replace').read()
    a, b = t.find('*** START OF'), t.find('*** END OF')
    return t[t.find('\n', a) + 1:b].strip() if a >= 0 and b > a else t


def _book_doc(tok, target, tail_chars=12000):
    """~target tokens of natural prose whose scored tail depends on far context: the anchor novel without its last
    tail_chars, then whole other novels (cut to fit), then the anchor's last tail_chars (its ending: names, plot and
    style from ~1M tokens back, not copyable text), then BOOK_Q."""
    anchor = _pg_text(BOOKS[0])
    head, tail = anchor[:-tail_chars], anchor[-tail_chars:]
    n = len(tok.encode(head)) + len(tok.encode(tail)) + 64
    fill = []
    for i in BOOKS[1:]:
        t = _pg_text(i)
        m = len(tok.encode(t))
        if n + m > target:
            t = t[:int(len(t) * (target - n) / m)]
            fill.append(t)
            break
        fill.append(t)
        n += m
    return '\n\n'.join([head] + fill) + '\n\n[The first novel, concluded.]\n\n' + tail


def _long_prompts(c):
    """long16k (data/prompts.pt) and the frozen ~64k / ~128k prompts (data/kl8long_docs.json; tiny: ~1k / ~2k built
    from the tree), as one user turn with a question at the end."""
    tok = c.eng.tok
    out = [('long16k', [p for p in torch.load(os.path.join(ROOT, 'data/prompts.pt'), weights_only=False)
                        if p['name'] == 'long16k'][0]['ids'])] if c.gpu else []
    if not c.gpu:
        docs = _long_docs(tok, (('long1k', 1000), ('long2k', 2000)))
    elif os.path.exists(LONG_DOCS):
        docs = json.load(open(LONG_DOCS))
    else:
        docs = _long_docs(tok, (('long64k', 64000), ('long128k', 128000)))
        with open(LONG_DOCS, 'w') as f:
            json.dump(docs, f)
    if c.gpu and os.environ.get('MG_KL8LONG_256', '0') != '0' and 'long256k' not in docs:  # (sparse: a 256k point,
        docs.update(_long_docs(tok, (('long256k', 256000),)))  # frozen like the others once built)
        with open(LONG_DOCS, 'w') as f:
            json.dump(docs, f)
    if c.gpu and os.environ.get('MG_KL8LONG_256', '0') == '0':
        docs.pop('long256k', None)
    if c.gpu and os.environ.get('MG_KL8LONG_512', '0') != '0':  # (sparse r3: a ~512k point, frozen apart from the
        p512 = LONG_DOCS.replace('.json', '_512k.json')       # others so their file stays as it was)
        if not os.path.exists(p512):
            with open(p512, 'w') as f:
                json.dump(_long_docs(tok, (('long512k', 512000),)), f)
        docs.update(json.load(open(p512)))
    if c.gpu and os.environ.get('MG_KL8LONG_1M', '0') != '0':  # (sparse r4: a ~1M point, 1,000,000 tokens of text)
        p1m = LONG_DOCS.replace('.json', '_1m.json')
        if not os.path.exists(p1m):
            with open(p1m, 'w') as f:
                json.dump(_long_docs(tok, (('long1m', 1000000),), more=True), f)
        docs.update(json.load(open(p1m)))
    if c.gpu and os.environ.get('MG_KL8LONG_BOOK1M', '0') != '0':  # (sparse r5: natural prose, far-context tail)
        pb = LONG_DOCS.replace('.json', '_book1m.json')
        if not os.path.exists(pb):
            with open(pb, 'w') as f:
                json.dump({'book1m': _book_doc(tok, 1000000)}, f)
        docs.update(json.load(open(pb)))
    if c.gpu and os.environ.get('MG_KL8LONG_ONLY'):  # (only these docs, e.g. long512k,long1m)
        keep = set(os.environ['MG_KL8LONG_ONLY'].split(','))
        out = [o for o in out if o[0] in keep]
        docs = {k: v for k, v in docs.items() if k in keep}
    out += [(name, prompt_ids(tok, doc + (BOOK_Q if name.startswith('book') else LONG_Q))) for name, doc in docs.items()]
    return [(n, torch.as_tensor(i)) for n, i in out]


# prefill perf r3: an entry 'Np' scores MG_ATTN_FP8X=N with MG_PROJ_FP8=1 (e4m3 q|k|v|gate / o_proj prefill rows);
# cold prefill r11: 'Ns' with MG_ATTN_SLIDE8=1 (fp8 sliding prefill attention), 'Nps' both;
# sparse global attention: 'NkK' (e.g. 10k256) with MG_SPARSE=1, MG_SPARSE_PAGES=K from MG_KL8LONG_SPARSE_FROM keys
# (default 8,192: every scored row of every prompt goes sparse); the engine must load with MG_SPARSE=1
LONG_FP8X = tuple(x.strip() for x in os.environ.get('MG_KL8LONG_FP8X', '3,7,8').split(',') if x.strip())


def _long_env(x):
    """MG_* switches of one LONG_FP8X entry; 'NkK@V' adds the selection variant V, the space-separated KEY=VALUE list
    in env MG_SV_<V> (sparse r2, window_sparse.sh)."""
    x, _, v = x.partition('@')
    x, _, k = x.partition('k')
    kv = dict(MG_ATTN_FP8=1, MG_ATTN_FP8X=int(x.rstrip('ps')), MG_PROJ_FP8=int('p' in x), MG_ATTN_SLIDE8=int('s' in x),
              MG_SPARSE=int(bool(k)))
    if k:
        kv.update(MG_SPARSE_PAGES=int(k), MG_SPARSE_FROM=int(os.environ.get('MG_KL8LONG_SPARSE_FROM', 8192)),
                  MG_SPARSE_RECENT=2048, MG_SPARSE_SINK=1, MG_SPARSE_SCORE=0, MG_SPARSE_SUB=0, MG_SPARSE_FRAC=0,
                  MG_SPARSE_QB=128, MG_SPARSE_HEADS=0)
        kv.update(dict(a.split('=', 1) for a in os.environ.get(f'MG_SV_{v}', '').split()) if v else {})
    return kv


def step_kl8long(c):
    """fp8 prefill attention at long context on the GPU (the CPU long16k ref is too slow): teacher-forced logits of
    long16k / ~64k / ~128k prompts, scored on their last LONG_TAIL text positions, fp8 mode 1 under each MG_ATTN_FP8X
    of LONG_FP8X (MG_KL8LONG_FP8X, default 3,7,8) vs the bf16 GPU engine. Band (§10.4 rule on the GPU): the bf16
    engine with its embeddings nudged +-1 bf16 ulp under LONG_SEEDS vs plain bf16 (deterministic kernels: the nudge
    is the only noise). Pass (each variant): mean KL <= 1.05 x the worst seed mean and top-1 >= the lowest seed top-1
    - 2 points on every prompt; mean_pct = share of seeds with a lower mean KL."""
    from tests import kl_gate
    e = c.eng
    report, ok = {}, True
    ch = e.chunk if c.gpu else 512
    for name, ids in _long_prompts(c):
        t0 = max(0, len(ids) - LONG_TAIL)
        keep = kl_gate.text_positions(ids)[t0:]
        t = time.perf_counter()
        with _env(MG_ATTN_FP8=0, MG_PROJ_FP8=0, MG_ATTN_SLIDE8=0, MG_SPARSE=0):
            base = _all_logits(c, ids, keep_from=t0, chunk=ch)

        def score(le, ref=base):
            k, t1 = kl_gate.kl_top1(ref, le)
            return dict(mean_kl=k[keep].mean().item(), max_kl=k[keep].max().item(), top1=t1[keep].mean().item())
        band = []
        # (sparse r3: the ~512k doc's bf16 band from MG_KL8LONG_SEEDS_512 seeds, default 4: ~4 min a bf16 run)
        nsd = {'long512k': int(os.environ.get('MG_KL8LONG_SEEDS_512', 4)),  # (bf16 ~4.5 min a run at 512k, ~15.5 at 1M)
               'long1m': int(os.environ.get('MG_KL8LONG_SEEDS_1M', 2)),
               'book1m': int(os.environ.get('MG_KL8LONG_SEEDS_1M', 2))}.get(name, len(LONG_SEEDS))
        for sd in LONG_SEEDS[:nsd]:
            with _env(MG_ATTN_FP8=0, MG_PROJ_FP8=0, MG_ATTN_SLIDE8=0, MG_SPARSE=0):
                band.append(score(_all_logits(c, ids, keep_from=t0, nudge_seed=sd, chunk=ch)))
        r = dict(tokens=len(ids), scored=int(keep.sum()), noise_mean_kl=max(b['mean_kl'] for b in band),
                 noise_top1=min(b['top1'] for b in band), seeds=band)
        for x in LONG_FP8X:  # window r7b: every fp8 variant against the same band (mean_pct: seeds it beats)
            with _env(**_long_env(x)):
                m = score(_all_logits(c, ids, keep_from=t0, chunk=ch))
            m['mean_pct'] = 100 * sum(b['mean_kl'] < m['mean_kl'] for b in band) / len(band)
            m['pass'] = (m['mean_kl'] <= kl_gate.MEAN_X * r['noise_mean_kl']
                         and m['top1'] >= r['noise_top1'] - kl_gate.TOP1_PTS)
            r[f'fp8x{x}'] = m
            ok &= m['pass'] or not c.gpu  # (tiny: random weights, only that it runs)
        r['s'] = round(time.perf_counter() - t, 1)
        report[name] = r
        print(name, json.dumps(r, default=lambda x: round(x, 5)), flush=True)
        del base
        c.free()
    return ok, report


def step_copy(c):
    """~60k-token copy task (greedy, effort low): 800 numbered records of random words, the model repeats one record
    at ~40% depth verbatim. Runs with MG_ATTN_FP8=0 and with the window's mode (prefix cache dropped before each run,
    so neither reuses the other's K/V). Pass: the fp8 answer holds the record exactly whenever the bf16 answer does
    (answers equal: reported)."""
    import random
    e = c.eng
    tok = e.tok
    rng = random.Random(4242)
    words = ('amber basalt cedar delta ember fjord granite harbor iris juniper kelp lumen marble nectar onyx pewter '
             'quartz raven sable tundra umber velvet willow xenon yarrow zephyr').split()
    nrec = 800 if c.gpu else 12  # (~60.7k tokens)
    recs = [f'Record {i:04d}: ' + ' '.join(rng.choice(words) for _ in range(40))
            + f' (checksum {rng.randrange(10**6):06d}).' for i in range(nrec)]
    tgt = int(nrec * 0.4)
    q = ('\n'.join(recs) + f'\n\nRepeat Record {tgt:04d} exactly as written above, from "Record {tgt:04d}:" to its '
         'checksum, and nothing else.')
    ids = prompt_ids(tok, q)
    out = {}
    for mode in (_fp8_mode(), 0):
        e.pool._evict(len(e.pool.evict))  # (no prefix reuse across the two runs)
        with _env(MG_ATTN_FP8=mode, **({} if mode else dict(MG_PROJ_FP8=0, MG_ATTN_SLIDE8=0, MG_SPARSE=0))):  # (bf16,
            # dense reference)
            t0 = time.perf_counter()
            r = drive(e, [request(e, ids, 1024 if c.gpu else 4, temperature=0.0)], chunk=e.chunk)[0]
            sync(c)
        ans = ''.join(r.text)
        out[mode] = dict(s=round(time.perf_counter() - t0, 1), exact=recs[tgt] in ans, answer=ans[-400:])
        c.free()
    f8, b16 = out[_fp8_mode()], out[0]
    res = dict(tokens=len(ids), target=recs[tgt], fp8=f8, bf16=b16, answers_equal=f8['answer'] == b16['answer'])
    return (f8['exact'] or not b16['exact']) if c.gpu else True, res


def step_tokens(c):
    """Greedy tokens, CUDA path vs the CPU kref path (batched, 2 short prompts x 8 tokens). A divergence passes only
    where the CPU path's top-2 gap at that step is < GAP (rounding noise between two valid W4A4 executions)."""
    e = c.eng
    ref = prepare_tokens(c) if c.tiny or not os.path.exists(TOKENS_REF) else torch.load(TOKENS_REF)
    if ref is None:
        return False, dict(error=f'no reference: run --prepare before the window ({TOKENS_REF})')
    rs = drive(e, [request(e, p, len(t), temperature=0.0, raw=True) for p, t in zip(ref['prompts'], ref['tokens'])])
    out, ok = [], True
    for r, want, gaps in zip(rs, ref['tokens'], ref['gaps']):
        first = next((i for i, (a, b) in enumerate(zip(r.out, want)) if a != b), None)
        good = first is None or gaps[first] < GAP
        ok &= good
        out.append(dict(got=r.out, want=want, first_diff=first, gap=None if first is None else gaps[first], ok=good))
    return ok, out


def prepare_tokens(c):
    """CPU kref path reference: greedy tokens + the top-2 gap of every sampled row (batched: one weight pass per
    step). Real model: ~20 min on 4 threads (run before the window)."""
    from engine import Engine
    e = Engine(model_dir(c), edit=edit_path(c), cache_dir=None, drafter='', device='cpu',
               **(dict(pool_tokens=1 << 15, slots=4) if c.tiny else dict(pool_tokens=1 << 14, slots=2)))
    prompts = [prompt_ids(e.tok, t) for t in SHORT[:2]]
    gaps = {}
    orig = type(e).sample

    def spy(r, x):
        v = x.float().topk(2).values
        gaps.setdefault(id(r), []).append(float(v[0] - v[1]))
        return orig(r, x)
    e.sample = spy
    rs = drive(e, [request(e, p, 8, temperature=0.0, raw=True) for p in prompts])
    out = dict(prompts=prompts, tokens=[r.out for r in rs], gaps=[gaps[id(r)] for r in rs])
    if not c.tiny:
        os.makedirs(REF_DIR, exist_ok=True)
        torch.save(out, TOKENS_REF)
    return out


def step_batched(c):
    """4 requests (greedy, seeded top-k/top-p, seeded min-p, greedy + logprobs) alone and batched: same tokens; a
    seeded request with its own output as the copy prediction (verify rows): == plain."""
    from tests.test_phase2_engine import ids
    e = c.eng
    n = 24 if c.gpu else 6
    specs = [dict(temperature=0.0), dict(temperature=1.0, top_k=40, top_p=0.75, seed=3),
             dict(temperature=0.5, min_p=0.125, seed=4), dict(temperature=0.0, logprobs=2)]
    prompts = [ids(80 + 40 * i, 20 + i) for i in range(4)]
    alone = [drive(e, [request(e, p, n, raw=True, **sp)])[0].out for p, sp in zip(prompts, specs)]
    rep0 = e.m.cuda.replays
    batched = [r.out for r in drive(e, [request(e, p, n, raw=True, **sp) for p, sp in zip(prompts, specs)])]
    r = request(e, prompts[1], n, raw=True, **specs[1])
    r.prediction = list(alone[1])
    spec = drive(e, [r])[0].out
    res = dict(alone_eq_batched=[a == b for a, b in zip(alone, batched)], spec_eq_plain=spec == alone[1],
               replays=e.m.cuda.replays - rep0, host_sampled=e.samp.host)
    return all(res['alone_eq_batched']) and res['spec_eq_plain'] and res['replays'] > 0, res


def prepare_drafter(c):
    """CPU reference for step_drafter: the kref path's taps of 2 short prompts (forward(taps=True), kept as the bf16
    the drafter's fc reads) and RingDrafter's drafts at 3 anchors inside each prompt (teacher-forced: the anchor is
    the prompt's own next token), greedy and T = 1 (coupled Gumbel). Real model: ~10 min on 4 threads."""
    import model
    from engine import Engine
    e = Engine(model_dir(c), edit=edit_path(c), cache_dir=None, device='cpu',
               **(dict(pool_tokens=1 << 15, slots=4) if c.tiny else dict(pool_tokens=1 << 14, slots=2)))
    assert e.dr is not None, 'no drafter (MG_DRAFTER / <model>-assistant)'
    out = []
    for text in SHORT[:2]:
        ids = prompt_ids(e.tok, text)
        s = model.Seq(e.pool, dring=e.dr.ring())
        assert e.pool.reserve(s.tbl, len(ids))
        g = model.Rows(s, 0, ids, tap=True)
        e.m.forward([g])
        taps, rounds, dn = g.taps.to(torch.bfloat16), [], 0
        for m in (len(ids) - 13, len(ids) - 7, len(ids) - 1):
            e.dr.extend([(s, dn, taps[dn:m].float())])
            dn = m
            for temp, seed in ((0.0, 0), (1.0, 11)):
                d = e.dr.draft([(s, ids[m], temp, seed, m)], 15)[0]
                rounds.append(dict(m=m, x0=ids[m], temp=temp, seed=seed, ids=d.ids, conf=d.conf))
        e.pool.release(s.tbl)
        out.append(dict(ids=ids, taps=taps, rounds=rounds))
    if not c.tiny:
        os.makedirs(REF_DIR, exist_ok=True)
        torch.save(out, DRAFTER_REF)
    return out


def step_drafter(c):
    """cuda drafter: CudaDrafter fed the CPU reference's taps (written into the tap buffer, extended in place) drafts
    what RingDrafter drafted, greedy and T = 1 (>= DRAFT_EQ of the draft tokens; a round may differ only from a row
    the CPU drafter itself was unsure of, conf < DRAFT_CONF); then one code prompt at B = 1, spec on vs off: same
    tokens, spec tok/s."""
    import model
    e = c.eng
    if type(e.dr).__name__ != 'CudaDrafter':
        return False, dict(error=f'no GPU drafter ({type(e.dr).__name__})')
    ref = prepare_drafter(c) if c.tiny or not os.path.exists(DRAFTER_REF) else torch.load(DRAFTER_REF)
    cu, eq, tot, rounds = e.m.cuda, 0, 0, []
    for pr in ref:
        s, dn = model.Seq(e.pool, ring=e.rings[0], dring=e.drings[0]), 0
        for rd in pr['rounds']:
            m = rd['m']
            if m > dn:  # (as a forward would leave them: taps rows + their positions, then the extend)
                k = m - dn
                cu.dtaps[:k].copy_(pr['taps'][dn:m])
                cu.dm['pos'][:k].copy_(torch.arange(dn, m, dtype=torch.int32))
                cu.last, cu.last_T = (0, 0, k), k
                e.dr.extend([(s, dn, cu.dtaps[:k])])
                dn = m
            d = e.dr.draft([(s, rd['x0'], rd['temp'], rd['seed'], m)], 15)[0]
            n = sum(a == b for a, b in zip(d.ids, rd['ids']))
            f = next((i for i, (a, b) in enumerate(zip(d.ids, rd['ids'])) if a != b), None)
            eq, tot = eq + n, tot + len(rd['ids'])
            rounds.append(dict(m=m, temp=rd['temp'], equal=n, first_diff=f,
                               cpu_conf=None if f is None else round(rd['conf'][f], 3),
                               ok=f is None or rd['conf'][f] < DRAFT_CONF))
        e.pool.release(s.tbl)
    res = dict(draft_tokens_equal=round(eq / max(tot, 1), 4), rounds=rounds)
    ids, n = prompt_ids(e.tok, CODE), 256 if c.gpu else 6
    outs = {}
    for flag in (True, False):
        e.spec = flag
        sync(c)
        t0 = time.perf_counter()
        r = drive(e, [request(e, ids, n, temperature=0.0)])[0]
        sync(c)
        outs[flag] = r.out
        res['spec_tok_s' if flag else 'plain_tok_s'] = round(len(r.out) / (time.perf_counter() - t0), 1)
    e.spec = False
    res.update(spec_eq_plain=outs[True] == outs[False], drafter_replays=cu.dreplays, drafter_eager=cu.deager)
    ok = res['draft_tokens_equal'] >= DRAFT_EQ and all(x['ok'] for x in rounds) and res['spec_eq_plain']
    return ok, res


class _G:
    """A decode-block row group without a request (synthetic-KV timing)."""
    buffered, logits, media, tap, taps, tree = True, 'last', None, False, None, None

    def __init__(self, j, seq, pos0):
        self.brow, self.seq, self.pos0, self.hids, self.ids = j, seq, pos0, [1000 + j], [1000 + j]


def _synthetic(c, B, ctx):
    """B decode groups at position ctx whose page tables cycle over random pool pages (rings slots 0..B-1)."""
    from types import SimpleNamespace
    import kvpool
    e = c.eng
    pool = e.pool
    if not getattr(c, '_filled', False):  # (random bytes under cached pages: drop the GPU tree and parks first)
        pool.release_parked()
        pool._evict(len(pool.evict))
        for t in pool.t.values():  # (in place: a randint temporary the size of the K pages was window A #5's
            kvpool._u8(t).random_(0, 120)  # 3.25 GiB VRAM dip, cached by the allocator for every later step)
        e.rings.normal_()
        if getattr(e.m.cuda, 'sp', False):  # (sparse global attention: summaries of the random pages)
            e.m.cuda.summarize([(p, 256) for p in range(1, pool.n)])
        c._filled = True
    pages = torch.arange(ctx // 256 + 1) % (pool.n - 1) + 1
    gs = []
    for j in range(B):
        e.buf.tbl[j].zero_()
        e.buf.tbl[j, :len(pages)].copy_(pages)
        gs.append(_G(j, SimpleNamespace(pool=pool, tbl=SimpleNamespace(t=e.buf.tbl[j]), ring=e.rings[j]), ctx))
    return gs


def step_decode(c):
    """Decode step (graph replay + device sampling + token readback) at B = 1 / 2 / 4 on synthetic KV: tok/s."""
    e = c.eng
    cu = e.m.cuda
    ctxs = {'short': 512, '128k': 131072, '1M': (1 << 20) - 64} if c.gpu else {'short': 64, '4k': 4096}
    out, ok = {}, True
    for name, ctx in ctxs.items():
        for B in (1, 2, 4):
            if B > e.slots or ctx >= e.max_ctx:
                continue
            gs = _synthetic(c, B, ctx)
            L = cu.logits_buf

            def stepf():
                e.m.forward(gs)
                Bk, W, _ = cu.last
                cu.ops.sample(L[:Bk * W], *_greedy_args(c, Bk * W))
                if c.gpu:
                    e.samp.htok[:Bk * W].copy_(e.samp.tok[:Bk * W], non_blocking=True)
            us = _wall(c, stepf, 30 if c.gpu else 1)
            c.free()
            out[f'{name} B={B}'] = dict(ms=round(us / 1e3, 3), tok_s=round(B / (us / 1e6), 1),
                                       graph=cu.last[:2] in cu.graphs)
            ok &= out[f'{name} B={B}']['graph']
    return ok, out


def _greedy_args(c, n):
    s = c.eng.samp
    if not hasattr(c, '_gargs') or c._gargs[0] < n:
        dev = c.eng.m.cuda.dev
        z = lambda dt, v: torch.full((s.n,), v, dtype=dt, device=dev)  # noqa: E731
        c._gargs = (s.n, z(torch.float32, 0.0), z(torch.float32, 1.0), z(torch.int32, 0), z(torch.float32, 0.0),
                    z(torch.float32, 1.0), z(torch.float32, 0.0), z(torch.float32, 0.0), z(torch.int64, 0),
                    z(torch.int64, 0))
    a = c._gargs
    return (a[1][:n], a[2][:n], a[3][:n], a[4][:n], a[5][:n], a[6][:n], a[7][:n], a[8][:n], a[9][:n], None, None,
            None, None, None, None, s.tok[:n], None, None, None, None)


def _wall(c, fn, reps):
    fn()
    sync(c)
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
        sync(c)
    return (time.perf_counter() - t0) / reps * 1e6


def step_prefill(c):
    """2,048-row chunks (eager) at contexts 0 / 32k / 128k on synthetic KV, and a cold 8k prompt end to end."""
    import model
    from tests.test_phase2_engine import ids
    e = c.eng
    out = {}
    n = 2048 if c.gpu else 128
    for ctx in ((0, 32768, 131072) if c.gpu else (0, 1024)):
        gs = _synthetic(c, 1, ctx)
        s = model.Seq(e.pool, e.rings[0])
        s.tbl.t[:len(gs[0].seq.tbl.t)].copy_(gs[0].seq.tbl.t.long())
        g = model.Rows(s, ctx, list(range(1000, 1000 + n)), logits='last')
        us = _wall(c, lambda: e.m.forward([g]), 3 if c.gpu else 1)
        out[f'chunk at {ctx}'] = dict(s=round(us / 1e6, 3), tok_s=round(n / (us / 1e6)))
    p = ids(8192 if c.gpu else 600, 3)
    t0 = time.perf_counter()
    drive(e, [request(e, p, 1, raw=True, temperature=0.0)], chunk=e.chunk)
    sync(c)
    dt = time.perf_counter() - t0
    out['cold prompt'] = dict(tokens=len(p), s=round(dt, 2), tok_s=round(len(p) / dt))
    return True, out


def step_vision(c):
    """A max image (grid 1 x 128 x 128 = 16,384 patches; tiny: 1 x 4 x 6) through Model.vision on the device: time,
    LM rows, the VRAM transient (the step's peak_gib)."""
    grid = (1, 128, 128) if c.gpu else (1, 4, 6)
    px = torch.rand(grid[0] * grid[1] * grid[2], 1176, generator=torch.Generator().manual_seed(1))
    m = c.eng.m
    m.vision(px, grid, False)  # (warm)
    sync(c)
    t0 = time.perf_counter()
    out = m.vision(px, grid, False)
    sync(c)
    ok = bool(torch.isfinite(out).all()) and out.shape[0] == grid[1] * grid[2] // 4
    return ok, dict(s=round(time.perf_counter() - t0, 3), rows=out.shape[0], patches=px.shape[0])


def step_needle(c):
    """Two prompts of ~256k tokens (tiny: ~2k), the same haystack with a different needle at 50% / 90% depth: greedy,
    effort low; the answer must contain the needle's number (tiny: random weights, only that it runs)."""
    e = c.eng
    tok = e.tok
    target = (256 * 1024 - 2048) if c.gpu else 1500
    lines, i = [], 0
    filler = ['The committee met on day {i} and discussed the harbor budget at length.',
              'Record {i}: the weather station logged mild wind and scattered clouds.',
              'In chapter {i}, the traveler crossed another quiet valley before dusk.']
    n_tok = 0
    while n_tok < target:
        s = filler[i % 3].format(i=i)
        lines.append(s)
        n_tok += len(tok.encode(s + '\n'))
        i += 1
    out, ok = [], True
    for depth, num in ((0.5, 7316492), (0.9, 5520871)):
        k = int(len(lines) * depth)
        doc = '\n'.join(lines[:k] + [f'Important: the secret code is {num}.'] + lines[k:])
        q = doc + '\n\nWhat is the secret code mentioned in the document above? Reply with the number only.'
        ids = prompt_ids(tok, q)
        t0 = time.perf_counter()
        r = drive(e, [request(e, ids, 512 if c.gpu else 4, temperature=0.0)], chunk=e.chunk)[0]
        sync(c)
        ans = ''.join(r.text)
        hit = str(num) in ans
        ok &= hit or not c.gpu
        out.append(dict(tokens=len(ids), depth=depth, s=round(time.perf_counter() - t0, 1), answer=ans[-200:],
                        hit=hit))
        c.free()
    return ok, out


def step_vram(c):
    """Lowest free VRAM seen across the steps (>= 1.5 GiB) and the allocator peak."""
    if not c.gpu:
        return True, {}
    c.free()
    steps = {n: (v.get('free_gib'), v.get('peak_gib')) for n, v in c.res.items() if 'free_gib' in v}
    r = dict(min_free_gib=round(c.free_min / 2 ** 30, 2), peak_allocated_gib=round(c.peak / 2 ** 30, 2),
             free_and_peak_gib_by_step=steps)
    return c.free_min >= FREE_MIN, r


FN = {n: globals()['step_' + n] for n, _ in STEPS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--prepare', action='store_true')
    ap.add_argument('--prepare-drafter', action='store_true')
    ap.add_argument('--tiny')
    ap.add_argument('--keep-going', action='store_true')
    ap.add_argument('-k', nargs='*')
    ap.add_argument('--out', help='results JSON (default data/window_a_engine.json)')
    a = ap.parse_args()
    steps = [(n, t) for n, t in STEPS if (n in a.k if a.k else n not in OPT_IN) or n == 'load']
    if a.list:
        for n, t in steps:
            print(f'{n:8s} ~{t:4d} s   {FN[n].__doc__.strip().splitlines()[0] if FN[n].__doc__ else ""}')
        print(f'{len(steps)} steps, ~{sum(t for _, t in steps) / 60:.0f} min on the GPU (+ the kernel matrix)')
        return 0
    torch.set_num_threads(int(os.environ.get('MG_THREADS', 4)))
    if a.prepare:
        t0 = time.time()
        r = prepare_tokens(Ctx(None))
        print(f'reference tokens {r["tokens"]} ({time.time() - t0:.0f} s) -> {TOKENS_REF}')
        return 0
    if a.prepare_drafter:
        t0 = time.time()
        r = prepare_drafter(Ctx(None))
        n = sum(len(p['rounds']) for p in r)
        print(f'drafter reference: {n} rounds ({time.time() - t0:.0f} s) -> {DRAFTER_REF}')
        return 0
    if a.tiny:
        from tests import tiny
        if not os.path.exists(os.path.join(a.tiny, 'config.json')):
            tiny.make(a.tiny)
        if not os.path.exists(os.path.join(a.tiny + '-assistant', 'config.json')):
            tiny.make_drafter(a.tiny + '-assistant')
    else:
        import musegine_ext as me
        if not me.available():
            print(f'SKIP: no GPU or extension not loadable ({me.load_error()})')
            return 0
    c = Ctx(a.tiny)
    bad = 0
    with torch.no_grad():
        for n, _ in steps:
            t0 = time.time()
            if c.gpu and c.eng is not None:
                a0, c.peak = torch.cuda.memory_allocated(), max(c.peak, torch.cuda.max_memory_allocated())
                torch.cuda.reset_peak_memory_stats()
            try:
                ok, r = FN[n](c)
            except Exception as e:
                ok, r = False, dict(exception=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-2000:])
            c.res[n] = dict(ok=ok, seconds=round(time.time() - t0, 1), result=r)
            if c.gpu and c.eng is not None and n != 'vram':  # which step moved free VRAM (window A #5: 0.45 GiB)
                pk = torch.cuda.max_memory_allocated()
                c.peak = max(c.peak, pk)
                c.res[n].update(free_gib=round(c.free() / 2 ** 30, 2),
                                peak_gib=None if n == 'load' else round((pk - a0) / 2 ** 30, 2))  # (above the start)
            print(f'[{"PASS" if ok else "FAIL"}] {n} ({time.time() - t0:.1f} s, free {c.res[n].get("free_gib")} GiB): '
                  f'{json.dumps(r, default=str)[:1500]}',
                  flush=True)
            bad += not ok
            if not ok and (not a.keep_going or n == 'load'):
                break
    path = a.out or (os.path.join(a.tiny, 'window_a_engine.json') if a.tiny else
                     os.path.join(ROOT, 'data', 'window_a_engine.json'))
    with open(path, 'w') as f:
        json.dump(c.res, f, indent=1, default=str)
    print('ALL PASS' if not bad else f'{bad} FAILED', '->', path)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
