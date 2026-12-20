"""Window A perf: where a decode step's time goes on the CUDA path (model.Cuda), per launch.

Every musegine_ext op call of a step is bracketed by two CUDA events (eager: graphs off for that step, so PDL
overlap and graph launch savings are absent from the per-op numbers; the graph / eager totals show them). Steps:

  load      Engine(device='cuda') as window A (default 2M pool, drafter, graphs), synthetic KV fill
  decode    B = 1 / 4 x context short / 128k / 1M (synthetic KV): per-op ms summed over the step by op (attention
            split by kind / mode, GEMMs by matrix), the launches of one global and one sliding layer, lm_head;
            totals: sum of per-op events, eager step, graph replay, graph + sampler + readback; the sampler alone
  drafter   one DFlash-2 round at A = 1 / 4: graph replay (incl. readback) and its eager per-op breakdown
  prefill   one 2,048-row and one 2,040-row chunk at context 0 / 32k / 128k: per-op totals, eager wall
  trace     torch.profiler (CPU + CUDA activities) over graph-replayed and eager decode steps (B = 1, 128k):
            chrome trace in logs/gpu_profile_trace.json

    python tests/gpu_profile.py --list                    # CPU: the steps and their estimated GPU seconds
    python tests/gpu_profile.py [-k step ...]             # GPU (a window): -> data/gpu_profile.json
    python tests/gpu_profile.py --old [-k ...]            # same with every perf round 1 switch off (MG_GLUE_V1=1
                                                          # MG_ATTN_COOP=0 MG_L2_PF_MB=0 MG_PDL_EARLY=0) and round 2's
                                                          # -> data/gpu_profile_old.json
    python tests/gpu_profile.py --r1 [-k ...]             # perf round 2 switches off (MG_ATTN_PREFILL_V2=0
                                                          # MG_ATTN_COOP=1 MG_L2_PF_DEEP_MB=0 MG_PDL_EARLY=1)
                                                          # -> data/gpu_profile_r1.json
    MG_DEVICE=emu python tests/gpu_profile.py --tiny DIR  # CPU dry run on the tiny model (emulated ops, wall clock)
Without a GPU / the extension it prints SKIP and exits 0. Not part of the CPU suite."""
import argparse
import json
import os
import statistics
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tests import gpu_window_a_engine as wa  # noqa: E402

STEPS = [('load', 45), ('decode', 60), ('drafter', 10), ('prefill', 50), ('trace', 15)]
KIND = {0: 'global', 1: 'sliding', 2: 'vit', 3: 'drafter'}
OUT = os.path.join(ROOT, 'data', 'gpu_profile.json')
TRACE = os.path.join(ROOT, 'logs', 'gpu_profile_trace.json')


class Timer:
    """Stands in for model.Cuda.ops: each op call between two CUDA events (CPU: perf_counter). rec: [(label, a, b)]."""

    def __init__(self, ops, gpu, d):
        self._ops, self._gpu, self._ev = ops, gpu, []
        self.reset()
        self._w16 = {(2 * d.nh + 2 * d.nkv) * d.hd: 'qkvg', d.H: 'o', d.vocab: 'lm_head'}
        self._w4 = {d.ffn: 'gu', d.H: 'down'}

    def reset(self):
        self.rec, self._k = [], 0

    def _mark(self):
        if not self._gpu:
            return time.perf_counter()
        if self._k == len(self._ev):  # (events reused across reps)
            self._ev.append(torch.cuda.Event(enable_timing=True))
        e = self._ev[self._k]
        self._k += 1
        e.record()
        return e

    def label(self, n, a):
        if n == 'attention':
            return f'attention:{KIND.get(a[10], a[10])}:{"decode" if a[24] is not None else "direct"}'
        if n == 'gemm_w4a16':
            return 'gemm:' + self._w16.get(a[7].shape[-1], str(a[7].shape[-1]))
        if n == 'gemm_w4a4':
            return 'gemm:' + self._w4.get(a[7].shape[-1], str(a[7].shape[-1]))
        if n == 'post_edit_residual':
            return {2: 'post_attn(+act quant)', 1: 'post_mlp(+next prenorm)'}.get(a[8], n)
        return n

    def __getattr__(self, n):
        fn = getattr(self._ops, n)

        def call(*a):
            t0 = self._mark()
            r = fn(*a)
            self.rec.append((self.label(n, a), t0, self._mark()))
            return r
        return call

    def durations(self):
        """-> [(label, us)] (synchronizes)."""
        if self._gpu:
            torch.cuda.synchronize()
            return [(n, a.elapsed_time(b) * 1e3) for n, a, b in self.rec]
        return [(n, (b - a) * 1e6) for n, a, b in self.rec]


def timed(c, fn, reps):
    """fn() under the Timer, reps times -> [(label, median us)] in call order."""
    cu = c.eng.m.cuda
    real = cu.ops
    t = Timer(real, c.gpu, cu.d)
    runs = []
    cu.ops = t
    try:
        for _ in range(reps):
            t.reset()
            fn()
            runs.append(t.durations())
    finally:
        cu.ops = real
    return [(runs[0][i][0], statistics.median(r[i][1] for r in runs)) for i in range(len(runs[0]))]


def by_layer(c, calls):
    """Split a decode / prefill step's calls at each layer's q|k|v|gate GEMM -> (pre, [layer calls], post)."""
    starts = [i for i, (n, _) in enumerate(calls) if n == 'gemm:qkvg']
    pre = calls[:starts[0]] if starts else calls
    layers = [calls[a:b] for a, b in zip(starts, starts[1:] + [len(calls)])]
    post = []
    if layers:  # the last layer's tail: lm_head / sampling of the step
        last = layers[-1]
        k = next((i for i, (n, _) in enumerate(last) if n == 'gemm:lm_head'), len(last))
        layers[-1], post = last[:k], last[k:]
    return pre, layers, post


def summarize(c, calls):
    d = c.eng.m.d
    pre, layers, post = by_layer(c, calls)
    tot = {}
    for n, us in calls:
        tot[n] = tot.get(n, 0.0) + us
    gi = next((i for i in range(len(layers)) if d.glob[i]), None)
    si = next((i for i in range(len(layers)) if not d.glob[i]), None)
    r = dict(ops_sum_ms=round(sum(us for _, us in calls) / 1e3, 3), launches=len(calls),
             by_op_ms={n: round(v / 1e3, 3) for n, v in sorted(tot.items(), key=lambda x: -x[1])},
             pre_us=[(n, round(us, 1)) for n, us in pre], post_us=[(n, round(us, 1)) for n, us in post])
    if gi is not None:
        r['global_layer_us'] = [(n, round(us, 1)) for n, us in layers[gi]]
    if si is not None:
        r['sliding_layer_us'] = [(n, round(us, 1)) for n, us in layers[si]]
    return r


def wall_us(c, fn, reps):
    """Mean us of fn() over reps (CUDA events around the batch; CPU: perf_counter), after one warm call."""
    fn()
    wa.sync(c)
    if c.gpu:
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        for _ in range(reps):
            fn()
        b.record()
        torch.cuda.synchronize()
        return a.elapsed_time(b) * 1e3 / reps
    t0 = time.perf_counter()
    for _ in range(reps):
        fn()
    return (time.perf_counter() - t0) * 1e6 / reps


class NoGraph:
    """Within: the decode bucket (B, W) (or drafter round bucket A) runs eager."""

    def __init__(self, table, key):
        self.table, self.key = table, key

    def __enter__(self):
        self.g = self.table.pop(self.key, None)

    def __exit__(self, *a):
        if self.g is not None:
            self.table[self.key] = self.g


# ------------------------------------------------------------------------------------------------ steps
def step_load(c):
    ok, r = wa.step_load(c)
    wa._synthetic(c, 1, 64)  # (fills the pool with random bytes once; drops the tree and parks)
    return ok, dict(seconds=r['seconds'], pool_tokens=r['pool_tokens'], graphs=r['graphs'], free_gib=r.get('free_gib'))


def step_decode(c):
    import model
    e = c.eng
    cu = e.m.cuda
    ctxs = {'short': 512, '128k': 131072, '1M': (1 << 20) - 64} if c.gpu else {'short': 64, '4k': 4096}
    reps = 5 if c.gpu else 1
    out = {}
    for name, ctx in ctxs.items():
        for B in (1, 4):
            if B > e.slots or ctx >= e.max_ctx:
                continue
            gs = wa._synthetic(c, B, ctx)
            fwd = lambda: e.m.forward(gs)  # noqa: E731
            fwd()
            key = cu.last[:2]
            L = cu.logits_buf
            Bk, W, _ = cu.last
            sargs = wa._greedy_args(c, Bk * W)

            def stepf():
                fwd()
                cu.ops.sample(L[:Bk * W], *sargs)
                if c.gpu:
                    e.samp.htok[:Bk * W].copy_(e.samp.tok[:Bk * W], non_blocking=True)
            with NoGraph(cu.graphs, key):
                calls = timed(c, fwd, reps)
                eager = wall_us(c, fwd, reps)
            r = summarize(c, calls)
            r.update(eager_ms=round(eager / 1e3, 3), graph_ms=round(wall_us(c, fwd, 2 * reps) / 1e3, 3) if key in
                     cu.graphs else None, step_ms=round(wa._wall(c, stepf, 2 * reps) / 1e3, 3),
                     sampler_us=round(wall_us(c, lambda: cu.ops.sample(L[:Bk * W], *sargs), reps), 1),
                     split=ctx // (model.kref.SPLIT * model.G_GLOBAL) + 1 > cu.jb.get(key, cu.jg))
            out[f'{name} B={B}'] = r
            print(f'  decode {name} B={B}: step {r["step_ms"]} ms, graph {r["graph_ms"]}, eager {r["eager_ms"]}, '
                  f'ops sum {r["ops_sum_ms"]} ({r["launches"]} launches); top: '
                  + ', '.join(f'{n} {v}' for n, v in list(r['by_op_ms'].items())[:5]), flush=True)
    return True, out


def step_drafter(c):
    import model
    e = c.eng
    cu = e.m.cuda
    if type(e.dr).__name__ != 'CudaDrafter':
        return False, dict(error=f'no GPU drafter ({type(e.dr).__name__})')
    out = {}
    for A in (1, 4):
        if A > e.slots:
            continue
        seqs = [model.Seq(e.pool, ring=e.rings[j], dring=e.drings[j]) for j in range(A)]
        for s in seqs:
            s.dlo, s.dn = 0, 4096  # (synthetic drafter context: the ring's random rows)
        items = [(s, 1000 + j, 0.0, 0, 0) for j, s in enumerate(seqs)]
        rnd = lambda: e.dr.draft(items, 15)  # noqa: E731
        rnd()
        key = next(b for b in cu.buckets if b >= A)
        replay = wall_us(c, rnd, 10 if c.gpu else 1) if key in cu.dgraphs else None
        with NoGraph(cu.dgraphs, key):
            calls = timed(c, rnd, 3 if c.gpu else 1)
            eager = wall_us(c, rnd, 3 if c.gpu else 1)
        tot = {}
        for n, us in calls:
            tot[n] = tot.get(n, 0.0) + us
        out[f'A={A}'] = dict(replay_ms=None if replay is None else round(replay / 1e3, 3), eager_ms=round(eager / 1e3, 3),
                             ops_sum_ms=round(sum(us for _, us in calls) / 1e3, 3), launches=len(calls),
                             by_op_ms={n: round(v / 1e3, 3) for n, v in sorted(tot.items(), key=lambda x: -x[1])})
        for s in seqs:
            e.pool.release(s.tbl)
        print(f'  drafter A={A}: {out[f"A={A}"]["replay_ms"]} ms replay, {out[f"A={A}"]["eager_ms"]} eager', flush=True)
    return True, out


def step_prefill(c):
    import model
    e = c.eng
    out = {}
    # perf round 3: 2,040-row chunks (510 attention CTAs = 3 waves on 170 SMs) next to 2,048 (512 = 3.01)
    for n, ctx in [(n, ctx) for n in ((2048, 2040) if c.gpu else (128, 120))
                   for ctx in ((0, 32768, 131072) if c.gpu else (0, 1024))]:
        gs = wa._synthetic(c, 1, ctx)
        s = model.Seq(e.pool, e.rings[0])
        s.tbl.t[:len(gs[0].seq.tbl.t)].copy_(gs[0].seq.tbl.t.long())
        g = model.Rows(s, ctx, list(range(1000, 1000 + n)), logits='last')
        fwd = lambda: e.m.forward([g])  # noqa: E731
        fwd()
        calls = timed(c, fwd, 2 if c.gpu else 1)
        r = summarize(c, calls)
        r['eager_ms'] = round(wall_us(c, fwd, 2 if c.gpu else 1) / 1e3, 3)
        r['tok_s'] = round(n / (r['eager_ms'] / 1e3))
        out[f'chunk {n} at {ctx}'] = r
        print(f'  prefill {n} at {ctx}: {r["eager_ms"]} ms ({r["tok_s"]} tok/s); top: '
              + ', '.join(f'{k} {v}' for k, v in list(r['by_op_ms'].items())[:5]), flush=True)
    return True, out


def step_trace(c):
    from torch.profiler import ProfilerActivity, profile
    e = c.eng
    cu = e.m.cuda
    ctx = 131072 if c.gpu else 4096
    if ctx >= e.max_ctx:
        return True, dict(skipped=f'context {ctx} >= max_ctx')
    gs = wa._synthetic(c, 1, ctx)
    e.m.forward(gs)
    key = cu.last[:2]
    wa.sync(c)
    acts = [ProfilerActivity.CPU] + ([ProfilerActivity.CUDA] if c.gpu else [])
    with profile(activities=acts) as prof:
        for _ in range(3):
            e.m.forward(gs)
        wa.sync(c)
        with NoGraph(cu.graphs, key):
            e.m.forward(gs)
        wa.sync(c)
    path = TRACE if c.gpu else os.path.join(c.tiny, 'gpu_profile_trace.json')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    prof.export_chrome_trace(path)
    return True, dict(path=os.path.relpath(path, ROOT), events=len(prof.events()))


FN = {n: globals()['step_' + n] for n, _ in STEPS}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--tiny')
    ap.add_argument('-k', nargs='*')
    ap.add_argument('--old', action='store_true', help='perf round 1 and 2 switches off (the baseline)')
    ap.add_argument('--r1', action='store_true', help='perf round 2 switches off (round 1 as measured)')
    a = ap.parse_args()
    r2_off = dict(MG_ATTN_PREFILL_V2='0', MG_ATTN_COOP='1', MG_L2_PF_DEEP_MB='0', MG_PDL_EARLY='1')
    if a.old:  # (read by the extension at every launch and by model.Cuda at load; graphs keep what they captured)
        os.environ.update(r2_off, MG_GLUE_V1='1', MG_ATTN_COOP='0', MG_L2_PF_MB='0', MG_PDL_EARLY='0')
    elif a.r1:
        os.environ.update(r2_off)
    steps = [(n, t) for n, t in STEPS if not a.k or n in a.k or n == 'load']
    if a.list:
        for n, t in steps:
            print(f'{n:8s} ~{t:4d} s')
        print(f'{len(steps)} steps, ~{sum(t for _, t in steps) / 60:.1f} min on the GPU (one engine load)')
        return 0
    torch.set_num_threads(int(os.environ.get('MG_THREADS', 4)))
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
    c = wa.Ctx(a.tiny)
    res, bad = {}, 0
    with torch.no_grad():
        for n, _ in steps:
            t0 = time.time()
            try:
                ok, r = FN[n](c)
            except Exception as e:
                import traceback
                ok, r = False, dict(exception=f'{type(e).__name__}: {e}', trace=traceback.format_exc()[-2000:])
            res[n] = dict(ok=ok, seconds=round(time.time() - t0, 1), result=r)
            print(f'[{"PASS" if ok else "FAIL"}] {n} ({time.time() - t0:.1f} s)', flush=True)
            bad += not ok
            if not ok and n == 'load':
                break
    path = os.path.join(a.tiny, 'gpu_profile.json') if a.tiny else OUT
    if a.old or a.r1:
        path = path.replace('.json', '_old.json' if a.old else '_r1.json')
    with open(path, 'w') as f:
        json.dump(res, f, indent=1, default=str)
    print('ALL PASS' if not bad else f'{bad} FAILED', '->', path)
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
