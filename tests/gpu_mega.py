"""Decode megakernel window (ARCHITECTURE §6 "decode megakernel", MG_MEGA=1): the real model, an engine with both
the bucket (1, 1) graph and the megakernel graph captured, synthetic KV (random pool pages and rings) at several
contexts.

  load      Engine(device='cuda') without the megakernel (MG_MEGA=0: the engine never tries it here)
  mega      the plan, one traced eager step (MG_MEGA_N: a prefix), its graph; on a fault each CTA's last instruction
  matrix    megakernel step == graph step, bit for bit, over 6 consecutive positions per context (512 / 3,000: the
            sliding ring wrapped / 33k / 128k): the logits row, the final residual x and every K / V row the step
            writes (39 ring rows, 13 NVFP4 page rows), alternating which path runs first; the step's counters all
            reached their need
  bench     step ms (graph replay + device sampling + readback) graph vs megakernel, interleaved rounds, at 512 / 4k /
            32k / 128k; and each one's graph replay alone
  tokens    greedy generation (2 prompts x 48 tokens) megakernel on == off, token for token

    python tests/gpu_mega.py [-k step ...] [--out data/window_mega.json]
    python tests/gpu_mega.py --tiny DIR      # CPU dry run on the tiny model (emulated ops)
Without a GPU / the extension it prints SKIP and exits 0. Not part of the CPU suite."""
import argparse
import json
import os
import statistics
import sys
import time
import traceback

# the engine loads WITHOUT the megakernel (model.Cuda.capture_all never tries it: a device fault would poison the
# process); step 'mega' then builds, runs and captures it on its own, traced, and reports where a fault happened
os.environ['MG_MEGA'] = '0'
os.environ.setdefault('MG_MEGA_TRACE', '0')  # (window #3: the per-instruction system fences cost ~6 ms; 1 to
# locate a fault)
os.environ.setdefault('MG_MEGA_CTX', str(1 << 21))  # (every context of the matrix / bench takes the megakernel)

import torch  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from tests import gpu_window_a_engine as wa  # noqa: E402

STEPS = [('load', 120), ('mega', 20), ('matrix', 60), ('bench', 120), ('tokens', 30)]
OUT = os.path.join(ROOT, 'data', 'window_mega.json')


def step_load(c):
    t0 = time.time()
    e = c.eng = wa.make_engine(c)
    e.spec = False
    cu = e.m.cuda
    r = dict(seconds=round(time.time() - t0, 1), failed=cu.failed, graphs=len(cu.graphs))
    return (1, 1) in cu.graphs and cu.mega is None, r


def step_mega(c):
    """Plan, one eager megakernel step (MG_MEGA_N: only the first N instructions) + sync, then its graph; a fault
    prints every CTA's last instruction / phase (MG_MEGA_TRACE) and stops the run (the context is gone)."""
    import mega
    e = c.eng
    cu = e.m.cuda
    t0 = time.time()
    m = mega.Mega(cu)
    ch = m.chunks_per_cta()
    r = dict(instructions=m.n, ctas=m.nctas, chunks_min=min(ch), chunks_max=max(ch),
             mb_per_cta=round(max(ch) * 4608 / 1e6, 2), deps_max=max(len(it.deps) for it in m.ins),
             plan_s=round(time.time() - t0, 1), trace=m.trace is not None)
    print(f'  plan: {r}', flush=True)
    gs = wa._synthetic(c, 1, int(os.environ.get('MG_MEGA_FIRST_CTX', 512)))
    e.m.forward(gs)  # (the graph path: this position's meta in the device buffer, which the megakernel reads too)
    wa.sync(c)
    nlim = int(os.environ.get('MG_MEGA_N', 0))
    try:
        if nlim:
            m.run_prefix(min(nlim, m.n))
        else:
            m.step()
        wa.sync(c)
        if nlim:
            r['prefix'] = nlim
            return True, r
        m.graph = cu._capture(m.step)
        m.graph.replay()
        wa.sync(c)
    except Exception as ex:
        rep = m.trace_report()
        print('  megakernel FAULT; last state per CTA:\n    ' + '\n    '.join(rep), flush=True)
        r.update(exception=f'{type(ex).__name__}: {str(ex)[:300]}', trace=rep[:20])
        c.fatal = True
        return False, r
    cu.mega = m
    r['graph'] = True
    return True, r


class _NoMega:
    def __init__(self, cu):
        self.cu, self.m = cu, cu.mega

    def __enter__(self):
        self.cu.mega = None

    def __exit__(self, *a):
        self.cu.mega = self.m


def _kv_rows(c, cu, pos):
    """The K / V rows a step at pos writes: ring slot pos % R of ring 0 (39 layers), page row pos of table 0 (13)."""
    import model
    e = c.eng
    ring = e.rings[0, pos % model.R].clone()
    pg = int(e.buf.tbl[0, pos // 256])
    rows = []
    for t in cu.pages:
        rows.append(t[pg, :, pos % 256].clone() if t.dim() == 5 else t[pg * 256 + pos % 256].clone())
    return [ring] + rows


def step_matrix(c):
    e = c.eng
    cu = e.m.cuda
    ctxs = [512, 3000, 33000, 131072] if c.gpu else [40, 2200]
    out, ok = {}, True
    for ctx in ctxs:
        if ctx + 8 >= e.max_ctx:
            continue
        gs = wa._synthetic(c, 1, ctx)
        res = []
        for k in range(6):
            gs[0].pos0 = ctx + k
            got = {}
            for path in ('mega', 'graph') if k % 2 == 0 else ('graph', 'mega'):  # (both write the same K / V rows)
                if path == 'graph':
                    with _NoMega(cu):
                        e.m.forward(gs)
                else:
                    e.m.forward(gs)
                    m = cu.mega
                    got['counters_ok'] = bool(torch.equal(m.ws[:m.n].cpu(), m.tab_cpu[:, 4])) if c.gpu else True
                wa.sync(c)
                got[path] = (cu.logits_buf[:1].clone(), cu.ws['x'][:1].clone(), _kv_rows(c, cu, ctx + k))
            (lm, xm, km), (lg, xg, kg) = got['mega'], got['graph']
            eq = dict(logits=bool(torch.equal(lm, lg)), x=bool(torch.equal(xm, xg)),
                      kv=all(bool(torch.equal(a, b)) for a, b in zip(km, kg)), counters=got['counters_ok'])
            if not eq['logits']:
                d = (lm.float() - lg.float()).abs()
                eq['max_diff'] = float(d.max())
                eq['n_diff'] = int((d > 0).sum())
            res.append(eq)
            ok &= all(eq[k_] for k_ in ('logits', 'x', 'kv', 'counters'))
        good = all(all(r[k_] for k_ in ('logits', 'x', 'kv', 'counters')) for r in res)
        out[f'ctx {ctx}'] = 'all equal' if good else dict(steps=res, bisect=bisect(c, gs))
        print(f'  matrix ctx {ctx}: {out[f"ctx {ctx}"]}', flush=True)
    return ok, out


def step_bench(c):
    e = c.eng
    cu = e.m.cuda
    ctxs = [512, 4096, 32768, 131072] if c.gpu else [40]
    reps, rounds = (40, 3) if c.gpu else (1, 1)
    out = {}
    L = cu.logits_buf
    for ctx in ctxs:
        if ctx + 8 >= e.max_ctx:
            continue
        gs = wa._synthetic(c, 1, ctx)

        def stepf():
            e.m.forward(gs)
            cu.ops.sample(L[:1], *wa._greedy_args(c, 1))
            if c.gpu:
                e.samp.htok[:1].copy_(e.samp.tok[:1], non_blocking=True)

        def replay(g):
            return lambda: g.replay()
        t = {'graph': [], 'mega': [], 'graph_replay': [], 'mega_replay': []}
        for _ in range(rounds):
            with _NoMega(cu):
                t['graph'].append(wa._wall(c, stepf, reps))
                t['graph_replay'].append(wa._wall(c, replay(cu.graphs[(1, 1)]), reps))
            t['mega'].append(wa._wall(c, stepf, reps))
            if cu.mega.graph is not None:
                t['mega_replay'].append(wa._wall(c, replay(cu.mega.graph), reps))
        r = {k: round(statistics.median(v) / 1e3, 3) for k, v in t.items() if v}
        r['speedup'] = round(r['graph'] / r['mega'], 3)
        if cu.mega.prof is not None:  # MG_MEGA_PROF: where the megakernel step's time goes (thread 0, per CTA)
            with torch.no_grad():
                stepf()
                wa.sync(c)
            r['prof_us'] = cu.mega.prof_report()
        r['tok_s_graph'], r['tok_s_mega'] = round(1e3 / r['graph'], 1), round(1e3 / r['mega'], 1)
        out[f'ctx {ctx}'] = r
        print(f'  bench ctx {ctx}: {r}', flush=True)
    return True, out


def step_tokens(c):
    e = c.eng
    cu = e.m.cuda
    prompts = [wa.prompt_ids(e.tok, wa.CODE), wa.prompt_ids(e.tok, wa.SHORT[0])]
    n = 48 if c.gpu else 6
    res = {}
    for on in (False, True):
        m0 = cu.mreplays
        if on:
            rs = wa.drive(e, [wa.request(e, p, n, temperature=0.0, raw=True) for p in prompts[:1]]) + \
                wa.drive(e, [wa.request(e, p, n, temperature=0.0, raw=True) for p in prompts[1:]])
        else:
            with _NoMega(cu):
                rs = wa.drive(e, [wa.request(e, p, n, temperature=0.0, raw=True) for p in prompts[:1]]) + \
                    wa.drive(e, [wa.request(e, p, n, temperature=0.0, raw=True) for p in prompts[1:]])
        res[on] = ([r.out for r in rs], cu.mreplays - m0)
    ok = res[False][0] == res[True][0] and res[True][1] > 0 and res[False][1] == 0
    return ok, dict(equal=res[False][0] == res[True][0], mega_steps=res[True][1], tokens=res[True][0])


def bisect(c, gs):
    """After a mismatch: the first instruction whose outputs differ between the megakernel and the graph path's own
    ops run eagerly over the same prefix (each run recomputes the step from the embedding)."""
    cu = c.eng.m.cuda
    m = cu.mega
    e = c.eng
    with _NoMega(cu):
        e.m.forward(gs)  # (meta of this position)
    for k in range(m.n):
        m.eager_prefix(k + 1)
        wa.sync(c)
        want = [t.clone() for t in m.outputs(k)]
        m.run_prefix(k + 1)
        wa.sync(c)
        got = m.outputs(k)
        if not all(torch.equal(a, b) for a, b in zip(want, got)):
            it = m.ins[k]
            return dict(first_bad=k, op=it.name, kind=it.kind, part=it.part,
                        diffs=[int((a != b).sum()) for a, b in zip(want, got)])
    return dict(first_bad=None)


FN = dict(load=step_load, mega=step_mega, matrix=step_matrix, bench=step_bench, tokens=step_tokens)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('-k', nargs='*')
    ap.add_argument('--tiny')
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--out', default=OUT)
    a = ap.parse_args()
    steps = [(n, t) for n, t in STEPS if not a.k or n in a.k or n in ('load', 'mega')]
    if a.list:
        for n, t in steps:
            print(f'{n:8s} ~{t:4d} s')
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
    torch.set_num_threads(int(os.environ.get('MG_THREADS', 4)))
    c = wa.Ctx(a.tiny)
    res, bad = {}, 0
    with torch.no_grad():
        for n, _ in steps:
            t0 = time.time()
            try:
                ok, r = FN[n](c)
            except Exception as ex:
                ok, r = False, dict(exception=f'{type(ex).__name__}: {ex}', trace=traceback.format_exc()[-2000:])
            res[n] = dict(ok=ok, seconds=round(time.time() - t0, 1), result=r)
            print(f'[{"PASS" if ok else "FAIL"}] {n} ({time.time() - t0:.1f} s): {json.dumps(r, default=str)[:1500]}',
                  flush=True)
            bad += not ok
            if n in ('load', 'mega') and not ok:
                break
    if not a.tiny:
        with open(a.out, 'w') as f:
            json.dump(res, f, indent=1, default=str)
    print(f'{len(res) - bad} passed, {bad} failed')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
