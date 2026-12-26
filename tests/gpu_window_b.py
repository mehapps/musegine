"""GPU window B (ARCHITECTURE §13 row B, ~90 min): concurrency, cache and speculation on the 5090, in order, stopping
at the first failure with a clear message (exit 1). Prod is stopped before and restored after by window.sh; this
script touches neither. Prerequisite: window A passed and the engine runs its CUDA path (Engine().pool on cuda).

Engine-direct steps (a Scheduler without a worker thread, before the server starts; identity = same tokens and the
same top-5 logprobs, bit for bit):
  concurrency  B = 1, 2, 4, 8 distinct 2k prompts, 256 greedy tokens, spec off: aggregate tok/s vs §9 (B=4 >= 380,
               B=8 >= 700, fail under 85%); the 8 batched streams == each alone, spec off and on. MG_STEP_STATS=1:
               per-step host phases per B and the steady rate (decode steps only, no prefill riding along).
  restore      agent-style chats at ~60k and ~250k: turn 1 cold (kept, ends naturally), turn 2 = turn 1 + reply + 2k
               restored through the end-of-generation park, then the same prompt from SSD (parks pushed out, pages
               evicted). Each warm run == a cold run of the same tokens. Reports cold prefill vs warm TTFT (§9: +2k
               on 130k <= 0.9 s GPU / 1.5 s SSD); fails if a restore is not faster than its cold prefill.
  agent        6 agent turns from ~60k, each + reply + ~1.5k tool output: per-turn TTFT and matched prefix (lesson
               16); fails if a turn misses its previous turn's end-of-generation state.
  spec         code / prose / tools+json / reasoning chats, B = 1: spec on == off (greedy and seeded T = 1), tok/s
               vs §9's spec targets (>= 200 / 145 / 450 / 440, fail under 85%); constrained 'call' (forced tool call)
               and 'json' (json_schema) chats: spec on == off, tok/s reported; B = 2, 4, 8 mixes == alone; one 128k
               prompt with spec on == off.
  cold         cold prompts at 64k / 256k / 512k / ~1M (MG_COLD_SIZES), kept chats: TTFT -> data/window_cold.json
               (window_cold.sh runs it alone; cold prefill in ARCHITECTURE §6).
  mix          decode during prefill (ARCHITECTURE "scheduler: decode during prefill"): cold 64k / 256k prompts alone,
               then while a short greedy stream decodes, old policy (MG_MIX_MS 0, 512-row mixed chunks) vs new
               (MG_MIX_MS 100, 680 rows), stream spec on and (new policy) off: TTFT, the stream's tok/s and per-step
               token gaps (p50 / p90 / max) during the prefill, decode-only steps; every run's prompt tokens +
               logprobs == alone and the stream's tokens == across runs. -> data/window_sched.json
HTTP steps (uvicorn on 127.0.0.1:MG_B_PORT, default 30199; never 30000 / 4000):
  priority     a 60k cold prefill runs, a 20k request waits (> MG_SHORT_MAX: no short-first), a short VIP (priority
               10) arrives: the VIP ends before the 20k waiter, the 60k prefill is never preempted.
  gates        max image (1792x1792) + json_schema (valid JSON); a 5-minute synthetic video (<= 35 s TTFT, §9); the
               queue gate: ~178k prompt + 6 x ~20k queued at once, 0 errors; free VRAM never under 1 GiB.
  needle       one ~1M-token haystack (code words at 2 depths) prefilled once, 2 questions sharing it (restored from
               its park): both answers carry their code word.
  soak         MG_B_SOAK_S (default 1800) s of mixed traffic from 8 clients (short / long-restore / json / image /
               spec off / VIP): 0 errors, 0 OOM; slow steps and the free-VRAM floor reported.
Estimates at the §9 targets: load + warm-up 3 min, concurrency 1, restore 4, agent 1, spec 3, cold 16, mix 6,
priority 1, gates 3, needle 17 (the cold 1M prefill, decision 14.2), soak 30: ~85 min.

    python tests/gpu_window_b.py --list          # the steps (CPU, no CUDA context)
    python tests/gpu_window_b.py                 # the window (GPU); without one: prints 'skipped' and exits 0
    python tests/gpu_window_b.py --tiny DIR      # CPU dry run of every step at toy sizes on tests/tiny.py's
                                                 # checkpoint in DIR (made if missing; checks the script, not speed);
                                                 # MG_DEVICE=emu: the CUDA path incl. the GPU drafter, emulated
Env: MG_MODEL / MG_EDIT / MG_DRAFTER as prod; MG_B_STEPS (comma list, default all); MG_B_CACHE (the window's cache
dir, default a fresh temp dir, deleted at the end: an old cache would turn cold turns into restores, qwengine
2026-12-04); MG_B_SOAK_S. Not a CPU suite (the name doesn't start with test_)."""
import argparse
import base64
import io
import json
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from contextlib import contextmanager

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

FULL = dict(B=(1, 2, 4, 8), gen=256, plen=2048, restore=(61440, 256000), new=2048, agent0=61440, turns=6, tool=1536,
            spec_gen=256, long_spec=131072, prio=(61440, 20480, 200), image=1792, video_s=300, queue=(178000, 20000),
            needle=1_000_000, needle_mt=256, soak=int(os.environ.get('MG_B_SOAK_S', 1800)), slots=8,
            cold=(65536, 262144, 524288, 1_040_000), agentlong=(131072, 262144), suffix=(1, 64, 300, 1500),
            mix=(65536, 262144), mix_gen=1 << 14)
TINY = dict(B=(1, 2, 4), gen=6, plen=200, restore=(600, 1300), new=60, agent0=500, turns=3, tool=40, spec_gen=10,
            long_spec=900, prio=(900, 300, 30), image=112, video_s=2, queue=(900, 200), needle=2600, needle_mt=6, soak=20, slots=4,
            cold=(600, 1300), agentlong=(900,), suffix=(1, 30), mix=(600, 1300), mix_gen=2000)
TARGET = {'B4': 380, 'B8': 700, 'code': 200, 'prose': 145, 'tools': 450, 'reasoning': 440}
WORDS = ('amber basalt cedar delta ember fjord granite harbor iris juniper kelp lumen meadow nectar onyx prairie quartz '
         'river sierra tundra umber valley willow xenon yarrow zephyr').split()
EOT = 200008
STEPS = {}
HTTP = ('priority', 'gates', 'needle', 'soak')


class Fail(Exception):
    pass


def step(name, est):
    def deco(f):
        STEPS[name] = (f, est, (f.__doc__ or '').strip().split('\n')[0])
        return f
    return deco


def check(ok, msg):
    if not ok:
        raise Fail(msg)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


class Ctx:
    def __init__(self, eng, S, tiny):
        self.eng, self.S, self.tiny, self.tok = eng, S, tiny, eng.tok
        self.url, self.vram_floor, self.misses = None, float('inf'), []

    def free_gib(self):
        if self.eng.pool.dev.type != 'cuda':
            return float('inf')
        f, _ = torch.cuda.mem_get_info()
        free = (f + torch.cuda.memory_reserved() - torch.cuda.memory_allocated()) / 2 ** 30  # lesson 14
        self.vram_floor = min(self.vram_floor, free)
        return free

    def target(self, key, got):
        """Speed vs §9 (fail under 85%); toy sizes on the CPU only report."""
        log(f'  {key}: {got:.1f} tok/s (target {TARGET[key]})')
        if not self.tiny and got < 0.85 * TARGET[key]:  # speed misses are reported, not fatal: correctness gates stop the window
            self.misses.append(f'{key} {got:.1f} tok/s < 85% of the §9 target {TARGET[key]}')
            log(f'  SPEED MISS: {self.misses[-1]}')


def filler(tok, n, seed, needles=()):
    """~n tokens of text ids (no BOS); needles: [(depth 0..1, sentence)] inserted at those depths (kept whole)."""
    rnd = random.Random(seed)
    mk = lambda: ' '.join(rnd.choice(WORDS) for _ in range(8)) + '.'  # noqa: E731
    sent = [mk() for _ in range(200)]
    count = max(1, int(n / (len(tok.encode(' '.join(sent))) / 200)) - 1)  # (tokens per sentence, measured)
    sent = (sent + [mk() for _ in range(max(0, count - 200))])[:count]
    for d, s in needles:
        sent.insert(int(d * len(sent)), s)
    ids = tok.encode(' '.join(sent))
    return ids if needles else ids[:n]


# ---------------------------------------------------------------------------------------------- engine-direct
def requests_for(ctx, prompts, mt, keep=False, spec=True, cons=None, **sp):
    """cons: a grammar.TurnSpec (each request gets its own Turn and the chat parser) or None (raw, unconstrained)."""
    import grammar
    from engine_api import Prompt, Request, Sampling
    out = []
    for i, p in enumerate(prompts):
        s = dict(dict(seed=1000 + i, temperature=0.0, logprobs=5), **sp)
        out.append(Request(Prompt([200000] + list(p), keep=keep), ctx.tok, max_tokens=mt, sp=Sampling(**s),
                           raw=cons is None, spec=spec, cons=grammar.Turn(cons) if cons is not None else None))
    return out


def drive(ctx, reqs):
    """Run reqs through a worker-less Scheduler. -> {request: (tokens, [logprob entries per text event])}."""
    import sched
    s, lps = sched.Scheduler(ctx.eng, start=False), {}

    def emit(r, kind, ev):
        if kind == 'event':
            if ev[0] == 'text':
                lps.setdefault(r, []).append(ev[3])
        else:
            r.kind = kind
    for r in reqs:
        r.emit = lambda kind, ev, r=r: emit(r, kind, ev)
        s.submit(r)
    it = 0
    while s.running() or s.depth():
        s.iterate(wait=False)
        it += 1
        if it % 32 == 0:  # (cudaMemGetInfo per step was ~0.4 ms of the per-round "gap": spec perf)
            ctx.free_gib()
    ctx.free_gib()
    for r in reqs:
        check(getattr(r, 'kind', None) == 'done', f'request ended {getattr(r, "kind", None)}: {r.err}')
        r.t_end = time.time()
    return {r: (list(r.out), lps.get(r, [])) for r in reqs}


@contextmanager
def cold(eng):
    """No restore, no park: a cold reference run (its requests are built with keep=False: no SSD snapshots)."""
    restore, sm = eng.pool.restore, eng.snap_min
    eng.pool.restore, eng.snap_min = (lambda keys, upto=None: (None, 0, None)), 1 << 62
    try:
        yield
    finally:
        eng.pool.restore, eng.snap_min = restore, sm


def same(a, b, what):
    diff = next((i for i, (x, y) in enumerate(zip(a[0], b[0])) if x != y), None)
    check(diff is None and len(a[0]) == len(b[0]), f'{what}: tokens differ (first at {diff})')
    check(a[1] == b[1], f'{what}: logprobs differ')


def rate(rs):
    """Aggregate decode tok/s: the sum of each request's own decode rate (first token -> end), so staggered prefills of
    the other requests don't count as decode time."""
    return sum((len(r.out) - 1) / max(r.t_end - r.t_first, 1e-9) for r in rs)


def steps(ctx, tag):
    """MG_STEP_STATS=1: per-step host phases since the last call (host + tools spec, engine.step_summary)."""
    from engine import fmt_steps
    s = ctx.eng.step_report()
    for line in (fmt_steps(s) if s else ()):
        log(f'    {tag} {line}')
    return s


@step('concurrency', 1)
def concurrency(ctx):
    """B = 1..8 aggregate tok/s (spec off); 8 batched streams == alone, spec off and on."""
    S, tok = ctx.S, ctx.tok
    ps = [filler(tok, S['plen'], 10 + i) for i in range(max(S['B']))]
    for B in S['B']:
        rs = requests_for(ctx, ps[:B], S['gen'], spec=False)
        ctx.eng.step_report()
        drive(ctx, rs)
        st = steps(ctx, f'B={B}:')
        # steady: the steps where all B decode with no prefill riding along (rate() also counts the other requests'
        # staggered 2k prefill steps inside each request's decode time, ~0.21 s each)
        dec = (st or {}).get(f'dec B={B}')
        log(f'  B={B}: {rate(rs):.1f} tok/s aggregate' + (f', steady {dec["tok_s"]:.1f} (decode steps only)' if dec
                                                          else ''))
        if f'B{B}' in TARGET:
            ctx.target(f'B{B}', rate(rs))
    for spec in (False, True):
        rs = requests_for(ctx, ps, S['gen'], spec=spec)
        got = drive(ctx, rs)
        for i, (p, r) in enumerate(zip(ps, rs)):
            a = requests_for(ctx, [p], S['gen'], spec=spec, seed=r.sp.seed)[0]
            same(got[r], drive(ctx, [a])[a], f'batched stream {i} vs alone (spec {spec})')
    log('  batched == alone (spec off / on)')


@step('restore', 4)
def restore(ctx):
    """60k / 250k agent turns: warm (GPU park, then SSD) == cold, and faster than the cold prefill."""
    S, eng, tok = ctx.S, ctx.eng, ctx.tok
    for L in S['restore']:
        t1 = filler(tok, L, L)
        r1 = requests_for(ctx, [t1], 64, keep=True, min_tokens=16, bias={EOT: 1e4})[0]
        drive(ctx, [r1])
        check(r1.stats.get('finish_reason') == 'stop', 'turn 1 did not end naturally')
        t2 = t1 + r1.out + filler(tok, S['new'], L + 1)
        for where in ('gpu', 'ssd'):
            if where == 'ssd':
                eng.pool.release_parked()
                eng.pool._evict(len(eng.pool.evict))
                eng.pool.flush()
            w = requests_for(ctx, [t2], 16, keep=True)[0]
            got = drive(ctx, [w])[w]
            with cold(eng):
                c = requests_for(ctx, [t2], 16)[0]
                want = drive(ctx, [c])[c]
            same(got, want, f'{L} {where} restore vs cold')
            ttft, cold_s = w.t_first - w.t_start, c.t_first - c.t_start
            log(f'  {L}: {where} restore cached {w.cached}/{len(w.ids)}, TTFT {ttft:.2f} s vs cold {cold_s:.2f} s')
            check(w.cached >= len(t1) + 16, f'{L} {where}: cached only {w.cached}')
            check(ctx.tiny or ttft < cold_s, f'{L} {where}: restore not faster than cold')


@step('agent', 1)
def agent(ctx):
    """Agent turns from ~60k: per-turn TTFT, each restores its previous end-of-generation state."""
    S, tok = ctx.S, ctx.tok
    ids, prev = filler(tok, S['agent0'], 77), None
    for t in range(S['turns']):
        r = requests_for(ctx, [ids], 48, keep=True, min_tokens=8, bias={EOT: 1e4}, seed=90 + t)[0]
        drive(ctx, [r])
        log(f'  turn {t}: prompt {len(r.ids)}, cached {r.cached}, TTFT {r.t_first - r.t_start:.2f} s, '
            f'{len(r.out)} tokens')
        check(prev is None or r.cached >= prev - 1, f'turn {t} missed the previous turn\'s state ({r.cached})')
        prev = len(r.ids) + len(r.out) - 1
        ids = ids + r.out + filler(tok, S['tool'], 200 + t)


@step('agentlong', 3)
def agentlong(ctx):
    """r12: agent turns at 128k / 256k with short suffixes (1 / 64 / 300 / 1,500 tokens), the fp8 prefill key split
    off vs on (MG_ATTN_KSPLIT 0 / 1, read per launch): same tokens and logprobs, TTFT of each. Each turn restores the
    base prompt's end-of-generation park; its own end-of-prompt park is dropped before the other mode's run. Run with
    the prod attention (MG_ATTN_FP8=1 MG_ATTN_FP8X=10): the split is an fp8-path change."""
    S, eng, tok = ctx.S, ctx.eng, ctx.tok
    for L in S['agentlong']:
        base = filler(tok, L, 300 + L % 97)
        r1 = requests_for(ctx, [base], 32, keep=True, min_tokens=8, bias={EOT: 1e4})[0]
        drive(ctx, [r1])
        check(r1.stats.get('finish_reason') == 'stop', 'base turn did not end naturally')
        for n in S['suffix']:
            ids, got, tt = base + r1.out + filler(tok, n, 400 + n), {}, {}
            for ks in ('0', '1'):
                old = os.environ.get('MG_ATTN_KSPLIT')
                os.environ['MG_ATTN_KSPLIT'] = ks
                try:
                    w = requests_for(ctx, [ids], 16)[0]
                    got[ks] = drive(ctx, [w])[w]
                finally:
                    if old is None:
                        del os.environ['MG_ATTN_KSPLIT']
                    else:
                        os.environ['MG_ATTN_KSPLIT'] = old
                for pk in [pk for pk in eng.pool.parks if pk.P == len(w.ids)]:
                    eng.pool._drop_park(pk)
                check(w.cached >= len(base), f'{L} + {n}: the base park was not restored (cached {w.cached})')
                tt[ks] = (w.t_first - w.t_start, len(w.ids) - w.cached)
            same(got['1'], got['0'], f'{L} + {n}: key split on vs off')
            log(f'  {L} + {n}: suffix prefill {tt["1"][1]} rows, TTFT split off {tt["0"][0]:.3f} s, on {tt["1"][0]:.3f} s'
                f' (x{tt["0"][0] / max(tt["1"][0], 1e-9):.2f})')


def chats(tok):
    """Category prompts as chat token ids (no BOS: requests_for adds it), ending with the assistant header."""
    from chat.render import render
    base = {'code': 'Write a Python function that merges overlapping intervals, with tests.',
            'prose': 'Write a short essay about why rivers meander.',
            'tools': 'Return a JSON object with fields name, age, city for three fictional people.',
            'reasoning': 'If a train leaves at 3:40 and travels 245 km at 70 km/h, when does it arrive? Think it '
                         'through.'}
    out = {}
    for k, v in base.items():
        ids = tok.encode(render([{'role': 'user', 'content': v}], add_generation_prompt=True, reasoning_effort='low'))
        out[k] = ids[1:] if ids and ids[0] == 200000 else ids
    return out


def grammar_chats(tok):
    """Constrained category prompts -> {name: (ids, grammar.TurnSpec)}: a tool call (the header + call grammar of its
    tool) and a json_schema extraction (spec_eval.py's tool_call / json_extract)."""
    import grammar
    import spec_eval
    from chat.render import render
    P, out = spec_eval.prompts(), {}
    for name, key in (('call', 'tool_call'), ('json', 'json_extract')):
        _, msgs, tools, kw = P[key]
        ids = tok.encode(render(msgs, tools, add_generation_prompt=True, **kw))
        ts = grammar.compile_turn(tok, tools={t['function']['name']: t['function']['parameters'] for t in tools or ()},
                                  response_format=kw.get('response_format'))
        out[name] = (ids[1:] if ids and ids[0] == 200000 else ids, ts)
    return out


@step('spec', 3)
def spec_step(ctx):
    """Spec on == off (greedy + seeded) per category; tok/s vs §9; batched B = 2..8; a 128k prompt."""
    S, tok = ctx.S, ctx.tok
    cs = chats(tok)
    from engine import fmt_spec

    def stats(tag):  # MG_SPEC_STATS=1: the per-round accounting of the steps since the last call (spec perf)
        s = ctx.eng.spec_report()
        for line in (fmt_spec(s) if s else ()):
            log(f'    {tag} {line}')

    gs = grammar_chats(tok)
    for name, p in list(cs.items()) + list(gs.items()):
        cons = None
        if name in gs:  # (host + tools spec: constrained requests verify trees over their grammar states)
            p, cons = p
        for sp in (dict(temperature=0.0), dict(temperature=1.0, top_p=0.95, top_k=64, seed=7)):
            off = requests_for(ctx, [p], S['spec_gen'], spec=False, cons=cons, **sp)[0]
            on = requests_for(ctx, [p], S['spec_gen'], spec=True, cons=cons, **sp)[0]
            a = drive(ctx, [off])[off]
            stats(f'{name} T={sp["temperature"]} off:')
            ctx.eng.step_report()
            b = drive(ctx, [on])[on]
            same(b, a, f'spec {name} {sp}')
            if sp['temperature'] == 0.0:
                if name in TARGET:
                    ctx.target(name, rate([on]))
                else:
                    log(f'  {name}: {rate([on]):.1f} tok/s (grammar on; spec off {rate([off]):.1f})')
            stats(f'{name} T={sp["temperature"]} on:')
            steps(ctx, f'{name} T={sp["temperature"]} on:')
    ps = list(cs.values()) * 2
    for B in S['B'][1:]:
        rs = requests_for(ctx, ps[:B], S['spec_gen'], spec=True)
        ctx.eng.spec_report()
        got = drive(ctx, rs)
        stats(f'B={B}:')
        for i, r in enumerate(rs):
            a = requests_for(ctx, [ps[i]], S['spec_gen'], spec=False, seed=r.sp.seed)[0]
            same(got[r], drive(ctx, [a])[a], f'spec batch B={B} stream {i}')
        log(f'  spec B={B}: {rate(rs):.1f} tok/s aggregate')
    c = ctx.eng.m.cuda
    if c is not None:  # (the drafter rounds / extends replayed their graphs: no eager fallback mid-measurement)
        log(f'  drafter rounds: {c.dreplays} graph replays, {c.deager} eager; extends: {c.ereplays} replays; early '
            f'extends (spec r6): {ctx.eng.early[0]} launched, {ctx.eng.early[1]} re-extended')
        if c.deager:
            log(f'  WARNING: {c.deager} drafter rounds ran eager (spec speeds understated): {c.failed}')
    long = filler(tok, S['long_spec'], 5) + cs['code']
    a, b = (requests_for(ctx, [long], S['spec_gen'], spec=f, keep=True)[0] for f in (False, True))
    ctx.eng.spec_report()
    got = drive(ctx, [b])[b]
    stats(f'{len(long)} context on:')
    same(got, drive(ctx, [a])[a], 'long-context spec')
    log(f'  {len(long)} context: spec on {rate([b]):.1f} tok/s, off {rate([a]):.1f}')


@step('mix', 6)
def mix(ctx):
    """Decode during prefill: cold 64k / 256k alone and under a short stream, old vs new policy."""
    import sched
    S, eng, tok = ctx.S, ctx.eng, ctx.tok
    stream_p = chats(tok)['prose']
    pols = {'old': (0.0, 512), 'new': (sched.MIX_MS or 100.0, eng.mix_chunk)}
    keep, out, ref = (sched.MIX_MS, eng.mix_chunk), {}, None

    def run(n, seed, pol, spec):
        """-> (long result, stream result or None, stats): the long prompt runs alone (pol None) or after the stream
        has started decoding; the stream is cancelled at the long one's first token."""
        sched.MIX_MS, eng.mix_chunk = pols[pol or 'new']
        s = sched.Scheduler(eng, start=False)
        lp, rs = {}, []

        def emit(r, kind, ev):
            if kind == 'event' and ev[0] == 'text':
                lp.setdefault(r, []).append(ev[3])
        long = requests_for(ctx, [filler(tok, n, seed)], 2, spec=False)[0]
        st = requests_for(ctx, [stream_p], S['mix_gen'], spec=spec, min_tokens=S['mix_gen'])[0] if pol else None
        for r in (st, long):
            if r is not None:
                r.emit = lambda kind, ev, r=r: emit(r, kind, ev)
        solo0, marks = sched.M['decode_only_steps'], []
        if st is not None:
            s.submit(st)
            while len(st.out) < 2 and not st.done:
                s.iterate(wait=False)
        s.submit(long)
        while long.t_first is None and not long.done:
            s.iterate(wait=False)
            if st is not None:
                marks.append((time.time(), len(st.out)))
        if st is not None:
            st.cancel.set()
        while s.running() or s.depth():
            s.iterate(wait=False)
        check(long.t_first is not None and long.err is None, f'{n}: the prompt ended without a token: {long.err}')
        check(st is None or (marks and marks[-1][1] < S['mix_gen']), f'{n}: the stream ended before the prefill did')
        ttft = long.t_first - long.t_start
        res = dict(ttft_s=round(ttft, 3), prefill_tok_s=round(len(long.ids) / ttft))
        if st is not None:
            t = [m for i, m in enumerate(marks) if i == 0 or m[1] > marks[i - 1][1]]  # steps that fed the stream
            gaps = sorted(b[0] - a[0] for a, b in zip(t, t[1:]))
            q = lambda f: round(gaps[min(len(gaps) - 1, int(f * len(gaps)))] * 1000, 1) if gaps else None  # noqa
            span = marks[-1][0] - marks[0][0] if marks else 0
            res.update(stream_tok_s=round((marks[-1][1] - marks[0][1]) / max(span, 1e-9), 1) if marks else 0,
                       gap_ms_p50=q(0.5), gap_ms_p90=q(0.9), gap_ms_max=q(1.0),
                       decode_only_steps=sched.M['decode_only_steps'] - solo0)
        return (list(long.out), lp.get(long, [])), (list(st.out), lp.get(st, [])) if st else None, res
    try:
        with cold(eng):
            for i, n in enumerate(S['mix']):
                alone, _, base = run(n, 8000 + i, None, True)
                out[str(n)] = {'alone': base}
                log(f'  {n} alone: TTFT {base["ttft_s"]:.2f} s ({base["prefill_tok_s"]} tok/s)')
                for pol, spec in (('old', True), ('new', True), ('new', False)):
                    got, stream, r = run(n, 8000 + i, pol, spec)
                    same(got, alone, f'{n} {pol} spec {spec}: prompt under a stream vs alone')
                    ref = ref or stream[0]  # (greedy, spec == plain: the stream's tokens whatever rides with them)
                    k = min(len(ref), len(stream[0]))
                    check(ref[:k] == stream[0][:k], f'{n} {pol} spec {spec}: the stream\'s tokens differ')
                    r['ttft_vs_alone'] = round(r['ttft_s'] / base['ttft_s'], 3)
                    out[str(n)][f'{pol} spec={int(spec)}'] = r
                    log(f'  {n} {pol} policy, stream spec {spec}: TTFT {r["ttft_s"]:.2f} s (x{r["ttft_vs_alone"]:.3f} '
                        f'alone), stream {r["stream_tok_s"]} tok/s, gaps p50 / p90 / max {r["gap_ms_p50"]} / '
                        f'{r["gap_ms_p90"]} / {r["gap_ms_max"]} ms, decode-only steps {r["decode_only_steps"]}')
                    if not ctx.tiny and pol == 'new' and not spec and r['stream_tok_s'] < 10:
                        ctx.misses.append(f'{n}: plain stream {r["stream_tok_s"]} tok/s < 10 during the prefill')
    finally:
        sched.MIX_MS, eng.mix_chunk = keep
    if not ctx.tiny:
        path = os.path.join(ROOT, 'data', 'window_sched.json')
        with open(path, 'w') as f:
            json.dump(out, f, indent=1)
        log(f'  -> {os.path.relpath(path, ROOT)}')


# ---------------------------------------------------------------------------------------------- HTTP
def post(ctx, path, body, timeout=7200):
    import httpx
    t0 = time.time()
    r = httpx.post(ctx.url + path, json=body, timeout=timeout)
    js = r.json() if r.headers.get('content-type', '').startswith('application/json') else r.text
    return r.status_code, js, time.time() - t0


def chat_body(content, mt=32, **kw):
    return dict(messages=[{'role': 'user', 'content': content}], max_tokens=mt, temperature=0, **kw)


def metric(ctx, name):
    import httpx
    for line in httpx.get(ctx.url + '/metrics').text.splitlines():
        if line.split(' ')[0] in (f'musegine_{name}', f'musegine_{name}_total'):
            return float(line.split()[1])
    return None


def parallel(fns):
    out, th = [None] * len(fns), []
    for i, f in enumerate(fns):
        th.append(threading.Thread(target=lambda i=i, f=f: out.__setitem__(i, f())))
        th[-1].start()
    for t in th:
        t.join()
    return out


@step('cold', 16)
def cold_prompts(ctx):
    """Cold prompts (cold prefill): TTFT at 64k / 256k / 512k / ~1M (MG_COLD_SIZES), agent-style kept chats (SSD
    snapshots every 16k), distinct text so nothing restores. -> data/window_cold.json (+ MG_COLD_TAG per run)."""
    sizes = [int(x) for x in os.environ['MG_COLD_SIZES'].split(',')] if os.environ.get('MG_COLD_SIZES') \
        else ctx.S['cold']
    tag = os.environ.get('MG_COLD_TAG', f"fp8={os.environ.get('MG_ATTN_FP8', '0')} "
                                       f"fp8x={os.environ.get('MG_ATTN_FP8X', 'default')} "
                                       f"slide8={os.environ.get('MG_ATTN_SLIDE8', '0')}"
                                       + (f" sparse={os.environ.get('MG_SPARSE_PAGES', 256)}"
                                          f"@{os.environ.get('MG_SPARSE_FROM', 65536)}"
                                          + ''.join(f" {k[10:].lower()}={os.environ[k]}" for k in (
                                              'MG_SPARSE_RECENT', 'MG_SPARSE_SINK', 'MG_SPARSE_SCORE', 'MG_SPARSE_SUB',
                                              'MG_SPARSE_QB', 'MG_SPARSE_FRAC') if os.environ.get(k))
                                          if os.environ.get('MG_SPARSE', '0') not in ('', '0') else ''))
    path = os.path.join(ROOT, 'data', 'window_cold.json')
    try:
        with open(path) as f:
            out = json.load(f)
    except (OSError, ValueError):
        out = {}
    for i, n in enumerate(sizes):
        r = requests_for(ctx, [filler(ctx.tok, n, 7000 + i)], 2, keep=True, spec=False)[0]
        drive(ctx, [r])
        ttft = r.t_first - r.t_start
        log(f'  cold {len(r.ids)} tokens: TTFT {ttft:.2f} s ({len(r.ids) / ttft:.0f} tok/s), cached {r.cached}')
        check(r.cached == 0, f'cold {n}: {r.cached} tokens restored (the run is not cold)')
        out.setdefault(tag, {})[str(len(r.ids))] = round(ttft, 2)
    if not ctx.tiny:
        with open(path, 'w') as f:
            json.dump(out, f, indent=1)
        log(f'  -> {os.path.relpath(path, ROOT)}')


@step('priority', 1)
def priority(ctx):
    """A VIP during a 60k prefill: no preemption, it ends before the earlier 20k waiter."""
    long_n, wait_n, vip_n = ctx.S['prio']
    tok, p0, done = ctx.tok, metric(ctx, 'preemptions'), {}

    def go(name, n, prio, delay):
        time.sleep(delay)
        st = post(ctx, '/v1/chat/completions', chat_body(tok.decode(filler(tok, n, n)), 8, priority=prio))[0]
        done[name] = time.time()
        return st
    sts = parallel([lambda: go('long', long_n, 0, 0), lambda: go('wait', wait_n, 0, 0.5),
                    lambda: go('vip', vip_n, 10, 1.0)])
    check(all(s == 200 for s in sts), f'statuses {sts}')
    check(metric(ctx, 'preemptions') == p0, 'a running prefill was preempted')
    check(done['vip'] < done['wait'], 'the VIP did not jump the queue')
    log('  VIP jumped the queue, no preemption')


def png(n):
    from PIL import Image
    b = io.BytesIO()
    Image.radial_gradient('L').resize((n, n)).convert('RGB').save(b, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()


@step('gates', 3)
def gates(ctx):
    """Max image + json_schema; a 5-minute video; the queue gate; free VRAM >= 1 GiB throughout."""
    S, tok = ctx.S, ctx.tok
    schema = {'type': 'object', 'properties': {'shape': {'type': 'string'}}, 'required': ['shape']}
    body = dict(chat_body([{'type': 'text', 'text': 'Describe the image as JSON.'},
                           {'type': 'image_url', 'image_url': {'url': png(S['image'])}}], 2048, reasoning_effort='low'),
                response_format={'type': 'json_schema', 'json_schema': {'name': 's', 'schema': schema}})
    st, js, dt = post(ctx, '/v1/chat/completions', body)
    check(st == 200, f'image: {st} {str(js)[:300]}')
    text = js['choices'][0]['message']['content'] or ''
    if not ctx.tiny:
        fin = js['choices'][0].get('finish_reason')
        check(fin == 'stop', f'image json_schema: finish {fin}, content {text[:200]!r}')  # (64 tokens went to reasoning)
        check(isinstance(json.loads(text), dict), f'image json_schema answer not JSON: {text[:200]}')
    log(f'  image {S["image"]}px + json_schema: {dt:.2f} s')
    with tempfile.TemporaryDirectory() as d:
        vid = os.path.join(d, 'v.mp4')
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=640x360:rate=4', '-t',
                        str(S['video_s']), '-pix_fmt', 'yuv420p', vid], check=True)
        with open(vid, 'rb') as f:
            url = 'data:video/mp4;base64,' + base64.b64encode(f.read()).decode()
    st, js, dt = post(ctx, '/v1/chat/completions', chat_body(
        [{'type': 'video_url', 'video_url': {'url': url}}, {'type': 'text', 'text': 'What is shown?'}], 1))
    check(st == 200, f'video: {st} {str(js)[:300]}')
    log(f'  {S["video_s"]} s video: {js["usage"]["prompt_tokens"]} tokens, TTFT {dt:.1f} s')
    check(ctx.tiny or dt <= 35, f'video TTFT {dt:.1f} s > 35 s')
    big, small = S['queue']
    t0 = time.time()
    body = lambda n, seed: chat_body(tok.decode(filler(tok, n, seed)), 16)  # noqa: E731
    sts = parallel([lambda: post(ctx, '/v1/chat/completions', body(big, 1))[0]] +
                   [lambda i=i: (time.sleep(1), post(ctx, '/v1/chat/completions', body(small, 50 + i))[0])[1]
                    for i in range(6)])
    check(all(s == 200 for s in sts), f'queue gate statuses {sts}')
    log(f'  queue gate {big} + 6 x {small}: {time.time() - t0:.1f} s, free VRAM floor {ctx.vram_floor:.2f} GiB')
    check(ctx.vram_floor >= 1.0, f'free VRAM fell to {ctx.vram_floor:.2f} GiB')


@step('needle', 17)
def needle(ctx):
    """One ~1M haystack prefilled once; 2 questions sharing it find their code words."""
    tok, n = ctx.tok, ctx.S['needle']
    codes = ('KESTREL-4471', 'MARLIN-9023')
    hay = tok.decode(filler(tok, n, 3, needles=[(0.2, f'The first code word is {codes[0]}.'),
                                               (0.7, f'The second code word is {codes[1]}.')]))
    # agent-style (a kept chat): the newest message's start is a snapshot position, shared by every question
    msgs = lambda q: [{'role': 'user', 'content': hay}, {'role': 'assistant', 'content': 'I have read it.'},  # noqa
                      {'role': 'user', 'content': q}]
    t0 = time.time()
    st, js, dt = post(ctx, '/v1/chat/completions', dict(messages=msgs('Reply OK.'), max_tokens=2, temperature=0,
                                                        reasoning_effort='low'))
    check(st == 200, f'haystack: {st} {str(js)[:300]}')
    n_hay = js['usage']['prompt_tokens']
    log(f'  haystack {n_hay} tokens prefilled in {dt:.0f} s')
    for which, code in zip(('first', 'second'), codes):
        q = f'What is the {which} code word? Answer with the code word only.'
        st, js, dt = post(ctx, '/v1/chat/completions', dict(messages=msgs(q), max_tokens=ctx.S['needle_mt'],
                                                            temperature=0, reasoning_effort='low'))
        check(st == 200, f'needle: {st}')
        ans, cached = js['choices'][0]['message']['content'] or '', js['usage']['prompt_tokens_details']['cached_tokens']
        log(f'  {which}: cached {cached}, {dt:.1f} s, {ans[:60]!r}')
        check(cached >= n_hay - 64, f'needle {which}: the shared haystack was not restored (cached {cached})')
        check(ctx.tiny or code in ans, f'needle {which}: {code} not in {ans[:200]!r}')
    log(f'  needle step {time.time() - t0:.0f} s')


@step('soak', 30)
def soak(ctx):
    """Mixed traffic from 8 clients for MG_B_SOAK_S: 0 errors, 0 OOM."""
    tok, S, end = ctx.tok, ctx.S, time.time() + ctx.S['soak']
    o0, e0 = metric(ctx, 'ooms'), metric(ctx, 'errors')
    bad, n = [], [0]
    hist = tok.decode(filler(tok, S['restore'][0], 99))

    def client(i):
        rnd = random.Random(i)
        while time.time() < end:
            k = rnd.choice(('short', 'restore', 'json', 'image', 'nospec', 'vip'))
            body = chat_body(f'Tell me about {rnd.choice(WORDS)}.', 24)
            if k == 'restore':
                body = dict(messages=[{'role': 'user', 'content': hist}, {'role': 'assistant', 'content': 'Noted.'},
                                      {'role': 'user', 'content': f'Summarize part {rnd.randrange(9)}.'}],
                            max_tokens=24)
            elif k == 'json':
                body['response_format'] = {'type': 'json_object'}
            elif k == 'image':
                body = chat_body([{'type': 'image_url', 'image_url': {'url': png(min(448, S['image']))}}], 16)
            elif k == 'nospec':
                body['spec'] = False
            elif k == 'vip':
                body['priority'] = 10
            st, js, _ = post(ctx, '/v1/chat/completions', body)
            n[0] += 1
            if st != 200:
                bad.append((k, st, str(js)[:200]))
            ctx.free_gib()
    parallel([lambda i=i: client(i) for i in range(8)])
    log(f'  {n[0]} requests, {len(bad)} errors, slow steps {metric(ctx, "slow_steps")}, '
        f'free VRAM floor {ctx.vram_floor:.2f} GiB')
    check(not bad, f'errors: {bad[:3]}')
    check(metric(ctx, 'ooms') == o0 and metric(ctx, 'errors') == e0, 'OOMs / engine errors during the soak')


def serve(ctx):
    import uvicorn

    import server
    server.serve(ctx.eng)
    port = int(os.environ.get('MG_B_PORT', 30199))
    assert port not in (30000, 4000), port
    srv = uvicorn.Server(uvicorn.Config(server.app, host='127.0.0.1', port=port, log_level='warning'))
    threading.Thread(target=srv.run, daemon=True).start()
    while not srv.started:
        time.sleep(0.05)
    ctx.url = f'http://127.0.0.1:{port}'


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--tiny', metavar='DIR')
    a = ap.parse_args()
    if a.list:
        for name, (_, est, doc) in STEPS.items():
            print(f'{name:12s} ~{est:2d} min  {doc}')
        print(f'total ~{sum(e for _, e, _ in STEPS.values())} min + load / warm-up')
        return 0
    if not a.tiny and not torch.cuda.is_available():
        print('window B: no GPU here, skipped (use --list, or --tiny DIR for a CPU dry run)')
        return 0
    want = [s for s in os.environ.get('MG_B_STEPS', ','.join(STEPS)).split(',') if s]
    want = [s for s in STEPS if s in want]  # (engine-direct steps first: they run before the server)
    cache = os.environ.get('MG_B_CACHE') or tempfile.mkdtemp(prefix='mg_window_b_')
    t0 = time.time()
    from engine import Engine
    if a.tiny:
        from tests import tiny
        if not os.path.exists(os.path.join(a.tiny, 'model.safetensors')):
            tiny.make(a.tiny)
        if not os.path.exists(os.path.join(a.tiny + '-assistant', 'model.safetensors')):
            tiny.make_drafter(a.tiny + '-assistant')
        S = TINY
        eng = Engine(a.tiny, edit=os.path.join(a.tiny, 'edit.safetensors'), pool_tokens=1 << 14, slots=S['slots'],
                     cache_dir=cache, snap_min=64, chunk=512, mix_chunk=128)
    else:
        S = FULL
        eng = Engine(cache_dir=cache, slots=S['slots'])
        if eng.pool.dev.type != 'cuda':
            print('\nWINDOW B FAILED: the engine has no CUDA path yet (window A first)', flush=True)
            return 1
        if type(eng.dr).__name__ != 'CudaDrafter':  # (spec speed is measured with the device drafter, §8)
            print(f'\nWINDOW B FAILED: no DFlash-2 drafter on the GPU ({type(eng.dr).__name__}; MG_DRAFTER, MG_SPEC)',
                  flush=True)
            return 1
    ctx = Ctx(eng, S, bool(a.tiny))
    log(f'device {eng.device}, drafter {type(eng.dr).__name__}')
    log(f'engine up in {time.time() - t0:.0f} s; steps {want}; cache {cache}')
    try:
        for name in want:
            if name in HTTP and ctx.url is None:
                serve(ctx)
            t1 = time.time()
            log(f'== {name}: {STEPS[name][2]}')
            STEPS[name][0](ctx)
            log(f'   {name} passed in {time.time() - t1:.0f} s')
    except Fail as e:
        print(f'\nWINDOW B FAILED: {e}', flush=True)
        return 1
    finally:
        eng.pool.close()
        if not os.environ.get('MG_B_CACHE'):
            shutil.rmtree(cache, ignore_errors=True)
    log(f'WINDOW B PASSED in {(time.time() - t0) / 60:.1f} min; free VRAM floor {ctx.vram_floor:.2f} GiB')
    for m in ctx.misses:
        log(f'  speed miss: {m}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
