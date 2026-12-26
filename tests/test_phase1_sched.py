"""Phase 1, CPU: sched.Scheduler over the FakeEngine. Priority order, every decode a row every step, mixed steps
(mix_chunk rows while decodes ride along, full chunks alone or for a short suffix), VIP never pauses running work
(lesson 5), head of line, cancellation, NoRoom / OOM, short-first (same priority, between chunks), multi-token
steps (speculation), prefix restores (a park resumes at S with its logits; a disk state re-runs S - 1), no page
leak. Adapted from qwengine's test_batch_sched / test_sched scenarios (each encodes a production incident)."""
import os
import threading
import time

import pytest

import sched as S
from chat.tok import Tok
from engine_api import Prompt, Request, Sampling
from fake_engine import FakeEngine

MODEL = os.path.join(os.environ.get('MG_MODELS', os.path.expanduser('~/llm/models')), 'Muse-Glimmer-1.5-30B-NVFP4')
pytestmark = pytest.mark.skipif(not os.path.isdir(MODEL), reason='checkpoint not downloaded')


@pytest.fixture(scope='module')
def tok():
    return Tok(MODEL)


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(S, 'SHORT_MAX', 64)
    monkeypatch.setattr(S, 'SHORT_MIX', 32)
    monkeypatch.setattr(S, 'NOROOM_S', 30)


def engine(tok, **kw):
    kw = dict(dict(slots=4, chunk=16, mix_chunk=4, chunk_s=0.01, step_s=0.005), **kw)
    e = FakeEngine(tok, **kw)
    word = tok.encode(' x')
    e.script = lambda r: word * 5000
    return e


def make(tok, name, plen, toks, prio=0, keep=False, res=None):
    """A raw-prompt request of plen tokens wanting toks output tokens."""
    res = res if res is not None else {}
    ev = threading.Event()

    def emit(kind, v):
        if kind != 'event':
            res[name] = dict(kind=kind, msg=v, t=time.time())
            ev.set()
    r = Request(Prompt([100 + i % 50 for i in range(plen)], keep=keep), tok, max_tokens=toks, raw=True, prio=prio,
                emit=emit, sp=Sampling(seed=1))
    r.name, r.ev = name, ev
    return r


def run(tok, eng, specs, sched=None):
    """specs: [(delay, name, prompt tokens, output tokens, prio)] submitted from threads. -> ({name: result}, reqs)"""
    sched = sched or S.Scheduler(eng)
    res, reqs = {}, {}

    def one(delay, name, plen, toks, prio):
        time.sleep(delay)
        r = reqs[name] = make(tok, name, plen, toks, prio, res=res)
        sched.submit(r)
        assert r.ev.wait(60), name
    th = [threading.Thread(target=one, args=s) for s in specs]
    for t in th:
        t.start()
    for t in th:
        t.join()
    return res, reqs


def order(res):
    return sorted(res, key=lambda k: res[k]['t'])


def starts(eng):
    return [e[1] for e in eng.log if e[0] == 'start']


def test_priority_order(tok):
    eng = engine(tok, slots=1)
    res, _ = run(tok, eng, [(0, 'blocker', 16, 60, 10), (0.05, 'a', 16, 1, 0), (0.1, 'b', 16, 1, 5),
                            (0.15, 'c', 16, 1, 0), (0.2, 'd', 16, 1, 5)])
    assert order(res) == ['blocker', 'b', 'd', 'a', 'c'], order(res)
    assert all(v['kind'] == 'done' for v in res.values()) and eng.free == eng.total


def test_rows_every_step(tok):
    eng = engine(tok)
    res, reqs = run(tok, eng, [(0, 'x', 16, 30, 0), (0.01, 'y', 16, 30, 0), (0.02, 'z', 16, 30, 0)])
    steps = [e[2] for e in eng.log if e[0] == 'step']
    assert max(len(s) for s in steps) == 3
    for n in 'xyz':
        idx = [i for i, s in enumerate(steps) if n in s]
        assert idx == list(range(idx[0], idx[-1] + 1)), (n, idx)  # never skipped once decoding
        assert len(reqs[n].out) == 30 and reqs[n].stats['finish_reason'] == 'length'


def test_mixed_steps(tok, monkeypatch):
    """A long prefill while a request decodes: every step carries the decode row and a mix_chunk prefill chunk (no
    stall, no time-slicing); alone, prefill chunks are full; a short suffix gets full chunks even with decodes (the
    old policy, MG_MIX_MS=0; test_sched_mix: the new one)."""
    monkeypatch.setattr(S, 'MIX_MS', 0.0)
    eng = engine(tok, chunk=16, mix_chunk=4)
    res, reqs = run(tok, eng, [(0, 'dec', 16, 200, 0), (0.1, 'long', 160, 2, 0)])
    ch = [e for e in eng.log if e[0] == 'chunk' and e[1] == 'long']
    asked = [e[3] for e in ch]  # mix_chunk while 'dec' decodes; full chunks once < SHORT_MIX is left
    assert asked[0] == 4 and set(asked) == {4, 16} and asked.count(4) >= (160 - 32) // 4, asked
    t0, t1 = ch[0][-1], ch[-1][-1]
    steps = [e for e in eng.log if e[0] == 'step' and t0 <= e[-1] <= t1]
    assert len(steps) >= len(ch) - 1 and all('dec' in e[2] for e in steps)
    eng = engine(tok, chunk=16, mix_chunk=4)
    run(tok, eng, [(0, 'alone', 48, 1, 0)])
    assert [e[2] for e in eng.log if e[0] == 'chunk'] == [16, 16, 16]
    eng = engine(tok, chunk=16, mix_chunk=4)
    run(tok, eng, [(0, 'dec', 16, 200, 0), (0.1, 'warm', 24, 1, 0)])  # 24 < SHORT_MIX: full chunks
    assert [e[3] for e in eng.log if e[:2] == ('chunk', 'warm')] == [16, 16]


def test_vip_never_pauses(tok):
    """All slots decoding: a VIP waits for a free slot (no decode paused), then goes ahead of an earlier waiter. A VIP
    arriving during a long prefill doesn't pause it either."""
    eng = engine(tok, slots=3)
    res, reqs = run(tok, eng, [(0, 'l1', 16, 40, 0), (0.01, 'l2', 16, 40, 0), (0.02, 'l3', 16, 40, 0),
                               (0.15, 'same', 16, 3, 0), (0.2, 'vip', 16, 3, 10)])
    assert not eng.has('preempt') and starts(eng) == ['l1', 'l2', 'l3', 'vip', 'same'], starts(eng)
    for n in ('l1', 'l2', 'l3'):
        assert len(reqs[n].out) == 40
    eng = engine(tok, slots=4)
    res, _ = run(tok, eng, [(0, 'low', 400, 2, 0), (0.05, 'n', 400, 2, 0), (0.1, 'vip', 16, 2, 10)])
    assert not eng.has('preempt') and starts(eng) == ['low', 'vip', 'n'], starts(eng)


def test_head_of_line(tok):
    eng = engine(tok, pages=10)  # 256 tokens a page
    res, _ = run(tok, eng, [(0, 'r1', 16, 1500, 0), (0.05, 'big', 16, 1200, 0), (0.08, 'small', 16, 10, 0),
                            (0.1, 'lower', 16, 10, -1)])
    first = [e[1] for e in eng.log if e[0] == 'chunk']
    assert eng.has('noroom', 'big') and first.index('big') < first.index('small') < first.index('lower'), first
    assert res['r1']['t'] < res['big']['t'] and eng.free == eng.total


def test_cancel(tok):
    eng = engine(tok, slots=1)
    sched = S.Scheduler(eng)
    rs = [make(tok, n, 16, t) for n, t in (('c1', 1000), ('c2', 1000), ('c3', 2))]
    for r in rs:
        sched.submit(r)
    time.sleep(0.2)
    rs[1].cancel.set()  # queued
    rs[0].cancel.set()  # decoding
    assert rs[2].ev.wait(10)
    time.sleep(0.05)
    assert not eng.has('start', 'c2') and not rs[0].done and eng.free == eng.total
    assert sched.running() == 0 and sched.depth() == 0


def test_noroom_and_oom(tok, monkeypatch):
    monkeypatch.setattr(S, 'NOROOM_S', 0.3)
    eng = engine(tok, pages=10)
    sched = S.Scheduler(eng)
    r1, wait = make(tok, 'r1', 16, 1800), make(tok, 'wait', 16, 1000)
    never, oom = make(tok, 'never', 16, 1), make(tok, 'oom', 16, 1)
    never.fake_noroom, oom.fake_oom = True, True
    res = {}
    for r in (r1, wait, oom):
        r.emit = (lambda r: lambda k, v: (res.__setitem__(r.name, (k, v, time.time())), r.ev.set()) if k != 'event'
                  else None)(r)
        sched.submit(r)
    for r in (r1, wait, oom):
        assert r.ev.wait(20)
    assert res['wait'][0] == 'done' and res['wait'][2] > res['r1'][2] and res['oom'][0] == 'oom'
    never.emit = lambda k, v: (res.__setitem__('never', (k, v)), never.ev.set()) if k != 'event' else None
    sched.submit(never)
    assert never.ev.wait(10) and res['never'][0] == 'error' and 'KV cache full' in res['never'][1]
    assert eng.free == eng.total


def test_short_first(tok, monkeypatch):
    eng = engine(tok, chunk=16, chunk_s=0.02)
    res, reqs = run(tok, eng, [(0, 'cold', 480, 2, 0), (0.15, 'warm', 32, 2, 0)])
    assert res['warm']['t'] < res['cold']['t'] and eng.has('preempt', 'cold')
    assert sum(e[2] for e in eng.log if e[:2] == ('chunk', 'cold')) == 480  # resumed where it was: no row twice
    assert S.M['short_preemptions'] >= 1
    eng = engine(tok, chunk=16, chunk_s=0.02)
    res, _ = run(tok, eng, [(0, 'cold', 480, 1, 0), (0.1, 'w1', 16, 1, 0), (0.1, 'w2', 16, 1, 0), (0.1, 'w3', 16, 1, 0)])
    ev = ['P' if e[0] == 'preempt' else 'c' for e in eng.log if e[:2] in (('chunk', 'cold'), ('preempt', 'cold'))]
    assert ev.count('P') == 3 and 'PP' not in ''.join(ev), ev  # a cold chunk between preemptions
    for specs in ([(0, 'cold', 480, 1, 5), (0.1, 'warm', 16, 1, 0)],    # lower priority: waits
                  [(0, 'cold', 480, 1, 0), (0.1, 'vip', 16, 1, 10)],    # higher: queued first, never pauses it
                  [(0, 'cold', 480, 1, 0), (0.1, 'mid', 80, 1, 0)]):    # 80 > SHORT_MAX: FIFO
        eng = engine(tok, chunk=16, chunk_s=0.01)
        res, _ = run(tok, eng, specs)
        assert not eng.has('preempt') and order(res)[0] == 'cold', (specs, order(res))
    monkeypatch.setattr(S, 'SHORT_FIRST', False)
    eng = engine(tok, chunk=16, chunk_s=0.01)
    res, _ = run(tok, eng, [(0, 'cold', 480, 1, 0), (0.1, 'warm', 16, 1, 0)])
    assert not eng.has('preempt') and order(res) == ['cold', 'warm']


def test_multi_token_steps(tok):
    eng = engine(tok, spec_k=5)
    res, reqs = run(tok, eng, [(0, 'a', 16, 23, 0), (0, 'b', 16, 7, 0)])
    assert len(reqs['a'].out) == 23 and len(reqs['b'].out) == 7  # never past max_tokens
    assert sum(1 for e in eng.log if e[0] == 'step') <= 6


def test_prefix_restore(tok):
    """A finished keep prompt is restorable: from a park the next identical prompt resumes at S with its logits (no
    prefill rows), from disk it re-runs position S - 1 (one row): the scheduler path is the same."""
    for disk, rows in ((False, 0), (True, 1)):
        eng = engine(tok, disk=disk)
        sched = S.Scheduler(eng)
        a = make(tok, 'a', 40, 3, keep=True)
        sched.submit(a)
        assert a.ev.wait(10)
        b = make(tok, 'b', 40, 3, keep=True)
        sched.submit(b)
        assert b.ev.wait(10)
        assert b.cached == 40 - rows and b.out == a.out and b.stats['cached_tokens'] == 40 - rows
        assert [e[2] for e in eng.log if e[:2] == ('chunk', 'b')] == [rows]


def test_one_token(tok):
    eng = engine(tok)
    res, reqs = run(tok, eng, [(0, 'one', 20, 1, 0)])
    assert len(reqs['one'].out) == 1 and not any(e[0] == 'step' for e in eng.log) and eng.free == eng.total


def test_outbox_hold():
    import asyncio
    loop = asyncio.new_event_loop()
    th = threading.Thread(target=loop.run_forever, daemon=True)
    th.start()
    q, box = asyncio.Queue(), S.Outbox(loop)

    def got():
        async def d():
            await asyncio.sleep(0.05)
            return [q.get_nowait() for _ in range(q.qsize())]
        return asyncio.run_coroutine_threadsafe(d(), loop).result()
    try:
        box.put(q, 1)
        assert got() == [1]
        S.Outbox.hold = True
        box.put(q, 2)
        box.put(q, 3)
        assert got() == []
        S.Outbox.flush()  # (the engine, right after launching the next step)
        assert got() == [2, 3]
        box.put(q, 4)
        S.Outbox.release()
        assert got() == [4] and not S.Outbox.hold
    finally:
        S.Outbox.release()
        loop.call_soon_threadsafe(loop.stop)
        th.join()


def test_priority_off(tok, monkeypatch):
    """MG_PRIORITY=0 (prod's setting, qwengine QW_PRIORITY=0): every request queues in arrival order."""
    monkeypatch.setattr(S, 'PRIORITY', False)
    sch = S.Scheduler(engine(tok), start=False)
    a, b = make(tok, 'a', 8, 1), make(tok, 'vip', 8, 1, prio=10)
    sch.submit(a)
    sch.submit(b)
    assert b.prio == 0 and [x[2] for x in sorted(sch.heap)] == [a, b]
