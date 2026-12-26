"""CPU: decode during prefill (sched MG_MIX_MS, ARCHITECTURE "scheduler: decode during prefill") over the FakeEngine.
Mixed steps slower than the budget get decode-only steps in between (never two in a row: the prefill always moves);
cheap ones none; a decoding request that outranks the prefill gets the tighter MG_MIX_MS_VIP; events of a request
that ends while a prefill goes on alone reach the event loop right away (window C vip, 2026-12-26: they waited for
the prefill's end)."""
import threading
import time

import pytest

import sched as S
from tests.test_phase1_sched import engine, make, run, tok  # noqa: F401 (tok: the fixture)
from tests.test_phase1_sched import MODEL  # noqa: F401
from tests.test_phase1_sched import pytestmark  # noqa: F401


@pytest.fixture(autouse=True)
def small(monkeypatch):
    monkeypatch.setattr(S, 'SHORT_MAX', 64)
    monkeypatch.setattr(S, 'SHORT_MIX', 32)
    monkeypatch.setattr(S, 'MIX_MS', 20.0)
    monkeypatch.setattr(S, 'MIX_MS_VIP', 20.0)
    monkeypatch.setattr(S, 'PRIORITY', True)


def kinds(eng, name='long'):
    """The steps while `name` prefills, in order: 'm' mixed (its chunk + decodes), 'd' decode-only."""
    ev = [e for e in eng.log if e[0] in ('chunk', 'step')]
    chunks = [i for i, e in enumerate(ev) if e[:2] == ('chunk', name)]
    seg, out = ev[chunks[0]:chunks[-1] + 1], ''
    for i, e in enumerate(seg):
        if e[0] == 'chunk':
            out += 'm'
        elif not (i and seg[i - 1][0] == 'chunk' and seg[i - 1][-2] == e[-2]):  # (else: its mixed step's)
            out += 'd'
    return out


def test_slow_mixed_steps_get_decode_only_steps(tok):
    """Mixed steps 30 ms vs a 20 ms budget, decode-only 5 ms: the prefill and decode-only steps alternate, every step
    carries the decode, the prefill finishes with mix_chunk chunks only, and the mean gap between decode steps stays
    under the budget (+ slack for a loaded host)."""
    eng = engine(tok, chunk=16, mix_chunk=4, chunk_s=0.03, step_s=0.005)
    res, reqs = run(tok, eng, [(0, 'dec', 16, 400, 0), (0.05, 'long', 160, 2, 0)])
    k = kinds(eng)
    assert 'dd' not in k and k.count('d') >= k.count('m') // 2, k  # no starvation either way
    asked = [e[3] for e in eng.log if e[:2] == ('chunk', 'long')]
    assert set(asked) == {4} and sum(e[2] for e in eng.log if e[:2] == ('chunk', 'long')) == 160, asked
    ch = [e for e in eng.log if e[:2] == ('chunk', 'long')]
    steps = [e[-1] for e in eng.log if e[0] == 'step' and ch[0][-1] <= e[-1] <= ch[-1][-1]]
    gap = (steps[-1] - steps[0]) / (len(steps) - 1)
    assert gap < 0.020 * 1.5, gap  # (alternating 30 + 5 ms: 17.5 ms)
    assert S.M['decode_only_steps'] >= k.count('d')
    assert res['long']['kind'] == res['dec']['kind'] == 'done' and len(reqs['dec'].out) == 400


def test_cheap_mixed_steps_unchanged(tok, monkeypatch):
    """Mixed steps under the budget: no decode-only steps; a short suffix takes mix_chunk rows too (MG_SHORT_MIX is the
    old policy's). MG_MIX_MS=0: the old policy (full chunks for a suffix < MG_SHORT_MIX, never decode-only)."""
    monkeypatch.setattr(S, 'MIX_MS', 100.0)
    eng = engine(tok, chunk=16, mix_chunk=4, chunk_s=0.01)
    run(tok, eng, [(0, 'dec', 16, 200, 0), (0.05, 'long', 96, 2, 0)])
    assert 'd' not in kinds(eng) and {e[3] for e in eng.log if e[:2] == ('chunk', 'long')} == {4}
    monkeypatch.setattr(S, 'MIX_MS', 0.0)
    eng = engine(tok, chunk=16, mix_chunk=4, chunk_s=0.03)
    run(tok, eng, [(0, 'dec', 16, 200, 0), (0.05, 'long', 96, 2, 0)])
    assert 'd' not in kinds(eng) and {e[3] for e in eng.log if e[:2] == ('chunk', 'long')} == {4, 16}


def test_vip_budget(tok, monkeypatch):
    """Mixed steps 30 ms: under a 100 ms budget no decode-only steps, unless the decoding request outranks the
    prefill (MG_MIX_MS_VIP 20 ms); same priority: none."""
    monkeypatch.setattr(S, 'MIX_MS', 100.0)
    for prio, want in ((10, True), (0, False)):
        eng = engine(tok, chunk=16, mix_chunk=4, chunk_s=0.03)
        run(tok, eng, [(0, 'dec', 16, 400, prio), (0.05, 'long', 120, 2, 0)])
        k = kinds(eng)
        assert ('d' in k) == want and 'dd' not in k, (prio, k)


def test_events_flow_while_a_prefill_runs_alone(tok):
    """A request ends while a long prefill goes on with no decodes: its events reach the event loop then, not at the
    prefill's end (the held wake of its last decode step used to wait for a decode step that never came)."""
    import asyncio
    loop = asyncio.new_event_loop()
    th = threading.Thread(target=loop.run_forever, daemon=True)
    th.start()
    got = {}

    class Q:  # (Outbox.drain runs on the loop and calls put_nowait)
        @staticmethod
        def put_nowait(m):
            if m[1] != 'event':
                got[m[0]] = time.time()
    box = S.Outbox.of(loop)
    eng = engine(tok, chunk=16, mix_chunk=4, chunk_s=0.02)
    sched = S.Scheduler(eng)
    try:
        rs = [make(tok, 'dec', 16, 20), make(tok, 'long', 640, 1)]  # ('dec' ends in a mixed step)
        for r in rs:
            r.emit = lambda kind, v, r=r: box.put(Q, (r.name, kind))
            sched.submit(r)
            time.sleep(0.05)
        t0 = time.time()
        while len(got) < 2 and time.time() - t0 < 30:
            time.sleep(0.01)
        assert set(got) == {'dec', 'long'}, got
        assert got['long'] - got['dec'] > 0.3, got  # (~35 more 20 ms chunks after 'dec' ends)
    finally:
        sched.close(5)
        S.Outbox.release()
        loop.call_soon_threadsafe(loop.stop)
        th.join()
