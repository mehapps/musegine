"""Phase 3, CPU: sched.Scheduler driving the real engine (tiny target + tiny drafter), speculation on (ARCHITECTURE
§3.7, §5, lesson 5). Every output is compared with the same request run alone with speculation off.

- mixed steps: requests decode (drafter rounds, copies, spec: false) while later ones prefill; n = 2 choices of one
  prompt share it (the second restores the first's prompt-end park, logits included);
- priority: a VIP never pauses the running prefill (it waits for its last chunk, then jumps the queue); a short
  same-priority request preempts a long prefill between chunks, which resumes at its position (drafter window in the
  park); cancelling the parked one drops its park;
- cancellation mid-spec: the request stops, its pages come back, the other streams are unchanged;
- NoRoom: a request that doesn't fit waits for pages, then runs; every page comes back;
- restore cost: uncached() counts SSD states found by kvpool.restore_point (a prompt-end state re-runs one token)."""
import os

import pytest
import torch

import sched
from tests import tiny
from tests.test_phase2_engine import ids, run, same
from tests.test_phase3_spec import mk, oracle, rq
from tests.test_phase3_state import plain

pytestmark = pytest.mark.skipif(not (os.path.isdir(tiny.REAL) and os.path.isdir(tiny.DRAFTER)),
                                reason='checkpoints (tokenizer/config) not downloaded')
torch.set_num_threads(4)


@pytest.fixture(scope='module')
def ck(tmp_path_factory):
    d, edit = tiny.make(str(tmp_path_factory.mktemp('tiny')))
    tiny.make_drafter(d + '-assistant')
    return d, edit


class Drive:
    """A Scheduler over eng (no worker thread): submit(), iterate until idle; records event kinds, the sampled
    logits rows, and the order requests start in."""

    def __init__(self, eng):
        self.eng, self.s, self.kinds, self.seen, self.starts = eng, sched.Scheduler(eng, start=False), {}, {}, []
        orig, start = type(eng).sample, eng.start
        eng.sample = lambda r, x: (self.seen.setdefault(r, []).append(x.clone()), orig(r, x))[1]
        eng.start = lambda r: (start(r), self.starts.append(r))[0]

    def submit(self, *rs):
        for r in rs:
            r.emit = lambda kind, ev, r=r: kind == 'event' or self.kinds.setdefault(r, []).append(kind)
            self.s.submit(r)

    def until(self, cond=None, limit=10000):
        for _ in range(limit):
            if cond is not None and cond():
                return
            if not (self.s.running() or self.s.depth()):
                assert cond is None, 'idle before the condition held'
                return
            self.s.iterate(wait=False)
        raise AssertionError('no progress')


def alone(ck, p, mt, **sp):
    r, lg = plain(ck, p, mt=mt, **sp)
    return r.out, lg


def test_mixed_spec_and_n_choices(ck, monkeypatch):
    """Four requests through the scheduler: oracle drafter (greedy), prediction copies (T = 1), spec: false, and two
    choices of one 300-token prompt (different seeds). Decodes ride along with later prefills, every other step a
    decode-only one (MG_MIX_MS 1 ms: every mixed step is late); the second choice restores the first's prompt-end
    park (logits included); every output == alone with spec off."""
    monkeypatch.setattr(sched, 'MIX_MS', 1.0)
    solo0 = sched.M['decode_only_steps']
    eng = mk(ck, chunk=256, mix_chunk=128)
    shared = ids(300, 70)
    specs = [(ids(90, 71), dict(temperature=0.0, seed=31), {}), (ids(150, 72), dict(seed=32), dict(pred=True)),
             (ids(60, 73), dict(seed=33), dict(spec=False)), (shared, dict(seed=34), {}), (shared, dict(seed=35), {})]
    want = [alone(ck, p, 10, **sp) for p, sp, _ in specs]
    oracle(eng, {31: want[0][0]}, bad={4})
    rs = [rq(eng, p, max_tokens=10, spec=o.get('spec', True), prediction=list(w[0]) if o.get('pred') else None, **sp)
          for (p, sp, o), w in zip(specs, want)]
    rows = []
    f = eng.m.forward
    eng.m.forward = lambda groups, **kw: (rows.append([len(g.ids) for g in groups]), f(groups, **kw))[1]
    d = Drive(eng)
    d.submit(*rs)
    d.until()
    for r, (out, lg) in zip(rs, want):
        assert d.kinds[r] == ['done'] and r.out == out and same(d.seen[r], lg)
    assert rs[4].cached == 300 and rs[3].cached == 0
    assert any(x[0] > 1 and len(x) > 1 and max(x[1:]) > 1 for x in rows), rows  # verify rows rode with a chunk
    assert sched.M['decode_only_steps'] > solo0


def test_priority_and_short_first(ck):
    """A VIP arriving during a long prefill waits for its last chunk (no preemption), then starts before an earlier
    same-priority waiter. A short same-priority request preempts a long prefill after its first chunk; the long one
    resumes at its position from the park (drafter window included) and both outputs == alone. Cancelling a parked,
    waiting request drops its park."""
    eng = mk(ck, chunk=128, mix_chunk=128)
    pl, pv, pw = ids(700, 80), ids(40, 81), ids(45, 82)
    d = Drive(eng)
    m0 = dict(sched.M)
    L, W_, V = (rq(eng, pl, max_tokens=6, seed=41), rq(eng, pw, max_tokens=4, seed=42),
                rq(eng, pv, max_tokens=4, seed=43))
    V.prio = 10
    d.submit(L)
    d.until(lambda: L.a >= 128)
    d.submit(W_)  # same priority, short: L is parked between chunks, W_ runs, L resumes
    d.until(lambda: len(d.starts) >= 3)
    assert sched.M['short_preemptions'] == m0['short_preemptions'] + 1 and d.starts[:3] == [L, W_, L]
    resume = L.cached
    assert resume >= 128 and resume % 128 == 0 and not any(not pk.keep for pk in eng.parked)  # (its park: dropped)
    d.submit(V)  # L is prefilling again: the VIP waits for its last chunk, no preemption across priorities
    d.until(lambda: V._s is not None if hasattr(V, '_s') else False)
    assert L.a >= len(L.ids) and sched.M['preemptions'] == m0['preemptions'] + 1
    d.until()
    for r, p, n, sp in ((L, pl, 6, 41), (W_, pw, 4, 42), (V, pv, 4, 43)):
        out, lg = alone(ck, p, n, seed=sp)
        assert d.kinds[r] == ['done'] and r.out == out and same(d.seen[r], lg), r is L
    # a parked waiting request cancelled: its park is dropped
    L2, S2 = rq(eng, ids(600, 83), max_tokens=3, seed=44), rq(eng, ids(30, 84), max_tokens=4, seed=45)
    d.submit(L2)
    d.until(lambda: L2.a >= 128)
    d.submit(S2)
    d.until(lambda: L2._s is None and S2.a >= len(S2.ids))
    assert any(not pk.keep and pk.P == L2.a for pk in eng.parked)
    L2.cancel.set()
    d.until()
    assert not any(not pk.keep and pk.P == L2.a for pk in eng.parked) and d.kinds[S2] == ['done']


def test_cancel_mid_spec(ck):
    """Two speculating streams (oracle drafts: multi-token rounds); one is cancelled between steps: it stops with no
    event (the client is gone), its pages come back, the other == alone."""
    eng = mk(ck, snap_min=1 << 30)
    free0 = eng.pool.free_pages()
    pa, pb = ids(80, 90), ids(70, 91)
    wa, wb = alone(ck, pa, 40, temperature=0.0, seed=51), alone(ck, pb, 40, temperature=0.0, seed=52)
    oracle(eng, {51: wa[0], 52: wb[0]}, bad={9, 20})
    a, b = rq(eng, pa, max_tokens=40, temperature=0.0, seed=51), rq(eng, pb, max_tokens=40, temperature=0.0, seed=52)
    d = Drive(eng)
    d.submit(a, b)
    d.until(lambda: len(b.out) > 8)
    b.cancel.set()
    n = len(b.out)
    d.until()
    assert b not in d.kinds and len(b.out) == n and b.out == wb[0][:n]
    assert d.kinds[a] == ['done'] and a.out == wa[0] and same(d.seen[a], wa[1])
    assert eng.pool.free_pages() == free0


def test_noroom_waits_then_runs(ck):
    """A pool with room for two of three requests: the third waits (NoRoom, head of line) until pages free up, then
    runs; outputs == alone and every page comes back."""
    from engine import Engine
    eng = Engine(ck[0], edit=ck[1], pool_tokens=2048, slots=3, cache_dir=None, snap_min=1 << 30, threads=4)
    free0 = eng.pool.free_pages()
    ps = [ids(500, 100 + i) for i in range(3)]
    stop = dict(min_tokens=3, bias={200001: 1e4})  # (EOS forced after 4 tokens keeps it short)
    rs = [rq(eng, p, max_tokens=200 if i < 2 else 100, seed=60 + i, **stop) for i, p in enumerate(ps)]  # 3 pages each
    d = Drive(eng)
    d.submit(*rs)
    d.until(lambda: getattr(rs[2], 'noroom0', None) is not None)  # it waited for pages
    assert rs[2] not in d.starts
    d.until()
    assert all(d.kinds[r] == ['done'] for r in rs) and d.starts == rs
    out, lg = alone(ck, ps[2], 100, seed=62, **stop)
    assert rs[2].out == out and same(d.seen[rs[2]], lg)
    assert eng.pool.free_pages() == free0


def test_uncached_counts_disk_states(ck, tmp_path):
    """A waiting request's uncached() (short-first's cost) counts SSD states via kvpool.restore_point: a kept chat's
    end-of-generation state pushed to SSD (the prompt-end park it extends is dropped, not spilled); a prompt equal to
    a stored state re-runs one token."""
    from tests.test_phase3_state import stop_after
    eng = mk(ck, str(tmp_path / 'c'))
    p1 = ids(300, 110)
    a = stop_after(eng, p1)
    run(eng, [a])
    eng.pool.release_parked()
    assert not eng.parked and eng.pool.states
    suf = ids(25, 111)[1:]
    for prompt, S in ((p1 + a.out[:4], 303), (p1 + a.out + suf, 304), (ids(200, 112), 0)):
        r = rq(eng, prompt)
        assert eng.uncached(r) == len(prompt) - S, (len(prompt), S, eng.uncached(r))
