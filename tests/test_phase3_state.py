"""Phase 3, CPU: state robustness with speculation on (ARCHITECTURE §5, §10.5, lessons 4 and 12), tiny target + tiny
drafter.

- warm == cold bit for bit after GPU-park restores and after disk restores (fresh engine over the same cache dir: the
  S - 1 recompute, mid-prompt states without a drafter window), with multi-token spec rounds; the end-of-generation
  state written after spec rounds restores through the reply == a cold re-prefill; the drafter window rides in parks
  and prompt-end / end-of-generation states, so the first warm round drafts exactly what the cold run drafts;
- parked states are released under pool pressure (kept ones go to SSD and restore from there == cold);
- OOM recovery: a forced OOM in a mixed step restarts the prefill from its restore point and re-runs the decode rows
  (outputs unchanged); a second OOM fails only the prefill; an OOM on the decode retry fails the step's requests
  (503-class OutOfMemory) and the engine serves the next request; an OOM in a drafter round makes that step plain."""
import os

import pytest
import torch

import engine_api as ea
from tests import tiny
from tests.test_phase2_engine import ids, run, same
from tests.test_phase3_spec import mk, oracle, rq

pytestmark = pytest.mark.skipif(not (os.path.isdir(tiny.REAL) and os.path.isdir(tiny.DRAFTER)),
                                reason='checkpoints (tokenizer/config) not downloaded')
torch.set_num_threads(4)


@pytest.fixture(scope='module')
def ck(tmp_path_factory):
    d, edit = tiny.make(str(tmp_path_factory.mktemp('tiny')))
    tiny.make_drafter(d + '-assistant')
    return d, edit


def record_drafts(eng):
    """eng.drafts: the ids the drafter proposed, per round (the real drafter's, before any policy cut)."""
    eng.drafts, real = [], eng.dr.draft

    def draft(items, k):
        ds = real(items, k)
        eng.drafts.append([d.ids for d in ds])
        return ds
    eng.dr.draft = draft


def stop_after(eng, p, n=5, **kw):
    """A kept request ending naturally after n tokens (EOS held off by min_tokens, then forced by a bias)."""
    return rq(eng, p, keep=True, max_tokens=12, min_tokens=n - 1, bias={200001: 1e4}, temperature=0.0, **kw)


def plain(ck, p, mt=6, **sp):
    cold = mk(ck, None, snap_min=1 << 30, spec=False)
    r = rq(cold, p, max_tokens=mt, **sp)
    return r, run(cold, [r])[r]


def test_warm_equals_cold_park_spec(ck, tmp_path):
    """A kept chat ends after spec rounds (prediction copies); its prompt-end park, and its end-of-generation park
    (written at r._n after multi-token rounds), restore into requests whose tokens / logits == cold spec-off runs.
    The parks carry 'dwin', and the first warm round drafts what the cold spec-on run drafts."""
    eng = mk(ck, str(tmp_path / 'c'))
    p1, suf = ids(300, 5), ids(41, 6)[1:]
    off = mk(ck, None, spec=False)
    ref_a = stop_after(off, p1, n=8)
    run(off, [ref_a])
    a = stop_after(eng, p1, n=8, prediction=list(ref_a.out))
    run(eng, [a])
    assert a.out == ref_a.out and a.stats['finish_reason'] == 'stop' and len(a.out) == 8
    assert all('dwin' in pk.state for pk in eng.parked) and {pk.P for pk in eng.parked} == {300, 307}
    for prompt, S, sp in ((p1, 300, dict(seed=3)), (p1 + suf, 300, dict(temperature=0.0)),
                          (p1 + a.out + suf, 307, dict(seed=4))):
        w = rq(eng, prompt, max_tokens=6, **sp)
        record_drafts(eng)
        lw = run(eng, [w])[w]
        c, lc = plain(ck, prompt, **sp)
        cs = mk(ck, None, snap_min=1 << 30)  # cold, spec on: the drafter's view of the same tokens
        record_drafts(cs)
        x = rq(cs, prompt, max_tokens=6, **sp)
        run(cs, [x])
        assert w.cached == S and w.out == c.out == x.out and same(lw, lc)
        assert eng.drafts[0] == cs.drafts[0] and len(eng.drafts) == len(cs.drafts)
        del eng.dr.draft


def test_warm_equals_cold_disk_spec(ck, tmp_path):
    """Parks -> SSD states (with 'dwin'), pages -> SSD extents, then fresh engines over the cache dir: the prompt-end
    state (S - 1 re-run), a suffix past it, the end-of-generation state; and a long kept prompt restored from a
    mid-prompt snapshot (no 'dwin': the drafter context restarts there). Tokens / logits == cold; the first round's
    drafts == cold spec-on wherever the state carried the drafter window."""
    d = str(tmp_path / 'c')
    eng = mk(ck, d, snap_every=256)
    p1, suf = ids(300, 8), ids(30, 9)[1:]
    a = rq(eng, p1, keep=True, max_tokens=2)  # ends by length: no end-of-generation state
    b = stop_after(eng, ids(280, 10))
    big = ids(900, 12)
    c0 = rq(eng, big, keep=True, max_tokens=1)  # mid-prompt snapshots at 256 / 512 / 768 (snap_every)
    for r in (a, b, c0):
        run(eng, [r])
    eng.pool.release_parked()
    eng.pool._evict(len(eng.pool.evict))
    eng.pool.flush()
    eng.pool.close()
    cases = ((p1, 299, True), (p1 + suf, 300, True), (b.prompt.ids + b.out + suf, 284, True),
             (big[:800] + suf, 768, False))
    for prompt, S, dwin in cases:
        e2 = mk(ck, d, snap_every=256)
        st = e2.pool.restore(e2._ckeys(rq(e2, prompt)))[2]
        assert ('dwin' in st) == dwin, (S, list(st))
        w = rq(e2, prompt, max_tokens=4, seed=5)
        record_drafts(e2)
        lw = run(e2, [w])[w]
        c, lc = plain(ck, prompt, mt=4, seed=5)
        assert w.cached == S, (w.cached, S)
        assert w.out == c.out and same(lw, lc)
        if dwin:
            cs = mk(ck, None, snap_min=1 << 30)
            record_drafts(cs)
            run(cs, [rq(cs, prompt, max_tokens=4, seed=5)])
            assert e2.drafts[0] == cs.drafts[0]
        e2.pool.close()


def test_restart_restores_from_disk(ck, tmp_path):
    """Window C fix: a kept agent chat, then a plain engine close (no manual eviction) and a NEW engine over the same
    cache dir: the next turn restores from SSD (>= 90% cached, through the end-of-generation state) == cold, bit for
    bit. Pages reach SSD with every SSD state / kept park, and close() pushes the kept parks out."""
    d = str(tmp_path / 'c')
    eng = mk(ck, d, snap_every=256)
    p1 = ids(900, 21)
    a = stop_after(eng, p1)
    run(eng, [a])
    assert a.stats['finish_reason'] == 'stop'
    eng.close()
    assert any(f.endswith('.ext') for _, _, fs in os.walk(d) for f in fs)
    prompt = p1 + a.out + ids(30, 22)[1:]
    e2 = mk(ck, d, snap_every=256)
    w = rq(e2, prompt, max_tokens=4, seed=5)
    lw = run(e2, [w])[w]
    c, lc = plain(ck, prompt, mt=4, seed=5)
    assert w.stats['src'] == 'disk' and w.cached == len(p1) + len(a.out) - 1 >= 0.9 * len(prompt), w.cached
    assert w.out == c.out and same(lw, lc)
    e2.close()


def test_restart_with_omitted_reasoning(ck, tmp_path, monkeypatch):
    """A reply with reasoning and its shorter prompt are both valid branches after eviction."""
    d = str(tmp_path / 'c')
    eng = mk(ck, d, spec=False)
    p = ids(300, 21)
    reply = eng.tok.encode(' to=self<|message|>think<|eom|><|start|>assistant to=user<|message|>yes<|eot|>')
    visible = eng.tok.encode(' to=user<|message|>yes<|eot|>')
    a = rq(eng, p, keep=True, raw=False, max_tokens=len(reply) + 1)
    with monkeypatch.context() as m:
        m.setattr(type(eng), 'sample', staticmethod(lambda r, x: (reply[len(r.out)], None)))
        run(eng, [a])
    assert a.n_reason and a.stats['finish_reason'] == 'stop'
    eng.pool.release_parked(1)  # prompt evicted first, while the longer reply is still resident
    eng.close()
    e2 = mk(ck, d, spec=False)
    for history, expected in ((visible, len(p)), (reply, len(p) + len(reply) - 1)):
        prompt = p + history + ids(15, 22)[1:]
        w = rq(e2, prompt, max_tokens=4, seed=5)
        lw = run(e2, [w])[w]
        assert w.stats['src'] == 'disk' and w.cached == expected
        c, lc = plain(ck, prompt, mt=4, seed=5)
        assert w.out == c.out and same(lw, lc)
    e2.close()


def test_parks_released_under_pressure(ck, tmp_path):
    """A small pool full of parks admits a request that needs nearly every page: parks are pushed out (the kept chat
    to SSD), the request runs, and the kept chat later restores from SSD == cold."""
    from engine import Engine
    d = str(tmp_path / 'c')
    eng = Engine(ck[0], edit=ck[1], pool_tokens=4096, slots=2, cache_dir=d, snap_min=64, threads=4)
    chats = [stop_after(eng, ids(600, 30 + i)) for i in range(3)]
    for r in chats:
        run(eng, [r])
    assert len(eng.parked) == 6  # prompt end + end of generation, each
    big = rq(eng, ids(3500, 40), max_tokens=8)
    assert eng.can_start(big)
    run(eng, [big], chunk=1024)
    assert big.err is None and len(big.out) == 8
    assert len(eng.parked) < 6
    r0 = chats[0]
    prompt = r0.prompt.ids + r0.out + ids(20, 41)[1:]
    w = rq(eng, prompt, max_tokens=4, seed=9)
    lw = run(eng, [w])[w]
    c, lc = plain(ck, prompt, mt=4, seed=9)
    assert w.cached >= 600 and w.out == c.out and same(lw, lc)


class Boom:
    """Make eng.m.forward raise torch.OutOfMemoryError on the given call numbers (1-based, counted from here);
    .parks: the parked-state count seen at each call."""

    def __init__(self, eng, at):
        self.eng, self.at, self.n, self.f, self.parks = eng, set(at), 0, eng.m.forward, []
        eng.m.forward = self

    def __call__(self, groups, **kw):
        self.n += 1
        self.parks.append(len(self.eng.parked))
        if self.n in self.at:
            raise torch.OutOfMemoryError('forced')
        return self.f(groups, **kw)


def drive(eng, reqs):
    """Submit reqs to a sched.Scheduler over eng, iterate until all ended. -> ({request: [event kinds]}, {request:
    [logits rows sampled]})."""
    import sched
    s, kinds, seen = sched.Scheduler(eng, start=False), {}, {}
    orig = type(eng).sample
    eng.sample = lambda r, x: (seen.setdefault(r, []).append(x.clone()), orig(r, x))[1]
    for r in reqs:
        r.emit = lambda kind, ev, r=r: kind == 'event' or kinds.setdefault(r, []).append(kind)
        s.submit(r)
    while s.running() or s.depth():
        s.iterate(wait=False)
    del eng.sample
    return kinds, seen


def test_oom_recovery(ck, monkeypatch):
    """Scheduler-driven: a decodes, b's prefill chunk rides in the same step and hits OOM (call 2): every park is
    pushed out, b restarts from its restore point, a's row re-runs: both outputs == no OOM. With a second OOM on b's
    restarted chunk (call 4): b alone ends 'oom', a is unchanged. (MG_MIX_MS 0: no decode-only steps, which would
    move the counted calls; CPU steps run past the budget.)"""
    import sched
    monkeypatch.setattr(sched, 'MIX_MS', 0.0)
    p_dec, p_pf = ids(70, 50), ids(500, 51)
    want = {k: plain(ck, p, mt=8, seed=1) for k, p in (('a', p_dec), ('b', p_pf))}
    for at, pf_fails in (({2}, False), ({2, 4}, True)):
        eng = mk(ck)
        run(eng, [stop_after(eng, ids(120, 52), n=2)])  # leaves parks behind
        assert eng.parked
        boom = Boom(eng, at)
        a, b = rq(eng, p_dec, max_tokens=8, seed=1), rq(eng, p_pf, max_tokens=8, seed=1)
        kinds, seen = drive(eng, [a, b])
        assert eng.ooms == len(at) and boom.parks[2] == 0, (eng.ooms, boom.parks)
        assert kinds[a] == ['done'] and a.out == want['a'][0].out and same(seen[a], want['a'][1])
        if pf_fails:
            assert kinds[b] == ['oom'] and isinstance(b.err, ea.OutOfMemory)
        else:
            assert kinds[b] == ['done'] and b.out == want['b'][0].out and same(seen[b], want['b'][1])


def test_oom_fails_step_then_serves(ck):
    """An OOM on the decode rows' retry fails every request in the step ('oom'), frees their pages, and the next
    request is served normally. A drafter-round OOM makes one step plain: output unchanged."""
    import sched
    eng = mk(ck)
    free0 = eng.pool.free_pages()
    s, kinds = sched.Scheduler(eng, start=False), {}
    a, b = rq(eng, ids(60, 60), max_tokens=12, seed=2), rq(eng, ids(50, 61), max_tokens=12, seed=3)
    for r in (a, b):
        r.emit = lambda kind, ev, r=r: kind == 'event' or kinds.setdefault(r, []).append(kind)
        s.submit(r)
    for _ in range(4):
        s.iterate(wait=False)
    assert a.out and b.out and not a.done and s.prefill is None
    Boom(eng, {1, 2})
    s.iterate(wait=False)
    assert kinds[a] == ['oom'] and kinds[b] == ['oom'] and not s.running()
    assert eng.pool.free_pages() == free0
    real, calls = eng.dr.draft, []

    def draft(items, k):
        calls.append(len(items))
        if len(calls) == 1:
            raise torch.OutOfMemoryError('forced')
        return real(items, k)
    eng.dr.draft = draft
    c = rq(eng, ids(80, 62), max_tokens=6, seed=4, temperature=0.0)
    k, _ = drive(eng, [c])
    w, _ = plain(ck, ids(80, 62), mt=6, seed=4, temperature=0.0)
    assert k[c] == ['done'] and c.out == w.out and len(calls) > 1


def test_park_byte_cap(ck):
    """perf round 1: GPU parks past engine.park_cap bytes are released least recently used first, so only the newest
    fit; no cap (park_cap None) keeps every park as before."""
    eng = mk(ck, None, spec=False)
    assert eng.park_cap is None  # (off the GPU: no cap unless set)
    prompts = [ids(80, 40 + j) for j in range(4)]
    for p in prompts[:2]:
        run(eng, [rq(eng, p, keep=True, max_tokens=2)])
    assert len(eng.pool.parks) == 2
    one = eng.pool.parks[0].nbytes
    eng.park_cap = int(2.5 * one)
    for p in prompts[2:]:
        run(eng, [rq(eng, p, keep=True, max_tokens=2)])
    assert eng.pool.parked_bytes() <= eng.park_cap
    assert [pk.keys.tolist() for pk in eng.pool.parks] == [p for p in prompts[2:]]
    eng.park_cap = 0
    run(eng, [rq(eng, ids(80, 50), keep=True, max_tokens=2)])
    assert eng.pool.parks == []
