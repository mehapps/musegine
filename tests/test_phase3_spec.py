"""Phase 3, CPU: speculative decoding inside the engine (ARCHITECTURE §8, §10.5 "spec on == off"), on the tiny
synthetic target + a tiny DFlash-2 drafter (tests/tiny.py).

- the drafter ring (dflash2.RingDrafter): chunked extends == one extend, a 'dwin' snapshot restores the same drafts,
  coupled uniforms == the sampler's;
- greedy spec == plain token for token (and the logits rows the sampler saw, bit for bit), with the real (random)
  drafter, with oracle drafts that are right or wrong at chosen positions (multi-token rounds, rejections, bonus rows),
  and with prediction copies;
- seeded sampling (temperature, top-p / top-k, penalties, logit bias, min_tokens, logprobs) spec on == off;
- a stop inside a verify (EOS forced by a bias, max_tokens) ends exactly where plain does;
- a grammar-constrained request: each verify row is masked with the grammar state after the rows before it;
- batched spec: several speculating requests (drafter, copies, spec: false) in one step, with a prefill chunk riding
  along, each == alone with spec off;
- `spec: false` per request and spec off per engine make no drafts."""
import os

import pytest
import torch

import grammar
from engine_api import Prompt, Request, Sampling
from tests import tiny
from tests.test_phase2_engine import ids, run, same

pytestmark = pytest.mark.skipif(not (os.path.isdir(tiny.REAL) and os.path.isdir(tiny.DRAFTER)),
                                reason='checkpoints (tokenizer/config) not downloaded')
torch.set_num_threads(4)


@pytest.fixture(scope='module')
def ck(tmp_path_factory):
    d, edit = tiny.make(str(tmp_path_factory.mktemp('tiny')))
    tiny.make_drafter(d + '-assistant')  # (the engine finds `<model>-assistant` by default)
    return d, edit


def mk(ck, cache=None, snap_min=64, **kw):
    from engine import Engine
    return Engine(ck[0], edit=ck[1], pool_tokens=1 << 14, slots=4, cache_dir=cache, snap_min=snap_min, threads=4, **kw)


def rq(eng, prompt_ids, max_tokens=12, keep=False, prediction=None, spec=True, cons=None, raw=True, emit=None, **sp):
    return Request(Prompt(list(prompt_ids), keep=keep), eng.tok, max_tokens=max_tokens,
                   sp=Sampling(**dict(dict(seed=7), **sp)), raw=raw, prediction=prediction, spec=spec, cons=cons,
                   emit=emit)


def forwards(eng):
    """Count the engine's model forwards (steps that ran rows) in eng.n_fwd."""
    eng.n_fwd, f = 0, eng.m.forward

    def fwd(groups, **kw):
        eng.n_fwd += 1
        return f(groups, **kw)
    eng.m.forward = fwd


def oracle(eng, want, bad=(), conf=0.99):
    """Replace the drafter's ids (the real drafter still runs) with the request's plain continuation want[seed]; output
    index in `bad` gets a wrong token. conf high: the gate verifies them all."""
    real = eng.dr.draft

    def draft(items, k):
        ds = real(items, k)
        for (_, _, _, seed, step), d in zip(items, ds):
            w = want.get(seed)
            if w is None:
                continue
            ids_ = [w[i] + (i in bad) if i < len(w) else 1000 for i in range(step, step + len(d.ids))]
            d.ids, d.conf = ids_, [conf] * len(ids_)
        return ds
    eng.dr.draft = draft


def test_drafter_ring(ck):
    """Chunked extends == one extend (bit for bit); a 'dwin' snapshot restored into a fresh ring drafts the same;
    coupled_u == the sampler's uniforms."""
    import dflash2
    import kvpool
    import model
    from tests import kref
    eng = mk(ck)
    dr = eng.dr
    pool = kvpool.KVPool(1 << 12, 'cpu', wid='t', cache_dir=None)
    g = torch.Generator().manual_seed(0)
    taps = torch.randn(2300, 5, tiny.H, generator=g)
    a, b = model.Seq(pool, dring=dr.ring()), model.Seq(pool, dring=dr.ring())
    dr.extend([(a, 0, taps)])
    for i in range(0, 2300, 700):
        dr.extend([(b, i, taps[i:i + 700])])
    assert (a.dlo, a.dn) == (b.dlo, b.dn) == (2300 - model.R, 2300) and torch.equal(a.dring, b.dring)
    st = b.state(2300)
    c = model.Seq(pool, dring=dr.ring())
    c.load(st, 2300)
    assert (c.dlo, c.dn) == (2300 - 2048, 2300)
    da = dr.draft([(a, 5, 0.0, 1, 0), (b, 9, 1.0, 3, 4)])
    dc = dr.draft([(c, 5, 0.0, 1, 0), (c, 9, 1.0, 3, 4)])
    assert [d.ids for d in da] == [d.ids for d in dc] and len(da[0].ids) == 15
    assert 'dwin' not in b.state(2300, dwin=False) and 'dwin' not in b.state(2299)
    ix = torch.tensor([0, 7, 202047])
    assert torch.equal(dflash2.coupled_u(5, 9, ix), kref.gumbel_u(5, 9, 202048)[ix])


def test_greedy_spec_equals_plain(ck):
    """Greedy: the real drafter, oracle drafts (right, wrong at chosen positions), prediction copies (right, wrong):
    tokens and every sampled logits row identical to spec off; the oracle and copy runs take fewer forwards."""
    on, off = mk(ck), mk(ck, spec=False)
    assert on.dr is not None and off.dr is None
    p = ids(150, 1)
    base = rq(off, p, max_tokens=24, temperature=0.0)
    lb = run(off, [base])[base]
    off_out = base.out
    forwards(on)
    for kind in ('drafter', 'oracle', 'oracle-bad', 'copy', 'copy-bad'):
        pred = None
        if kind.startswith('copy'):
            pred = list(off_out)
            if kind == 'copy-bad':
                pred[9] += 1
        if kind.startswith('oracle'):
            want = {7: off_out}
            oracle(on, want, bad={5, 13} if kind == 'oracle-bad' else ())
        r = rq(on, p, max_tokens=24, temperature=0.0, prediction=pred)
        on.n_fwd = 0
        la = run(on, [r])[r]
        print(kind, 'forwards', on.n_fwd, 'for', len(r.out), 'tokens')
        assert r.out == off_out and same(la, lb), kind
        if kind != 'drafter':
            assert on.n_fwd < len(r.out) - 3, (kind, on.n_fwd)
        if kind.startswith('oracle'):
            del on.dr.draft


def test_seeded_sampling_spec_equals_plain(ck):
    """T = 1 with top-p / top-k, penalties, a logit bias, min_tokens and logprobs, drafts from prediction copies and
    oracle drafts: same tokens, same logits rows, same logprob info."""
    on, off = mk(ck), mk(ck, spec=False)
    p = ids(120, 2)
    sp = dict(temperature=1.0, top_p=0.9, top_k=50, repetition=1.1, presence=0.3, frequency=0.2,
              bias={1000: 2.0}, min_tokens=4, logprobs=3, seed=11)
    evb = []
    base = rq(off, p, max_tokens=20, emit=lambda *e: evb.append(e), **sp)
    lb = run(off, [base])[base]
    assert any(e[1][0] == 'text' and e[1][3] for e in evb)  # (logprob entries ride on the text events)
    forwards(on)
    for kind in ('copy', 'oracle'):
        ev = []
        r = rq(on, p, max_tokens=20, prediction=list(base.out) if kind == 'copy' else None,
               emit=lambda *e: ev.append(e), **sp)
        if kind == 'oracle':
            oracle(on, {11: base.out}, bad={7})
        on.n_fwd = 0
        la = run(on, [r])[r]
        print(kind, 'forwards', on.n_fwd, 'for', len(r.out), 'tokens')
        assert r.out == base.out and same(la, lb) and ev == evb, kind
        assert on.n_fwd < len(r.out) - 4, (kind, on.n_fwd)


def test_stop_inside_verify(ck):
    """EOS forced (bias, after min_tokens) and max_tokens both land inside a verified round: the request ends exactly
    as without spec (tokens, finish reason)."""
    on, off = mk(ck), mk(ck, spec=False)
    p = ids(90, 3)
    for sp in (dict(min_tokens=5, bias={200001: 1e4}), dict(max_tokens=7)):
        mt = sp.pop('max_tokens', 16)
        a, b = rq(on, p, max_tokens=mt, temperature=0.0, **sp), rq(off, p, max_tokens=mt, temperature=0.0, **sp)
        run(off, [b])
        oracle(on, {7: b.out + [5] * 20})
        run(on, [a])
        del on.dr.draft
        assert a.out == b.out and a.stats['finish_reason'] == b.stats['finish_reason'], (sp, a.out, b.out)


def test_grammar_spec(ck):
    """A json_object answer with no reasoning budget (the header and body are constrained): with the plain output as a
    prediction every row is verified at once and must see the grammar's mask after the rows before it."""
    on, off = mk(ck), mk(ck, spec=False)
    p = ids(60, 4)
    ts = grammar.compile_turn(off.tok, response_format={'type': 'json_object'}, think_budget=0)
    b = rq(off, p, max_tokens=24, temperature=0.0, raw=False, cons=grammar.Turn(ts))
    lb = run(off, [b])[b]
    a = rq(on, p, max_tokens=24, temperature=0.0, raw=False, cons=grammar.Turn(ts), prediction=list(b.out))
    forwards(on)
    la = run(on, [a])[a]
    assert a.out == b.out and same(la, lb)
    assert on.n_fwd < len(a.out) // 2, on.n_fwd


def test_batched_spec_equals_alone(ck):
    """Three decoding requests in one step (oracle drafter, prediction copies at T = 1, spec: false) while a fourth
    prefills in chunks that the decodes ride along with: each == its own spec-off run alone."""
    on, off = mk(ck), mk(ck, spec=False)
    specs = [(ids(80, 5), dict(temperature=0.0, seed=21)), (ids(140, 6), dict(seed=22)),
             (ids(60, 7), dict(temperature=0.0, seed=23)), (ids(700, 8), dict(seed=24))]
    alone = []
    for p, sp in specs:
        r = rq(off, p, max_tokens=14, **sp)
        alone.append((r, run(off, [r])[r]))
    oracle(on, {21: alone[0][0].out}, bad={6})
    rs = [rq(on, specs[0][0], max_tokens=14, **specs[0][1]),
          rq(on, specs[1][0], max_tokens=14, prediction=list(alone[1][0].out), **specs[1][1]),
          rq(on, specs[2][0], max_tokens=14, spec=False, **specs[2][1]),
          rq(on, specs[3][0], max_tokens=14, **specs[3][1])]
    rows = []
    f = on.m.forward
    on.m.forward = lambda groups, **kw: (rows.append([len(g.ids) for g in groups]), f(groups, **kw))[1]
    got = run(on, rs, chunk=128)
    for (r0, l0), r in zip(alone, rs):
        assert r.out == r0.out and same(got[r], l0)
    assert any(len(x) >= 2 and x[0] == 128 and max(x[1:]) > 1 for x in rows), rows  # verify rows rode with a chunk


def test_spec_off(ck):
    """spec: false per request, and an engine with spec off: one forward per token, no Spec object."""
    on, off = mk(ck), mk(ck, spec=False)
    p = ids(70, 9)
    for eng, flag in ((on, False), (off, True)):
        forwards(eng)
        r = rq(eng, p, max_tokens=8, temperature=0.0, spec=flag, prediction=ids(30, 10))
        eng.start(r)
        assert r._sp is None and r._s.dring is None
        eng.finish(r)
        r = rq(eng, p, max_tokens=8, temperature=0.0, spec=flag)
        run(eng, [r])
        assert eng.n_fwd == len(r.out)


def test_injected_rows(ck):
    """An engine-run tool search injects its output as pending tokens (engine_api.Request._inject): the decode group
    runs them all (no drafts that step), every row's K/V stays, and the next token's logits == a cold prefill of the
    same tokens. Pages reserved at start are topped up for the injected rows."""
    eng, off = mk(ck), mk(ck, spec=False)
    p, inj = ids(80, 11), ids(300, 12)[1:]
    r = rq(eng, p, max_tokens=4, temperature=0.0, prediction=inj[:20])
    seen = []
    orig = type(eng).sample
    eng.sample = lambda q, x: (seen.append(x.clone()), orig(q, x))[1]
    r.slot = 0
    eng.start(r)
    eng.step(r, 4096, [])
    t = r.out[0]
    r.pending, r.injected = [t] + inj, len(inj)  # (as _inject leaves it)
    pages = len(r._s.tbl.pages)
    eng.step(None, 0, [r])
    assert r._n == len(p) + 1 + len(inj) and len(r.out) == 2 and len(r._s.tbl.pages) > pages
    del eng.sample
    c = rq(off, p + [t] + inj, max_tokens=1, temperature=0.0)
    lc = run(off, [c])[c]
    assert torch.equal(seen[1], lc[0]) and r.out[1] == c.out[0]
    eng.finish(r)


def test_tree_size_by_batch():
    """decode r4: 31 nodes only for a lone request while the 32-row verify costs <= TREE31_GAIN x the 16-row round
    (verify_cost.json), 15 when batched or past that context; a cap below 31 (MG_TREE=15 / 0) is kept."""
    import spec

    def rnd(n, ctx):
        return spec.verify_cost(n, ctx) + spec.DRAFT + spec.ROUND_REST

    for ctx in (0, 512, 4096, 32768, 131072, 1 << 20):
        want = 31 if rnd(31, ctx) / rnd(15, ctx) <= spec.TREE31_GAIN else 15
        assert spec.tree_size(1, ctx, 31) == want
        for B in (2, 3, 4, 8):
            assert spec.tree_size(B, ctx, 31) == 15
        assert spec.tree_size(1, ctx, 15) == 15 and spec.tree_size(2, ctx, 0) == 0


def test_spec_r5_calibrated_cut():
    """spec r5: cal_logp == the logistic over cal_feats; a calibrated tree is still parents-first with values that never
    beat a parent's; a 31-node tree cut to 15 is exactly the 15-node tree; adapt_cut keeps 31 only when the tail's
    expected tokens pay for the 32-row round; tree_size gives 31 only to a lone adapt request."""
    import math
    import spec
    g = torch.Generator().manual_seed(3)
    cand = torch.stack([torch.randperm(500, generator=g)[:16] for _ in range(15)])
    for scale in (0.5, 4.0):  # flat and peaked lattices
        S = torch.randn(15, 16, 16, generator=g) * scale
        w = torch.tensor(spec.CAL_W)
        ref = torch.nn.functional.logsigmoid(spec.cal_feats(S) @ w[:-1] + w[-1])
        assert torch.allclose(spec.cal_logp(S), ref, atol=1e-5) and (ref <= 0).all()
        for cal in (None, spec.CAL_W):
            t15 = spec.tree(cand, S, 15, cal=cal)
            assert spec.tree(cand, S, 31, cal=cal, cut=lambda v: 15) == t15
            vals = []
            t31 = spec.tree(cand, S, 31, cal=cal, cut=lambda v: vals.extend(v) or len(v))
            assert len(t31[0]) == 31 and vals == sorted(vals)  # (pop order = best first)
            assert all(p < i for i, p in enumerate(t31[1]))
    c15, c31 = spec.round_cost(15), spec.round_cost(31)
    assert c31 > c15
    peaked = [-math.log(0.99 ** (i + 1)) for i in range(15)] + [30.0] * 16  # the tail holds ~nothing
    flat = [-math.log(0.3)] * 31
    assert spec.adapt_cut(peaked) == 15 and spec.adapt_cut(flat) == 31 and spec.adapt_cut(flat[:9]) == 9
    assert spec.tree_size(1, 512, 15, adapt=True) == 31 and spec.tree_size(2, 512, 15, adapt=True) == 15
    assert spec.tree_size(1, 512, 0, adapt=True) == 0 and spec.tree_size(1, 512, 15) == 15
