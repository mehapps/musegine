"""Phase 4, CPU: CUDA-graph readiness of the decode step (ARCHITECTURE §3.1). A captured graph replays fixed
addresses, so every per-step value of a decode / verify step must live in buffers allocated once and written in
place: engine.DecodeBuf (ids, positions, row counts, ring slots, output steps, seeds, sampler settings, page tables,
the logits the sampler reads) and the per-slot sliding / drafter rings.

- the step's preparation (engine._prep) creates no new torch storage after warm-up, across batch sizes 1..3, plain
  and verify widths (a TorchDispatchMode sees every aten op and its outputs);
- buffer and ring addresses never change, and the decode row groups the model runs are views of them;
- decode rows read through the buffers == the eager path (no decode slot), bit for bit."""
import os

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten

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


class NewStorage(TorchDispatchMode):
    """Records every aten op whose output tensor has storage none of its inputs had (an allocation)."""

    def __init__(self):
        super().__init__()
        self.new = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        ins = {t.untyped_storage().data_ptr() for t in tree_flatten((args, kwargs))[0] if isinstance(t, torch.Tensor)}
        out = func(*args, **kwargs)
        for t in tree_flatten(out)[0]:
            if isinstance(t, torch.Tensor) and t.untyped_storage().nbytes() and \
                    t.untyped_storage().data_ptr() not in ins:
                self.new.append(str(func))
        return out


def ptrs(eng):
    t = dict(eng.buf.tensors(), rings=eng.rings, drings=eng.drings)
    return {k: (v.data_ptr(), v.untyped_storage().nbytes()) for k, v in t.items()}


def test_decode_step_allocates_nothing(ck):
    """Three requests join one after another (batch 1, 2, 3), with oracle drafts (verify widths up to 16) and copies:
    every _prep after the first allocates no torch storage, buffer / ring addresses never move, and the decode groups
    the model runs alias the buffers (ids, page tables) and the rings."""
    with NewStorage() as ns:  # (the tracker sees allocations, and not in-place writes / views)
        x = torch.zeros(4)
        x[1:].copy_(torch.ones(3)[:3])
    assert len(ns.new) == 2
    eng = mk(ck)
    p0 = ptrs(eng)
    want, off = {}, mk(ck, spec=False)
    for i in range(3):
        r = rq(off, ids(60 + 10 * i, 120 + i), max_tokens=20, temperature=0.0, seed=70 + i)
        run(off, [r])
        want[70 + i] = r.out
    oracle(eng, want, bad={6, 11})
    allocs, groups = [], []
    prep = eng._prep

    def tracked(dec, drafts):
        with NewStorage() as ns:
            out = prep(dec, drafts)
        allocs.append((len(dec), max((len(d) for d in drafts), default=0), ns.new))
        groups.extend(g for *_, g in out if g.buffered)
        return out
    eng._prep = tracked
    rs = [rq(eng, ids(60 + 10 * i, 120 + i), max_tokens=20, temperature=0.0, seed=70 + i,
             prediction=list(want[71]) if i == 1 else None) for i in range(3)]
    run(eng, rs)
    assert [r.out for r in rs] == [want[70 + i] for i in range(3)]
    print([(b, w, len(n)) for b, w, n in allocs])
    assert {b for b, _, _ in allocs} >= {1, 2, 3} and max(w for _, w, _ in allocs) >= 8
    assert all(not n for _, _, n in allocs[1:]), [x for x in allocs if x[2]][:3]
    assert ptrs(eng) == p0
    b = eng.buf
    for g in groups:
        assert g.ids.untyped_storage().data_ptr() == b.di.untyped_storage().data_ptr()
        assert g.seq.tbl.t.untyped_storage().data_ptr() == b.tbl.untyped_storage().data_ptr()
        assert g.seq.ring.untyped_storage().data_ptr() == eng.rings.untyped_storage().data_ptr()


def test_buffered_equals_eager(ck):
    """The same requests decoded through the buffers (decode slots) and eagerly (no slot: own rings, list ids): the
    same tokens and logits rows."""
    specs = [(ids(70, 130), dict(seed=81)), (ids(50, 131), dict(temperature=0.0, seed=82))]
    got = []
    for slotted in (True, False):
        eng = mk(ck)
        rs = [rq(eng, p, max_tokens=8, **sp) for p, sp in specs]
        if not slotted:
            eng.slots = 0  # (run() still numbers slots 0, 1: >= eng.slots means no buffer row, no ring view)
        seen = run(eng, rs)
        got.append([(r.out, seen[r]) for r in rs])
    for (oa, la), (ob, lb) in zip(*got):
        assert oa == ob and same(la, lb)
