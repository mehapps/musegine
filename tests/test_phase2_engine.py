"""Phase 2, CPU: the real engine (engine.py over model.py's kref torch path) on a tiny synthetic checkpoint with the
real layout (tests/tiny.py). Bit-exact identities (§10 level 5 basics): chunked == whole across the sliding ring
boundary, batched == alone, warm == cold after a GPU-park restore and after a disk restore (incl. the S - 1 recompute
and the end-of-generation state), preempt + resume == uninterrupted; and text / image / video requests end to end
through server.py."""
import base64
import io
import os
import subprocess

import pytest
import torch
from PIL import Image
from starlette.testclient import TestClient

from engine_api import Prompt, Request, Sampling
from tests import tiny

pytestmark = pytest.mark.skipif(not os.path.isdir(tiny.REAL), reason='checkpoint (tokenizer/config) not downloaded')
torch.set_num_threads(4)


@pytest.fixture(scope='module')
def ck(tmp_path_factory):
    return tiny.make(str(tmp_path_factory.mktemp('tiny')))


def mk(ck, cache=None, snap_min=64, **kw):
    from engine import Engine
    return Engine(ck[0], edit=ck[1], pool_tokens=1 << 14, slots=4, cache_dir=cache, snap_min=snap_min, threads=4, **kw)


def ids(n, seed):
    g = torch.Generator().manual_seed(seed)
    return [200000] + torch.randint(1000, 150000, (n - 1,), generator=g).tolist()


def req(eng, prompt_ids, keep=False, max_tokens=4, **sp):
    return Request(Prompt(list(prompt_ids), keep=keep), eng.tok, max_tokens=max_tokens,
                   sp=Sampling(**dict(dict(seed=7), **sp)), raw=True)


def run(eng, reqs, chunk=4096):
    """Drive the engine like sched.Scheduler: one prefill at a time, every started request decodes in each step.
    -> {request: [logits rows the sampler saw]}."""
    seen = {}
    orig = type(eng).sample

    def spy(r, x):
        seen.setdefault(r, []).append(x.clone())
        return orig(r, x)
    eng.sample = spy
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
    del eng.sample
    return seen


def same(a, b):
    assert len(a) == len(b)
    return all(torch.equal(x, y) for x, y in zip(a, b))


def test_chunked_equals_whole(ck):
    eng = mk(ck)
    p = ids(2300, 1)  # crosses the 2,112-row ring and the 2,048 window
    a, b = req(eng, p, max_tokens=3), req(eng, p, max_tokens=3)
    la, lb = run(eng, [a], chunk=4096)[a], run(eng, [b], chunk=300)[b]
    assert a.out == b.out and same(la, lb)


def test_batched_equals_alone(ck):
    eng = mk(ck)
    specs = [(ids(90, 2), dict()), (ids(170, 3), dict(temperature=0.0)), (ids(33, 4), dict(logprobs=3, top_p=0.5))]
    alone = []
    for p, sp in specs:
        r = req(eng, p, max_tokens=6, **sp)
        alone.append((r, run(eng, [r])[r]))
    rs = [req(eng, p, max_tokens=6, **sp) for p, sp in specs]
    got = run(eng, rs)
    for (r0, l0), r in zip(alone, rs):
        assert r.out == r0.out and same(got[r], l0)


def _stop_after(eng, p, keep=True):
    """A kept request that ends naturally after 4 tokens (EOS banned by min_tokens, then forced by a bias)."""
    return req(eng, p, keep=keep, max_tokens=8, min_tokens=3, bias={200001: 1e4})


def test_verify_rows_equal_alone(ck):
    """A row's logits are the same bits computed alone (sequential decode), as one of 16 verify rows of its sequence,
    and in a batch of 3 sequences: what makes speculation on == off (§6 kernel rules)."""
    import kvpool
    import model
    from ref import load_edit
    m = model.Model(ck[0], load_edit(ck[1]))
    pool = kvpool.KVPool(1 << 14, 'cpu', wid='t', cache_dir=None)
    prompts = [ids(150, 20), ids(97, 21), ids(220, 22)]
    drafts = ids(17, 23)[1:]

    def fresh(p):
        s = m.seq(pool)
        assert pool.reserve(s.tbl, len(p) + 16)
        m.forward([model.Rows(s, 0, p)])
        return s
    p = prompts[0]
    s = fresh(p)  # alone, one row per step
    alone = [m.forward([model.Rows(s, len(p) + j, [t], logits='last')])[0].out[0] for j, t in enumerate(drafts)]
    s = fresh(p)  # one 16-row verify group
    ver = m.forward([model.Rows(s, len(p), drafts, logits='all')])[0].out
    assert all(torch.equal(ver[j], alone[j]) for j in range(16))
    ss = [fresh(q) for q in prompts]  # first token batched with two other sequences
    got = m.forward([model.Rows(x, len(q), [drafts[0]], logits='last') for x, q in zip(ss, prompts)])
    assert torch.equal(got[0].out[0], alone[0])
    ss = [fresh(q) for q in prompts]  # verify group batched with two other verify groups
    got = m.forward([model.Rows(x, len(q), drafts, logits='all') for x, q in zip(ss, prompts)])
    assert torch.equal(got[0].out, ver)


def test_warm_equals_cold_park(ck, tmp_path):
    eng, cold = mk(ck, str(tmp_path / 'c')), mk(ck, None, snap_min=1 << 30)
    p1, suf = ids(300, 5), ids(41, 6)[1:]
    a = _stop_after(eng, p1)
    run(eng, [a])
    assert a.stats['finish_reason'] == 'stop' and len(a.out) == 4
    for prompt, S in ((p1, 300), (p1 + suf, 300), (p1 + a.out + suf, 303)):
        w, c = req(eng, prompt, max_tokens=5), req(cold, prompt, max_tokens=5)
        lw, lc = run(eng, [w])[w], run(cold, [c])[c]
        assert w.cached == S and c.cached == 0
        assert w.out == c.out and same(lw, lc)


def test_warm_equals_cold_disk(ck, tmp_path):
    d = str(tmp_path / 'c')
    cold = mk(ck, None, snap_min=1 << 30)
    p1, suf = ids(300, 8), ids(30, 9)[1:]
    eng = mk(ck, d)
    a = req(eng, p1, keep=True, max_tokens=2)   # ends by length: no end-of-generation state
    b = _stop_after(eng, ids(280, 10))
    run(eng, [a])
    run(eng, [b])
    for e in (eng,):  # parks -> SSD states, pages -> SSD extents, as at a restart
        e.pool.release_parked()
        e.pool._evict(len(e.pool.evict))
        e.pool.flush()
        e.pool.close()
    for prompt, S in ((p1, 299), (p1 + suf, 300), (b.prompt.ids + b.out + suf, 280 + 3)):
        w, c = req(eng, prompt, max_tokens=4), req(cold, prompt, max_tokens=4)
        e2 = mk(ck, d)  # a fresh engine over the same cache dir: everything comes from disk
        lw, lc = run(e2, [w])[w], run(cold, [c])[c]
        assert w.cached == S, (w.cached, S)
        assert w.out == c.out and same(lw, lc)
        e2.pool.close()


def test_preempt_resume(ck, tmp_path):
    eng, cold = mk(ck, str(tmp_path / 'c')), mk(ck, None, snap_min=1 << 30)
    p = ids(700, 11)
    c = req(cold, p)
    lc = run(cold, [c])[c]
    r, seen = req(eng, p), []
    orig = type(eng).sample
    eng.sample = lambda q, x: (seen.append(x.clone()), orig(q, x))[1]
    r.slot = 0
    eng.start(r)
    eng.step(r, 256, [])
    eng.preempt(r)
    assert r.a == 256 and len(eng.parked) == 1
    eng.start(r)
    assert r.cached == 256
    while r.a < len(r.ids):
        eng.step(r, 256, [])
    while not r.done:
        eng.step(None, 0, [r])
    eng.finish(r)
    del eng.sample
    assert r.out == c.out and same(seen, lc)


def _png(w=60, h=44):
    b = io.BytesIO()
    Image.radial_gradient('L').resize((w, h)).convert('RGB').save(b, 'PNG')
    return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()


def test_server_text_image_video(ck, tmp_path):
    import server
    eng = mk(ck, str(tmp_path / 'c'))
    server.serve(eng)
    cl = TestClient(server.app)
    vid = tmp_path / 'v.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=112x84:rate=4', '-t', '1',
                    '-pix_fmt', 'yuv420p', str(vid)], check=True)
    url = 'data:video/mp4;base64,' + base64.b64encode(vid.read_bytes()).decode()
    for content in ('hi there', [{'type': 'text', 'text': 'see'}, {'type': 'image_url', 'image_url': {'url': _png()}}],
                    [{'type': 'video_url', 'video_url': {'url': url}}, {'type': 'text', 'text': 'what'}]):
        r = cl.post('/v1/chat/completions', json=dict(messages=[{'role': 'user', 'content': content}], max_tokens=3,
                                                      temperature=0))
        assert r.status_code == 200, r.text
        assert r.json()['usage']['completion_tokens'] == 3
    r = cl.post('/v1/completions', json=dict(prompt='hello', max_tokens=2, temperature=0, logprobs=2))
    assert r.status_code == 200, r.text
    assert len(r.json()['choices'][0]['logprobs']['tokens']) == 2
