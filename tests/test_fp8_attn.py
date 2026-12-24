"""fp8 prefill attention on the CPU (ARCHITECTURE §6 "fp8 prefill attention", MG_ATTN_FP8): the kref contract's
exact properties, and the engine with the switch on through the torch path and the emulated CUDA path (kemu), both
built on kref.attn_prefill_fp8. The kernel's fragment layouts are host_test's (test_phase2_build). The properties
that relax with the flag on (decode == prefill, so warm == cold after a generation) are ARCHITECTURE's list."""
import pytest
import torch

from tests import kref, tiny
from tests.test_phase2_engine import ids, mk, req, run, same

torch.set_num_threads(4)
BF = torch.bfloat16


def _rms(x):
    return x / (x.pow(2).mean(-1, keepdim=True) + 1e-5).sqrt()


def _inputs(n, seed, nh=32, nkv=2, d=128):
    g = torch.Generator().manual_seed(seed)
    kf = _rms(torch.randn(n, nkv, d, generator=g) * torch.linspace(0.2, 2.0, d))
    vf = torch.randn(n, nkv, d, generator=g) * 0.8
    k, v = kref.kv_page_read(kref.kv_page_write(kf, vf))
    q = (_rms(torch.randn(n, nh, d, generator=g) + 0.5 * kf.repeat_interleave(nh // nkv, 1)) * 3.87).to(BF)
    gate = torch.randn(n, nh * d, generator=g).to(BF)
    return q, k.to(BF), v.to(BF), gate


def test_e4m3s_saturates_and_is_symmetric():
    x = torch.tensor([0.0, 1e-9, 0.3, 1.0625, 447.0, 448.0, 449.0, 1e6, float('inf')])
    a, b = kref.e4m3s(x).float(), kref.e4m3s(-x).float()
    assert torch.equal(a, -b)
    assert a[-3:].eq(448.0).all() and a[3] == 1.0  # 1.0625: the tie rounds to even (1.0)


@pytest.mark.parametrize('qk8', [True, False])
def test_single_key_row_is_v8(qk8):
    """Row 0 sees only key 0: p = 1 exactly (P8 = 256), so out = V8[0] = e4m3s(v[0]) bit for bit (the scales cancel)."""
    q, k, v, _ = _inputs(70, 1)
    out = kref.attn_prefill_fp8(q, torch.arange(70), k, v, torch.arange(70), qk8=qk8)
    want = kref.e4m3s(v[0].float()).float().repeat_interleave(16, 0)
    assert torch.equal(out[0].float(), want)  # (values: a -0 code comes out +0, as o starts from +0)


@pytest.mark.parametrize('qk8,fast,i8,fpv', [(True, False, False, False), (False, False, False, False),
                                             (True, True, False, False), (True, False, True, False),
                                             (True, True, False, True)])
def test_chunked_equals_whole(qk8, fast, i8, fpv):
    """Rows split at any position (CTA / chunk cuts), keys over split (512) and group (G x 512) boundaries."""
    n = 2600
    q, k, v, gate = _inputs(n, 2, nh=16, nkv=1)
    pos = torch.arange(n)
    whole = kref.attn_prefill_fp8(q, pos, k, v, pos, gate=gate, G=2, qk8=qk8, fast=fast, i8=i8, fast_pv=fpv)
    parts = []
    for a, b in ((0, 1), (1, 511), (511, 1030), (1030, 2049), (2049, n)):
        parts.append(kref.attn_prefill_fp8(q[a:b], pos[a:b], k[:b], v[:b], pos[:b], gate=gate[a:b], G=2, qk8=qk8,
                                           fast=fast, i8=i8, fast_pv=fpv))
    assert torch.equal(torch.cat(parts).view(torch.int16), whole.view(torch.int16))


@pytest.mark.parametrize('poly,cr', [(True, False), (True, True), (False, True)])
def test_poly_cr_chunked_equals_whole(poly, cr):
    """cold prefill r12 (fp8x 16 / 17): the poly / cr choices depend only on the row and its keys (sub-chunk fully
    visible; the row's own running max), so chunk / CTA cuts don't change a bit."""
    n = 2600
    q, k, v, gate = _inputs(n, 2, nh=16, nkv=1)
    pos = torch.arange(n)
    kw = dict(G=2, fast=True, poly=poly, cr=cr)
    whole = kref.attn_prefill_fp8(q, pos, k, v, pos, gate=gate, **kw)
    parts = [kref.attn_prefill_fp8(q[a:b], pos[a:b], k[:b], v[:b], pos[:b], gate=gate[a:b], **kw)
             for a, b in ((0, 1), (1, 511), (511, 1030), (1030, 2049), (2049, n))]
    assert torch.equal(torch.cat(parts).view(torch.int16), whole.view(torch.int16))
    assert not torch.equal(whole, kref.attn_prefill_fp8(q, pos, k, v, pos, gate=gate, G=2, fast=True))


def test_ex2_poly():
    """common.cuh ex2p's contract: max rel err vs 2^x <= 7.6e-5 over the softmax's range (x <= 8 + CR_TAU), under
    f16's 2^-12; positive and tiny below -126 (P8 0, nothing next to l); integers exact up to c0's 7.2e-5."""
    x = torch.linspace(-125.0, 8.0 + kref.CR_TAU, 2_000_001)
    y = kref.ex2_poly(x).double()
    rel = (y / torch.exp2(x.double()) - 1).abs().max().item()
    assert rel < 7.6e-5, rel
    lo = kref.ex2_poly(torch.tensor([-126.0, -127.0, -200.0, -1e30]))
    assert (lo >= 0).all() and (lo < 2.0**-125).all() and kref.e4m3s(lo).float().eq(0).all()
    assert 2.0 ** (8 + kref.CR_TAU) * (1 + 7.6e-5) < 448  # (cr: P never saturates e4m3)


def test_close_to_bf16_contract():
    """A sanity bound (catches a scale or layout slip; the accuracy gate is the KL band in the fp8 window). fast (cold
    prefill r7: f16 QK^T sums, exp2) must land next to the fp32-accumulate contract, not just under the bound."""
    n = 1100
    q, k, v, gate = _inputs(n, 3)
    pos = torch.arange(n)
    ref = kref.attention(q, pos, k, v, pos, gate=gate).float()
    rels = {}
    for qk8, fast, i8, fpv, bound in ((True, False, False, False, 0.06), (False, False, False, False, 0.03),
                                      (True, True, False, False, 0.06), (True, False, True, False, 0.06),
                                      (True, True, False, True, 0.06)):
        x = kref.attn_prefill_fp8(q, pos, k, v, pos, gate=gate, qk8=qk8, fast=fast, i8=i8, fast_pv=fpv).float()
        rels[qk8, fast, i8, fpv] = rel = ((x - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
        assert rel < bound, (qk8, fast, i8, fpv, rel)
    rels = {k[:3] if not k[3] else 'fast_pv': v for k, v in rels.items()}
    assert rels[True, True, False] < 1.1 * rels[True, False, False], rels
    # (cold prefill r9, measured: fast_pv 0.026146 / 0.026236 vs fast 0.026146 / 0.026237, mode 1 0.026137 / 0.026237
    # at seeds 3 / 7; fast_pv moves 4.8e-4 rel rms from fast, fast moved ~8e-4 from mode 1)
    assert rels['fast_pv'] < 1.02 * rels[True, True, False], rels
    assert rels[True, False, True] < rels[True, False, False], rels  # (i8: exact s32 sums, finer Q steps)
    pc = kref.attn_prefill_fp8(q, pos, k, v, pos, gate=gate, fast=True, poly=True, cr=True).float()
    rpc = ((pc - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
    assert rpc < 1.02 * rels[True, True, False], (rpc, rels)  # (cold prefill r12: fp8x 16 next to 10)


def test_fast_f16_scores_cannot_overflow():
    """fast's f16 QK^T sums: the model's q = rms(q) x 3.87 and k = rms(k) fix |q| = 43.8 and |k| = 11.3 (L2), so a q
    exactly along a key (the worst row) still sums far below the f16 max 65,504 at K x 4, Q x 8, after NVFP4 and e4m3
    rounding; every partial sum is bounded the same way (Cauchy-Schwarz on the 32-wide pieces)."""
    q, k, v, _ = _inputs(512, 4)
    kq = k.float()[:, 0]                                   # dequantized NVFP4 keys of kv head 0
    qa = _rms(kq) * 3.87                                   # q parallel to each key: the largest score it can make
    raw = kref._qk_f16(kref.e4m3s(qa * kref.Q8_SCALE).float(), kref.e4m3s(kq * kref.K8F_SCALE).float())
    worst = float(raw.diagonal().max())
    assert torch.isfinite(raw).all() and worst < 65504 / 2, worst
    assert worst > 0.5 * 43.8 * 11.3 * 32, worst            # (the scales are what the bound assumes)


# ------------------------------------------------------------------------------------------- engine, flag on
@pytest.fixture(scope='module')
def ck(tmp_path_factory):
    return tiny.make(str(tmp_path_factory.mktemp('tiny')))


@pytest.fixture
def fp8(monkeypatch):
    monkeypatch.setenv('MG_ATTN_FP8', '1')


def test_emu_equals_torch_path(ck, fp8):
    """The emulated CUDA path (fp8 in kemu's direct-mode attention) == the torch path: the prompt's last-row logits
    (host-sampled on both: the fp8 rows) bit for bit, and the tokens (later rows sample on the emulated device)."""
    eng, cpu = mk(ck, device='emu'), mk(ck)
    p = ids(900, 11)
    a, b = req(eng, p, max_tokens=4), req(cpu, p, max_tokens=4)
    la, lb = run(eng, [a])[a], run(cpu, [b])[b]
    assert a.out == b.out and torch.equal(la[0], lb[0])


@pytest.mark.parametrize('x', ['13', '16', '18'])
def test_emu_equals_torch_path_fp8x(ck, fp8, monkeypatch, x):
    """MG_ATTN_FP8X 13 (cold prefill r9, kref fast_pv) / 16 (r12, poly + cr) / 18 (r13: the global layers on
    model.py's 12-row CTA table, G12_MIN lowered so the 900-row prompt uses it): the emulated CUDA path == the torch
    path, as above."""
    import model

    monkeypatch.setenv('MG_ATTN_FP8X', x)
    monkeypatch.setattr(model, 'G12_MIN', 64)
    eng, cpu = mk(ck, device='emu'), mk(ck)
    p = ids(900, 11)
    a, b = req(eng, p, max_tokens=4), req(cpu, p, max_tokens=4)
    la, lb = run(eng, [a])[a], run(cpu, [b])[b]
    assert a.out == b.out and torch.equal(la[0], lb[0])


def test_fp8x_numerics_follow_the_kernels(ck, fp8, monkeypatch):
    """The torch path takes each MG_ATTN_FP8X's numerics: 10 / 12 / 14 / 15 / 18 (r8 / r10 / r13, exact twins of 7) == 7,
    9 / 11 == 3, 13 (fast P V) != 7, 7 != 3, 16 / 17 (r12 poly / cr) != 7 and each other (the last-row logits, fresh
    engines)."""
    p, got = ids(700, 12), {}
    for x in ('3', '7', '9', '10', '11', '12', '13', '14', '15', '16', '17', '18'):
        monkeypatch.setenv('MG_ATTN_FP8X', x)
        eng = mk(ck)
        r = req(eng, p, max_tokens=1, temperature=0.0)
        got[x] = run(eng, [r])[r][0]
    assert all(torch.equal(got[x], got['7']) for x in ('10', '12', '14', '15', '18'))
    assert torch.equal(got['9'], got['3']) and torch.equal(got['11'], got['3'])
    assert not torch.equal(got['7'], got['3']) and not torch.equal(got['13'], got['7'])
    assert not torch.equal(got['16'], got['7']) and not torch.equal(got['17'], got['7'])
    assert not torch.equal(got['16'], got['17'])


def test_flag_is_live(ck, monkeypatch):
    """The switch is read at run time: the prompt's last-row logits move with it (fresh engines, no prefix reuse)."""
    p, got = ids(700, 12), []
    for f in ('0', '1', '2'):
        monkeypatch.setenv('MG_ATTN_FP8', f)
        eng = mk(ck)
        r = req(eng, p, max_tokens=1, temperature=0.0)
        got.append(run(eng, [r])[r][0])
    assert not torch.equal(got[0], got[1]) and not torch.equal(got[0], got[2]) and not torch.equal(got[1], got[2])


def test_chunked_and_warm_prompt_prefix(ck, fp8, tmp_path):
    """With the flag on: chunked == whole, and a warm start from a prompt-only prefix (GPU park) == cold."""
    eng, cold = mk(ck, str(tmp_path / 'c')), mk(ck, None, snap_min=1 << 30)
    p = ids(2300, 13)
    a, b = req(cold, p, max_tokens=3), req(cold, p, max_tokens=3)
    la, lb = run(cold, [a], chunk=4096)[a], run(cold, [b], chunk=300)[b]
    assert a.out == b.out and same(la, lb)
    p1, suf = ids(300, 14), ids(41, 15)[1:]
    w0 = req(eng, p1, keep=True, max_tokens=2)  # ends by length: its states are prompt-only up to 300
    run(eng, [w0])
    w, c = req(eng, p1 + suf, max_tokens=4), req(cold, p1 + suf, max_tokens=4)
    lw, lc = run(eng, [w])[w], run(cold, [c])[c]
    assert w.cached == 300 and w.out == c.out and same(lw, lc)


@pytest.mark.parametrize('ng', [2, 3])
@pytest.mark.parametrize('n', [1, 2, 3, 8, 9])
def test_pingpong_schedule(n, ng):
    """attn_prefill8pp_kernel's turn schedule (MG_ATTN_FP8X=3; ng 3: the r13 ring of FP8X=18, group g waits on
    barrier 1 + g, arrives on 2 + g, the last group on 1 for group 0's next turn) for n sub-chunks, replayed in the
    order its named barriers force (group 0's turn i, group 1's turn i, ...): barrier arrivals balance syncs (no hang,
    nothing left pending), every turn reads K i / V i - 1 from stages that hold them and have landed (a copy is in
    flight from its issue to group 0's next cp.async wait), and a warp's ops come out in v2's order."""
    K, V = [None, None], [None, None]
    pend = []

    def issue(arr, slot, val):
        arr[slot] = 'in flight'
        pend.append((arr, slot, val))

    arrive = {b: int(b == 1) for b in range(1, ng + 1)}  # the last group pre-arrives on barrier 1
    syncs = {b: 0 for b in range(1, ng + 1)}
    issue(K, 0, 0)  # prologue: K 0
    ops = {g: [] for g in range(ng)}
    for i in range(n + 1):
        for g in range(ng):
            bar = 1 + g
            if g == 0:  # cp.async.wait_group 0, then the barrier
                for arr, slot, val in pend:
                    arr[slot] = val
                pend.clear()
            syncs[bar] += 1
            assert arrive[bar] >= syncs[bar], f'group {g} turn {i} waits forever'
            if g == 0 and i < n:  # loads at the start of group 0's turn (every group-0 warp is past the barrier)
                if i + 1 < n:
                    issue(K, (i + 1) & 1, i + 1)
                issue(V, i & 1, i)
            if i < n:
                assert K[i & 1] == i, (i, g, K)
                ops[g].append(('qk', i))
            if i > 0:
                assert V[(i - 1) & 1] == i - 1, (i, g, V)
                ops[g].append(('pv', i - 1))
            if g + 1 < ng:
                arrive[2 + g] += 1
            elif i < n:
                arrive[1] += 1
            if i < n:
                ops[g].append(('softmax', i))
    assert arrive == syncs
    v2 = [o for i in range(n) for o in (('qk', i), ('softmax', i), ('pv', i))]
    for g in range(ng):  # QK^T i moves before P V i - 1: it touches no state, so the state ops keep v2's order
        assert [o for o in ops[g] if o[0] != 'qk'] == [o for o in v2 if o[0] != 'qk']
        assert all(ops[g].index(('qk', i)) < ops[g].index(('softmax', i)) for i in range(n))


@pytest.mark.parametrize('ng', [2, 3])
@pytest.mark.parametrize('ns', [(1,), (2, 1), (3, 9, 2), (8,)])
def test_pingpong_bulk_mbarriers(ns, ng):
    """MG_ATTN_FP8X 6 / 7 (cold prefill r7): batch b (the block's prologue K 0, then K i + 1 / V i at group 0's turn
    i) completes on mbar[b & 1]; both groups wait batch nw with parity (nw >> 1) & 1 before turn i. try_wait.parity
    passes once that phase completed, so a wait goes wrong (hangs, or passes on a newer phase) if its barrier was
    armed again before it ran. Replayed with every copy landing the moment it is issued (phases advance as early as
    possible) and group 1 waiting as late as the named barriers allow (group 1 arrives on barrier 1 after its wait,
    and group 0's next issue follows that barrier), over several token blocks (ns: sub-chunks per block). ng 3 (r13,
    FP8X=18): groups 1 and 2 both wait as late as the ring allows (each before its own turn i, which precedes group
    0's turn i + 1 and its issue)."""
    done = [0, 0]  # completed phases per mbarrier
    cnt = {'b': 0, **{g: 0 for g in range(ng)}}  # batches issued; batches waited per group

    def issue():
        b = cnt['b']
        assert done[b & 1] == b >> 1, (b, done)  # the barrier's previous phase completed
        done[b & 1] += 1
        cnt['b'] += 1

    def wait(g):
        b = cnt[g]
        assert done[b & 1] == (b >> 1) + 1, (g, b, done)  # its phase completed, and nothing newer on that barrier
        cnt[g] += 1

    for n in ns:
        issue()  # prologue: K 0
        pending = False
        for i in range(n + 1):
            wait(0)
            if pending:
                for g in range(1, ng):  # the later groups' waits of turn i - 1, as late as possible
                    wait(g)
            if i < n:
                issue()
            pending = True
        for g in range(1, ng):
            wait(g)  # (before the next block's prologue issue: the __syncthreads)
        assert all(cnt[g] == cnt['b'] for g in range(ng))


def test_lean_softmax_selects_are_identities():
    """MG_ATTN_FP8X 9 (cold prefill r8, softmax8 LEAN): on a fully visible sub-chunk every raw score is a sum of 128
    products of e4m3 bytes (|raw| <= 128 x 448^2, exact range in fp32), so the scaled scores and mnew = max(m, max s)
    are finite and the selects LEAN drops are identities, bit for bit: live is true, and m - mnew == (m == -inf ? -inf
    : m - mnew) for every fp32 m, -inf included (P and the o / l updates then take the same operands)."""
    f32, inf = torch.float32, float('inf')
    g = torch.Generator().manual_seed(0)
    scale = torch.tensor(128**-0.5 / (8 * 32), dtype=f32)  # p.scale / (F8_Q F8_K), as the kernel
    rmax = 128 * 448.0**2
    assert torch.isfinite(torch.tensor(rmax, dtype=f32) * scale)
    for _ in range(200):
        raw = (torch.rand(64, generator=g, dtype=torch.float64) * 2 - 1) * rmax * float(torch.rand(1, generator=g))
        raw[0] = rmax * (1 if torch.rand(1, generator=g) < 0.5 else -1)  # (an extreme)
        s = raw.to(f32) * scale
        m = torch.tensor([-inf, float(s.max()) + 1, float(s.min()) - 1e30, float(s.max())], dtype=f32)
        mnew = torch.maximum(m, s.max())
        assert torch.isfinite(mnew).all()  # live
        lean = m - mnew
        old = torch.where(m == -inf, torch.tensor(-inf, dtype=f32), m - mnew)
        assert torch.equal(lean.view(torch.int32), old.view(torch.int32))


def _pp_warp(scores, vis, V, cs, defer, fast, SPLIT=128, GK=256, dr=0):
    """One warp's state flow through attn_prefill8pp_kernel's loop (2 rows, sub-chunks of 64 keys from cs; SPLIT / GK
    shrunk so a short run crosses many boundaries): P V of sub-chunk i - 1 in turn i, then the folds of i - 1, the
    resets and softmax i, or with DEFER (cold prefill r8) at a split boundary softmax i FRESH first, then the folds,
    the resets and the fresh m / l. dr (cold prefill r10, FP8X 14 / 15): 1 = softmax i hands alpha back and turn i + 1
    applies o x alpha right before P V i; 2 = also the split fold in turn i + 1 (softmax i FRESH at a split boundary,
    then in turn i + 1: fold, reset, fresh m / l, P V i; the group fold and its reset after that turn).
    softmax8 / softmax8f / fold_ml / fold_into_smem arithmetic in fp32 (torch's exp stands in for expf / ex2: both
    orders call the same function on what must be the same operands)."""
    f32, inf = torch.float32, float('inf')
    E = (lambda x: torch.exp2(x)) if fast else torch.exp
    c2 = torch.tensor(0.37, dtype=f32)

    def reset(d=4):
        return dict(o=torch.zeros(2, d, dtype=f32), m=torch.full((2,), -inf, dtype=f32), l=torch.zeros(2, dtype=f32))

    def softmax(st, sc, vs, fresh, late=False):
        m, l = (torch.full((2,), -inf, dtype=f32), torch.zeros(2, dtype=f32)) if fresh else (st['m'], st['l'])
        sc = torch.where(vs, sc, torch.tensor(-inf, dtype=f32))
        if fast:
            mnew = torch.maximum(m, sc.max(1).values * c2)
            live = mnew != -inf
            alpha = torch.where(m == mnew, torch.ones_like(m), E(m - mnew))
            nb = torch.where(live, 8 - mnew, torch.tensor(-inf, dtype=f32))
            p = E(sc * c2 + nb[:, None])
            l2, m2 = l * alpha + p.sum(1), mnew
            o = st['o'] if bool((alpha == 1).all()) else st['o'] * alpha[:, None]
        else:
            mnew = torch.maximum(m, sc.max(1).values)
            live = mnew != -inf
            alpha = E(torch.where(m == -inf, torch.tensor(-inf, dtype=f32), m - mnew))
            p = E(torch.where(live[:, None], sc - mnew[:, None], torch.tensor(-inf, dtype=f32)))
            l2 = torch.where(live, l * alpha + p.sum(1), l)
            m2 = torch.where(live, mnew, m)
            o = torch.where(live[:, None], st['o'] * alpha[:, None], st['o'])
        if fresh:
            return p, (m2, l2)
        if late:  # (DR: o untouched here; the next turn multiplies when some alpha != 1, as the kernel's vote)
            st.update(m=m2, l=l2)
            return p, (alpha, not bool((alpha == 1).all()))
        st.update(o=o, m=m2, l=l2)
        return p, None

    def fold(dst, src):
        mn = torch.maximum(dst['m'], src['m'])

        def w(m):
            if fast:
                return torch.where(m == -inf, 0.0, torch.where(m == mn, 1.0, E(m - mn)))
            return torch.where(m == -inf, 0.0, E(m - mn))
        a, b = w(dst['m']), w(src['m'])
        dst.update(o=dst['o'] * a[:, None] + src['o'] * b[:, None], l=dst['l'] * a + src['l'] * b, m=mn)

    n = len(scores)
    st, grp, glob, p = reset(), reset(), reset(), None
    resc, pfold, pgrp, dfml = None, False, False, None
    for i in range(n + 1):
        kp0 = cs + 64 * i
        if i > 0:
            if pfold:  # (dr 2: the split before i - 1, folded in this turn, then the fresh split state)
                fold(grp, st)
                st = reset()
                st['m'], st['l'] = dfml
            elif resc is not None and resc[1]:
                st['o'] = st['o'] * resc[0][:, None]
            st['o'] = st['o'] + p @ V[i - 1]
        if pgrp:
            fold(glob, grp)
            grp = reset()
        resc = None
        dfr = (defer or dr == 2) and 0 < i < n and kp0 % SPLIT == 0
        if i > 0 and not dfr:
            if kp0 % SPLIT == 0 or i == n:
                fold(grp, st)
            if kp0 % GK == 0 or i == n:
                fold(glob, grp)
        pfold = dr == 2 and dfr
        pgrp = pfold and kp0 % GK == 0
        if i < n:
            if not dfr:
                if kp0 == cs or kp0 % GK == 0:
                    grp = reset()
                if kp0 == cs or kp0 % SPLIT == 0:
                    st = reset()
            p, fml = softmax(st, scores[i], vis[i], dfr, late=dr > 0)
            if dr and not dfr:
                resc = fml
            elif pfold:
                dfml = fml
            elif dfr:
                fold(grp, st)
                if kp0 % GK == 0:
                    fold(glob, grp)
                    grp = reset()
                st = reset()
                st['m'], st['l'] = fml
    return glob


@pytest.mark.parametrize('fast', [False, True])
def test_deferred_split_fold_is_exact(fast):
    """MG_ATTN_FP8X 11 / 12 (cold prefill r8, DEFER): the split fold behind the next sub-chunk's FRESH softmax leaves
    every output bit as the kernel's usual order (11 == 9 == 3, 12 == 10 == 7), over random starts (mid-split /
    mid-group), lengths, fully / partly / not visible sub-chunks (rows not live yet, rows whose keys end)."""
    g = torch.Generator().manual_seed(1)
    for trial in range(300):
        n = int(torch.randint(1, 14, (1,), generator=g))
        cs = 64 * int(torch.randint(0, 8, (1,), generator=g))
        scores = [torch.randn(2, 64, generator=g) * 3 for _ in range(n)]
        vis = []
        for _ in range(n):
            k = int(torch.randint(0, 4, (1,), generator=g))
            v = torch.ones(2, 64, dtype=torch.bool) if k < 2 else torch.rand(2, 64, generator=g) < 0.6
            if k == 3:
                v[int(torch.randint(0, 2, (1,), generator=g))] = False  # (a row that sees nothing here)
            vis.append(v)
        V = [torch.randn(64, 4, generator=g) for _ in range(n)]
        a = _pp_warp(scores, vis, V, cs, False, fast)
        b = _pp_warp(scores, vis, V, cs, True, fast)
        for k in ('o', 'm', 'l'):
            assert torch.equal(a[k].view(torch.int32), b[k].view(torch.int32)), (trial, k)


@pytest.mark.parametrize('dr', [1, 2])
def test_deferred_rescale_is_exact(dr):
    """MG_ATTN_FP8X 14 / 15 (cold prefill r10, DR / DRF): the o rescale (and with DRF the split fold) moved into the
    next turn, right before P V of the sub-chunk, leaves every output bit as 10's order (== 7), over the same random
    runs as the DEFER test. Fails if the rescale lands after P V, or the fold is dropped / moved past P V."""
    g = torch.Generator().manual_seed(2)
    for trial in range(300):
        n = int(torch.randint(1, 14, (1,), generator=g))
        cs = 64 * int(torch.randint(0, 8, (1,), generator=g))
        scores = [torch.randn(2, 64, generator=g) * 3 for _ in range(n)]
        vis = []
        for _ in range(n):
            k = int(torch.randint(0, 4, (1,), generator=g))
            v = torch.ones(2, 64, dtype=torch.bool) if k < 2 else torch.rand(2, 64, generator=g) < 0.6
            if k == 3:
                v[int(torch.randint(0, 2, (1,), generator=g))] = False
            vis.append(v)
        V = [torch.randn(64, 4, generator=g) for _ in range(n)]
        a = _pp_warp(scores, vis, V, cs, False, True)
        b = _pp_warp(scores, vis, V, cs, False, True, dr=dr)
        for k in ('o', 'm', 'l'):
            assert torch.equal(a[k].view(torch.int32), b[k].view(torch.int32)), (trial, k)


def test_f16_pair_max_is_the_f32_max():
    """softmax8f DR's row max on raw f16 pairs (HMNMX2 tree, then fmaxf(-inf, .)) == the fmaxf chain over the f32
    conversions from -inf, for every f16 pattern class: random finite, +-0, +-inf, subnormals, NaN (skipped by both;
    an all-NaN half gives -inf in both). torch.maximum propagates NaN, so NaN-skipping max is modelled with nan_to_num
    to -inf, as max.f16x2 / fmaxf return the other operand."""
    g = torch.Generator().manual_seed(3)
    f16 = torch.float16
    special = torch.tensor([0.0, -0.0, float('inf'), -float('inf'), float('nan'), 6.0e-8, -6.0e-8, 65504.0, -65504.0],
                           dtype=f16)

    def skipmax(x):  # (fmaxf / max.f16x2: NaN loses to any number; all NaN -> NaN, then fmaxf(-inf, NaN) = -inf)
        y = torch.where(torch.isnan(x), torch.tensor(-float('inf'), dtype=x.dtype), x)
        return y.max()
    for _ in range(2000):
        x = (torch.randn(16, generator=g) * 4 ** float(torch.randint(-6, 6, (1,), generator=g))).to(f16)
        msk = torch.rand(16, generator=g) < 0.2
        x[msk] = special[torch.randint(0, len(special), (int(msk.sum()),), generator=g)]
        if torch.rand(1, generator=g) < 0.02:
            x[:] = float('nan')
        chain = skipmax(x.float())
        tree = x.view(8, 2)
        for w in (4, 2, 1):
            a, b = tree[:w], tree[w:2 * w]
            tree = torch.where(torch.isnan(a), b, torch.where(torch.isnan(b), a, torch.maximum(a, b)))
        pair = skipmax(tree[0].float())
        assert float(chain) == float(pair) or (torch.isnan(chain) and torch.isnan(pair)), (x, chain, pair)


def test_fast_pv_f16_cannot_overflow():
    """fast_pv (MG_ATTN_FP8X=13): with u = max(0, ceil(log2(psum / 64))), a sub-chunk's f16 P V partial stays finite
    and <= 64 x 1.0625 x 448 = 30,464 for ANY e4m3 V (|V8| <= 448), whatever the P distribution: all 64 keys at the
    max, sums just past each threshold 64 x 2^u, P values that e4m3 rounds up, single spikes, and random spreads.
    Also the u rule itself: exact at the powers of two (psum 64 x 2^k -> k, just above -> k + 1)."""
    f32 = torch.float32
    ps = torch.tensor([0.0, 1.0, 64.0, 64.0001, 128.0, 129.0, 16384.0, 8192.5], dtype=f32)
    assert kref.pvh_shift(ps).tolist() == [0, 0, 0, 1, 1, 2, 8, 8]
    g = torch.Generator().manual_seed(5)
    rows = [torch.full((64,), 256.0)] + [torch.full((64,), min(1.03 * 2.0**k, 256.0)) for k in range(9)]  # (rounds up)
    rows += [torch.cat([torch.full((1,), 256.0), torch.zeros(63)])]
    for u in range(9):  # just past the threshold 64 x 2^u, spread as evenly as possible (max e4m3 round-up)
        rows.append(torch.full((64,), 2.0**u * 1.0001).clamp(max=256.0))
    for _ in range(300):
        r = torch.rand(64, generator=g) ** float(torch.rand(1, generator=g) * 8 + 0.1) * 256
        r[int(torch.randint(0, 64, (1,), generator=g))] = 256.0
        rows.append(r)
    P = torch.stack(rows).to(f32)
    psum = kref._psum_tree(P)
    u = kref.pvh_shift(psum)
    P8 = kref.e4m3s(P * torch.ldexp(torch.ones_like(psum), -u)[:, None]).float()
    assert (P8.sum(1) <= 64 * 1.0625).all(), float(P8.sum(1).max())
    for sign in (1.0, -1.0):
        V = torch.full((64, 128), 448.0 * sign)
        part = kref._pv_f16(P8, V)
        assert torch.isfinite(part).all() and float(part.abs().max()) <= 64 * 1.0625 * 448, float(part.abs().max())
    assert int(u.max()) == 8


# ------------------------------------------------------------------ cold prefill r11: sliding layers (MG_ATTN_SLIDE8)
def _slide_inputs(n, seed, nh=32, nkv=2, d=128):
    """Sliding-layer rows: bf16 K / V as the ring holds them, RoPE on q / k (norm-preserving rotations)."""
    import ref
    g = torch.Generator().manual_seed(seed)
    kf = _rms(torch.randn(n, nkv, d, generator=g) * torch.linspace(0.2, 2.0, d))
    vf = torch.randn(n, nkv, d, generator=g) * 0.8
    qf = _rms(torch.randn(n, nh, d, generator=g) + 0.5 * kf.repeat_interleave(nh // nkv, 1)) * 3.87
    cos, sin = ref.text_rope(n)
    q, k = ref.rope(qf, cos, sin).to(BF), ref.rope(kf, cos, sin).to(BF)
    return q, k, vf.to(BF), torch.randn(n, nh * d, generator=g).to(BF)


def test_slide8_chunked_equals_whole():
    """window + G = 1 (kref.attn_prefill_fp8 fast, window): rows split anywhere, each part given only its window's
    keys [first_key(part start), part end) as the kernel's scratch piece: == the whole call bit for bit."""
    n, W = 2300, 700
    q, k, v, gate = _slide_inputs(n, 21)
    pos = torch.arange(n)
    whole = kref.attn_prefill_fp8(q, pos, k, v, pos, gate=gate, G=1, fast=True, window=W)
    parts = []
    for a, b in ((0, 1), (1, 511), (511, 1030), (1030, 2049), (2049, n)):
        lo = max(0, a - (W - 1))
        parts.append(kref.attn_prefill_fp8(q[a:b], pos[a:b], k[lo:b], v[lo:b], pos[lo:b], gate=gate[a:b], G=1,
                                           fast=True, window=W))
    assert torch.equal(torch.cat(parts).view(torch.int16), whole.view(torch.int16))


def test_slide8_close_to_bf16_contract():
    """Sanity bound vs the bf16 sliding contract (kref.attention with the window): bf16 K rounded to e4m3 is a coarser
    step than the global layers' NVFP4 -> e4m3, so the bound is the global fast one's; the real gate is the KL band."""
    n, W = 1600, 700
    q, k, v, gate = _slide_inputs(n, 22)
    pos = torch.arange(n)
    ref_ = kref.attention(q, pos, k, v, pos, window=W, gate=gate).float()
    x = kref.attn_prefill_fp8(q, pos, k, v, pos, gate=gate, G=1, fast=True, window=W).float()
    rel = ((x - ref_).pow(2).mean().sqrt() / ref_.pow(2).mean().sqrt()).item()
    assert rel < 0.06, rel
    nowin = kref.attn_prefill_fp8(q, pos, k, v, pos, gate=gate, G=1, fast=True).float()
    assert not torch.equal(nowin[W + 64:], x[W + 64:])  # (the window is applied)


def test_slide8_f16_scores_cannot_overflow():
    """fast's f16 QK^T bound holds on the sliding layers: RoPE rotates (x_i, x_i+64) pairs, so |q| = 43.8 and |k| =
    11.3 (L2) as on the global layers; bf16 K (not NVFP4) makes |k| a hair larger, not 1.25x."""
    import ref
    q, k, v, _ = _slide_inputs(512, 23)
    kq = k.float()[:, 0]
    cos, sin = ref.text_rope(512)
    qa = _rms(kq) * 3.87                                   # q along each (rotated) key
    raw = kref._qk_f16(kref.e4m3s(qa * kref.Q8_SCALE).float(), kref.e4m3s(kq * kref.K8F_SCALE).float())
    worst = float(raw.diagonal().max())
    assert torch.isfinite(raw).all() and worst < 65504 / 2 and worst > 0.5 * 43.8 * 11.3 * 32, worst
    assert float(kq.abs().max()) * kref.K8F_SCALE < 448 and float(q.float().abs().max()) * kref.Q8_SCALE < 448


@pytest.fixture
def slide8(monkeypatch):
    monkeypatch.setenv('MG_ATTN_SLIDE8', '1')


def test_slide8_emu_equals_torch_path(ck, slide8):
    """MG_ATTN_SLIDE8=1 alone and with the prod global variant: the emulated CUDA path (kemu: eager sliding rows with
    a kvs table) == the torch path, a prompt past the 2,048-key window (logits of the last row bit for bit, tokens)."""
    p = ids(2400, 31)
    for f8 in ('0', '1'):
        with pytest.MonkeyPatch.context() as m:
            m.setenv('MG_ATTN_FP8', f8)
            m.setenv('MG_ATTN_FP8X', '10')
            eng, cpu = mk(ck, device='emu'), mk(ck)
            a, b = req(eng, p, max_tokens=3), req(cpu, p, max_tokens=3)
            la, lb = run(eng, [a], chunk=1000)[a], run(cpu, [b], chunk=1000)[b]
            assert a.out == b.out and torch.equal(la[0], lb[0]), f8


def test_slide8_flag_and_chunked(ck, monkeypatch):
    """The switch is live (last-row logits move with it), and with it on chunked == whole (chunk cuts inside and
    across the window)."""
    p, got = ids(2400, 32), []
    for f in ('0', '1'):
        monkeypatch.setenv('MG_ATTN_SLIDE8', f)
        eng = mk(ck)
        r = req(eng, p, max_tokens=1, temperature=0.0)
        got.append(run(eng, [r])[r][0])
    assert not torch.equal(got[0], got[1])
    cold = mk(ck, None, snap_min=1 << 30)
    a, b = req(cold, p, max_tokens=3), req(cold, p, max_tokens=3)
    la, lb = run(cold, [a], chunk=4096)[a], run(cold, [b], chunk=700)[b]
    assert a.out == b.out and same(la, lb)
