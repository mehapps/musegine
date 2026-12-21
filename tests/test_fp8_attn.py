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


@pytest.mark.parametrize('qk8,fast,i8', [(True, False, False), (False, False, False), (True, True, False),
                                         (True, False, True)])
def test_chunked_equals_whole(qk8, fast, i8):
    """Rows split at any position (CTA / chunk cuts), keys over split (512) and group (G x 512) boundaries."""
    n = 2600
    q, k, v, gate = _inputs(n, 2, nh=16, nkv=1)
    pos = torch.arange(n)
    whole = kref.attn_prefill_fp8(q, pos, k, v, pos, gate=gate, G=2, qk8=qk8, fast=fast, i8=i8)
    parts = []
    for a, b in ((0, 1), (1, 511), (511, 1030), (1030, 2049), (2049, n)):
        parts.append(kref.attn_prefill_fp8(q[a:b], pos[a:b], k[:b], v[:b], pos[:b], gate=gate[a:b], G=2, qk8=qk8,
                                           fast=fast, i8=i8))
    assert torch.equal(torch.cat(parts).view(torch.int16), whole.view(torch.int16))


def test_close_to_bf16_contract():
    """A sanity bound (catches a scale or layout slip; the accuracy gate is the KL band in the fp8 window). fast (cold
    prefill r7: f16 QK^T sums, exp2) must land next to the fp32-accumulate contract, not just under the bound."""
    n = 1100
    q, k, v, gate = _inputs(n, 3)
    pos = torch.arange(n)
    ref = kref.attention(q, pos, k, v, pos, gate=gate).float()
    rels = {}
    for qk8, fast, i8, bound in ((True, False, False, 0.06), (False, False, False, 0.03), (True, True, False, 0.06),
                                 (True, False, True, 0.06)):
        x = kref.attn_prefill_fp8(q, pos, k, v, pos, gate=gate, qk8=qk8, fast=fast, i8=i8).float()
        rels[qk8, fast, i8] = rel = ((x - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
        assert rel < bound, (qk8, fast, i8, rel)
    assert rels[True, True, False] < 1.1 * rels[True, False, False], rels
    assert rels[True, False, True] < rels[True, False, False], rels  # (i8: exact s32 sums, finer Q steps)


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


@pytest.mark.parametrize('n', [1, 2, 3, 8, 9])
def test_pingpong_schedule(n):
    """attn_prefill8pp_kernel's turn schedule (MG_ATTN_FP8X=3) for n sub-chunks, replayed in the order its named
    barriers force (group 0's turn i, group 1's turn i, ...): barrier arrivals balance syncs (no hang, nothing left
    pending), every turn reads K i / V i - 1 from stages that hold them and have landed (a copy is in flight from its
    issue to group 0's next cp.async wait), and a warp's ops come out in v2's order."""
    K, V = [None, None], [None, None]
    pend = []

    def issue(arr, slot, val):
        arr[slot] = 'in flight'
        pend.append((arr, slot, val))

    arrive = {1: 1, 2: 0}  # group 1 pre-arrives on barrier 1
    syncs = {1: 0, 2: 0}
    issue(K, 0, 0)  # prologue: K 0
    ops = {0: [], 1: []}
    for i in range(n + 1):
        for g in (0, 1):
            bar = 1 if g == 0 else 2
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
            if g == 0:
                arrive[2] += 1
            elif i < n:
                arrive[1] += 1
            if i < n:
                ops[g].append(('softmax', i))
    assert arrive == syncs
    v2 = [o for i in range(n) for o in (('qk', i), ('softmax', i), ('pv', i))]
    for g in (0, 1):  # QK^T i moves before P V i - 1: it touches no state, so the state ops keep v2's order
        assert [o for o in ops[g] if o[0] != 'qk'] == [o for o in v2 if o[0] != 'qk']
        assert all(ops[g].index(('qk', i)) < ops[g].index(('softmax', i)) for i in range(n))


@pytest.mark.parametrize('ns', [(1,), (2, 1), (3, 9, 2), (8,)])
def test_pingpong_bulk_mbarriers(ns):
    """MG_ATTN_FP8X 6 / 7 (cold prefill r7): batch b (the block's prologue K 0, then K i + 1 / V i at group 0's turn
    i) completes on mbar[b & 1]; both groups wait batch nw with parity (nw >> 1) & 1 before turn i. try_wait.parity
    passes once that phase completed, so a wait goes wrong (hangs, or passes on a newer phase) if its barrier was
    armed again before it ran. Replayed with every copy landing the moment it is issued (phases advance as early as
    possible) and group 1 waiting as late as the named barriers allow (group 1 arrives on barrier 1 after its wait,
    and group 0's next issue follows that barrier), over several token blocks (ns: sub-chunks per block)."""
    done = [0, 0]  # completed phases per mbarrier
    cnt = {'b': 0, 0: 0, 1: 0}  # batches issued; batches waited per group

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
                wait(1)  # group 1's wait of turn i - 1, as late as possible: right before group 0 issues again
            if i < n:
                issue()
            pending = True
        wait(1)  # (before the next block's prologue issue: the __syncthreads)
        assert cnt['b'] == cnt[0] == cnt[1]
