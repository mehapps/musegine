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


@pytest.mark.parametrize('qk8', [True, False])
def test_chunked_equals_whole(qk8):
    """Rows split at any position (CTA / chunk cuts), keys over split (512) and group (G x 512) boundaries."""
    n = 2600
    q, k, v, gate = _inputs(n, 2, nh=16, nkv=1)
    pos = torch.arange(n)
    whole = kref.attn_prefill_fp8(q, pos, k, v, pos, gate=gate, G=2, qk8=qk8)
    parts = []
    for a, b in ((0, 1), (1, 511), (511, 1030), (1030, 2049), (2049, n)):
        parts.append(kref.attn_prefill_fp8(q[a:b], pos[a:b], k[:b], v[:b], pos[:b], gate=gate[a:b], G=2, qk8=qk8))
    assert torch.equal(torch.cat(parts).view(torch.int16), whole.view(torch.int16))


def test_close_to_bf16_contract():
    """A sanity bound (catches a scale or layout slip; the accuracy gate is the KL band in the fp8 window)."""
    n = 1100
    q, k, v, gate = _inputs(n, 3)
    pos = torch.arange(n)
    ref = kref.attention(q, pos, k, v, pos, gate=gate).float()
    for qk8, bound in ((True, 0.06), (False, 0.03)):
        x = kref.attn_prefill_fp8(q, pos, k, v, pos, gate=gate, qk8=qk8).float()
        rel = ((x - ref).pow(2).mean().sqrt() / ref.pow(2).mean().sqrt()).item()
        assert rel < bound, (qk8, rel)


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
