"""Phase 2, CPU: the CUDA build without a GPU (ARCHITECTURE §3.1, §10.4).
- csrc/index.h compiled as plain C++ (csrc/host_test.cpp): weight tile orders checked by emulating the mma.sync
  fragment layouts on repacked weights, the e2m1 -> bf16 lookup, page / ring / split math; plus its host rounding,
  noise hash and RoPE sin / cos against tests/kref.py.
- The build gate (csrc/build_gate.py: sm_120a, no spills / local memory / smem over the limit) when the toolkit is
  present, and the extension package importing cleanly on a host without CUDA.
Run with CUDA_VISIBLE_DEVICES= (nothing here opens a CUDA context)."""

import os
import shutil
import subprocess
import sys

import numpy as np
import pytest
import torch

from tests import kref

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSRC = os.path.join(ROOT, 'csrc')


@pytest.fixture(scope='module')
def host_test(tmp_path_factory):
    if shutil.which('g++') is None:
        pytest.skip('no g++')
    exe = str(tmp_path_factory.mktemp('ht') / 'host_test')
    subprocess.run(
        [
            'g++',
            '-std=c++20',
            '-O2',
            '-ffp-contract=off',
            '-Wall',
            '-Werror',
            f'-I{CSRC}',
            os.path.join(CSRC, 'host_test.cpp'),
            '-o',
            exe,
        ],
        check=True,
    )
    return exe


def test_index_selftest(host_test):
    r = subprocess.run([host_test, 'selftest'], capture_output=True, text=True)
    assert r.returncode == 0 and r.stdout.strip() == 'ok', r.stdout


def _quant_cases():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(64, 256, generator=g) * torch.logspace(-4, 3, 64)[:, None]
    grid = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 7.0, -0.1, -0.75, 0.0, -0.0, 6.0, 5.9, 0.5, 3.0])
    x[0, :16] = grid  # amax 7 -> scale e4m3(7/6): q lands near the e2m1 ties
    x[1, :16] = grid * 6 / 7
    x[2, :16] = 0  # zero block: scale 0, codes +0
    x[3, 16:32] = -1e-30  # scale rounds to 0: q = +0
    x[4, :16] = torch.tensor([448 * 6.0] * 16)
    return x


@pytest.mark.parametrize('gs', [1.0, 37.5, 2688.0 / 3.1])
def test_nvfp4_block_matches_kref(host_test, tmp_path, gs):
    x = _quant_cases()
    gs = float(np.float32(gs))
    x.numpy().astype(np.float32).tofile(tmp_path / 'x.f32')
    subprocess.run(
        [host_test, 'quant', str(tmp_path / 'x.f32'), repr(gs), str(tmp_path / 'c.u8'), str(tmp_path / 's.u8')],
        check=True,
    )
    codes = torch.from_numpy(np.fromfile(tmp_path / 'c.u8', dtype=np.uint8)).view(x.shape)
    sc = torch.from_numpy(np.fromfile(tmp_path / 's.u8', dtype=np.uint8)).view(x.shape[0], -1)
    kc, ks = kref.nvfp4_quant(x, torch.tensor(gs))
    assert torch.equal(kref.pack(codes), kc)
    assert torch.equal(sc, ks.view(torch.uint8))


@pytest.mark.parametrize('seed,step', [(0, 0), (12345, 7), (2**40 + 3, 2**33 + 1)])
def test_gumbel_matches_kref(host_test, tmp_path, seed, step):
    V = 5000
    subprocess.run([host_test, 'gumbel', str(seed), str(step), str(V), str(tmp_path / 'u.f32')], check=True)
    u = torch.from_numpy(np.fromfile(tmp_path / 'u.f32', dtype=np.float32))
    assert torch.equal(u, kref.gumbel_u(seed, step, V))
    assert float(u.min()) > 0 and float(u.max()) < 1


def test_rope_sincos_within_one_ulp(host_test, tmp_path):
    pos = torch.cat([torch.arange(0, 4096), torch.randint(0, 1 << 20, (4096,)), torch.tensor([(1 << 20) - 1])])
    inv = 1.0 / 500000.0 ** (torch.arange(0, 128, 2, dtype=torch.float32) / 128)
    a = (pos.float()[:, None] * inv).flatten()
    a.numpy().tofile(tmp_path / 'a.f32')
    subprocess.run([host_test, 'sincos', str(tmp_path / 'a.f32'), str(tmp_path / 'sc.f32')], check=True)
    sc = torch.from_numpy(np.fromfile(tmp_path / 'sc.f32', dtype=np.float32)).view(-1, 2)
    ref_s, ref_c = torch.sin(a.double()).float(), torch.cos(a.double()).float()
    for got, want, tw in ((sc[:, 0], ref_s, a.sin()), (sc[:, 1], ref_c, a.cos())):
        ulp = (torch.nextafter(want.abs(), torch.tensor(2.0)) - want.abs()).clamp(min=2.0**-149)
        assert float(((got - want).abs() / ulp).max()) <= 1.0  # vs the correctly rounded value
        ulp_t = (torch.nextafter(tw.abs(), torch.tensor(2.0)) - tw.abs()).clamp(min=2.0**-149)
        assert float(((got - tw).abs() / ulp_t).max()) <= 2.0  # vs torch's float32 sin / cos (kref)


def _toolkit():
    sys.path.insert(0, CSRC)
    import toolchain

    try:
        toolchain.cuda_home()
        toolchain.torch_includes()
        return True
    except SystemExit:
        return False


@pytest.mark.skipif(not _toolkit(), reason='no CUDA toolkit / cu132 torch headers (see csrc/toolchain.py)')
def test_build_gate():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    r = subprocess.run(
        [sys.executable, os.path.join(CSRC, 'build_gate.py'), '--jobs', '3', '--table', os.devnull],
        capture_output=True,
        text=True,
        env=env,
        cwd=ROOT,
    )
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-2000:]
    assert ' 0 failures' in r.stdout


def test_extension_registers_every_op():
    """Load the built .so with the toolkit's cudart and the cu132 torch libs (no CUDA context): every schema in
    reg.cpp binds to its C++ signature, and a CPU tensor is rejected by the argument checks."""
    import re

    lib = [
        os.path.join(ROOT, 'third_party/cuda-13.2/nvidia/cu13/lib'),
        os.path.join(ROOT, 'third_party/torch-cu132-lib'),
    ]
    sys.path.insert(0, ROOT)
    import musegine_ext

    if musegine_ext.so_path() is None or not all(os.path.isdir(d) for d in lib):
        pytest.skip('extension not built / cu132 libs absent')
    names = re.findall(r'm\.def\("(\w+)\(', open(os.path.join(CSRC, 'reg.cpp')).read())
    code = (
        'import torch, musegine_ext as m\n'
        'assert m.load_error() is None, m.load_error()\n'
        f'for n in {names!r}: getattr(torch.ops.musegine, n).default._schema\n'
        't = torch.zeros(1, 128)\n'
        'try:\n    torch.ops.musegine.edit_partials(t, t[0], torch.zeros(1, 1))\n    raise SystemExit("no check")\n'
        'except RuntimeError as e:\n    assert "CUDA tensor" in str(e), e\n'
        'print(len(' + repr(names) + '))\n'
    )
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', LD_LIBRARY_PATH=os.pathsep.join(lib))
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, cwd=ROOT)
    assert r.returncode == 0 and r.stdout.strip() == str(len(names)), r.stdout + r.stderr[-3000:]


def test_extension_imports_without_cuda():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='')
    code = 'import musegine_ext as m; print(m.available())'
    r = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True, env=env, cwd=ROOT)
    assert r.returncode == 0 and r.stdout.strip() == 'False', r.stderr


# ------------------------------------------------------------------------------- window A fixes (the matrix's checks)
def _np_rowsum(x):
    """R256 in numpy fp32 (glue.cuh / vit.cuh: thread j's sequential partial, then tree256 / tree32)."""
    n = x.shape[-1]
    L = 256 if n % 256 == 0 else 32
    p = x.reshape(*x.shape[:-1], n // L, L)
    a = p[..., 0, :].copy()
    for i in range(1, n // L):
        a = a + p[..., i, :]
    while a.shape[-1] > 1:
        a = a[..., : a.shape[-1] // 2] + a[..., a.shape[-1] // 2 :]
    return a[..., 0]


def _np_rms_r(x, eps):  # common.cuh rms_r: __fdiv_rn(1, __fsqrt_rn(__fdiv_rn(sum, n) + eps))
    f = np.float32
    return f(1) / np.sqrt(_np_rowsum(x * x) / f(x.shape[-1]) + f(eps))


def test_norm_kernels_arithmetic_matches_contract():
    """The row-norm kernels' fp32 arithmetic (embed_rows, prenorm_quant's h / gs, post_edit_residual, qkvg k, ViT
    layer_norm), modelled op for op in numpy (IEEE sqrt, like __fsqrt_rn), equals kref under its contract's IEEE sqrt
    bit for bit. Window A: torch's CPU fp32 sqrt is not correctly rounded, so kref computes it in double (kref.sqrt);
    this model reproduced the window's mismatch counts against the old kref exactly."""
    from tests import gpu_kernels as G

    f = np.float32
    g = torch.Generator().manual_seed(5)
    T, H = 12, 6656
    x, y = torch.randn(T, H, generator=g), torch.randn(T, H, generator=g) * 3
    v = torch.randn(H, generator=g)
    v = v / v.norm()
    gain = 1 + 0.1 * torch.randn(H, generator=g)
    codes, sc = G.rand_nvfp4(g, T, H, 0x40)
    emb = kref.embed_rows(codes, sc, 0.37, 1e-5)
    _, _, gs = kref.prenorm_quant(x, gain, 1e-5)
    parts = kref.edit_partials(y, v)
    x2, z = kref.post_edit_residual(x.clone(), y, parts, v, 1.0, gain, 1e-8)
    ln = kref.layer_norm(x[:, :1536], gain[:1536], v[:1536])
    k = kref.qkvg_epilogue(x[:, :768], 1, 2, 128, 3.87, 1e-5)[1]
    xn, yn, vn, gn = x.numpy(), y.numpy(), v.numpy(), gain.numpy()
    e = kref.nvfp4_dequant(codes, sc).numpy() * f(0.37)
    assert np.array_equal(e * _np_rms_r(e, 1e-5)[:, None], emb.numpy())
    h = (xn * _np_rms_r(xn, 1e-5)[:, None]) * gn
    assert np.array_equal(f(2688) / np.abs(h).max(-1), gs.numpy())
    p = parts.numpy()
    c = p[:, 0].copy()
    for j in range(1, p.shape[1]):
        c = c + p[:, j]
    y2 = yn - (f(1.0) * c)[:, None] * vn
    zn = (y2 * _np_rms_r(y2, 1e-8)[:, None]) * gn
    assert np.array_equal(zn, z.numpy()) and np.array_equal(xn + zn, x2.numpy())
    xl = xn[:, :1536]
    xc = xl - (_np_rowsum(xl) / f(1536))[:, None]
    r = f(1) / np.sqrt(_np_rowsum(xc * xc) / f(1536) + f(1e-5))
    assert np.array_equal((xc * r[:, None]) * gn[:1536] + vn[:1536], ln.numpy())
    kk = xn[:, 128:384].reshape(T, 2, 128)  # acc columns: q 128 | k 256 | v 256 | gate 128
    assert np.array_equal(kk * _np_rms_r(kk, 1e-5)[..., None], k.numpy())


def test_matrix_checks_compare_e4m3_as_bytes_and_ties_by_lowest_id():
    from tests import gpu_kernels as G

    sc = torch.tensor([0x38, 0x3C, 0x41, 0x00], dtype=torch.uint8)  # e4m3 1.0, 1.5, 2.25, 0
    assert G.exact('scales', sc, sc.view(torch.float8_e4m3fn))[1]
    assert not G.exact('scales', sc, (sc + 1).view(torch.float8_e4m3fn))[1]
    x = torch.tensor([1.0, 5.0, 3.0, 5.0, 5.0, -2.0, 3.0])
    assert kref.top_ids(x, 5).tolist() == [1, 3, 4, 2, 6]
    assert kref.selector_top(x[None], 5)[0].tolist() == [[5.0, 5.0, 5.0, 3.0, 3.0]]
    assert [i for i, _ in kref.logprobs(x, 0, 3)[1]] == [1, 3, 4]


def test_image_extension_guard(tmp_path):
    """window C prep: the Docker image's extension (MG_EXT_SO) is refused when the mounted tree's csrc differs from
    the csrc it was built from (CSRC_SHA beside it, deploy/Dockerfile)."""
    import musegine_ext
    sys.path.insert(0, CSRC)
    import toolchain
    so = tmp_path / '_C.so'
    so.write_bytes(b'')
    assert musegine_ext.stale(str(so), CSRC) is None                      # no tag: a dev build, not checked
    (tmp_path / 'CSRC_SHA').write_text(toolchain.sources_sha() + '\n')
    assert musegine_ext.stale(str(so), CSRC) is None
    (tmp_path / 'CSRC_SHA').write_text('0' * 64)
    assert 'rebuild the image' in musegine_ext.stale(str(so), CSRC)


@pytest.mark.parametrize('wn', [1, 2])
def test_w4a4_prefill2_fragments_equal_decode(wn):
    """prefill perf r2: emulate w4a4_prefill2's copies into a stage (gemm.cuh index math, every thread) and its
    fragment reads (LDS.128 a, LDS sa, ldmatrix.x4 b0 / b1, transposed LDS.128 sb) for every warp, lane, k-step and
    CTA; each register must hold the same global bytes the decode kernel (w4a4_decode) loads for that (row tile, token,
    k-step), the warp tiles must cover the CTA once, and the epilogue's (row, token) of acc[r][j] must match the
    fragments' tile. With the mma itself and the ascending k-step chain unchanged, that makes v2 == decode bit for
    bit (the GPU matrix checks the same on hardware)."""
    WM, RT, NT = 4, 4, 8
    NTH, TOK, TILES, BSW = WM * wn * 32, 64 * wn, RT * WM, 8 * wn + 4
    A_B, AS_B, B_B = TILES * 512, TILES * 64, TOK * 48
    STAGE = A_B + AS_B + B_B + 8 * BSW * 4
    assert STAGE == RT * WM * 576 + 64 * wn * 48 + 8 * (8 * wn + 4) * 4  # smem.h w4a4_prefill2_smem
    N, K, T = 2 * 16 * TILES, 192, TOK + 77  # 2 row blocks, 3 k-steps, a partial token tile
    KS = K // 64

    def sfa_row(lane):
        return (lane >> 2) + 8 * (lane & 1)

    for rblk in range(N // (16 * TILES)):
        cta_rt = rblk * TILES
        for tblk in range((T + TOK - 1) // TOK):
            tok0 = tblk * TOK
            seen = set()
            for s in range(KS):
                sm = {}

                def put(dst, buf, src, n):
                    for b in range(n):
                        assert dst + b not in sm and 0 <= dst + b < STAGE
                        sm[dst + b] = (buf, src + b)

                for tid in range(NTH):
                    for q in range(TILES * 32 // NTH):
                        i = tid + q * NTH
                        tl, c = i // 32, i % 32
                        put(tl * 512 + c * 16, 'w', (cta_rt + tl) * KS * 512 + c * 16 + s * 512, 16)
                    for q in range(TOK * 2 // NTH):
                        i = tid + q * NTH
                        n, c = i // 2, i % 2
                        put(A_B + AS_B + n * 48 + c * 16, 'a', min(tok0 + n, T - 1) * (K // 2) + c * 16 + s * 32, 16)
                    if tid < TILES * 4:
                        put(A_B + (tid // 4) * 64 + (tid % 4) * 16, 'ws', (cta_rt + tid // 4) * KS * 64 + (tid % 4) * 16 + s * 64, 16)
                    if tid < TOK:
                        put(A_B + AS_B + B_B + ((tid % 8) * BSW + tid // 8) * 4, 'as', min(tok0 + tid, T - 1) * (K // 16) + s * 4, 4)

                def rd(off, n):
                    return [sm[off + b] for b in range(n)]

                for warp in range(WM * wn):
                    wm, wnn = warp // wn, warp % wn
                    b_lane = lambda L: A_B + AS_B + (64 * wnn + 8 * (L >> 4) + (L & 7)) * 48 + ((L >> 3) & 1) * 16  # noqa: E731
                    for lane in range(32):
                        g, t = lane >> 2, lane & 3
                        sb_lane = A_B + AS_B + B_B + (g * BSW + 8 * wnn) * 4
                        b0, b1, sb = [None] * NT, [None] * NT, [None] * NT
                        for jj in range(NT // 2):
                            r4 = [rd(b_lane(8 * m + g) + jj * 16 * 48 + 4 * t, 4) for m in range(4)]  # ldmatrix.x4
                            b0[2 * jj], b1[2 * jj], b0[2 * jj + 1], b1[2 * jj + 1] = r4
                        for q in range(NT // 4):
                            v = rd(sb_lane + q * 16, 16)
                            for i in range(4):
                                sb[4 * q + i] = v[4 * i:4 * i + 4]
                        for r in range(RT):
                            rt = cta_rt + wm * RT + r
                            a = rd(wm * RT * 512 + lane * 16 + r * 512, 16)
                            sa = rd(A_B + wm * RT * 64 + sfa_row(lane) * 4 + r * 64, 4)
                            assert a == [('w', (rt * KS + s) * 512 + lane * 16 + b) for b in range(16)]  # decode: wp
                            assert sa == [('ws', (rt * KS + s) * 64 + sfa_row(lane) * 4 + b) for b in range(4)]
                            for j in range(NT):
                                base = tok0 + 64 * wnn + 8 * j  # == the epilogue's tok0 + 64 wn + 8 j
                                n = min(base + g, T - 1)  # decode: aoff (rows past T read row T - 1, never stored)
                                assert b0[j] == [('a', n * (K // 2) + s * 32 + 4 * t + b) for b in range(4)]
                                assert b1[j] == [('a', n * (K // 2) + s * 32 + 16 + 4 * t + b) for b in range(4)]
                                assert sb[j] == [('as', n * (K // 16) + s * 4 + b) for b in range(4)]
                                if s == 0 and lane == 0:
                                    assert (rt, base) not in seen
                                    seen.add((rt, base))
            assert seen == {(cta_rt + i, tok0 + 8 * j) for i in range(TILES) for j in range(TOK // 8)}


def test_w4a4_prefill2_sb_and_ldmatrix_conflict_free():
    """prefill perf r2: the transposed activation-scale LDS.128 (8 distinct rows, stride 8 WN + 4 words) and the
    48-byte B rows read by ldmatrix (8 rows of 16 B a phase) each touch 32 distinct banks."""
    for wn in (1, 2):
        bsw = 8 * wn + 4
        assert sorted((g * bsw + w) % 32 for g in range(8) for w in range(4)) == list(range(32))
    assert sorted((r * 12 + w) % 32 for r in range(8) for w in range(4)) == list(range(32))


def test_w4a16_x8_weight_rounding_is_one_rtne():
    """prefill perf r3: w4a16_prefill8 forms each weight as f16(e2m1) x f16(scale x 2^-wsh) (__hmul2) and rounds it
    once to e4m3 (cvt.rn.satfinite.e4m3x2.f16x2). For every e2m1 code, every finite e4m3 scale and wsh 0..3 the f16
    product is exact (<= 5 significant bits, normal range) and its e4m3 rounding == kref's e4m3s of the fp32 product."""
    from tests import kref
    codes = torch.arange(16, dtype=torch.uint8)
    q = kref.nvfp4_dequant(kref.pack(codes[None]), torch.ones(1, 1).to(kref.F8))[0]  # the 16 e2m1 values
    sc = torch.arange(0, 0x7f, dtype=torch.uint8).view(kref.F8).float()
    for wsh in range(4):
        s = sc * 2.0 ** -wsh
        assert torch.equal(s.half().float(), s)  # (the kernel's f16x2_bcast of fp32 scale x 2^-wsh)
        prod32 = q[:, None] * s[None, :]
        prod16 = q.half()[:, None] * s.half()[None, :]
        assert torch.equal(prod16.float(), prod32)
        if wsh == 3:  # (any scale fits the e4m3 range)
            assert prod32.abs().max() <= 448
        assert torch.equal(prod16.float().clamp(-448, 448).to(kref.F8).view(torch.uint8),
                           kref.e4m3s(prod32).view(torch.uint8))


def test_w4a16_x8_contract():
    """prefill perf r3: act_quant8 puts each row's amax on +-448 and is per-row (rows alone == batched);
    gemm_w4a16_x8 stays within a few % of exact W4A16 (the CPU estimate the gates check on the GPU)."""
    from tests import kref
    g = torch.Generator().manual_seed(3)
    N, K, T = 64, 512, 9
    codes = torch.randint(0, 256, (N, K // 2), generator=g, dtype=torch.uint8)
    ws = torch.randint(0x20, 0x7f, (N, K // 16), generator=g, dtype=torch.uint8).view(kref.F8)
    x = (torch.randn(T, K, generator=g) * torch.logspace(-2, 2, T)[:, None]).to(kref.BF)
    x8, gs = kref.act_quant8(x)
    assert torch.equal(x8.float().abs().amax(-1), torch.full((T,), 448.0))
    x8b, gsb = kref.act_quant8(x[3:5])
    assert torch.equal(x8b.view(torch.uint8), x8[3:5].view(torch.uint8)) and torch.equal(gsb, gs[3:5])
    wsh = kref.w8_shift(ws)
    assert wsh == 3  # (scales up to 448)
    out = kref.gemm_w4a16_x8(x8, gs, codes, ws, 0.01, wsh)
    ref = kref.gemm_w4a16(x, codes, ws, 0.01)
    assert float((out - ref).norm() / ref.norm()) < 0.05


def test_w4a4_prefill2mb_barrier_schedule():
    """prefill perf r3: w4a4_prefill2mb's mbarrier protocol under random thread interleavings (mbarrier phase /
    try_wait.parity semantics modelled exactly): every stage read sees all threads' copies of that k-step, no copy
    lands in a stage a thread still reads, and no parity wait passes on a phase one round too old (ABA)."""
    import random
    for ST in (4, 5):
        D = ST - 2
        for trial in range(60):
            rng = random.Random(trial)
            nth, KS = 3, 3 * ST + 2 + trial % 5
            full_cnt, empty_cnt = [0] * ST, [0] * ST     # arrivals in the current phase
            full_ph, empty_ph = [0] * ST, [0] * ST       # completed phases
            copies = [dict() for _ in range(ST)]         # stage -> {thread: step copied}
            reading = [set() for _ in range(ST)]         # stage -> threads that read it and did not release yet

            def arrive(cnt, ph, st):
                cnt[st] += 1
                if cnt[st] == nth:
                    cnt[st], ph[st] = 0, ph[st] + 1

            def passes(ph, st, k):  # try_wait.parity(k & 1): the phase with that parity completed
                ok = ph[st] % 2 != k % 2
                assert not ok or ph[st] == k + 1, ('stale parity pass', ph[st], k)
                return ok

            # per thread program: prologue loads 0..D-1, then for s: [wait empty, load s + D], wait full s, read, release
            prog = []
            for t in range(nth):
                ops = [('load', s) for s in range(min(D, KS))]
                for s in range(KS):
                    if s + D < KS:
                        if s + D >= ST:
                            ops.append(('wait_empty', s + D))
                        ops.append(('load', s + D))
                    ops += [('wait_full', s), ('read', s), ('release', s)]
                prog.append(ops)
            pc = [0] * nth
            while any(pc[t] < len(prog[t]) for t in range(nth)):
                t = rng.choice([t for t in range(nth) if pc[t] < len(prog[t])])
                op, s = prog[t][pc[t]]
                st = s % ST
                if op == 'wait_empty' and not passes(empty_ph, st, s // ST - 1):
                    continue
                if op == 'wait_full' and not passes(full_ph, st, s // ST):
                    continue
                if op == 'load':
                    assert not reading[st], ('copy into a stage still read', s)
                    copies[st][t] = s
                    arrive(full_cnt, full_ph, st)  # (cp.async completion modelled as immediate)
                elif op == 'read':
                    assert all(copies[st].get(u) == s for u in range(nth)), ('read before all copies', s)
                    reading[st].add(t)
                elif op == 'release':
                    reading[st].discard(t)
                    arrive(empty_cnt, empty_ph, st)
                pc[t] += 1


def test_w4a4_prefill2p_stream_schedule():
    """prefill perf r4: w4a4_prefill2p (persistent v2mb) under random thread interleavings: one copy stream over a
    CTA's tiles (step g = i KS + s, the copy cursor D steps ahead, its stage / round counters incremental) keeps v2mb's
    guarantees across tile boundaries, the SwiGLU amax partials in `red` are never rewritten for tile i + 1 while a
    thread still reads tile i's (no barrier between the epilogue and the next tile), and the tiles a CTA walks cover
    the grid once in v2mb's block order."""
    import random
    # tile walk: L = blockIdx.x + i gridDim.x -> (row block, token tile) == v2mb's block (x fastest) for both orders
    for nrb, ntb, grid in ((156, 16, 170), (26, 16, 170), (26, 1, 26), (5, 3, 4)):
        tiles = nrb * ntb
        for tmaj in (0, 1):
            seen = []
            for b in range(min(tiles, grid)):
                my = (tiles - b + min(tiles, grid) - 1) // min(tiles, grid)
                for i in range(my):
                    L = b + i * min(tiles, grid)
                    seen.append((L // ntb, L % ntb) if tmaj else (L % nrb, L // nrb))
            blocks = [(by, bx) if tmaj else (bx, by) for by in range(nrb if tmaj else ntb)
                      for bx in range(ntb if tmaj else nrb)]  # (row block, token tile) in launch order
            assert sorted(seen) == sorted(blocks) and len(seen) == tiles
    for ST in (5, 6):
        D = ST - 2
        for trial in range(120):
            rng = random.Random(1000 + trial)
            nth, KS, ntile = 3, 1 + trial % 7, 1 + trial % 4
            total = ntile * KS
            full_cnt, empty_cnt, full_ph, empty_ph = [0] * ST, [0] * ST, [0] * ST, [0] * ST
            copies, reading = [dict() for _ in range(ST)], [set() for _ in range(ST)]
            red, red_read, at_sync = {}, [-1] * nth, {}

            def arrive(cnt, ph, st):
                cnt[st] += 1
                if cnt[st] == nth:
                    cnt[st], ph[st] = 0, ph[st] + 1

            def passes(ph, st, k):
                ok = ph[st] % 2 != k % 2
                assert not ok or ph[st] == k + 1, ('stale parity pass', ph[st], k)
                return ok

            prog = []
            for t in range(nth):
                # the kernel's cursors: copy (stc, rc) = ((g + D) % ST, (g + D) // ST), compute (st, r)
                ops, stc, rc = [], 0, 0
                for g in range(min(D, total)):
                    ops.append(('load', g, stc, rc))
                    stc, rc = (0, rc + 1) if stc + 1 == ST else (stc + 1, rc)
                g = st = r = 0
                for i in range(ntile):
                    for s in range(KS):
                        if g + D < total:
                            if g + D >= ST:
                                ops.append(('wait_empty', g + D, stc, rc))
                            ops.append(('load', g + D, stc, rc))
                            stc, rc = (0, rc + 1) if stc + 1 == ST else (stc + 1, rc)
                        ops += [('wait_full', g, st, r), ('read', g, st, r), ('release', g, st, r)]
                        st, r = (0, r + 1) if st + 1 == ST else (st + 1, r)
                        g += 1
                    ops += [('red_write', i, 0, 0), ('sync', i, 0, 0), ('red_read', i, 0, 0)]
                    if KS <= D:  # the kernel's extra barrier: with KS > D step D of the next tile orders it
                        ops.append(('sync', ntile + i, 0, 0))
                prog.append(ops)
            pc = [0] * nth
            while any(pc[t] < len(prog[t]) for t in range(nth)):
                t = rng.choice([t for t in range(nth) if pc[t] < len(prog[t])])
                op, g, st, r = prog[t][pc[t]]
                if op in ('load', 'wait_empty', 'wait_full', 'read', 'release'):
                    assert (st, r) == (g % ST, g // ST), ('cursor', op, g, st, r)
                if op == 'wait_empty' and not passes(empty_ph, st, r - 1):
                    continue
                if op == 'wait_full' and not passes(full_ph, st, r):
                    continue
                if op == 'sync':  # __syncthreads in the SwiGLU epilogue
                    at_sync.setdefault(g, set()).add(t)
                    if len(at_sync[g]) < nth:
                        continue
                if op == 'load':
                    assert not reading[st], ('copy into a stage still read', g)
                    copies[st][t] = g
                    arrive(full_cnt, full_ph, st)
                elif op == 'read':
                    assert all(copies[st].get(u) == g for u in range(nth)), ('read before all copies', g)
                    reading[st].add(t)
                elif op == 'release':
                    reading[st].discard(t)
                    arrive(empty_cnt, empty_ph, st)
                elif op == 'red_write':
                    assert all(rr >= g - 1 for rr in red_read), ('red rewritten while read', g, red_read)
                    red[t] = g
                elif op == 'red_read':
                    assert all(red.get(u) == g for u in range(nth)), ('red read stale', g)
                    red_read[t] = g
                pc[t] += 1
            assert red_read == [ntile - 1] * nth
