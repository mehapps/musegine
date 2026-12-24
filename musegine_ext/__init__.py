"""Loads the musegine CUDA extension: the ops live in torch.ops.musegine (csrc/reg.cpp has the schemas).
`available()` is False when the extension isn't built or CUDA can't load (CPU hosts); importing never raises."""

import os
import sys

import torch


def so_path():
    if os.environ.get('MG_EXT_SO'):  # the Docker image's build (deploy/Dockerfile), not one in the mounted tree
        return os.environ['MG_EXT_SO']
    d = os.path.dirname(os.path.abspath(__file__))
    return next((os.path.join(d, f) for f in sorted(os.listdir(d)) if f.startswith('_C') and f.endswith('.so')), None)


def stale(so, csrc):
    """The image's extension (MG_EXT_SO) carries the sha of the csrc it was built from (CSRC_SHA beside it): a mounted
    tree with other kernels -> the reason to rebuild, else None."""
    tag = os.path.join(os.path.dirname(so), 'CSRC_SHA')
    if not os.path.exists(tag) or not os.path.isdir(csrc):
        return None
    sys.path.insert(0, csrc)
    try:
        import toolchain
    finally:
        sys.path.remove(csrc)
    with open(tag) as f:
        built = f.read().strip()
    have = toolchain.sources_sha()
    return None if built == have else f'{so} was built from csrc {built[:12]}, this tree has {have[:12]}: rebuild the image'


_err = None
try:
    if so_path() is None:
        raise ImportError('musegine_ext/_C*.so not built (python setup.py build_ext --inplace)')
    if os.environ.get('MG_EXT_SO') and (why := stale(so_path(), os.path.join(os.path.dirname(os.path.dirname(
            os.path.abspath(__file__))), 'csrc'))):
        raise ImportError(why)
    torch.ops.load_library(so_path())  # TORCH_LIBRARY(musegine) registers the ops; no Python module init
except Exception as e:  # not built, or no CUDA runtime on this host
    _err = e

ops = torch.ops.musegine

# epilogue / variant codes shared with csrc/gemm.cuh, csrc/vit.cuh
EPI_PLAIN, EPI_SWIGLU, EPI_SOFTCAP, EPI_BIAS = 0, 1, 2, 3
VE_F32, VE_RESID, VE_GELU_BF16, VE_F32_DEC = 0, 1, 2, 3
GEMM_AUTO, GEMM_DECODE, GEMM_CUDA_CORE, GEMM_PREFILL = 0, 1, 2, 3
GEMM_PF_DEEP = 128  # perf round 2 variant bit: deep L2 prefetch (MG_L2_PF_DEEP_MB)
GEMM_WS = 256  # decode r4 variant bit: warp-specialized W4A16 decode kernel (T <= 16; MG_GEMM_WS=0 off)
GEMM_WS_ON = 512  # drafter r2 variant bit (with GEMM_WS): the warp-specialized kernel whatever MG_GEMM_WS
GEMM_SKINNY = 4  # spec r8 variant kind: the skinny-M decode kernels (csrc/skinny.cuh) at any T <= 64
REPACK_W4A4, REPACK_W4A4_SCALES, REPACK_W4A16, REPACK_W4A16_SCALES = 0, 1, 2, 3
ROWS_PLAIN, ROWS_SWIGLU = 0, 1
ATTN_GLOBAL, ATTN_SLIDING, ATTN_VIT, ATTN_DRAFTER = 0, 1, 2, 3
G_GLOBAL, G_SLIDING, G_VIT = 8, 1, 1  # splits per attention group (csrc/index.h)
LP_MAX = 20


def available():
    return _err is None and torch.cuda.is_available()


def load_error():
    return _err
