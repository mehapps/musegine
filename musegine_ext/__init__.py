"""Loads the musegine CUDA extension: the ops live in torch.ops.musegine (csrc/reg.cpp has the schemas).
`available()` is False when the extension isn't built or CUDA can't load (CPU hosts); importing never raises."""

import os

import torch


def so_path():
    d = os.path.dirname(os.path.abspath(__file__))
    return next((os.path.join(d, f) for f in sorted(os.listdir(d)) if f.startswith('_C') and f.endswith('.so')), None)


_err = None
try:
    if so_path() is None:
        raise ImportError('musegine_ext/_C*.so not built (python setup.py build_ext --inplace)')
    torch.ops.load_library(so_path())  # TORCH_LIBRARY(musegine) registers the ops; no Python module init
except Exception as e:  # not built, or no CUDA runtime on this host
    _err = e

ops = torch.ops.musegine

# epilogue / variant codes shared with csrc/gemm.cuh, csrc/vit.cuh
EPI_PLAIN, EPI_SWIGLU, EPI_SOFTCAP, EPI_BIAS = 0, 1, 2, 3
VE_F32, VE_RESID, VE_GELU_BF16 = 0, 1, 2
GEMM_AUTO, GEMM_DECODE, GEMM_CUDA_CORE, GEMM_PREFILL = 0, 1, 2, 3
GEMM_PF_DEEP = 128  # perf round 2 variant bit: deep L2 prefetch (MG_L2_PF_DEEP_MB)
REPACK_W4A4, REPACK_W4A4_SCALES, REPACK_W4A16, REPACK_W4A16_SCALES = 0, 1, 2, 3
ROWS_PLAIN, ROWS_SWIGLU = 0, 1
ATTN_GLOBAL, ATTN_SLIDING, ATTN_VIT, ATTN_DRAFTER = 0, 1, 2, 3
G_GLOBAL, G_SLIDING, G_VIT = 8, 1, 1  # splits per attention group (csrc/index.h)
LP_MAX = 20


def available():
    return _err is None and torch.cuda.is_available()


def load_error():
    return _err
