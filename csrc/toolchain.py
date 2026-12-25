"""Build configuration shared by setup.py and csrc/build_gate.py (ARCHITECTURE §3.1).

Toolkit: $CUDA_HOME, else the pip-installed CUDA 13.2 under third_party/cuda-13.2 (gitignored; created by
`uv pip install --target third_party/cuda-13.2 nvidia-cuda-nvcc==13.2.86 nvidia-cuda-runtime==13.2.86
nvidia-cuda-cccl==13.2.86 nvidia-cuda-crt==13.2.86 nvidia-nvvm==13.2.86`). When the installed torch is a CPU wheel
(the dev box), libc10_cuda / libtorch_cuda for linking come from third_party/torch-cu132-lib (extracted from the
matching torch 2.15.0+cu132 wheel) and its headers from third_party/torch-cu132-include; in the Docker image
torch is the cu132 build and none of this is needed."""

import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CSRC = os.path.join(ROOT, 'csrc')
SOURCES = ['reg.cpp', 'ops_gemm.cu', 'ops_glue.cu', 'ops_attn.cu', 'ops_misc.cu', 'ops_drafter.cu', 'ops_mega.cu', 'ops_sparse.cu']
ARCH = ['-gencode', 'arch=compute_120a,code=sm_120a']
NVCC_FLAGS = ARCH + [
    '-O3',
    '-std=c++20',
    '--expt-relaxed-constexpr',
    '-lineinfo',
    '-Xptxas=-v,-warn-spills,-warn-lmem-usage',
    '-DNDEBUG',
]
CXX_FLAGS = ['-O3', '-std=c++20', '-DNDEBUG']
SMEM_LIMIT = 101376


def sources_sha():
    """sha256 over the extension's inputs (csrc *.cu / *.cuh / *.h / *.cpp + this file, by sorted name): the Docker
    image records it next to its build (deploy/Dockerfile) and musegine_ext refuses a build from other sources."""
    import hashlib

    h = hashlib.sha256()
    for f in sorted(os.listdir(CSRC)):
        if f.endswith(('.cu', '.cuh', '.h', '.cpp')) or f == 'toolchain.py':
            with open(os.path.join(CSRC, f), 'rb') as fh:
                h.update(f.encode() + b'\0' + fh.read() + b'\0')
    return h.hexdigest()


def cuda_home():
    for c in (os.environ.get('CUDA_HOME'), os.path.join(ROOT, 'third_party/cuda-13.2/nvidia/cu13')):
        if c and os.path.exists(os.path.join(c, 'bin', 'nvcc')):
            lib = os.path.join(c, 'lib')
            # the pip layout has lib/ with versioned names only; the linker and cpp_extension want these
            if os.path.isdir(lib):
                for so, real in (('libcudart.so', 'libcudart.so.13'),):
                    if not os.path.exists(os.path.join(lib, so)) and os.path.exists(os.path.join(lib, real)):
                        os.symlink(real, os.path.join(lib, so))
                if not os.path.exists(os.path.join(c, 'lib64')):
                    os.symlink('lib', os.path.join(c, 'lib64'))
            return c
    raise SystemExit('no CUDA toolkit: set CUDA_HOME or install the pip toolkit under third_party/cuda-13.2')


def torch_cuda_lib():
    """Directory with libc10_cuda.so / libtorch_cuda.so to link against (None when torch itself has them)."""
    import torch

    if torch.version.cuda is not None:
        return None
    d = os.environ.get('MG_TORCH_CUDA_LIB', os.path.join(ROOT, 'third_party/torch-cu132-lib'))
    if not os.path.exists(os.path.join(d, 'libtorch_cuda.so')):
        raise SystemExit(f'CPU torch: need libtorch_cuda.so / libc10_cuda.so of torch {torch.__version__}+cu132 in {d}')
    return d


def torch_includes():
    """Header dirs of the CUDA torch build: the CPU wheel lacks the generated CUDA config headers, so use the ones
    extracted from the cu132 wheel (third_party/torch-cu132-include) when torch is CPU-only."""
    import torch
    from torch.utils.cpp_extension import include_paths

    if torch.version.cuda is not None:
        return include_paths(device_type='cuda')
    d = os.environ.get('MG_TORCH_CUDA_INCLUDE', os.path.join(ROOT, 'third_party/torch-cu132-include'))
    if not os.path.exists(os.path.join(d, 'c10/cuda/impl/cuda_cmake_macros.h')):
        raise SystemExit(f'CPU torch: need the torch {torch.__version__}+cu132 headers in {d}')
    return [d, os.path.join(d, 'torch/csrc/api/include'), os.path.join(cuda_home(), 'include')]


def setup_env():
    home = cuda_home()
    os.environ['CUDA_HOME'] = home
    os.environ['PATH'] = os.path.join(home, 'bin') + os.pathsep + os.environ.get('PATH', '')
    os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '12.0a')
    import torch.utils.cpp_extension as ce

    if ce.CUDA_HOME is None:  # CPU torch wheel: point cpp_extension at our toolkit
        ce.CUDA_HOME = home
    return home
