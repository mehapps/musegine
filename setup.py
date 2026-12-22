"""musegine CUDA extension (ARCHITECTURE §3.1): `python setup.py build_ext --inplace` builds musegine_ext/_C*.so
offline (sm_120a only; no GPU needed). csrc/build_gate.py checks registers / spills / shared memory per kernel."""

import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'csrc'))
import toolchain  # noqa: E402

toolchain.setup_env()

from setuptools import setup  # noqa: E402
from torch.utils.cpp_extension import BuildExtension, CUDAExtension  # noqa: E402

lib = toolchain.torch_cuda_lib()
link = ['-Wl,--allow-shlib-undefined'] + ([f'-Wl,-rpath-link,{lib}'] if lib else [])
setup(
    name='musegine_ext',
    packages=['musegine_ext'],
    ext_modules=[
        CUDAExtension(
            'musegine_ext._C',
            [os.path.join('csrc', s) for s in toolchain.SOURCES],
            include_dirs=[toolchain.CSRC] + (toolchain.torch_includes() if lib else []),
            library_dirs=[lib] if lib else [],
            extra_compile_args={'cxx': toolchain.CXX_FLAGS, 'nvcc': toolchain.NVCC_FLAGS},
            extra_link_args=link,
            depends=sorted(glob.glob(os.path.join('csrc', '*.h')) + glob.glob(os.path.join('csrc', '*.cuh'))),  # header edits rebuild
        )
    ],
    cmdclass={'build_ext': BuildExtension.with_options(use_ninja=False)},
)
