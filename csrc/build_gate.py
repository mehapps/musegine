"""Build gate (ARCHITECTURE §3.1, §10.4): compile every CUDA translation unit for sm_120a with ptxas -v, fail on any
register spill, local memory (stack frame) or > 101,376 B of shared memory (static + the launcher's dynamic size),
and write the per-kernel table to csrc/BUILD_GATE.md. No GPU needed.

    CUDA_VISIBLE_DEVICES= .venv/bin/python csrc/build_gate.py [--jobs 3] [--only ops_gemm.cu]
"""

import argparse
import concurrent.futures as cf
import os
import re
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import toolchain  # noqa: E402

ENTRY = re.compile(r"Compiling entry function '([^']+)' for 'sm_120a'")
PROPS = re.compile(r'(\d+) bytes stack frame, (\d+) bytes spill stores, (\d+) bytes spill loads')
USED = re.compile(r'Used (\d+) registers(?:, used (\d+) barriers)?(?:, (\d+) bytes smem)?')


def nvcc_cmd(src, obj):
    inc = [f'-I{p}' for p in toolchain.torch_includes()] + [f'-I{toolchain.CSRC}']
    # the same defines torch.utils.cpp_extension adds, so the register counts match the setup.py build
    torch_defs = [
        '-D__CUDA_NO_HALF_OPERATORS__',
        '-D__CUDA_NO_HALF_CONVERSIONS__',
        '-D__CUDA_NO_BFLOAT16_CONVERSIONS__',
        '-D__CUDA_NO_HALF2_OPERATORS__',
    ]
    return [
        'nice',
        '-n',
        '19',
        'nvcc',
        *torch_defs,
        *toolchain.NVCC_FLAGS,
        *inc,
        '-DTORCH_API_INCLUDE_EXTENSION_H',
        '-DTORCH_EXTENSION_NAME=_C',
        '-D_GLIBCXX_USE_CXX11_ABI=1',
        '-Xcompiler',
        '-fPIC',
        '-c',
        src,
        '-o',
        obj,
    ]


def compile_one(src, tmp):
    obj = os.path.join(tmp, os.path.basename(src) + '.o')
    r = subprocess.run(nvcc_cmd(os.path.join(toolchain.CSRC, src), obj), capture_output=True, text=True)
    return src, r.returncode, r.stdout + r.stderr


def demangle(names):
    if not names:
        return {}
    r = subprocess.run(['c++filt'], input='\n'.join(names), capture_output=True, text=True)
    return dict(zip(names, r.stdout.splitlines()))


def short(dm):
    s = re.sub(r'\(.*\)$', '', dm)  # drop the parameter list
    s = s.replace('mg::', '').replace('(mg::Epi)', '').replace('(mg::QMode)', '').replace('(mg::KSrc)', '')
    s = s.replace('(mg::VEpi)', '').replace('void ', '')
    return s


def dynamic_smem(name):
    """The launcher's dynamic shared memory for a kernel (csrc/smem.h formulas)."""

    def args(kname):
        m = re.search(kname + r'<([^>]*)>', name)
        return [int(re.sub(r'[^0-9-]', '', a) or 0) for a in m.group(1).split(',')] if m else None

    if a := args('w4a4_skinny_s4'):  # scale4 (w4a4_skinny's stages; a[0] = NT)
        return 2 * 8 * a[0] * (32 * 8 + 16 + 4 * (8 + 4))
    if a := args('w4a4_skinny'):  # spec r8 (skinny.cuh w4a4_skinny_smem: 2 stages x 8 NT rows x (272 + 48) B)
        return 2 * 8 * a[1] * (32 * 8 + 16 + 4 * (8 + 4))
    if a := args('w4a16_decode_ws'):  # decode r4 (smem.h w4a16_ws_smem)
        return 2 * 4 * (2048 + 1024 * a[0])
    if a := args('w4a4_prefill2'):  # prefill perf r2 / r3 (smem.h w4a4_prefill2_smem; a[5] = KSUB)
        wm, wn, rt, st = a[0], a[1], a[2], a[4] * (a[5] if len(a) > 5 else 1)
        return st * (rt * wm * 576 + 64 * wn * 48 + 8 * (8 * wn + 4) * 4)
    if a := args('w4a4_prefill2mb') or args('w4a4_prefill2p'):  # prefill perf r3 / r4 (smem.h w4a4_prefill2mb_smem)
        wm, wn, rt, st = a[0], a[1], a[2], a[4]
        return st * (rt * wm * 576 + 64 * wn * 48 + 8 * (8 * wn + 4) * 4) + 2 * st * 8 + wn * wm * 256
    if a := args('w4a16_prefill8'):  # prefill perf r3 (smem.h w4a16_prefill8_smem)
        w, st = a[0], a[1]
        return st * (w * 512 + w * 256 + 128 * 64)
    if a := args('w4a4_prefill'):
        rt, w, st = a[0], a[1], a[3]
        return st * (rt * w * 512 + rt * w * 64 + 64 * 48 + 64 * 4)
    if a := args('w4a16_prefill'):
        rt, w, st = a[0], a[1], a[3]
        return st * (rt * w * 512 + rt * w * 256 + 64 * 144)
    if a := args('attn_kernel'):
        d = a[0]
        return 2 * 64 * 256 + 2 * 4 * 16 * (d + 2) * 4
    if a := args('attn_coop_kernel'):
        return 4 * (2 * 64 * 64 + 2 * 64 * 8) + 2 * 64 * 256 + 4 * 16 * 4 + 64 * 4 if a[0] == 0 else 3 * 2 * 64 * 256 + 4 * 16 * 4
    if 'attn_prefill8x_kernel' in name or 'attn_prefill8pp_kernel' in name:  # smem.h attn_prefill8x_smem
        return 4 * 64 * 128 + 8 * 16 * (128 + 2) * 4
    if 'attn_prefill8_kernel' in name:  # fp8 prefill attention (smem.h attn_prefill8_smem)
        return 64 * (128 if '<true>' in name else 256) + 64 * 128 + 8 * 16 * (128 + 2) * 4
    if 'attn_prefill_kernel' in name:  # perf round 2 (smem.h attn_prefill_smem / attn_coop2_smem)
        return 2 * 64 * 256 + 8 * 16 * (128 + 2) * 4
    if 'attn_coop2_kernel' in name:
        return 3 * (2 * 64 * 64 + 2 * 64 * 8) + 64 * 256 + 16 * 72 * 4 + 4 * 16 * 4 + 64 * 4
    if 'attn_coop3_kernel' in name:  # decode attn r6 (smem.h attn_coop3_smem)
        return 3 * (2 * 64 * 64 + 2 * 64 * 8) + 64 * 256 + 4 * 16 * 4 + (256 + 2) * 4 + 16 * 64 * 4  # (r13: + SC)
    if 'mega_kernel' in name:  # decode megakernel (mega.cuh MEGA_DYN: ring / attention smem + glue region)
        return 3 * 2 * 64 * 256 + 4 * 16 * 4  # (= attn_coop_smem(false) > 15 chunks + glue)
    if 'vit_gemm_kernel' in name:
        return 3 * 128 * 80 * 2
    return 0


def parse(log):
    rows, cur = {}, None
    for line in log.splitlines():
        if m := ENTRY.search(line):
            cur = m.group(1)
            rows[cur] = {'stack': 0, 'spill_st': 0, 'spill_ld': 0, 'regs': 0, 'smem': 0}
        elif cur and (m := PROPS.search(line)):
            rows[cur].update(stack=int(m.group(1)), spill_st=int(m.group(2)), spill_ld=int(m.group(3)))
        elif cur and (m := USED.search(line)):
            rows[cur].update(regs=int(m.group(1)), smem=int(m.group(3) or 0))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--jobs', type=int, default=3)
    ap.add_argument('--only', nargs='*')
    ap.add_argument('--table', default=os.path.join(toolchain.CSRC, 'BUILD_GATE.md'))
    a = ap.parse_args()
    toolchain.setup_env()
    srcs = [s for s in toolchain.SOURCES if s.endswith('.cu') and (not a.only or s in a.only)]
    allrows, failed = {}, []
    with tempfile.TemporaryDirectory() as tmp, cf.ThreadPoolExecutor(a.jobs) as ex:
        for src, rc, log in ex.map(lambda s: compile_one(s, tmp), srcs):
            if rc != 0:
                print(log[-6000:])
                failed.append(f'{src}: nvcc failed')
                continue
            for k, v in parse(log).items():
                allrows[k] = dict(v, tu=src)
            print(f'{src}: ok ({sum(1 for v in allrows.values() if v["tu"] == src)} kernels)')
    dm = demangle(list(allrows))
    table = []
    for k, v in sorted(allrows.items(), key=lambda kv: (kv[1]['tu'], short(dm.get(kv[0], kv[0])))):
        name = short(dm.get(k, k))
        dyn = dynamic_smem(name)
        bad = []
        if v['spill_st'] or v['spill_ld']:
            bad.append('spills')
        if v['stack']:
            bad.append('local memory')
        if v['smem'] + dyn > toolchain.SMEM_LIMIT:
            bad.append('smem')
        if bad:
            failed.append(f'{name}: {", ".join(bad)}')
        table.append(
            (
                v['tu'],
                name,
                v['regs'],
                v['stack'],
                v['spill_st'] + v['spill_ld'],
                v['smem'],
                dyn,
                'FAIL ' + ','.join(bad) if bad else 'ok',
            )
        )
    if not a.only:
        with open(a.table, 'w') as f:
            f.write(
                '# Build gate (generated by csrc/build_gate.py; sm_120a, nvcc '
                + subprocess.run(['nvcc', '--version'], capture_output=True, text=True)
                .stdout.split('release ')[-1]
                .split(',')[0]
                + ')\n\n| TU | kernel | regs | stack B | spill B | static smem B | dynamic smem B | gate |\n'
                '|---|---|---|---|---|---|---|---|\n'
            )
            for r in table:
                f.write('| ' + ' | '.join(str(x) for x in r) + ' |\n')
    else:  # (--only: print the rows instead of rewriting the full table)
        for r in table:
            print('  ' + ' | '.join(str(x) for x in r))
    print(f'{len(table)} kernels, {len(failed)} failures')
    for x in failed:
        print('  FAIL', x)
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
