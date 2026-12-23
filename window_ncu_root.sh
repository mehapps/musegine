#!/usr/bin/env bash
# Runs as root (sudo) so Nsight Compute can read GPU counters (RmProfilingAdminOnly: 1). No system settings change.
# 1) window_ncu.sh: prefill hot kernels (fp8 attention 128k, sliding 32k, gu / qkvg prefill GEMMs) + attn clock profile.
# 2) Decode: 40 consecutive kernels from the middle of `gpu_profile -k decode` (graph nodes profiled one by one)
#    -> logs/ncu_decode.ncu-rep / .txt / _raw.csv.
# Outputs are chowned back to the invoking user. Run through ../qwengine/deploy/window.sh with sudo -S.
set -uo pipefail
cd "$(dirname "$0")"
owner=${SUDO_UID:-1000}:${SUDO_GID:-1000}
ncu=third_party/ncu/ncu
bash window_ncu.sh
echo "== ncu decode"
timeout 1500 "$ncu" --set full --import-source yes --launch-skip 3000 --launch-count 40 -f -o logs/ncu_decode \
  .venv-gpu/bin/python tests/gpu_profile.py -k decode 2>&1 | tail -5
if [ -f logs/ncu_decode.ncu-rep ]; then
  "$ncu" --import logs/ncu_decode.ncu-rep --page details > logs/ncu_decode.txt 2>&1
  "$ncu" --import logs/ncu_decode.ncu-rep --page raw --csv > logs/ncu_decode_raw.csv 2>&1
fi
chown -R "$owner" logs data musegine_ext 2>/dev/null
echo "ncu root window done"
