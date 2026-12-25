#!/usr/bin/env bash
# CPU prep for the drafter retrain (DRAFTER_PLAN.md §2): fetch the public datasets, then build DIR/prompts.jsonl.
set -euo pipefail
cd "$(dirname "$0")/.."
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2
D=${MG_TRAIN_DIR:-$HOME/llm/drafter_train}/src; mkdir -p "$D"
g() { o="${@: -1}"; [ -s "$o" ] && { echo "have $o"; return; }; nice -n 19 .venv/bin/python train/gen_data.py fetch "$@"; }
g --dataset ise-uiuc/Magicoder-OSS-Instruct-75K --limit 4000 --out "$D/magicoder.jsonl"
g --dataset theblackcat102/evol-codealpaca-v1 --limit 2500 --out "$D/evolcode.jsonl"
g --dataset sahil2801/CodeAlpaca-20k --limit 500 --out "$D/codealpaca.jsonl"
g --dataset SWE-Gym/OpenHands-SFT-Trajectories --split train.success.oss --limit 491 --out "$D/swegym.jsonl"
g --dataset SWE-bench/SWE-smith-trajectories --split tool --limit 1000 --out "$D/swesmith.jsonl"
g --dataset nebius/SWE-agent-trajectories --limit 1500 --out "$D/nebius.jsonl"
g --dataset glaiveai/glaive-function-calling-v2 --limit 1200 --out "$D/glaive.jsonl"
g --dataset NousResearch/hermes-function-calling-v1 --config func_calling --limit 400 --out "$D/hermes_fc.jsonl"
g --dataset NousResearch/hermes-function-calling-v1 --config json_mode_agentic --limit 400 --out "$D/hermes_json.jsonl"
g --dataset HuggingFaceH4/ultrachat_200k --split train_sft --limit 3000 --out "$D/ultrachat.jsonl"
g --dataset openai/gsm8k --config main --limit 2000 --out "$D/gsm8k.jsonl"
nice -n 19 .venv/bin/python train/gen_data.py prompts --src code:$D/magicoder.jsonl code:$D/evolcode.jsonl \
  code:$D/codealpaca.jsonl agent:$D/swegym.jsonl:491:3 agent:$D/swesmith.jsonl agent:$D/nebius.jsonl \
  tools:$D/glaive.jsonl tools:$D/hermes_fc.jsonl tools:$D/hermes_json.jsonl prose:$D/ultrachat.jsonl \
  reasoning:$D/gsm8k.jsonl
