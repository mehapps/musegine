# Fine-tuning the DFlash-2 drafter on the served model (plan, not run)

Status: plan only. Nothing here has run on the GPU. Tags as in ARCHITECTURE.md: [m] measured, [e] estimated,
[v] verified from a file or source.

**Bottom line: no-go for now.** On the CPU recordings the edit costs the drafter nothing measurable: −1% to +2%
tokens per round vs stock taps on the same text (§0). The literature's
gain for further training an already well-trained DFlash-2 drafter is +3 to 4% tokens per round, and it comes only
from on-policy training. Off-policy training on target outputs, the cheap version, made a well-trained DFlash-2
drafter *worse* (§1). Our version would be about 25 to 40 GPU-hours of prod downtime plus new training code, for a
likely +0 to 4% tok/s. §6 lists what would change this call and the cheaper levers to try first.

## 0. Is there an edit shift? (measured on the CPU)

The drafter was trained against stock Muse Glimmer 1.5. We serve stock NVFP4 plus OpenUncensored's runtime edit
(`x -> x - s v vᵀ x` on every attention and MLP output of layers 0 to 51, before the post norms). Every tap the
drafter reads (inputs of layers 2, 14, 26, 38, 50) therefore lacks the refusal direction's component. OpenUncensored
report a drift on harmless prompts of 0.017 KL per token, and they serve the edited model with Meta's drafter
unchanged ([v] the edit's README).

Experiment ([m], `/tmp/mg_shift/shift.py`, not committed, CPU only: 3 threads, nice 19, RSS ≤ 6.5 GB). Inputs are the
phase-2 greedy recordings (`spec_eval.py gen`, edited target, 10 prompts, code / prose / tools / reasoning, cut at
end of turn). The same token sequences run teacher-forced through `ref.py`'s target (NVFP4 as trained) **without**
the edit, and the stock taps go through the same fc projection. Then `spec_eval.replay` (the fp32 drafter, greedy,
every anchor, 15 drafts) runs once on edited taps (the existing `replay.pt`) and once on stock taps:

Teacher-forced tokens per round at width 16 (and 8), linear drafts, anchor-weighted (1,383 anchors):

| category (anchors) | edited taps (what we serve) | stock taps, same text | stock-chain proxy* | first draft same | taps' rel. L2 diff |
|---|---|---|---|---|---|
| code (387) | **6.00** / 4.61 | 5.93 / 4.53 | 5.64 / 4.35 | 90 to 94% | 0.20 to 0.23 |
| prose (173) | **5.00** / 4.09 | 4.89 / 4.13 | 4.63 / 4.02 | 89 to 95% | 0.20 to 0.21 |
| tools (343) | 9.57 / 6.29 | 9.58 / 6.23 | 9.48 / 6.15 | 96 to 99% | 0.29 to 0.34 |
| reasoning (480) | 9.53 / 6.20 | 9.62 / 6.23 | 9.56 / 6.19 | 97 to 98% | 0.20 |

\* The proxy counts a draft as kept only if it also equals the stock target's argmax and that argmax matches the
recorded text. It is a lower bound, not a fair stock-on-its-own-text number. The stock argmax agrees with the edited
greedy text at 92 to 100% of output positions per prompt.

**Reading.** The edit shifts the fc-projected taps a lot (20 to 34% relative L2), yet the drafter's acceptance on
the edited target equals what stock taps give on the same text: −1% to +2% per category, within per-prompt noise
(±0.5 on single prompts, e.g. code_js 4.72 edited vs 5.17 stock, code_fn 6.93 vs 6.63). The drafter is robust to the
edit. **On harmless text there is no edit penalty to train away.** Cost: 1,356 s for the stock forward (4,896
tokens) + replay, 40 min wall. Peak RSS was 10.3 GB at the very end, slightly over the 10 GB cap; a rerun should
free the stock forward's outputs before replay.

What this does not cover: refusal-adjacent text (all 10 prompts are harmless; that is where the edit changes the
target's *outputs*, not just its taps), T = 1, and long agent contexts. Prod traffic is mostly code and agent turns,
where the edit's drift is smallest.

## 1. Expected gain

Sources:
- **Meta's model card** ([v] the drafter README): the drafter is "~2.8B, 5 layers, QAT W4A16", trained through
  quantization-aware distillation for the NVFP4 target. It gives no numbers for self-distillation or fine-tuning.
  Inco's DFlash-2 post ([inco.ai/blog/dflash2](https://inco.ai/blog/dflash2/)) has none either. Its Muse Glimmer
  table (official DFlash 4.44 → DFlash-2 5.70 mean acceptance length) is an architecture gain, not a training-data one.
- **SpecOPD** ([arXiv 2611.02846](https://arxiv.org/abs/2611.02846), Nov 2026), the closest study: on-policy
  distillation of parallel drafters including DFlash V2 (= DFlash-2).
  - Well-trained public DFlash V2 on its own target (Qwen3.8-27B): mean AL **+2.7% (T = 0), +3.5% (T = 1)**
    (5.10 → 5.24, 4.72 → 4.88, Table 1). Agentic workloads were flat; Terminal fell slightly at T = 1. Measured
    throughput gain: up to +2.8% geometric mean.
  - **Off-policy** fine-tuning of that drafter on fixed target-generated responses (CE or E2E-TV), at matched steps:
    mean AL **fell** 4.62 → 4.10 to 4.49 (Table 2, App. A.6), even as training loss dropped.
  - Public BF16 DFlash V2 moved to a **different-precision target** (FP8 Flash-Next), our closest analogue:
    best checkpoint **+5 to 8% at block 4, +10 to 16% at block 8** (App. A.5). That took 16 to 24k steps at a
    global batch of 48 to 96 sequences on 16 to 32 datacenter GPUs.
  - The large gains (+41%) are on weak drafters (public Qwen3-8B DFlash at AL 2.6).
- **EAGLE** ([arXiv 2401.15077](https://arxiv.org/html/2401.15077v3) §4.3.3): training *from scratch* on
  target-generated answers instead of a fixed dataset gave τ 3.62 → 3.75 (+3.6%).
- **DistillSpec** ([arXiv 2310.08461](https://arxiv.org/abs/2310.08461)): on-policy KD gives 10 to 45% speedups,
  but for weak, generic small drafters, not target-conditioned ones.

**Our realistic range.** We are in SpecOPD's "well-trained drafter, same target" case, and no measurable extra shift: the
edit costs nothing on harmless text (§0), and Meta trained against the same NVFP4 weights we serve, so there is no
precision shift either. That rules out the FP8-target-style +5 to 16%. Expected:
- **on-policy: +2 to 5% tokens per round** (code ~4.0 → 4.1 to 4.2 at B = 1);
- **off-policy SFT on our outputs: −10% to +2%**, with real risk of regression.

Per-round cost does not change, so tok/s moves by the same fraction: code ~265 → ~270 to 280. The top of the range
assumes our agent traffic is out of Meta's training distribution the way Terminal/SWE were for SpecOPD's drafters.
We cannot check that without prod recordings (§2).

## 2. Data

**What one training example needs**: a token sequence; the target's taps at every position (5 × 6,656 values = 66.6
KB/token in bf16); and for distillation, the target's distribution at the 15 positions after each anchor (top-32
logprobs ≈ 200 B/token). On-policy training also needs target scores on *drafter-sampled* branches (one 16-row
branch per anchor), so pre-recorded taps alone can never feed it.

**Do not store taps.** 66.6 KB/token means 1M tokens = 67 GB (disk has ~118 GB free [m]), and prod traffic is
hundreds of millions of tokens. Recomputing taps is cheap: an engine prefill runs at ~10k tok/s at short context
([m] window r6), ~5% of a training step (§3). So store **text only** (token ids, 4 B/token) and recompute taps and
target logprobs inside the training process with the engine's own prefill. That also keeps every training tap
bit-identical to what serving produces: same kernels, same edit, same fp8 attention flags.

**Where the text comes from**, in order of preference:
1. **Prod traffic, recorded passively** (no downtime). Log each finished request's prompt ids + output ids and
   sampling params into a local file outside the repo (opt-in flag, e.g. `MG_RECORD_DIR`). These are the target's
   own outputs on the real mix: agent turns, code, tools/json, reasoning. Disk: ~4 B/token, so 100M tokens ≈ 0.4 GB.
   This is private data: it never goes into the public repo, a commit or a log line. Long agent prompts (64k+)
   need their full prefill to get correct taps (the drafter window is 2,047 keys, but the target's taps depend on
   the whole context). Keep the last ~4k tokens of output plus the prompt's prefix-cache key, and recompute the
   prefill at training time (64k cold ≈ 10 s [m]), which is affordable only for a few hundred long turns.
2. **Synthetic generation over the engine's HTTP API** (needs GPU time while prod is down): prompts from public sets
   (ShareGPT-style chat, HumanEval/MBPP/SWE-style code, BFCL-style tool calls, GSM8K/MATH reasoning, and agent
   traces replayed from public SWE/Terminal trajectories) answered by our engine at T = 1 / top-p 0.95 (Meta's
   defaults) and T = 0. Throughput at B = 8 with spec ≈ 600 tok/s [m], so 20M tokens ≈ 9 GPU-hours. Use this only if
   prod traffic is too narrow.

**How much.** SpecOPD's drafter adaptation used 0.8 to 2.3M sequence presentations, far beyond one 5090. A LoRA
domain adaptation would start at **20k sequences × ~2k tokens (40M tokens, 10M anchors at 512 per sequence max)**.
Then check whether the offline acceptance is still rising before buying more.

**Mix** (weights by prod share once recorded; starting guess): code 35%, agentic multi-turn with tool results 30%,
tools/json 10%, reasoning (effort low/high, the private reasoning message included) 15%, prose 10%. Plus 1 to 2%
refusal-adjacent prompts, where the edit changes outputs (§0). Hold out 5% of *prompts*, not positions, for §5.

## 3. Training on the 5090

**Sizes** [v] from the safetensors header: 5 layers × 489M (q 27M, k/v 6.8M each, o 27M, gate/up/down 133M each,
conv kernel projections 2 × 11M) + fc 221M + selector codebooks 2 × 52M + small ≈ **2.77B trainable-shaped
params**. The drafter has **no embed_tokens or lm_head of its own**: it borrows the target's (dflash2.py TAP SPEC).
They are frozen by construction, and the lm_head stays NVFP4 as served.

**Why the naive version does not fit**: full FT in bf16 with AdamW takes weights 5.5 GB + grads 5.5 + fp32 Adam
moments 22 (+ fp32 master 11) ≈ 33 to 44 GB, before the target. Even with 8-bit Adam (5.5 GB) and no master copy
it is ~16.5 GB. Add the target co-resident for taps (text layers + embed + lm_head ≈ 15.6 GB, no vision) and it is
over 32 GB.

**Recommended setup** (one process, target and drafter both resident):

| item | GB [e] |
|---|---|
| target text layers + embed + lm_head (NVFP4, engine kernels, no vision, KV for 1 seq ≤ 8k) | 15.9 |
| drafter base, frozen, dequantized to bf16 (or kept NVFP4 with a dequant-matmul: −3.6) | 5.5 |
| LoRA r = 64 on q/k/v/o/gate/up/down/fc (~40M) + full train of norms, conv base kernels, selector projection; fp32 AdamW | 0.7 |
| activations: microbatch 256 anchors × 16 rows, checkpoint per drafter layer, chunked lm_head + loss (no [rows × 202k] logits held) | 3 to 4 |
| CUDA context, allocator slack | 1.5 |
| **total** | **~27** |

- LoRA rather than partial full FT: the shift is small (§0), LoRA's low capacity limits forgetting (the off-policy
  failure in §1 is forgetting a better-trained init), and the adapter checkpoint is ~0.5 GB with optimizer state.
- Freeze: the target's embed/lm_head (shared), the selector codebooks (103M, embedding-like tables).
- Loss: forward KL to the target's top-32 distribution at each block position (soft labels, DistillSpec style),
  plus the selector's pairwise path score trained on the same targets. On-policy (phase 2, if phase 1 shows a gain):
  SpecOPD's E2E-TV on drafter-sampled branches. That needs target scoring of 16-row branches per anchor, which the
  engine's tree-verify path already does at decode time; a prefill-time tree mask does not exist yet (new kernel work).
- 8-bit optimizers and fp32 masters: not needed at LoRA scale.

**Compute per anchor** [e]: drafter body forward 2 × 2.44B × 16 rows = 78 GFLOP, backward (activation grads) ~78,
checkpoint recompute ~78; lm_head forward + dX for 15 rows ≈ 80; context K/V and fc per position amortised. Total
≈ **315 GFLOP per anchor**. At ~100 TFLOPS effective bf16 (40% of the 254 TF measured peak [m]) that is ~3.2 ms. A
2k-token sequence with 512 anchors ≈ 1.6 s + 0.25 s prefill ≈ **~1.9 s per sequence, ~1,900 sequences per hour**.

**GPU-hours**:

| phase | work | GPU-h [e] |
|---|---|---|
| data, prod-recorded | logging only | 0 |
| data, synthetic (only if needed) | 20M tokens at ~600 tok/s | ~9 |
| training phase 1 (LoRA, KL) | 20k seq × 1 epoch, + 2 offline evals | ~11 to 13 |
| fake-quant tail (§4) | last ~10% of steps with NVFP4 STE | ~2 |
| eval windows (§5) | offline acceptance on held-out recordings + window B spec | ~1.5 |
| **phase 1 total** | | **~15 to 25** |
| phase 2 on-policy, if phase 1 moves the number | ~1.6× cost per sequence (branch scoring), 20k seq | +20 to 25 |

**Chunked around prod: yes.** Training state is small and resumable: adapter, AdamW moments, data-loader cursor
and RNG ≈ 0.5 GB per checkpoint, written every ~15 min. A 2-hour nightly window = ~5 min startup (target load from
page cache, graph capture) + ~110 min training (~3,500 sequences) + 2 min checkpoint. **Phase 1 ≈ 6 to 7 nightly
windows**; nothing needs one long window. Each window follows the usual protocol: `CUDA_VISIBLE_DEVICES` owned by
the trainer, prod down, an explicit per-window OK from the user, and try.sh/rollback afterwards. Stopping
mid-window loses at most 15 min.

## 4. Back to NVFP4 W4A16 for serving

- Merge: W = dequant(W_nvfp4) + B·A in fp32, then requantize with the checkpoint's recipe (per-16 e4m3 block scales,
  one fp32 global `weight_scale_2` per matrix, e2m1 codes; `ref.e2m1_round` / the modelopt recipe). The file layout
  stays as is, so `dflash2.py` and the CUDA drafter load it unchanged. Conv, selector and norms stay bf16 (excluded
  from quantization in the original too).
- Cost: Meta's weights were *QAT'd* onto the grid. A merged delta knocks them off it, and plain requantization adds
  fresh PTQ error the QAT had absorbed. To keep it small: (a) small LoRA deltas (r ≤ 64, low LR, a weight
  decay pull toward 0); (b) a **fake-quant tail**: the last ~10% of steps run the forward on fake_quant(W + BA)
  with a straight-through estimator, so the final weights are trained on the grid (QA-LoRA style).
- Measure it, don't assume it: offline acceptance on held-out data of (i) the merged bf16 drafter, (ii) the
  requantized one, (iii) Meta's original. Accept the requant only if (ii) − (iii) > 0 by more than the noise band.
  Meta also ships a BF16 drafter; its acceptance vs the NVFP4 one bounds what quantization costs at all (expected
  ≤ 1 to 2% [e], given QAT).

## 5. Evaluation

1. **Offline, CPU** (no downtime): `spec_eval.py replay` / `lattice` / `adapt` on held-out *recorded prod* prompts:
   teacher-forced tree-15 and calibrated tokens per round, greedy and T = 1, per category, new drafter vs original.
   The taps for these need one prefill each, so recording ~200 held-out sequences' taps once (200 × 2k × 66.6 KB ≈
   27 GB, bf16, deleted after) during a training window keeps the eval CPU-only. Re-fit `spec.CAL_W` for the new
   drafter (`spec_eval.py adapt`); calibration is drafter-specific.
2. **Gate before any serving**: the drafter changes only drafts. Equality acceptance keeps output == spec off by
   construction, so correctness gates are just window B's spec on == off checks.
3. **Window B spec** (~20 min): `window_spec.sh` tok/s by category at B = 1 / 2 / 4 / 8, plus 128k. Adopt only if
   code + agent categories gain ≥ 2% and no category loses > 1%.

## 6. Risks and recommendation

Risks:
- **Regression**: off-policy fine-tuning lowered a well-trained DFlash-2's acceptance in SpecOPD; on-policy needs a
  prefill tree-mask path we do not have.
- **Requantization** may eat a 2 to 4% gain whole (§4).
- **Downtime vs payoff**: 15 to 25 GPU-hours (phase 1) to 40 to 50 (with on-policy) of prod downtime for +0 to 4%
  tok/s, about 3 to 10 tok/s at B = 1 code.
- **Privacy**: recorded prod text is the user's data, local only and never committed. The repo gets the code and
  this plan.
- **Maintenance**: a fork of Meta's drafter has to be redone if Meta updates the drafter or the target.

**Recommendation: no-go now.** Revisit if any of these hold:
- prod recordings (start logging text now, zero cost) show prod tokens per round clearly below the offline
  recordings on agent turns (> 15 to 20% gap), i.e. a real domain gap like SpecOPD's Terminal/SWE;
- a refusal-adjacent CPU recording shows a large edit shift that matters for actual traffic;
- a public on-policy recipe/codebase for DFlash-2 (SpecOPD's code release) makes phase 2 cheap to port.

**Cheaper alternatives first:**
- **Prod recording + offline analysis** (zero GPU): the same recorded text answers whether a domain gap exists.
- **Suffix / n-gram drafting for agent turns** (SuffixDecoding-style, over a tree of past *outputs* across requests,
  not just the prompt): agent loops repeat tool-call scaffolding and file contents across turns. spec r5 found prompt
  lookup adds ≤ 1% on the phase-2 prompts, but those are single-turn; check on recorded agent traces before building.
- **A new EAGLE-style drafter from scratch: no.** DFlash beats EAGLE-3 by up to 2.5× in speedup (DFlash paper,
  [arXiv 2602.06036](https://arxiv.org/abs/2602.06036)), and training one from scratch is far more than the budget above.
