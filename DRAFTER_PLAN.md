# Drafter r3: a retrained DFlash-2 drafter on Glimmer's own outputs (plan + CPU-built code)

Status: planned, code built and tested on the CPU (tiny checkpoints), nothing run on the GPU. Tags: [m] measured,
[e] estimated, [v] verified from a file or source. Supersedes FINETUNE_PLAN.md's LoRA design. That plan's no-go rested on
+2–5% for the cost; the user has since approved overnight windows, and this design adds two things it lacked: a
selector-path objective and a context path that costs nothing per round.

**Bottom line.** Keep the 5-layer, block-16 backbone, so the drafter round stays at 2.34 ms [m]. Give each layer its own
context K / V projections (`ctx_kv`, 0 ms per round, +38 MB VRAM). Retrain everything except the MLPs on ~10M tokens of
Glimmer + edit answers to public prompts, weighted toward code and agent turns. The loss adds a path-listwise selector
term and KL to the target's top-32 on top of DFlash's position-decayed CE. Expected **+4 to 10% tokens per round
(central +6%), the same in tok/s** (round cost unchanged): B = 1 code ~282 → ~300 tok/s. There is a real chance of 0 or
a regression (§6), and a held-out replay after every window catches it. Budget **~25.5 GPU-hours in 5 windows of ≤ 6 h**,
each resumable.

## 1. Candidates (cost per round on this GPU, expected gain)

Round today [m] (window drafter / spec r7): code greedy 15.9 ms = drafter 2.14–2.34 + verify 12.16 + sampler 0.26 +
extend 0.37 + host 0.97. Drafter bytes per round [v] (§8 drafter r2): 5 × (q|k|v 22.6 + o 15.3 + gate|up 141 + down 75
MB) + 10 conv projections × 22 MB + raw lm_head 756 MB ≈ 2.25 GB, 1.26 ms at 1.79 TB/s. The measured 2.34 ms works out
to ~0.35 ms per layer (GEMMs ~225 µs [m] + attention ~60 + glue) plus ~0.6 ms of head / top-16 / walk.

| candidate | round bytes | drafter ms [e] | Δ round | expected tokens / round | basis | net B = 1 |
|---|---|---|---|---|---|---|
| **r3: 5L + ctx_kv + retrain (chosen)** | 2.25 GB (same) | 2.34 | 0 (extend: same bytes, own k\|v tiles; +38 MB VRAM) | **+4 to 10%** | §1.1 | **+4 to 10%** |
| 7 layers (2 appended, zero-init = exact start) | +0.60 GB | ~3.05 | +0.70 ms (+4.4%) | +1 to 3% | DFlash Table 6: 5 → 8 L +5.7 / +7.1 / +3.9% τ *without* conv; Inco: 5L + conv ≈ 15L at most positions (conv already buys the depth) | −3 to −1% |
| 8 layers | +0.89 GB | ~3.4 | +1.05 ms (+6.6%) | +2 to 5% | same | −4 to −1.5% |
| FFN × 1.5 | +0.54 GB | ~2.8 | +0.45 ms (+2.8%) | ≤ depth's | none better | ≤ 0 |
| block 32 | same weights, 2× rows | ~2.8–3.0 | +0.5–0.7 ms | code +1–2%, tools +5–8% | r7: depth cap ends 5% of code rounds, 23% tools, 14% reasoning; DFlash Table 8: rows past the trained block length must be trained from scratch | code ≈ −2 to 0 |
| 9 taps through fc (zero-init new columns) | round same; extend +100 MB | 2.34 (+0.06 extend) | +0.4% | 0 to 2% | DFlare §6.2: with a shared fc (DFlash-style) 5 → 7 taps "modest", 7 → 9 "almost no gain" | ~0; taps 66 → 120 KB/row, no precomputed c (§2) |
| DFlare (per-layer tap fusion, 9 taps, 7L) | +0.60 GB | ~3.05 | +4.4% | +8 to 15% *from scratch at 2.4M samples* | DFlare Table 1 (+15% τ Qwen3-4B T = 0) | needs ~100× our training budget |

Why not bigger. With the verify at 12 ms the drafter is ~15% of a round, and depth or width costs bytes about in step
with what it buys. DFlash's own ablation picks 5 layers over 8 for speed, and DFlash-2's conv has already absorbed most
of what extra depth gives. Block 32 needs new kernel instantiations plus from-scratch rows 16–31 for a gain on tools and
json, which are already the fastest categories. Every candidate that pays per round loses at B = 1 unless its acceptance
gain beats ~4–7%, and the evidence for depth does not.

### 1.1 Expected gain for r3 (basis)
- **Retraining on Glimmer + edit outputs with a selector-conditioned objective: +2 to 5%.** SpecOPD
  ([arXiv 2611.02846](https://arxiv.org/abs/2611.02846) [v], Table 2 / App. A.6) on a well-trained DFlash V2 (= DFlash-2)
  on its own target: on-policy training that "differentiates selector-conditioned probabilities" gave +2.7% (T = 0) /
  +3.5% (T = 1). Off-policy training on fixed target answers with *unary* CE / E2E-TV lost 3–11% (4.62 → 4.10–4.49 AL)
  "despite decreasing training loss". For a parallel drafter, the drafter-sampled branches only change the supervision
  where a draft is accepted, so under greedy acceptance the reference path is the accepted path. What our recipe keeps
  from SpecOPD is the selector-conditioned path loss (`sel`), not the branches. Same target and precision as Meta's
  training, so the +5–16% different-precision case does not apply. The edit costs nothing measurable on harmless text
  (FINETUNE_PLAN §0 [m]).
- **ctx_kv: 0 to 2%.** DFlare Table 2 [v]: removing its separate context K / V projections takes average τ from 4.52 to
  4.48 (−0.9%).
- **Path-listwise selector loss + KL: +1 to 3% [e].** spec r7 [m]: 65% of code rounds end with the true token inside the
  top-16 but outside the tree. The top-16 bound is 5.70 tokens kept vs 4.09 live (+39%). The tree ranks nodes by the
  lattice's path probability, which `sel` trains directly on the true path. Inco (DFlash 2 post [v]): adding the path
  selector to DFlash gave +8% (T = 0) / +12% (T = 1); we already have a selector and would only retune it. There is no
  direct literature number for this term.
- **Total +4 to 10% tokens per round, central +6%.** The round cost does not change (§7), so tok/s moves by the same
  fraction: B = 1 code 282 → ~300 (293–310), prose 199 → ~211, tools 462 → ~490, reasoning 495 → ~525 (central, from
  window spec6b / drafter numbers [m]). The new drafter needs its own CAL_W refit (§5), as calibration is drafter-specific.

## 2. Data

**Prompts (public only; licenses [v] from each Hugging Face dataset card via the HF API, 2026-12-23):**

| cat | dataset | license | rows → prompts | row format → prompt |
|---|---|---|---|---|
| code | ise-uiuc/Magicoder-OSS-Instruct-75K | MIT | 4,000 | `problem` |
| code | theblackcat102/evol-codealpaca-v1 | Apache-2.0 | 2,500 | `instruction` |
| code | sahil2801/CodeAlpaca-20k | CC BY 4.0 | 500 | `instruction` + `input` |
| agent | SWE-Gym/OpenHands-SFT-Trajectories (train.success.oss) | MIT | 491 × 3 cuts | `messages`, cut before a random assistant turn |
| agent | SWE-bench/SWE-smith-trajectories (split `tool`) | MIT | 1,500 × 1 | `messages` (JSON text) |
| agent | nebius/SWE-agent-trajectories | CC BY 4.0 | 1,500 × 1 | `trajectory` (role / text) |
| tools | glaiveai/glaive-function-calling-v2 | Apache-2.0 | 1,200 | `system` + `chat` |
| tools | NousResearch/hermes-function-calling-v1 (func_calling, json_mode_agentic) | Apache-2.0 | 800 | `conversations` |
| prose | HuggingFaceH4/ultrachat_200k (train_sft) | MIT | 3,000 | `messages` |
| reasoning | openai/gsm8k (main) | MIT | 2,000 | `question` (effort high) |

That is ~17k prompts, with agent prompts capped at 16k tokens. Tool / function outputs become user text: the target
writes its own continuation, so only the context style matters. Reasoning effort is xhigh (the API default) for half,
low / high for a quarter each, and high for gsm8k. 5% of *rows* are held out (all cuts of a held-out trajectory
together). Nemotron-Post-Training-v2 (DFlash's source) is gated, so it is skipped. CC BY 4.0 sets need attribution, which
this table gives. No prod traffic and no user data are used.

**Answers:** musegine itself (`gen_data.py gen`: the engine with the edit, spec on, B = 8, raw mode, so the reasoning
message, tool calls and answer are all kept), with max tokens by category (code 1024, agent 768, tools 512, prose 1024,
reasoning 1536). Half are greedy and half use Meta's defaults (T = 1, top-p 0.95, top-k 64), seeded per prompt. That
gives **~10M answer tokens** [e]: code 4.6M, agent 1.8M, tools 0.6M, prose 2.1M, reasoning 2.2M. Stored as token ids
only (~40 MB).

**Tap records** (`gen_data.py tap`, recomputed every epoch through the engine's own prefill, never stored for the whole
set):
- `c`: the drafter's context rows, bf16 = prenorm(fc(bf16 taps)) × hidden_norm, positions max(0, P − 2047) .. L − 1.
  fc is frozen, so c is all the trainer needs. That is 13.3 KB per row instead of 66.6 KB of raw taps.
- `tk_ids` / `tk_lp`: the target's top-32 log-probs (full-vocab softmax of the softcapped logits) at every answer
  position (192 B per row).
- A sequence stores min(P, 2047) + answer rows: ~25M rows ≈ **330 GB per epoch**, so tap records live in a **75 GB ring**
  (~4.4 fills per epoch). gen_data deletes the shards listed in the trainer's `consumed.json` before writing more. Disk:
  116 GB free [m]; peak ≈ ring 75 + checkpoint 7.5 (+7.5 while saving) + held-out ~6 + exports 1.9 each.
- Prefill per epoch: ~42M tokens (agent prompts dominate: ~27M) at ~9k tok/s [e: chunk prefill 10.6k tok/s at short
  context, window r12] ≈ **1.3 h per epoch**.

## 3. Training recipe (train/train_drafter.py)

- **Init = the shipped drafter, exactly.** NVFP4 linears train as fp32 masters through a fake quantizer with the
  checkpoint's per-block e4m3 scales *frozen*: fq(W) = (e2m1(W / (sc ws2)) sc) ws2, with a straight-through gradient,
  cached once per optimizer step. At init fq(W) = W bit for bit. Export writes e2m1 codes of the trained W with the same
  sc / ws2, so the served weights are exactly the last training forward's. There is no post-hoc requantization, which
  was FINETUNE_PLAN §4's worry. BF16 tensors train through a bf16 round. ctx_k / ctx_v start as copies of k / v.
- **Trained:** q / k / v / o, ctx_k / ctx_v, conv kernel projections + bases, all norms, the selector (projection +
  both codebooks): ~625M params. **Frozen:** MLPs (bf16 copies, exact), fc + hidden_norm (c is precomputed), the
  target's embed / lm_head.
- **Loss** per anchor block row j = 1..15, weight exp(−(j − 1) / γ), γ = 7 (DFlash eq. 4; DFlare's γ schedule is an
  option via `--gamma-end`):
  - `ce`: cross-entropy of the raw head logits vs the target's argmax (greedy acceptance).
  - `kl`: forward KL from the target's top-32 distribution, renormalized (T = 1 acceptance), weight 0.5.
  - `sel`: softmax over row j's lattice scores S_j(y_(j−1), c), c ∈ top-16 ∪ {y_j}, with the true previous token as
    predecessor. This is the selector-conditioned path likelihood, the same score the walk and the best-first tree rank
    by. Weight 1.0.
- **Optimizer:** AdamW β (0.9, 0.95), wd 0, lr 2e-5 (codebooks ×3), 300 warmup steps, cosine to 10% over 20k steps,
  clip 1.0.
- **Batches:** 512 anchors per step (micro-batches of 64 anchors from one sequence; anchors drawn with p = 0.5 per
  sequence per epoch from a generator seeded by (shard, sequence)). Two epochs ≈ 10M anchor presentations ≈ 20k steps.
- **Precision:** bf16 GEMMs / attention (SDPA, GQA, explicit block + window mask), fp32 residuals and masters,
  activation checkpointing per layer and around head + loss.
- **Memory** [e]: masters + grads + AdamW for 625M params 10 GB, frozen MLP bf16 4 GB, lm_head bf16 2.7 GB, embed 0.8 GB,
  activations + head logits (960 × 202k fp32) ~4–6 GB, foreach-AdamW temporaries ~2.5 GB: **~23–25 GB of 32**. No target
  is co-resident, because tapping is a separate process. If it OOMs, use `--micro 32`.
- **Throughput** [e]: ~400 GFLOP per anchor (forward 127: backbone 78, ctx K / V 4.6, attention 4.2, head 40; backward
  ~147; recompute ~127) at ~95 TFLOPS effective (~37% of the 254 TF peak [m]) ≈ 4.2 ms → **~0.85M anchors per GPU-hour**.
  W2 measures it (`anchors_s` in train_log.jsonl).
- **Resumable:** `ckpt.pt` (params, AdamW, step, data cursor; ~7.5 GB, atomic) every 20 min and before exit; SIGTERM
  saves too. A resume replays the identical stream (tests/test_train_drafter.py `resume_is_exact`). Exit 3 means the ring
  is dry and the window taps more.

## 4. GPU-hours and windows (each ≤ 6 h, prod down, each with its own user OK)

| step | where | GPU-h [e] | work |
|---|---|---|---|
| fetch + prompts | CPU, network | 0 | `gen_data.py fetch` × 11, `prompts` (~1 h wall) |
| **W1** `gen 6` | GPU | 6 | ~10M answer tokens at ~600 tok/s (B = 8 spec [m] 584–621) + prompt prefill ~0.7 h |
| **W2** `train 6` | GPU | 6 | held-out records (400 seqs, ~0.1 h); ring cycles of tap (~0.3 h) + train (~1.2 h); export + 200-record held-out replay. **Decision point** |
| **W3** `train 6` | GPU | 6 | ~3.5M anchors |
| **W4** `train 6` | GPU | 6 | rest of epoch 2 (~10M anchors total: 11.8 h train + 2.6 h tap + ~1.8 h reloads / exports / evals over W2–W4) |
| CAL_W refit | CPU | 0 | `MG_SPEC_DIR=<eval dir>/new spec_eval.py adapt` → `<export>/cal_w.txt` |
| **W5** `eval 1.5 <export>` | GPU | 1.5 | full held-out replay + window B spec, base / new / new / base |
| **total** | | **~25.5** | if W2 measures < 0.85M anchors/h, add one train window per ~3.5M anchors missing |

Commands (one per window, through window.sh; MAX_MINUTES = 60 × hours + 10):
```
../qwengine/deploy/window.sh 370 ./window_drafter_train.sh gen 6
../qwengine/deploy/window.sh 370 ./window_drafter_train.sh train 6      # W2, W3, W4 (same command; it resumes)
../qwengine/deploy/window.sh 100 ./window_drafter_train.sh eval 1.5 ~/llm/drafter_train/export_<MMDD_HHMM>
```

## 5. Gates (ship only if tok/s improves)

1. **Per training window (automatic):** export, then `eval_accept.py --max-seqs 200` new vs base: live-round replay
   (spec_eval.live_sim, the r5 / r8 policy) tokens per round and B = 1 tok/s per category, plus teacher-forced recall@1
   / @16 per row.
   - After W2: continue if code or agent tokens per round ≥ base +1%; else halve lr (`MG_TRAIN_ARGS="--lr 1e-5"`) for
     W3. Stop if W3 is still ≤ base.
   - The best window's export is the candidate. Exports are per window; rolling back means retraining from an older
     export as `MG_DRAFTER`.
2. **Offline gate (W5 / CPU):** the full held-out set (400 sequences), after the CAL_W refit. Required: code and agent
   ≥ +3%, no category < −1%. `--impl ref` (dflash2.Drafter, exact fp32, CPU) on ~20 sequences confirms the GPU numbers.
3. **Window B spec (W5):** spec on == off in every category (correctness: equality acceptance makes any drafter exact).
   B = 1 tok/s interleaved base / new / new / base: code ≥ +2% and no category loses > 1% (FINETUNE_PLAN §5's rule).
4. Then the usual release gate (max image + json_schema + queued long prompt) and the user's go. Deploy means
   `MG_DRAFTER=<export>` + `MG_CAL_W` (or spec.CAL_W updated at cutover); verify_cost.json is unchanged (same round).

## 6. Risks

- **Regression from off-policy training** (SpecOPD's unary baselines fell 3–11%). Mitigations: selector-conditioned
  loss, low lr, per-window held-out replay, per-window exports. If it happens, the next step is SpecOPD's branch
  scoring. The engine's verify already scores the drafter's tree rows each round, so `gen` could record (anchor, tree
  nodes, target top-k per node) for an on-policy term (not built; +2.7–3.5% in SpecOPD).
- **The gain may be small** (central +6% ≈ +18 tok/s code). That is the honest range for a well-trained drafter. The
  big-ticket alternatives (§1) lose at B = 1.
- **Throughput estimate** (0.85M anchors/h) is unmeasured. The budget scales with it; W2 tells.
- **Frozen block scales** cap each weight at 6 · sc · ws2 of its block (a weight that wants more saturates). This is
  harmless at fine-tuning step sizes. If W2 shows saturation hurting, refresh scales at export (exactness then needs a
  matching fake-quant).
- **Long agent contexts:** prompts are capped at 16k; taps at 60k–1M contexts are untrained. The drafter's 2,047-row
  window is the same, but the target's taps drift with context. The held-out set does not cover it; window B's 128k
  spec step does.
- **Disk** is tight (116 GB free). Lower `MG_TAP_GB` if needed. **VRAM** for training ~23–25 GB [e]: `--micro 32`.
- **Licenses / privacy:** permissive public data only; the repo gets code and this plan. Data, checkpoints and exports
  live in ~/llm/drafter_train. Exports carry Meta's drafter LICENSE / USAGE_POLICY.

## 7. Engine changes (CPU-built, exact)

- **Context K / V projections (`ctx_kv`):** checkpoint tensors `layers.i.self_attn.ctx_k_proj` / `ctx_v_proj` (NVFP4)
  and `ctx_k_norm` (bf16); config `dflash_config.ctx_kv: true`. Read by
  - `dflash2.Drafter` (fp32 reference): context K / V in `hidden()`.
  - `dflash2.RingDrafter` (kref): `extend_rows`.
  - `model.Cuda`: `load_drafter` repacks ctx_k | ctx_v as the extend's `kv` GEMM, and `_extend_run` uses `ckn`.
  The round's q|k|v (block rows) is untouched.
- **New CUDA kernel instantiations: none.** The extend's k|v GEMM keeps its shape (2,048 × 6,656, 'dkv' configs) and
  only reads its own tiles instead of views of q|k|v's. head_norm_rope gets a different norm pointer. +38 MB VRAM.
- **Exactness:**
  - `tests/test_train_drafter.py::test_engine_drafters_on_ctx_export`: emulated CudaDrafter == RingDrafter on a ctx_kv
    export (drafts, tokens, every logits row; greedy + seeded, batched), and its drafts differ from the base drafter's.
  - `test_trained_export_equals_dflash2`: the trainer's forward == dflash2.Drafter on the export.
  - `test_init_forward_equals_dflash2`: init == the reference.
  - `test_export_at_init_is_the_base`: export at init == the base checkpoint byte for byte.
  - Existing `drafter_r2_equals_old` / `emu_drafter_equals_cpu` / test_phase2_dflash pass unchanged.
  - Window B's spec on == off is the GPU check.
- **If a later round changes the shape** (not planned):
  - Depth: no new instantiations (same per-layer shapes). kvpool.DL / FORMAT, the drafter rings (+40% at 7L) and graph
    capture change.
  - Block 32: `drafter_walk_kernel` (NR = 15), the attention block mode (`AttnArgs.block`, 17-row groups),
    `drafter_qkv_post_kernel` / `head_norm_rope` row groups, `drafter_conv(2)_kernel` (block-of-16 predecessor),
    topk_part / topk_merge row counts, the round's bucket sizes and spec.tree depth (16) all change.
- **Also:**
  - spec.py `MG_CAL_W` (a drafter's own CAL_W, comma-separated).
  - spec_eval.py `live_sim` (r8's live-round replay, factored out of `live_cmd`, output identical [m]).
  - `adapt` skips categories it has no rows for.

## 8. Code

- `train/gen_data.py`: fetch (HF datasets-server JSON rows, resumable) / prompts / gen / tap / heldout / estimate.
- `train/train_drafter.py`: TrainDrafter + loss + loop + export.
- `train/eval_accept.py`: lattice at every held-out anchor, then live_sim replay and recall; writes spec_eval-format
  gen.pt + lattice.pt for `adapt`.
- `window_drafter_train.sh`: gen / train / eval chunks.
- Tests: `tests/test_train_drafter.py` (9 tests, CPU, tiny checkpoints, ~2 min). The window script was dry-run on the
  CPU with the tiny checkpoints (gen and train modes end to end).
