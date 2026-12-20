# musegine: target architecture and roadmap

musegine is an inference engine for one model, Meta's Muse Glimmer 1.5 30B, on one GPU: an RTX 5090 (SM120, 32 GB,
~1.79 TB/s), with a 6-core host, 30 GB RAM and an NVMe SSD. It replaces qwengine (our Qwen4-35B-A3B engine) as the
model behind the gateway. This file is the plan every change should fit into. Read it before writing code, and update
it when a decision changes.

**How facts are marked.** **[v]** = verified from the files (config.json, hf_quant_config.json,
qat_quantization_spec.json, processor_config.json, chat_template.jinja, tokenizer_config.json, safetensors headers) or
from reference code; the source is named. **[card]** = only read on the model card or Meta's guide. **[m]** = measured
(qwengine's BENCHMARKS.md unless named). **[e]** = estimated, arithmetic shown. **[?]** = open, resolved in the named
phase. GB = 10^9 bytes, GiB = 2^30 bytes. Reference code used for the math: transformers `models/muse_glimmer` at
35e0f8a (Glimmer 1.0 semantics), plus the 1.5 deltas (row-major `ij` position encoding, video pooling) from the
llama.cpp PR #35153 diff; vLLM PR #75696 / SGLang PR #59492 are the other 1.5 references.

## 1. End state, and what we are not doing
**Done means** musegine serves Muse Glimmer 1.5 30B with OpenUncensored's edit behind the gateway, has passed the
cutover gate (§13), and the user has said go. It must have:
- Text, image and **video** input: images up to the model's 4,096 visual tokens, videos up to 600 sampled frames.
- A 1,048,576-token context on the single 5090. Smaller requests share the same memory pool.
- An SSD prefix cache, so a repeated long agent turn restores its history and prefills only the new tokens.
- Concurrent requests with VIP priority (queue jump only; running work is never paused for a VIP).
- Both API families with every parameter accounted for (§11): OpenAI chat/completions, completions, Responses, and
  Anthropic `/v1/messages` + `count_tokens`, all streaming, plus today's extras (`priority`, `reasoning_effort`, ...).
- Speed is a design driver. The order: long-agent-turn latency (restore + suffix prefill + long-context decode) first,
  then single-stream decode, then aggregate throughput, then cold prefill.

**Non-goals:** other models; multi-GPU; audio; LoRA/training; server-side state (stored responses, conversations,
background jobs, files API); hosted tools (web search, code execution, file search); a host-RAM KV tier (the OS page
cache over the SSD files plays that role); baking the edit into the weights (§3.4).

## 2. The model in plain terms
| fact | value | mark |
|---|---|---|
| parameters | text 27.85B (52 layers 25.17B + embed 1.34B + lm_head 1.34B), vision tower 1.85B, adapter + projection 0.07B (0.14 GB in BF16) = **29.78B** (card: 29.6B) (fixed in phase 0 level 0: tests/test_level0_checkpoint.py) | [v: headers] |
| layers | 52, hidden 6656, `[sliding, sliding, sliding, full]` × 13; full ("global") layers 3, 7, ..., 51 | [v: config `layer_types`] |
| attention | 32 Q / 2 KV heads, head_dim 128; q/k get a **weightless** RMSNorm (eps 1e-5), then q × `qk_scale_factor` 3.87, on top of 1/√128 | [v: config, modeling] |
| gate | `attn_out *= sigmoid(gate_proj(x))`, elementwise over 4,096 (32 × 128), input = the same normed x as q/k/v, applied before o_proj | [v: modeling] |
| positions | 1-D positions for every token (text, image and video pads alike). RoPE θ 500k, NEOX half-split, on the 39 sliding layers only; global layers are NoPE (`layer_rope_theta` 0) | [v: config, modeling; NEOX: vLLM docs] |
| sliding window | 2048: key t visible to query p iff p − t < 2048 | [v: config; mask rule == transformers' sliding mask at T = 3000, phase 0 L1] |
| norms | sandwich: input / pre-FFN RMSNorm eps 1e-5, post-attention / post-FFN eps **1e-8**, all gain `1 + w`; final norm is **plain** gain `w`; token embeddings get a weightless RMSNorm after lookup (no √d scale) | [v: modeling] |
| MLP | SwiGLU, 6656 → 19,968 → 6656 | [v: headers] |
| logits | `20 · tanh(lm_head(h) · 0.19612 / 20)` (`output_multiplier` = 1/√26, softcap 20), untied lm_head | [v: config, modeling] |
| vocab | 202,048 = 200,000 BPE + 2,048 specials; BOS 200000, EOS 200001 and `<\|eot\|>` 200008; `<\|eom\|>` 200007 is **not** an EOS (a turn has several messages) | [v: tokenizer_config, generation_config] |
| vision | 50-layer ViT, width 1536, 16 heads (head_dim 96), MLP 8960 GELU, patch 14, temporal patch 2 (a still image is duplicated into both temporal slots), 32×32 learned pos-emb bilinearly resampled + axial 2-D RoPE θ 1e4; window attention over 32×32-patch windows in 37 layers, full attention per frame-pair in 13 (3, 7, ..., 47, 49); 2×2 pixel shuffle → 6144 → GELU MLP 4096 → 4096 → projection to 6656 → weightless RMSNorm | [v: config, headers, modeling] |
| image tokens | resize so (h/28)·(w/28) ≤ 4,096, Lanczos; `<\|image_start\|>` + n × `<\|patch\|>` + `<\|image_end\|>`. Max image ≈ 1792×1792 px = 16,384 ViT patches = 4,096 LM tokens | [v: processor_config, processing code] |
| context | `max_position_embeddings` 1,048,576 | [v: config] |
| reasoning | effort low/medium/high/xhigh = a system line "Reasoning strength: 8/32/256/512." at the start of the prompt; default xhigh; no "off" | [v: chat_template] |
| sampling | T 1.0, top_p 0.95, top_k 64 | [v: generation_config] |

**Chat format** [v: chat_template.jinja]. `<|start|>ROLE<|message|>...<|eot|>`. The system message is built by the
template: identity line, "Knowledge cutoff: 2026-02-28.", "Current date: YYYY-MM-DD." only when a date is available
(lines 5 and 196–198: the `current_date` kwarg, else `strftime_now` if the renderer defines one; HF's renderer does,
ours does not, decision 14.3), the caller's system text,
tool definitions, the json_schema line (if `response_format` is json_schema), the reasoning-strength line, and the list
of valid recipients. An assistant turn is a sequence of messages `<|start|>assistant to=R<|message|>BODY<|eom|>`, where
R is `self` (private reasoning), `commentary` (visible interim text), a tool name (body =
`<atem:function_calls><atem:invoke name="N"><atem:parameter name="K">V</atem:parameter>...</atem:invoke></atem:function_calls>`;
strings raw, other values JSON), or `user` (final answer, ends with `<|eot|>`). One tool call per message; parallel
calls are consecutive messages; the last message of the turn ends with `<|eot|>`. Tool results come back as
`<|start|>tool NAME<|message|><tool_output name="NAME">\n...\n</tool_output><|eot|>`. User text is escaped
(`<|` → `< |`), so special tokens never come from user data. Namespaces and deferred (`defer_loading`) tools are
native to the template. Media parts: `image`/`input_image`/`image_url` → `<|patch|>`, `video`/`input_video`/`video_url`
→ `<|video|>`, expanded by the processor.

**Video** [v: processor_config, HF processor, llama.cpp PR #35153]. Sample at 2 fps, at most 600 frames (longer clips
are sampled uniformly to 600), rounded down to an even count (indices = float64 linspace truncated, as all three 1.5
references; transformers' 1.0 code uses float32 and picks a neighbouring frame now and then [v: phase 0 L0]). Frames are grouped in temporal pairs. 1.5 adds
`video_compression_ratio` 4 = a 2×2 average pool of the ViT output before the pixel shuffle, so each frame pair is
resized to fit ≤ 256 cells of 56×56 px (e.g. 896×896 → 64×64 = 4,096 ViT patches → pool 32×32 → shuffle 16×16).
- **Tokens: at most 256 per frame pair = 128 per sampled frame** (= the pair's cell count; 16:9 at ≥ 720p gives
  12 × 21 = 252, and small videos are not upscaled: 640×360 gives 66) [fixed in phase 0 L0], plus a text stamp per pair ("Time: 12.5s", ~6 tokens) and a
  `<|vid_frame_separator|>` between pairs, inside `<|vid_start|>...<|vid_end|>`. A 5-minute clip at the cap = 300
  pairs = 76,800 video tokens + ~2.1k stamp/separator tokens ≈ **79k tokens** (measured: 79,201 square, 78,001 for 16:9 1080p). A 30 s clip ≈ 7.9k tokens.
- The ViT sees 4,096 patches per pair, with full attention inside each pair only (`get_vision_cu_seqlens`,
  `merge_temporal=False`) [v]. The pooling step is not in transformers 35e0f8a (it is 1.0 code); its exact form
  (contiguous 2×2 pool of the raster grid) is from llama.cpp's port, and vLLM PR #75696 and SGLang PR #59492 do the same (fp32 mean, cast back)
  [v: phase 0 L0, tests/test_level0_media.py].

**NVFP4 checkpoint** (17.40 GB, [v: headers + qat_quantization_spec.json]):
- Every text weight is NVFP4: e2m1 codes (2 per byte, low nibble first), one e4m3 scale per 16, one fp32
  `weight_scale_2` per tensor, **shared across the fused [q, k, v, gate] and [gate, up] groups**, so those fuse into one
  GEMM each. A code × e4m3 product has ≤ 6 significant bits, so dequantizing to bf16 is exact (qwengine, kernels/moe.py).
- MLP gate/up/down are **W4A4**: activations are NVFP4 too. Training used dynamic per-token global scales
  (2688 / row amax); the serving package ships static `input_scale` scalars. §10 level 2 picks one: **dynamic** (phase 0
  L2 fix, text positions: mean KL vs BF16 0.295 dynamic vs 0.305 static on the 7 short prompts; data/level2.json).
- Attention q/k/v/gate/o, `embed_tokens` and `lm_head` are **W4A16** (NVFP4 weights, bf16 activations).
- Vision: q/k/v/proj and fc2 are MXFP8 (e4m3 + e8m0 scale per 32, no input scales); fc1 is W4A16 NVFP4; patch
  embedding, adapter and projection are BF16.
- KV cache: the trained recipe ("NVFP4-unit-global-KV") stores the 13 global layers' K (after qk-norm) and V (after
  v_proj) as NVFP4, block 16 along head_dim, **global scale fixed at 1.0**; the 39 sliding layers stay BF16. The package
  says `kv_cache_quant_algo: null`, so stock engines default to BF16 everywhere.

**Card facts that are wrong or misleading against the files:**
1. "Attention projections and lm_head stay BF16": only their *activations* are bf16. Their weights, and the embedding
   table's, are NVFP4 (W4A16).
2. "~17 GB read per decode step": a text decode step reads **14.91 GB** (52 layers 14.16 GB + lm_head 0.76 GB). 17.4 GB
   is the whole checkpoint including vision (1.73 GB with the BF16 patch embedder; fixed in phase 0 level 0) and the embedding table (0.76 GB, one row per token).
3. "256 tokens per frame": it is 256 per frame *pair* (128 per sampled frame), after a 2×2 pool.
4. "KV cache NVFP4 on global layers": that is the trained recipe, but the package doesn't enable it.
5. 29.6B parameters: the headers add up to 29.78B (fixed in phase 0 level 0: tests/test_level0_checkpoint.py).
6. The edit: the brief says it is applied "after the sandwich post-norm gain". The file's `V` vectors are
   `±(1+w)⊙r / |(1+w)⊙r|` (cosine −1.0000 with `gain⊙r` on layers 0, 28 and 51, both kinds) and are applied to the raw
   writer output **before** the post-norm, which is exactly the BF16 model's `W' = (I − s v vᵀ) W` (§3.4) [v: phase 0
   L3a: OpenUncensored's o_proj/down_proj of layers 0, 28, 51 == bf16-RTNE((I − s v vᵀ) W_meta) bit for bit]. The file
   also carries `layers.N.B` = `r` itself (s = 1); used as an output projection that would be a different model, so it
   is never loaded.
7. transformers' `MuseGlimmerTextConfig` defaults to 131,072 positions (Glimmer 1.0); the 1.5 config says 1,048,576.

**DFlash-2 drafter** (1.87 GB, [v: config, headers]): 5 layers at full width (hidden 6656, 32 Q / 8 KV heads, MLP
19,968), NVFP4 W4A16 except the conv and selector parts, sliding window 2048, block 16 (anchor + 15 drafts), mask token
201818, taps from target layers 1, 13, 25, 37, 49 (fc 5 × 6656 → 6656), candidate selector rank 256 over the target
lm_head's top-16 per row, `is_causal: false` inside the block. It shares the target's embedding (raw rows, **without**
the embedding norm) and lm_head. ~2.77B parameters. (Phase 2: `model.forward(taps=True)` returns the residual stream after target layers
1, 13, 25, 37, 49, i.e. HF `hidden_states[L + 1]`, fp32.)

**Uncensored edit** (6.8 MB, [v: file]): per layer i ∈ 0..51 and kind ∈ {attn, mlp}: `V.layers.i.kind.V` (6656, fp32,
unit norm), `s` = 1.0 everywhere, plus `direction` r (from layer 28) and the gains it used (`gain.i.kind` ≈ 1 + w of
the post-norm; phase 0 L3a: within 0.021 of 1 + w of Meta's BF16 release, within 0.043 of the NVFP4 package's norms on
layers 0/28/51 [m]).

## 3. Decisions that shape everything else
1. **Language and runtime: Python host; every GPU kernel in CUDA C++; no Triton** (user decision 14.1).
   - *Host cost per step.* qwengine's Python host costs ~0.15 ms per decode step engine-direct and ~0.3 ms over HTTP
     [m], and ~29 µs per spec round for the gate [m]. A Glimmer step is ~9–10 ms [e §9], so the host is ≤ 3% of a step
     before launch-ahead (step n+1's graph is launched before token n is read), and less when batched. A C++ or Rust
     host would buy at most ~3 tok/s at B=1, so the host stays Python (API layer, scheduler, engine loop, grammar,
     tokenizer, reference and oracles). *Revisit when* window A's profile shows host gaps > 3% of a step at any batch
     size: then only the step-prep loop moves to C++.
   - *Kernels: CUDA C++ only.* Decode is memory-bound on 15 GB of NVFP4 weights and prefill is compute-bound on the
     W4A4 MLP; the fast paths need SM120's block-scaled MMA (`mma.sync ... kind::mxf4nvf4.block_scale`, `sm_120a`),
     explicit smem/TMA pipelining and fused epilogues, which CUDA C++ (raw PTX where needed, CUTLASS/CuTe elsewhere)
     gives directly. Attention, norms, sampling and glue are CUDA C++ too, so every kernel can fuse with its neighbors
     and use PDL the same way. Build time doesn't matter; parity does (§10).
   - *Build.* CUTLASS/CuTe is a header-only git submodule pinned to one CUTLASS 4.x release tag (the newest at phase 2
     with the SM120 block-scaled NVFP4 GEMMs; tag recorded in NOTICE). nvcc from the CUDA 13.2 toolkit (matching the
     torch cu132 wheels), flags `-gencode arch=compute_120a,code=sm_120a -O3 -std=c++20 --expt-relaxed-constexpr
     -lineinfo -Xptxas=-v,-warn-spills,-warn-lmem-usage`, and **no** `--use_fast_math` (each kernel picks its
     exp/tanh/rsqrt explicitly, and the torch reference emulates the same choice). One ahead-of-time torch extension
     (`torch.utils.cpp_extension.CUDAExtension`, built in the Docker image and on the dev box), ops registered with
     `TORCH_LIBRARY(musegine, ...)`. Not ctypes: torch ops get the current stream, the caching allocator and graph
     capture for free. Every variant (tile config, batch bucket, verify width) is a template instantiation compiled
     ahead of time, so nothing JITs while serving (lesson 10 reduces to warming graph captures). The build fails on any
     register spill, local-memory use or > 101,376 B of shared memory per block.
   - *CUDA graphs.* Ops launch on `at::cuda::getCurrentCUDAStream()`, never allocate (Python preallocates every
     output and workspace), and read per-step scalars (positions, lengths, page counts, sampling params) from device
     buffers, so one captured graph per decode bucket (B ∈ {1,2,3,4,6,8} × verify width {1, 16, 32}) replays for
     every step. Mixed prefill steps run eager (≥ 50 ms each). (Phase 4, as built: `engine.DecodeBuf` holds the
     per-step values, rows [:B] = bucket B: ints (pos0, rows, ring slot, output step, seed, top_k, ids[32]), floats
     (temperature, top_p, min_p), page tables [slots, pool pages], logits [slots × 32, V]; host staging (pinned,
     written through numpy views) + one copy_ to the device buffer per step. Sliding and drafter rings are rows of
     per-slot buffers allocated at startup. The torch path reads decode rows from these buffers; a CPU test checks
     that a step's preparation allocates no torch storage and that no address moves (tests/test_phase4_graph.py).
     Rows past 32 per request (a long injected tool-search output) or a request without a slot run eager. The kref
     forward itself still allocates its intermediates: on the GPU those live in the graph's pool.)
   - *PDL.* Kernels launch through `cudaLaunchKernelEx` with `cudaLaunchAttributeProgrammaticStreamSerialization`.
     Each kernel does its independent work first (a GEMV starts streaming its weight tiles), then calls
     `cudaGridDependencySynchronize()` before reading the previous kernel's output, and
     `cudaTriggerProgrammaticLaunchCompletion()` once the next kernel may start its own prologue. Stream capture keeps
     programmatic edges in the graph (CUDA ≥ 12.3; qwengine ran PDL inside torch graphs [m]); window A confirms it for
     these ops.
   - *Cost.* None of the kernels run on CPU. How checks move to the GPU, and how few windows that takes, is §10.4 and
     §13.
2. **Checkpoint: Meta's NVFP4 package, unchanged**, executed the way it was trained: W4A4 MLP, W4A16 attention /
   embedding / lm_head, NVFP4 global KV with unit scale, BF16 sliding KV. No FP8 conversions and no requantization: the
   QAD grid is the model (Meta: re-rounding costs ~3% perplexity [card]).
3. **4-bit global KV is required, not a trade-off.** 1M tokens of global KV is 3.93 GB in NVFP4 vs 27.9 GB in BF16 and
   14.0 GB in FP8; only NVFP4 fits next to 19.3 GB of weights, and it is what the model was trained with.
4. **The edit runs at runtime, fused, never baked** (user decision). Per edited writer (o_proj, down_proj, all 52
   layers), with y = W x the raw writer output:
   `y' = y − s·v·(vᵀy)`, then the post-norm `z = y' · rsqrt(mean(y'²) + 1e-8) · (1 + w)`, then `h += z`.
   - This equals the BF16 edited model exactly (linearity: `(I − s v vᵀ) W x`). It removes r from the residual write:
     `rᵀz ∝ ((1+w)⊙r)ᵀ y' ∝ vᵀy' = (1 − s) vᵀy = 0`. The rms is taken **after** the projection.
   - v already contains the post-norm gain; never recompute it from the checkpoint's norm weights (they differ from the
     file's gains by up to 0.04).
   - Measured (phase 0 L3c, fp32, every post-norm output): BF16 path |rᵀz|/|z| ≤ 1.5e-7. NVFP4 path ≤ 1.5e-4, because the
     package's post-norm gains differ from the BF16 ones the edit was built on; there the removed direction is
     u ∝ v / (1 + w_nvfp4) (|uᵀz|/|z| ≤ 1.6e-7). Unedited, |rᵀz|/|z| reaches 0.13.
   - Fusion. vᵀy is a dot over the whole 6656-wide row, and at decode the writer GEMV is split over ~100+ CTAs by
     output rows, so no single CTA can finish y' in its epilogue. So the writer's epilogue writes y plus fixed-order
     per-tile partials of vᵀy and Σy² (deterministic, no atomics). The post-norm/residual step, which already reduces
     the row and is fused into the next GEMM's prologue at decode, sums the partials and applies `y − s c v` while
     normalizing. No extra kernel and no extra pass over y. Cost: one FMA per output element + a few dozen partials per row.
     Prefill: the same split, with per-(row, N-tile) partials. (Phase 2, tests/kref.py: only the vᵀy partials are
     stored, one per 128-column tile in a fixed lane order, and y is stored fp32; the norm-apply step reduces Σy'² from
     y' itself while it reads the row, which avoids the Σy² − c² cancellation.)
   - Behind a setting (`MG_EDIT=path`; off = stock Glimmer). The edit file's hash joins the cache key.
5. **One global-KV pool, paged; a private ring per running sequence for the sliding layers.** Pool pages are 256 tokens
   and cover all 13 global layers (958,464 B per page). Each running sequence also owns a BF16 ring of R = 2,112
   positions for the 39 sliding layers and a drafter ring. Because R ≥ 2,048 + 64 verify rows, rejected drafts never
   clobber a key that a later query needs. No recurrent state: everything is addressed by position, so rejected
   speculative tokens are simply overwritten.
6. **Exact prefix restore** = global pages [0, S) + a sliding-window snapshot at S, then prefill from S. Never
   approximate (§5).
7. **One process, one GPU, mixed steps.** A step is one forward over [prefill-chunk rows | decode/verify rows]. Decode
   rows ride along in the prefill chunk's GEMMs, so a long prefill doesn't stop other streams, and there is no extra
   15 GB weight pass per interleaved decode step. Pure-decode steps are CUDA graphs. Shapes are hardcoded for this model.
8. **Reference first.** `ref.py` (fp32 torch on dequantized weights, one layer at a time) is the oracle for every kernel
   and stays in the tree.
9. **Speculative decoding: DFlash-2 + prompt-copy hybrid**, exact acceptance, on by default (§8).

## 4. Memory budget
**VRAM** (31.8 GiB usable [e]; qwengine runs with ≥ 2 GiB free [m]):

| item | arithmetic | 1 × 1M | 8 × 256k (or 4 × 512k) |
|---|---|---|---|
| text layers (NVFP4) | headers: 14.157 GB | 13.18 GiB | 13.18 |
| embed_tokens + lm_head (NVFP4) | 2 × 0.756 GB | 1.41 | 1.41 |
| vision tower + adapter/projection | 1.592 + 0.138 GB (fixed, phase 0 L0) | 1.61 | 1.61 |
| DFlash-2 drafter | 1.870 GB | 1.74 | 1.74 |
| global KV pool, 2M tokens | 13 layers × 2 heads × 128 × (K+V) × 0.5625 B = 3,744 B/token | 7.31 (1M used) | 7.31 (all used) |
| per running seq: sliding ring + drafter ring | (39 × 1,024 B + 20,480 B) × 2,112 = 127.6 MB | 0.12 | 0.95 |
| cuda drafter: tap buffer + extend K/V + round workspaces | 2,176 rows × (5 × 6,656 × 2 + 8 KB) + ~34 MB (4 slots) | 0.19 [e] | 0.2 |
| prefill workspace, 8k-row step | fp32 residual 218 MB + q/gate/attn-out 200 MB + SwiGLU bf16 327 MB (phase 2, #1) + scratch | 0.8 [e] | 0.8 |
| vision peak (max image / one video chunk) | 16,384 patches: MLP 294 MB + qkv 150 MB + per-layer dequant 74 MB + acts | 0.6 [e] | 0.6 |
| decode buffers + CUDA graphs | buckets B ∈ {1,2,3,4,6,8} × verify widths | 0.4 [e] | 0.5 |
| CUDA context, allocator slack | | 0.8 [e] | 0.8 |
| **total / headroom** | | **28.16 / 3.6** | **29.10 / 2.7** |

Headroom holds GPU-parked snapshots (118 MiB each, LRU, released under pressure) and the VRAM margin. Weights are
17.94 GiB, so the pool is sized at startup to what is left (default 2M tokens). One 1M request uses half of it;
others share the rest. Levers that need no design change: embedding table in pinned host RAM, gathered zero-copy
inside the graph (−0.70 GiB); vision weights moved to host between media requests (−1.6 GiB, ~70 ms PCIe per load);
a smaller pool.

**Vision peaks** [e]. A max image (16,384 patches) runs the ViT in one pass, ~0.6 GiB of activations, with flash
attention so there is no n² buffer. A long video never materializes whole: frames are decoded, resized and
patchified, and the ViT runs in chunks of 16 frame pairs (65,536 patches, ~0.5 GiB of activations). Each chunk's
4,096 LM embeddings (54.5 MB) feed the next LM prefill chunk directly. A 5-minute clip's embeddings would be 1.05 GB
if kept whole.

**Host RAM** (30 GB) [e]: server process ~3 GB (torch, CUDA, tokenizer, xgrammar); load staging ≤ 1 GB (tensors
streamed from mmap, then the checkpoint's pages are dropped from the page cache, qwengine's `drop_host_pages`);
disk-writer pinned buffers 0.5 GB; video/image decode ≤ 0.8 GB; OS + gateway + DB + others ~4 GB. Total ≈ 9 GB,
which leaves ~20 GB of page cache for recent prefix-cache files. There is no 20 GB n-gram table this time.

**Disk** (~170 GB free [m]): weights 19.3 GB [v]. Prefix cache cap 512 GB (decision 14.10), never writing below 30 GB free; it fits once qwengine's weights and cache are gone. The BF16
oracle is streamed one shard (~5 GB) at a time. qwengine's weights (47 GB) and cache are deleted at cutover (user OK
approved, decision 14.10).

## 5. Per-request state, prefix cache, snapshots, disk tier
**Running sequence**:
- a page-table row into the global pool (up to 4,096 pages at 1M);
- a sliding ring: 39 layers × 2,112 positions × (K, V) × 2 heads × 128 bf16, post-RoPE K;
- a drafter ring (5 layers × 2,112 × 8 heads × 128 × K/V bf16);
- the last logits row, the sampler / grammar / stop state (host);
- nothing recurrent.

Prefill writes a chunk's sliding K/V to a per-layer scratch (4 MB per 4k rows). Attention reads ring + scratch, and
the chunk's last 2,048 positions go into the ring.

**A restore needs** the global pages for [0, S) and the 39 sliding layers' K/V for [S − 2048, S): a **window
snapshot** at S. The receptive field of the sliding layers grows by 2,048 per layer (39 × 2,048 ≈ 80k tokens), so the
window can't be rebuilt from pages without recomputing from an earlier snapshot. The cost of a restore is therefore a
re-prefill from the deepest snapshot S ≤ the divergence point.

| payload | size | note |
|---|---|---|
| global KV per token | 3,744 B | 958,464 B per 256-token page; 1M tokens = 3.93 GB |
| window snapshot (sliding K/V at S) | 2,048 × 39 × 1,024 B = **81.8 MB** | all snapshots |
| + drafter window | 2,048 × 20,480 B = 41.9 MB | end-of-prompt / end-of-generation snapshots only |
| + last logits | 0.8 MB fp32 | park states only |
| 1M-token chat on disk, 16k snapshot spacing | 3.93 GB + 64 × 81.8 MB = 9.2 GB | vs qwengine 6.0 + ~4 GiB |

**Where snapshots go** (inkgine/qwengine `snap_next` rule, plus two additions):
1. **End of every prompt** ≥ `MG_SNAP_MIN` (2,048): parked on the GPU (124 MB), and published to the tree.
2. **End of generation** (new): the reply's full pages are published and a window snapshot is parked. The next agent
   turn re-renders the reply. If its tokens match (Anthropic clients return thinking blocks whose signature carries
   our exact reasoning; tool-call arguments re-render deterministically), the restore runs through the reply.
   Otherwise it falls back to snapshot 1. At 512k a 2k-token reply costs ~1.9 s to re-prefill [e §9], so this matters
   more here than it did for qwengine. The matched length is logged per request so the hit rate is measured, not
   assumed.
3. The newest message's start B, and every `MG_SNAP_EVERY` = 16,384 tokens inside long reads, counted from the
   deepest saved state (the 2026-11-28 rule; a skipped write still advances the schedule). Prefill chunks end on
   snapshot positions.
4. Anthropic `cache_control` breakpoints are extra snapshot positions (new): clients mark exactly the prefixes they
   expect to reuse.

The park states of one chat dominate each other (a newer one extends the older), so a dominated state is dropped, not
spilled. That keeps SSD writes to one 124 MB state per chat per eviction rather than per turn.

**Prefix tree and disk tier**: qwengine's `kvpool.py` design, with a new payload.
- Chain-hashed 256-token pages; key = H(weights id, edit id, FORMAT, token ids + media-bytes hashes).
- Files: header + crc32, .tmp then rename, 64-byte aligned. One writer thread that makes no CUDA calls; host bytes in
  flight capped.
- One LRU for pages and states under a size cap and a free-space floor. Only continued chats (an assistant/tool turn
  or tools, ≥ 2,048 tokens) and preempted prompts reach the SSD.
- New: pages are written in 16-page extents (15.3 MB, 4,096 tokens): fewer files and sequential reads on a DRAM-less
  SSD.
- Restore from the GPU park: refcount the pages + a 124 MB device copy (~0.1 ms). From disk: read pages + snapshot,
  ~2 GB for a 512k chat, at ~1 GB/s cold (840–1000 MB/s measured on this SSD in Nov) or page-cache speed warm. The
  GPU keeps serving other requests during the read.
- (phase 1, as built in kvpool.py) An extent is a run of ≤ 16 consecutive pages inside one 16-page group of depth
  (a chat's tail, or pages spilled after part of their group, give shorter runs), named by its last page's chain key;
  it carries the pages' token keys (8 B/token: a full extent is 15.37 MB on disk). SSD states never carry logits, so a
  prompt-end state restored from SSD makes the engine recompute position S − 1 (its sliding queries need only keys
  [S − 2048, S − 1], all in the window). cache_control hints below `MG_SNAP_MIN` are ignored. Reader threads, like the
  writer, make no CUDA calls and never free a host buffer (the main thread does).
- (phase 3, as built in engine.py) The drafter window is the drafter ring's per-layer K / V (bf16 [rows, 5, 2, 8,
  128]), filled from the target's taps of every row whose K/V stays, prompt rows included (~0.6% of a prefill's
  FLOPs [e]: fc + 5 × k|v per token). Parks (prompt end, preemption, end of generation) carry it when the ring holds
  all of [P − 2048, P); mid-prompt SSD snapshots don't (§5 table). A restore without it restarts the drafter's context
  at S: drafts are worse until it refills, output is unchanged (spec is lossless). A resumed preemption drops its own
  park (qwengine's rule); a waiting request that is cancelled drops it too. `Engine.uncached` (short-first's cost)
  counts SSD states via `restore_point` (index only, memoized per request while the pool's parks / states don't
  change); a prompt-end state without logits counts as S − 1. The drafter directory joins the weights id.

**Media and the cache.** Pad positions are keyed by media-bytes hash + index, as in qwengine. A restore covering all
of a media item's pads skips decode and the ViT. A video's token layout (frame count, pair grid, stamps) depends only
on its metadata, so it is computed from a container probe (no decode) and memoized by the video hash. A cached video
prefix therefore costs nothing to re-send.

**Prompt-format caveats** [v: chat_template]: the effort line sits in the system message at the very start, so
changing effort mid-chat misses the whole cache. Changing the tool list also misses it, as before. The engine adds no
date (decision 14.3); a caller that passes `current_date` and changes it daily gets a daily miss, by its own choice.

## 6. Engine layers and kernels
```
server.py         one Starlette app for both families (phase 1: Starlette over FastAPI, measured on uvicorn:
                  478 vs 521 µs per small POST, SSE 12-13 µs per chunk on both)
api/openai.py     chat/completions, completions, responses (+ input_tokens), SSE      (ported from qwengine server.py)
api/anthropic.py  /v1/messages, /v1/messages/count_tokens, SSE events                 (new)
api/common.py     Gen (API-neutral request), prompt build (render, media expansion,    (phase 1)
                  snapshot hints), sampling, submit; api/toolsearch.py: engine-run search
engine_api.py     the engine contract: Request (feed: parser, grammar, stops, logprobs, (phase 1)
                  calls, search injection), Engine step API, PrefixCache view of kvpool
fake_engine.py    FakeEngine: scripted tokens, pages, parks, disk restores, for the CPU suites (phase 1)
sched.py          priority queue, admission by pool pages, mixed-step budget,          (ported: qwengine Scheduler)
                  short-first between chunks, NoRoom requeue, preemption
engine.py         Request steps: start / step / preempt / finish, park/restore,        (rewritten around the new model)
                  snapshots, OOM recovery, warm-up of every kernel variant
chat.py           template-exact renderer to token ids, channel/atem output parser     (new)
grammar.py        xgrammar: json, recipient headers, atem tool calls, lazy auto        (rewritten tool part)
kvpool.py         global pages, window snapshots, tree, disk extents                   (adapted)
media.py          image/video/PDF decode, resize, patchify, stamps                    (new)
model.py, ref.py  fixed-shape forward; fp32 reference                                  (new)
spec.py, dflash2.py  gate, width, copy hybrid, exact accept; drafter                   (adapted)
csrc/             CUDA C++ kernels (one AOT torch extension, §3.1); tests/kref.py their torch references
```

**Kernels, in priority order** (all CUDA C++; decode-step budget first: ≤ 6 launches per layer, one graph, PDL):

| # | kernel | built from | exists for SM120 NVFP4? | notes |
|---|---|---|---|---|
| 1 | W4A4 skinny GEMM, T ≤ 64 rows: MLP gate\|up fused + SwiGLU + NVFP4 act-quant epilogue (phase 2: bf16 m + per-128-column amax partials; the down GEMM's prologue finishes the dynamic act-quant, because the per-token scale needs the whole row's amax); down + edit partials | raw PTX `mxf4nvf4` MMA, swap-AB (weights as M, ≤ 8/16 rows as N); CUDA-core dequant variant for comparison | no off-the-shelf kernel with these epilogues; CUTLASS's SM120 block-scaled GEMMs are tile-based, M ≥ 64–128 [?] | 78% of decode bytes; pick the variant by sweep |
| 2 | W4A16 skinny GEMM: q\|k\|v\|gate fused (+ qk-norm, ×3.87, RoPE, KV write in epilogue), o_proj + edit partials, lm_head + ×mult + softcap | exact dequant to bf16 in registers, bf16 `mma.sync` swap-AB | no | 22% of decode bytes; lm_head (0.76 GB) is the largest single matrix |
| 3 | decode attention, global: NVFP4 pages, split-K over ≤ 1M keys, 16 q heads per KV head share each K/V load, verify rows share it too | hand-written, fixed-order split combine | FlashInfer has NVFP4-KV attention for Blackwell [card: GETTING_STARTED], benchmark only | 3.7 GB read per step at 1M |
| 4 | decode attention, sliding: BF16 ring, 2,048 keys | hand-written | trivial | fused with #3's launch where the layer allows |
| 5 | glue: pre-norm + NVFP4 act-quant, post-norm + edit apply + residual, sigmoid gate, embedding gather + norm | hand-written, mostly as prologues/epilogues of #1/#2 | n/a | |
| 6 | prefill W4A4 GEMM (MLP) with custom epilogues (SwiGLU + act-quant; edit partials + residual) | CUTLASS/CuTe SM120 block-scaled GEMM, our epilogue visitors | CUTLASS 4.x ships SM120 NVFP4×NVFP4 block-scaled GEMMs [?: tag check phase 2] | 80% of short-context prefill FLOPs |
| 7 | prefill W4A16 GEMM (attention projections, lm_head for draft rows) | CuTe: NVFP4 tiles dequantized to bf16 in smem, bf16 MMA | n/a | exact dequant |
| 8 | prefill attention: global causal over NVFP4 pages (K/V dequant in smem), sliding window 2,048; bidirectional variant for the ViT (head_dim 96) | FA2-style, `mma.sync` bf16, TMA loads | no NVFP4-page prefill kernel we know of [?] | the long-context prefill bottleneck: 213k·p FLOP per token; FP8 variant as a KL-gated lever |
| 9 | device sampler: softcapped logits, top-k/p/min-p, penalties, logit_bias, grammar bitmask, Gumbel | hand-written; logic from qwengine `sample.py` | n/a | keep the 23-bit uniform fix (lesson 8) |
| 10 | ViT: per-layer exact dequant (MXFP8/NVFP4 → bf16), bf16 GEMMs (phase 2: the patch embedding stays fp32, since pixel values aren't bf16-exact), #8's bidirectional attention, 2-D RoPE, pos-emb interp, 2×2 video pool, pixel shuffle, adapter | CuTe bf16 GEMM + small kernels | n/a | compute-bound, ~0.2 s for a max image |
| 11 | DFlash-2: #1/#2 at T = 16, grouped conv, selector top-16, codebook gather | hand-written; structure from qwengine's fused drafter | n/a | |
| 12 | page/snapshot copy, NVFP4 KV quant on write | hand-written | trivial | |

**Kernel rules**: decode/verify kernels reduce in an order independent of the row count, so batched rows and verify
rows equal the row computed alone, bit for bit (spec on == off, batched == alone). Prefill attention splits keys at
absolute positions, so chunked == whole (phase 2: every attention kernel, decode included, splits at multiples of 512
keys and combines the splits in ascending order; tests/kref.py `attention`). Index math (page addressing, ring slots, swizzles, split boundaries) lives
in `__host__ __device__` functions so CPU tests cover it. Startup captures every graph a request can reach (lesson 10).

**Phase 2 cuda (as built in csrc/, compiled only; window A confirms):**
- Build: CUTLASS submodule pinned at v4.9.0 (used for the SM120 fragment layouts; no CUTLASS GEMM is instantiated,
  see #6/#7). Dev box: pip CUDA 13.2.86 + torch 2.15.0+cu132 headers/libs under third_party/ (gitignored,
  csrc/toolchain.py); `python setup.py build_ext --inplace`; `csrc/build_gate.py` writes csrc/BUILD_GATE.md.
- #1/#2/#6/#7: each output element is one warp's ascending MMA chain over all of K (no split-K) on weights repacked at
  load into MMA-fragment tile order (index.h). Decode streams weights into registers, prefill stages them through
  smem; the per-element chain is the same, so decode rows == prefill rows bit for bit. The prefill GEMMs are
  hand-written on those tiles, not CUTLASS (its scale-factor layout differs from the act-quant contract's [T, K/16],
  and the epilogues need both halves of a gate|up column): **pending the user's OK** against §3.1. gate|up decode at
  T > 32 runs the prefill kernel (a 256-row CTA = one amax partial). A CUDA-core W4A4 variant (T ≤ 4) is built for
  the sweep; it is not bit-equal to the MMA path.
- Edit partials are computed by the post-norm/residual kernel from y in kref.edit_partials' order (bit-identical),
  not in the writer's epilogue, and #2a's qk-norm / RoPE / KV write is a per-row kernel after the q|k|v|gate GEMM:
  CTAs owning whole 128-column tiles or heads over all of K would leave 52 / 68 CTAs at decode. Decode launches per
  layer: 9 (the next pre-norm is fused into the post-norm kernel); prologue fusion toward ≤ 6 is a window-A item.
- Attention: online update inside a 512-key split; splits fold into groups of G (global 8 = 4,096 keys, window A perf; sliding,
  ViT, drafter 1 = kref's single-level combine), groups into the row, ascending. Decode writes group partials and a
  combine kernel folds them. Tolerance vs kref; decode == prefill, chunked == whole, verify == single stay bit-exact.
  Prefill sliding rows reach the ring after the chunk's attention (scratch_to_ring), decode / verify rows before.
- RoPE sin / cos: an fdlibm-style double routine (CUDA's cosf / sinf keep a local-memory slow path the gate forbids),
  within 1 ulp of torch. Sampler top-p: integer radix select + fixed-point mass (deterministic).
- Window A fix (all 8 failing cases were reference / check faults; no kernel changed): kref says "IEEE sqrt", but
  torch 2.15's CPU fp32 `torch.sqrt` is 1 ulp off in ~19% of values on the dev box, so `rms_rsqrt` / `layer_norm`
  (and the torch path) differed from the kernels' `__fsqrt_rn` in ~1 row in 5; kref now takes the sqrt in double,
  rounded once to fp32 (`kref.sqrt`, correctly rounded; moves the CPU path by 1 ulp there). kref's `torch.topk`
  broke ties arbitrarily, not by lowest id as documented and as the kernels do; `selector_top` / `logprobs` now use
  a stable sort (`kref.top_ids`). Also fixed in the matrix: e4m3 scales were compared after a numeric cast to u8,
  and the ViT case's sets overlapped (real sets partition the rows). ViT attention then sat at 1.36x of a 2^-9
  floor: a CPU model of the kernel (bf16 p against the running 64-key max, the online update above) reproduces it,
  and kref itself is 1.63x from fp32-p softmax on those inputs (~700 flat keys cancel to outputs far below |v|), so
  that case's floor is 2^-8; kernel and contract unchanged.
- Window A perf (after window A #5; CPU-checked, the kernel matrix re-checks it next window):
  - VRAM gate (min free 0.45 GiB): a test artifact. tests/gpu_window_a_engine.py filled the synthetic KV pool with
    `torch.randint(...)` the size of the K pages (3.25 GiB = 30.0 - 26.75 GiB peak - allocated) at its first decode
    step; the caching allocator kept the block, so every later reading was 3.7 - 3.25 = 0.45. Now `random_` in place;
    every step records free_gib after it and its allocator peak, and a `vision` step runs a max image (16,384
    patches). No engine change; the pool stays 2M. Not covered: GPU parks (124 MB + 42 MB drafter window each) are
    only released under pool-page pressure or OOM, so a long-running server's free VRAM drifts below the margin
    (perf round 1: capped by bytes, below).
  - Global decode attention: one CTA per (request, kv head, 16,384-key group) left 16 CTAs busy at 128k B = 1 (of
    170 SMs), each streaming its group with load -> sync -> compute and nothing in flight: 128k and 1M B = 1 both cost
    ~13 ms (1M = 130 CTAs, one wave; B = 2 / 4 at 1M two / four waves). G_GLOBAL 32 -> 8 (64 CTAs at 128k B = 1, 514
    at 1M); identical in decode and prefill, so decode == prefill, chunked == whole, verify == single and batched ==
    alone hold; only the (tolerance-level) fold tree vs kref moves. Partials: J per bucket = min(jg, slots / (B W)),
    slots = model.part_slots (a full bucket at 64 groups = 256k keys, or one request at 1M): same bytes as before
    for 4 slots; a step whose row needs more groups than its bucket's J (W = 32 copy verifies of >= 2 requests past
    ~512k, or shared-prefix batches) runs that layer's decode attention one request at a time, eager (bit-equal).
  - attn_kernel: NVFP4 pages are fetched into registers (fetch_pages) one 64-key sub-chunk ahead of the compute and
    dequantized into smem after the barrier (store_pages); the bf16 ring in decode mode streams the next sub-chunk with
    cp.async into a second buffer (the row-state region, unused in decode). Same bytes to the same smem slots: bit-equal.
    Chunk positions are int32 inside the loop (keeps 251-255 registers, no spills). attn_combine loads 8 partials
    ahead of its (unchanged, ascending) fold.
  - Left for after profiling (tests/gpu_profile.py): one CTA per (request, kv head) at short context and in the
    sliding layers (8 sequential sub-chunks; warps 1-3 only load at B = 1); 9 launches + combine per layer; prefill
    attention CTAs of 4 tokens re-stream every key per CTA (1.8k tok/s at 128k); empty CTAs of the J grid at short
    context; lm_head over padded verify rows.
- Perf round 1 (from window A #6's profile, data/gpu_profile.json + the kernel trace; CPU-built, gate clean, not yet
  timed): every change keeps the kernels' bits (decode == prefill, batched == alone, verify == single, chunked ==
  whole hold by construction), and each has a launch-time switch read on every launch (a graph keeps what it
  captured): `MG_GLUE_V1=1`, `MG_ATTN_COOP=0`, `MG_L2_PF_MB=0`, `MG_PDL_EARLY=0` restore the old kernels.
  - Byte accounting: the profile's "gu at 79% of bandwidth" counted codes only (6.9 GB). With the e4m3 scales (1/16
    B per element) the decode weights are 14.91 GB (§9): gu 149.5 MB / layer at 95.6 us (trace) = 87%, down 74.8 MB
    at 47.6 us = 88%, lm_head 93%, q|k|v|gate ~75-80%, o ~70%. The step's gap to the ceiling sat in the glue (51 us
    a layer, 2.7 ms a step), sliding decode attention (47 + 6 us a layer) and global attention at long context.
  - Glue: the kernels were latency chains, not bandwidth: each per-thread load sat between stores through pointers
    the compiler can't disambiguate, so post_edit_residual paid ~26 serial L2 round trips (18 us at T = 1),
    qkvg_post's gate copy 16, down_act_quant 5. `post_edit_residual_v2` batches every load before the first store,
    loads gain / v / the next norm's gain before the PDL wait and stages y in smem for the edit partials (same
    operations, same order); qkvg_post and down_act_quant run Y CTAs per row at T <= 32 (heads 8 y + warp, blocks
    y 256 + j; down's amax max is redone per CTA, exact). Expected ~3-4 us each.
  - Cooperative decode attention (`attn_coop_kernel`, decode CTAs with one row = the W = 1 buckets): in attn_kernel
    only warp 0 computed there and each 64-key sub-chunk waited on its own load. Now all 4 warps share a sub-chunk
    (QK^T by key quarter, P V by d-column quarter, the row max folded with fmaxf, p through smem so every warp redoes
    psum in attend_chunk's order: each element the same operations), K / V stream through a 3-stage bf16 cp.async
    ring (sliding) or 4 raw NVFP4 stages dequantized per sub-chunk by store_pages (global; the CTA's page-table slice
    preloaded), and the split / group state lives in registers. Partials equal attn_kernel's bit for bit (matrix:
    coop single rows == attn_kernel single rows == verify rows). attn_combine loads its first 8 partials in parallel
    with the CTA / position lookups. Expected: sliding ~5 + 2 us a layer (was 53), global at 1M bandwidth-bound
    (~190 us a layer at B = 1, was ~1.1 ms).
  - PDL: the coop kernel, the combine and the v2 glue call launch_dependents right after their wait (never before
    it, so data two kernels back is still complete when a kernel starts). The next decode GEMM's CTAs then start
    during the latency-bound kernel and, before their own wait, ask L2 for the next `pre` k-steps of every row tile
    (`MG_L2_PF_MB`, default 8 MB a GEMM): DRAM moves this GEMM's weights while the glue / attention runs.
  - Not done this round: prefill global attention (777 of 1,130 ms at 128k; ~74 TFLOPS, already near §9's rate),
    W = 16 / 32 verify rows still use attn_kernel (4 rows a pass), drafter round, fusing the glue into GEMM prologues.
  - Engine: GPU parks are capped at the VRAM free after startup minus `MG_PARK_FREE_GB` (default 1.5); a park past
    the cap releases parks least recently used first (kept ones to SSD), so free VRAM no longer erodes
    (tests/test_phase3_state.py::test_park_byte_cap).
  - Measure: `tests/gpu_kernels.py --bench` (old vs new per op, glue -> GEMM pairs, whole sliding / global layers,
    global attention at 512 / 128k / 1M x B = 1 / 4, plus a 3-layer new-graph == old-eager bit check ->
    data/gpu_bench.json); `tests/gpu_profile.py --old` for the engine baseline next to the default run.
- Perf round 2 (from window P1: data/gpu_profile.json, data/gpu_bench.json; CPU-built, gate clean, not yet timed).
  Same rules as round 1: every change keeps the kernels' bits by construction and has a launch-time switch:
  `MG_ATTN_PREFILL_V2=0`, `MG_ATTN_COOP=1`, `MG_PDL_EARLY=1`, `MG_L2_PF_DEEP_MB=0` restore round 1
  (`tests/gpu_profile.py --r1`; window: `window_p2.sh`).
  - Prefill global attention, measured vs ideal: a 2,048-row chunk at 128k is 13 x 32 x 128 x 4 x 2,048 x ~132k =
    57.6 TFLOP in 779 ms = 74 TFLOPS. The practical bf16 `mma.sync` rate on this card is ~210-230 TFLOPS (spec 209.5
    at the 2.41 GHz boost; our own prefill q|k|v|gate GEMM does 12.3 TFLOP in 57.9 ms = 213), so the kernel ran at
    about a third of it, and 3x (222 TFLOPS) is at or past the bf16 ceiling: past ~2x only FP8 attention (§9 lever,
    KL-gated) gets there. Cause: attn_kernel's direct mode fit one 4-warp CTA per SM (99 KB smem), one warp per
    sub-partition, so QK^T -> softmax -> PV, both barriers and the NVFP4 dequant of every sub-chunk ran back to back
    with nothing to hide them. `attn_prefill_kernel` (8 warps = 8 tokens per CTA, 255 regs, same 99 KB): the row
    state moves to a global workspace (`row_ws` = the q|k|v|gate GEMM output, dead after qkvg_post; touched once per
    4,096 keys), 8 group states fit next to the K / V sub-chunk, each sub-chunk feeds 128 rows (half the dequant /
    loads per row), two warps share a sub-partition, fully visible sub-chunks skip the mask (`attend_chunk<FULL>`),
    and the page fetch is spread over 256 threads. Each warp's sequence is attn_kernel's (same attend_chunk / fold
    calls, same order), so v2 == v1, chunked == whole and decode == prefill stay bit-exact; model.py builds 8-row
    eager CTAs and passes `row_ws` (kemu NaN-fills it, so any later read of acc would break the CPU equality tests).
    Sliding prefill (ring + scratch) takes the same kernel. Expected 1.4-1.8x at 128k (~450-550 ms a chunk): the
    per-SM gain is offset by waves, 2,048 rows x 2 KV heads = 512 CTAs = 3.01 waves on 170 SMs (was 1,024 = 6.02);
    a 2,040-row chunk would make it 3 waves exactly (+~25%), a scheduler change left for the user.
  - Decode GEMMs: q|k|v|gate and o "alone" (77% / 73% of bytes incl. scales) are launch / ramp / drain on 18 / 8.5
    us kernels, not SM coverage: window A's sweep over CTA shapes and prefetch depths gave 21.5-23 us for every
    q|k|v|gate variant. Inside the layer, the pairs reached ~87% (q|k|v|gate), 92% (gate|up, down). The real loss
    was o: the decode attention's combine released o only after its PDL wait (the attention complete), so o's L2
    prefetch overlapped the 1-2 us combine, not the attention (pair 22.2 us = attention 12.6 + 9.6). Now
    (`MG_PDL_EARLY=2`) the coop kernels and the combine call launch_dependents before their wait: o is resident
    during qkvg_post + attention (~17 us = ~30 MB of DRAM time) and, with the new `GEMM_PF_DEEP` variant bit (o and
    gate|up, `MG_L2_PF_DEEP_MB` default 16), prefetches all of its 15.3 MB there. Safe: the combine and every GEMM
    read only weights before their wait, every kernel waits, and the kernel after the GEMM starts only once the GEMM
    is past its wait. Expected ~4-6 us a layer (0.2-0.3 ms a step at short B = 1, ~93-96 tok/s); the bench sweeps
    8-32 MB. gate|up / down at 92%: no concrete path, left as is.
  - Global decode attention at long context: attn_coop_kernel<pages> (70 KB smem) ran one CTA per SM, each
    latency-bound (~1.4 us per 64-key sub-chunk); 1M B = 1 = 512 CTAs = 3.01 waves, 385 us a layer vs 168 us of
    bytes (302 MB); B = 4 1,232 vs 672. `attn_coop2_kernel`: K and V take turns in one 16 KB bf16 buffer (V is
    dequantized after the row-max barrier, once every warp is done with K), p gets its own buffer, 3 raw stages:
    48 KB and 179 regs, so two CTAs per SM (`__launch_bounds__(128, 2)`, max carveout). Same values, same smem
    layout, same per-element operations: partials == round 1 bit for bit. Expected 1M B = 1 ~220 us a layer (one
    DRAM-bound round of 340 CTAs + a half round), B = 4 ~800 (7 rounds): step ~13.4 / ~21 ms (was 16.0 / 27.3).
    128k B = 1 (64 CTAs) only gains the mask fast path.
  - Not done: a 2-m-tile-per-warp prefill kernel (Q from smem, FA2 shape: registers would need the group state out
    of smem too), FP8 prefill attention (numerics: user decision), cross-kernel prefetch of the next GEMM from inside
    the previous one (covers qkvg_post's ~4.6 us a layer; needs op plumbing), chunk size vs waves.
- Perf round 3 (from window P2: logs/window_p2_bench.log, logs/gpu_profile.log; CPU-built, gate clean, not yet timed;
  window: `window_p3.sh`). P2 measured, global decode attention ms a step, coop2 vs coop: 128k B = 1 1.54 vs 1.35
  (worse: 64 CTAs, coop2's 3 shared stages hide less latency per CTA), 128k B = 4 1.89 vs 2.60, 1M B = 1 4.72 vs
  5.53, 1M B = 4 12.4 vs 16.7. Prefill v2 1.15-1.61x (128k chunk 0.85 s, ~111 TFLOPS). PDL early = 2 and the deep
  L2 prefetch: 1.00-1.07x on pairs, 1.00 on whole layers.
  - Coop / coop2 per row: graphs are per (B, W) bucket, never per context (the context lives in the device meta), so
    a host-side pick by context would freeze in the captured graph. The op takes `coop2_from` (keys); with
    `MG_ATTN_COOP=3` (default) the launcher runs coop with `csel = coop2_from` and coop2 with `csel = -coop2_from`,
    and each CTA, after its PDL wait, drops a row on the other side of the split (`coop_skip`: last key + 1 vs csel).
    The partials are equal bit for bit, so any split (even a mixed batch) gives the same bits (matrix: splits at
    the median / below / above every row == coop alone; bench: the auto split == coop at 128k / 1M). A call whose J
    groups can't reach coop2_from launches coop alone, coop2_from <= 1 coop2 alone. Cost when both launch: one
    extra launch of early-exiting CTAs per global layer (the bench's "best kernel vs auto split" row measures it).
    PDL stays safe: every CTA of both kernels waits before exiting, so the combine (waits on coop2) still sees coop's
    partials. `coop2_from` per bucket B comes from `data/attn_variants.json` (`{"coop2_from": {"1": keys | null,
    "2": ..., "4": ...}}`, model.load_attn_variants; B = 3 / 6 / 8 take the largest measured B below), written by
    `tests/gpu_kernels.py --bench`: coop vs coop2 at 32k / 64k / 128k / 256k / 512k / 1M x B = 1 / 2 / 4, the
    crossover = the smallest swept context from which coop2 wins at every larger one. Default before a measurement:
    512k at B = 1, 128k from B = 2. `MG_ATTN_COOP=2` / `1` force coop2 / coop (round 2 / round 1).
  - Prefill chunk: `MG_CHUNK` (Engine(chunk=...), default 2,040: window P3 measured prefill attention 1.29-1.31x vs 2,048; 260k cold prompt 108 -> 91 s). 2,040 rows = 255
    8-row CTAs x 2 KV heads = 510 = exactly 3 waves on 170 SMs (2,048 = 512 = 3.01: a 4th wave of 2 CTAs, the
    whole CTA time again at 128k); GEMM row tiles are 64 rows, 32 for both. Nothing assumes a page multiple: a chunk
    already starts at any cached prefix length (prefix-cache hits are token-granular; kv_page_write / partial-page
    copy-on-write handle any position), the workspaces follow max(chunk, mix_chunk), the scheduler / _chunk_end take
    eng.chunk, and the tests already run 96-row (emulated CUDA path) and 16-row chunks. The one cost: kept-chat
    snapshots every 16,384 tokens after `last` (kvpool.snap_next) cut chunks at those positions, and 16,384 = 8 x
    2,040 + 64, so a 2,040 schedule pays one 64-row chunk per 16k (a GEMM weight pass, ~1-2% of 16k at 128k; 2,048 divides 16,384).
    Bench: global / sliding prefill attention us per row at 32k / 128k, 2,048 vs 2,040; profile: both chunk sizes at
    0 / 32k / 128k; the window's engine steps run with MG_CHUNK=2040 (chunked == whole, so tokens / KL as before).
  - Reverted defaults (no gain in P2): `MG_PDL_EARLY` 2 -> 1 (launch_dependents right after the PDL wait),
    `MG_L2_PF_DEEP_MB` 16 -> 0 (the GEMM_PF_DEEP bit falls back to MG_L2_PF_MB). Flags kept; the bench re-measures
    both against the round 3 defaults at layer level (re-enable only above +2%).

**cuda wiring (as built in model.py `Cuda` / engine.py, CPU-checked through emulated ops; window A runs it):**
- `Model(dir, edit, device='cuda')`: weights go to the GPU at load, NVFP4 text linears repacked by the `repack` op
  into the A4 / A16 tile orders (q|k|v|gate and gate|up fused; gate|up rows interleaved), embed_tokens raw (gathered
  by `embed_rows`), ViT weights as stored and dequantized per layer into one bf16 scratch. `device='emu'` runs the
  same backend on the CPU with tests/kemu.py: every op call checked against its reg.cpp schema, contiguity and the
  int32 / dtype checks, the semantics emulated with kref; so the CUDA path's wiring is tested end to end without a
  GPU (tests/test_cuda_wiring.py: same tokens as the torch path, graphs, verify rows, grammar, parks, ViT).
- Step layout: [eager rows | decode block]. Eager rows = prefill chunks (and decode groups without a buffer row):
  attention in direct mode on CTAs of 4 rows, sliding K/V via the scratch, `scratch_to_ring` after the attention.
  The decode block = engine.DecodeBuf rows, request j at rows [jW, jW + W) of a bucket (B, W), B in {1, 2, 3, 4, 6,
  8}, W in {1, 16, 32}: real rows write their ring row in `qkvg_post` (row_flags bit 0) and attend in decode mode (one
  CTA per request; J global key groups per bucket, window A perf below; 6 sliding). Padding rows repeat the last real
  position, write no ring row and send their page writes to a trash page-table row (all page 0, the pool's zero
  page) and a trash ring (rings are [slots + 1, ...]), so they never touch live state. Per-step values go through one
  pinned int32 meta buffer and one H2D copy (staging reuse waits on that copy's event). The prenorm of layer i + 1
  (and the final norm) is fused into layer i's MLP post-norm kernel, the pre-FFN act-quant into the attention
  post-norm: 9 launches per layer + the decode combines.
- Graphs: every (B, W) bucket is warmed eagerly then captured at startup (`capture_error_mode='thread_local'`); a
  failed capture is logged and that bucket runs eager (never an error); `MG_GRAPHS=0` disables them. A pure decode
  step without taps / media replays its bucket; mixed steps run eager. PDL edges come from the ops (`MG_PDL=0` off).
- Decode GEMM variants: `data/gemm_variants.json` (`<gemm>:<n-tile bucket>` -> variant), written by window A's sweep;
  default the MMA decode kernel; `MG_GEMM_CC=1` uses the CUDA-core W4A4 variant at T <= 4 (not bit-equal to the MMA
  path, so batched == alone and spec == plain no longer hold bit for bit with it on).
- Sampling: the decode block's rows on the device (`engine.DevSampler`, one `sample` launch over B W rows, one
  readback); verify row j uses output step len(out) + j, the min_tokens ban by that step and the grammar mask after
  drafts d[:j], computed up front on a copy of the constraint (forked xgrammar matcher). Host per-row sampling
  remains for penalties, > 6 stop ids, > 20 logprobs, and a constraint that can't be copied; a prompt's first token
  is sampled on the host. top_p / min_p reach the device as fp32 (the host path compares in double: a cut can differ
  in the last ulp).
- Engine: `MG_DEVICE` (auto: cuda when musegine_ext and an sm_120 GPU are there). Startup fails fast on: the
  extension not loading, no GPU, not sm_120, the weights (header bytes, 17.4 GB with the ViT) + the smallest pool +
  margin exceeding VRAM. The pool is sized after the weights from free VRAM minus workspaces / rings / decode logits /
  256 MiB for graphs and `MG_VRAM_MARGIN_GB` (default 2 GiB), capped at `MG_POOL_TOKENS` (default 2M tokens).
  `CudaHostIO` (kvpool's HostIO): exact-size `cudaHostAlloc` buffers freed when their last view dies (a free that
  would happen on a reader / writer thread is deferred to the engine thread), D2H / H2D on a side stream with events.
  Prefill chunks are capped at max(chunk, mix_chunk) rows (the workspaces).
- Not wired yet: launch-ahead of step n + 1, device penalties. (The DFlash-2 drafter is: "cuda drafter" below and §8.)

**cuda drafter (as built in dflash2.CudaDrafter / model.Cuda, CPU-checked through emulated ops; windows A / B run it):**
- Weights at load, before the pool is sized (§7, 1.87 GB in the files): q|k|v and gate|up repacked A16 as one GEMM each
  (they share ws2 in the package; per-tensor ws2 falls back to one GEMM per linear), o / down / fc A16, conv
  projections, selector projection and codebooks BF16 as stored, norms fp32. The k|v rows of the q|k|v tiles are a
  slice of the repacked buffer (16-row tiles), so the context extend reuses them.
- State: drafter rings [slots + 1, R, 5, 2, 8, 128] bf16 on the device (the last = trash), so 'dwin' parks / SSD
  states / restores go through Seq exactly as on the CPU path. Every forward writes the 5 taps of every row into a
  bf16 tap buffer [tmax, 5, H] (one `head_norm_rope` cast per tap layer, inside the decode graphs); the bf16 rounding
  is the one RingDrafter's fc applies. After sampling, the extend runs fc + prenorm + per layer k|v GEMM +
  `head_norm_rope` (k_norm + RoPE / plain cast) straight into the rings over all rows of the step: rows that don't
  stay write the trash ring (a per-row int32 slot array, one H2D), so its shapes depend only on the step's rows.
- A round (A requests, bucket A ∈ the decode buckets): RingDrafter.draft op for op: `drafter_embed`, per layer
  `prenorm` (gain w) / fp32 adds / `vit_gemm` (conv projection, bf16 x bf16 fp32 acc = kref.mm) / `drafter_conv` /
  W4A16 GEMMs / `head_norm_rope` / `swiglu_bf16`, then raw lm_head into the decode logits buffer, `topk_rows`, the
  selector projection, `codebook_scores`, and the walk (greedy argmax, or T > 0 with dflash2.coupled_u's uniforms) as
  torch ops on the device; one readback of ids / conf / candidates. Attention is kind 3 in decode mode (J = 6 key
  groups of 512) over 17 rows per request: a leading dummy row whose position lo + 2047 makes the CTA's first key
  lo = max(dlo, p - 2047), the context RingDrafter uses; without it a restore without 'dwin' (mid-prompt SSD
  snapshot) would let the block see stale ring rows below dlo. Costs a second 16-row pass per key chunk.
- Graphs: one per round bucket A (round + walk), one extend graph per decode bucket (B, W) (a pure decode step's
  extend replays it); a failed capture runs eager. Verify widths stay the decode buckets W ∈ {1, 16, 32}: the gate
  picks m ≤ 15 drafts (≤ 16 rows), copies ≤ 31.
- Checks (tests/test_cuda_wiring.py, emulated ops): drafts (ids and conf), tokens and every sampled logits row ==
  the CPU path (RingDrafter), greedy / seeded / logprobs / grammar / batched with a prefill riding along / GPU park
  and SSD restores incl. a mid-prompt snapshot (restricted context); graph replays == eager. Window A step
  `drafter`: the GPU drafter fed the CPU reference's taps (`--prepare-drafter`) drafts the same tokens (a round may
  differ only from a row the CPU drafter had conf < 0.9: GEMM order and expf flip near-ties), and code spec tok/s at
  B = 1.

## 7. Weights plan (sizes [v] from the safetensors headers)
| part | checkpoint | runs as | where | size |
|---|---|---|---|---|
| attention q/k/v/gate/o × 52 | NVFP4 W4A16 | same; q\|k\|v\|gate one GEMM | GPU | 2.49 GB |
| MLP gate/up/down × 52 | NVFP4 W4A4 + input_scale | same; gate\|up one GEMM | GPU | 11.66 GB |
| norms × 52 × 4 + final | BF16 | BF16 | GPU | 2.8 MB |
| lm_head | NVFP4 W4A16 | same | GPU | 0.756 GB |
| embed_tokens | NVFP4 W4A16 | dequant one row per token, then weightless RMSNorm | GPU (host lever) | 0.756 GB |
| vision tower | MXFP8 + NVFP4 fc1 + BF16 | exact per-layer dequant; MXFP8 linears may run W8A8 (phase 0 L2 fix: text-position KL ties weight-only, 0.212 vs 0.213) | GPU | 1.592 GB (fixed, phase 0 L0: incl. patch embedder) |
| adapter + projection | BF16 | BF16 | GPU | 0.138 GB |
| DFlash-2 drafter | NVFP4 W4A16 + BF16 conv/selector | same | GPU | 1.870 GB |
| edit V, s | fp32 | fp32 | GPU | 2.8 MB |
| **GPU total** | | | | **19.27 GB = 17.94 GiB** |

At load, weights are repacked in place on the GPU into the decode kernels' tile order (same bytes), and the
checkpoint's pages are dropped from the page cache. (cuda wiring: repacked into a second buffer one matrix at a time,
so the peak is one extra matrix, 133 MB for gate|up; the page-cache drop is not built yet.)

## 8. Speculative decoding
- **Drafter.** DFlash-2, block 16. One drafter round reads ~1.66 GB of drafter weights (the codebooks are gathered,
  not streamed) plus the target lm_head once for the 15 draft rows (0.76 GB): ~2.4 GB ≈ 0.16 of a plain step [e].
- **Verify.** A 16-row verify reads the same 14.9 GB as a plain step. Its compute (16 × 50 GFLOP = 0.8 TFLOP) hides
  under the ~9 ms of memory time, so a round costs ≈ 1.2 plain steps for up to 16 tokens [e]. On a dense model verify
  width is nearly free: unlike qwengine's MoE, where 8 rows read the union of experts (~1.7× a step [m]), the gate can
  verify all 15 drafts each round.
- **Copy hybrid.** qwengine's prompt-lookup Copy/Lookup is kept for edits and tool calls (it reached 12.2 tokens/round
  on a rename [m]), with copy verifies up to 32 rows (ring margin R − 2,048 = 64).
- **Exactness and policy** are carried over from qwengine's `spec.py`: q_j from the selector walk, standard
  accept/resample, seeded Gumbel. The gate is a stopping rule over widths with learned costs, with its capture/outlier
  fixes (lesson 11). `spec: false` per request.
- **Batched.** Up to 8 decoding requests speculate in one drafter round and one verify of B × n rows. Past ~64 rows
  the verify turns compute-bound (B × 16 × 50 GFLOP vs ~9 ms of memory time), so the gate prices widths per batch size.
- **Edit and acceptance.** The edit changes the target's taps slightly; acceptance is measured with the edit on.
- **Drafter math (phase 2, [v]: SGLang PR #59492 code; `dflash2.py`, `tests/test_phase2_dflash.py` within 9e-5 of
  a line-by-line restatement).** Taps = the residual *after* target layers 1, 13, 25, 37, 49 (= inputs of layers 2, 14,
  26, 38, 50; the config's ids are HF layer outputs and SGLang maps them to i + 1), concatenated [5 × 6656], edit
  included. The block attends bidirectionally (`is_causal: false`) over itself plus context keys within 2,047 of each
  row. The drafter embeds with the target's raw embed_tokens rows (no weightless norm) and scores candidates with the
  target lm_head's **raw** logits (no ×0.196, no softcap). Scoring with the softcapped logits instead loses 20–50% of
  τ (offline, every prompt), which confirms the raw choice.
- **Acceptance (phase 2, [m] offline CPU: `spec_eval.py`, `ref.py` target NVFP4 as trained + the edit, 10 prompts ×
  {greedy, T = 1.0}, 32 live rounds each at width 16).** Tokens per round (accepted drafts + 1). Width w = the first
  w − 1 of the 16-block's drafts, read from the same rounds (coupled):

  | category (prompts) | greedy w = 4 / 8 / 16 | T = 1 w = 4 / 8 / 16 |
  |---|---|---|
  | code (3) | 2.86 / 3.89 / 4.47 | 2.49 / 3.09 / 3.49 |
  | prose (2) | 2.30 / 2.69 / 3.14 | 2.30 / 2.89 / 3.27 |
  | tools + json (3) | 3.20 / 5.27 / 7.66 | 3.31 / 5.23 / 8.11 |
  | reasoning (2) | 3.44 / 5.64 / 7.94 | 3.47 / 5.53 / 7.42 |

  Caveats: outputs are short (100–270 tokens), so the reasoning message dominates them. At effort low/high that
  message restates the prompt, which the drafter copies easily. Prose after the reasoning message is lower: T = 1
  2.42 at w = 16 (55 rounds). Two tool prompts ended their turn in 10–20 rounds. Width: τ keeps growing to 16 in
  every category, and with dense verify costs the gate (bin rates re-fit: 85% of drafts have conf ≥ 0.95 and are kept
  99% of the time) verifies all 15 in most rounds. Its job here is the drafter-off switch for prose. Greedy
  speculative output == `ref.forward`'s argmax chain on 111/117 and 93/97 tokens. The first divergences (top-2 gaps
  0.79 and 0.22) are the CPU reference's row-grouping noise under W4A4 dynamic act quant: the CPU path is not
  row-invariant, while the GPU kernels are by rule (§6). With the unquantized math, spec == plain token for token
  (`tests/test_phase2_dflash_spec.py`).
- **In the engine (phase 3, as built in engine.py / dflash2.RingDrafter).**
  - *Acceptance by equality* (replaces "standard accept/resample" above for the engine; the user's call to revisit).
    A verify's rows are sampled in order with the request's own sampler state (penalties over the output so far,
    grammar mask after the rows before, min_tokens, logprobs, the Gumbel noise of that output step), and a draft is
    kept while it equals the sample. Every emitted token is the token plain decoding emits, greedy or seeded, which is
    what §10.5's "spec on == off (greedy + seeded)" needs, and grammar / penalty state never needs a rollback. At
    T > 0 drafts are drawn with the same per-step uniforms as the target's sample (`dflash2.coupled_u`), so a draft
    matches whenever both laws put the noise's winner on the same token. Cost vs residual sampling: the
    coupled-Gumbel acceptance is at most min(p, q)'s total mass and can be below it; window B measures T = 1 rounds.
    Greedy is unaffected. `spec.accept` (residual) is still there if acceptance should win over identity.
  - *Drafter in kref #11 arithmetic*: bf16 GEMM inputs, `drafter_residual_norm` (fp32 add, then the prenorm
    kernel's bf16 output) and `drafter_swiglu` (bf16, the CUDA `swiglu_bf16`); context K/V computed once per position
    into the drafter ring (§5). Greedy teacher-forced τ on the recorded runs (`spec_eval.py ring`), engine drafter vs
    dflash2.py's fp32 drafter at w = 4 / 8 / 16: code_fn 3.09 / 4.90 / 7.03 vs 3.09 / 4.88 / 6.93 (98.4% of draft
    tokens equal), prose_essay 2.82 / 4.01 / 4.85 vs 2.78 / 3.96 / 4.80 (97.1%) [m, CPU]. (The replay feeds the
    recorded fp32 context rows rounded to bf16, so the fc GEMM's bf16-input rounding is the one step left out.)
  - *A step*: one batched drafter round for every request whose policy wants it (copies need none), each request's
    anchor + drafts as one row group of the mixed forward, then sampling; rows whose K/V stay (anchor + kept drafts)
    extend the drafter ring in one pass. Drafts are capped by max_tokens and the reserved pages. CPU checks:
    tests/test_phase3_spec.py (greedy and seeded identity with the real drafter, oracle drafts, prediction copies,
    grammar, stops inside a verify, batched with a prefill riding along).
  - *cuda drafter*: the same round on the device (dflash2.CudaDrafter; §6 "cuda drafter"), same drafts as
    RingDrafter bit for bit under emulated ops; window B measures its speed.

## 9. Speed targets
**Decode bytes per step at B=1** [e]: weights 14.91 GB + sliding window 39 × 2,048 × 1,024 B = 81.8 MB + global KV
3,744 B × context + ~20 MB of activations/glue.
- 15.0 GB short, 15.5 GB at 128k, 16.9 GB at 512k, 18.9 GB at 1M.
- At the 1.79 TB/s peak: 8.4 / 8.7 / 9.4 / 10.6 ms = **119 / 115 / 106 / 95 tok/s ceilings**.
- Dense GEMVs this size typically reach 85–90% of bandwidth; qwengine reaches ~54% (310 tok/s × ~3.1 GB [e]), with
  ~700 small MoE launches per token.

**Prefill FLOPs per token** [e]: MLP 41.5 GFLOP (FP4 MMA) + attention projections 8.9 GFLOP (bf16 MMA) + sliding
attention 1.3 GFLOP + **global attention 213k × position** (13 layers × 32 heads × 128 × 4 FLOP per key).
- Assumed sustained rates: FP4 GEMM ~400 TFLOPS, bf16 GEMM / attention ~150 TFLOPS, FP8 attention ~280 TFLOPS
  (spec-sheet peaks 838 / 209 / 419 dense with fp32 accumulate [?: measured in window A]).
- Short context: 0.17 ms/token = ~5.8k tok/s.
- Cold N-token prompt: N × 0.17 ms + 213k × N²/2 / 150 TFLOPS. That gives 8k 1.5 s, 128k 35 s, 512k 4.8 min,
  1M ~16 min (~10 min with FP8 attention).
- The model is dense: 13 global layers at 32 heads see every key, against qwengine's sparse 2k-token reads. This is
  why the prefix cache and the warm-turn path come first.

**Turn cost** = restore + suffix prefill. A 2k-token suffix at context C costs 0.35 s + 2,048 × 213k × C / 150 TFLOPS:
0.73 s at 130k, 1.9 s at 512k, 3.4 s at 1M (FP8 attention: 0.55 / 1.2 / 2.0 s). Glimmer uses ~1/3 the output tokens
per task of Qwen4-35B-A3B (66.2K vs 205.1K, AA) [card], so 100 tok/s here ≈ 310 tok/s on qwengine per task.

| metric | qwengine today [m] | ceiling [e] | target | stretch |
|---|---|---|---|---|
| decode B=1 short, spec off | 310 | 119 | ≥ 95 | 105 |
| decode B=1 at 128k / 1M, spec off | 284 / 245 | 115 / 95 | ≥ 90 / ≥ 75 | 100 / 85 |
| aggregate B=4 / B=8 short, spec off | 953 / – | 470 / 920 | ≥ 380 / ≥ 700 | 420 / 800 |
| spec B=1: code / tools+json / prose / reasoning | 981 / 498–542 / 457 / – | – | ≥ 200 / ≥ 450 / ≥ 145 / ≥ 440 (phase 2, below) | 345 / 590 / 240 / 610 |
| spec, copy-heavy edit | 1,761 | – | ≥ 800 | 1,200 |
| warm agent turn, +2k on 130k / 512k (GPU park) | 0.30–0.31 s (54k / 234k) | 0.73 / 1.9 s | ≤ 0.9 / ≤ 2.3 s | 0.6 / 1.2 (FP8 attn) |
| same, restored from SSD | 0.43 s at 54k, 0.70 s at 234k | +0.5 / +2 s read | ≤ 1.5 / ≤ 4 s | |
| prefill short (8k) | 14.2k tok/s | 5.8k | ≥ 4.5k tok/s | 5.5k |
| cold 128k / 1M | 9 s / 71–78 s | 35 s / 16 min | ≤ 45 s / ≤ 18 min (**known regression**, below) | 30 s / 10 min |
| max image (4,096 tokens) TTFT | 5.1–5.4 s (16.7 MP) | ~1 s | ≤ 1.5 s | |
| 5-min video (600 frames, ~79k tokens) TTFT | n/a | decode 3–5 s (NVDEC) + ViT 0.78 PFLOP ≈ 5 s + LM 18 s | ≤ 35 s | 25 s |
| decode while another request runs a long prefill | ~3 tok/s [e] (interleaved 4k chunks) | – | ≥ 15 tok/s (mixed steps, 60 ms budget) | 25 |

**Spec targets (phase 2, from §8's offline acceptance).** Speed = plain × τ / round cost, where a 16-wide round
costs ≈ 1.36 plain steps [e]: a 1.2 verify plus a 0.16 drafter round (§8). Target = 0.85 × 95 tok/s × τ_low / 1.36.
Here τ_low is the lowest measured τ at w = 16 (greedy, T = 1, or prose after the reasoning message), and 0.85 covers
host and round costs that the estimate leaves out (qwengine landed at ~0.8–0.85 of its estimates). Stretch = 105 ×
greedy τ / 1.36. The τ_low values are code 3.49, tools 7.66, prose 2.42, reasoning 7.42. Code drops from ≥ 350 to
≥ 200: the old figure assumed qwengine's 4.8 tokens/round on code, and Glimmer's drafter measures 3.5–4.5. Tools and
reasoning rise, but with low confidence (short outputs that echo the prompt). Window B re-measures all of them on
real outputs.

**Known regressions / later work.** Cold long prompts: ~35 s for 128k and ~10–16 min for a cold 1M prompt (today
9 s / ~75 s), because 13 full-attention layers at 32 heads see every key. Accepted for now (decision 14.2); warm turns
stay ~1–2 s through the cache. Later levers, in order: FP8 prefill attention (KL-gated, ~2× on attention), a tuned
CUDA global-attention kernel past FA2-style, and longer prefill chunks when nothing is decoding.

Speed rules: one CUDA graph per decode bucket; device sampling with no host sync; launch step n+1
before reading token n; every fusion checked against `ref.py`; tuning sweeps batched into GPU windows; no CPU test
suites during a window (lesson 13).

## 10. Correctness plan (CPU first; kernels on the GPU)
The fp32 reference streams one layer at a time (one dequantized layer is 1.9 GB fp32). On 6 cores a 2k-token
teacher-forced prompt takes ~10 min [e], which is fine offline.
0. **Facts.** Config/header parsing tests. Our renderer == jinja2 rendering of the official template, byte for byte,
   on a corpus covering tools, namespaces, deferred tools, json_schema, every effort, images, videos, reasoning, tool
   outputs, consecutive same-role messages and escapes. Our tokenization == HF `tokenizers` on the same corpus. Image
   and video preprocessing (resize, patchify, frame indices, stamps, token counts) == the HF processor bit for bit,
   plus the 1.5 video pooling from the PR reference, on 3 clips (short, odd frame count, > 300 s).
1. **Semantics.** `ref.py` vs transformers' modules (pinned commit + the 1.5 deltas), same dequantized weights,
   teacher-forced, layer by layer: text (6 prompts ≤ 2k: chat, tools, json, one image, one 4-pair video) and the ViT
   alone. Gate: per-layer relative error ≤ 1e-4, logit KL ≤ 1e-4.
2. **Quantization drift** (informational, and it settles three choices). Meta's BF16 checkpoint (59.6 GB) is streamed
   shard by shard; every prompt runs through the layers in each shard, then the shard is deleted. Output: an oracle
   file of top-256 logits per position (8 prompts incl. a 16k one and a video).
   - Report NVFP4-as-trained vs BF16.
   - Choose: MLP activation global scale, dynamic per-token (trained) vs static `input_scale` (package); global KV
     NVFP4 vs BF16 (expect NVFP4 ≈ BF16, since it was trained that way); ViT MXFP8 as W8A8 vs weight-only.
   - Phase 0 results [m, data/level2.json] (phase 0 L2 fix: scored at text positions only; positions whose next token
     is an image/video pad, stamp or media delimiter are never sampled and are excluded, 19,951 of 20,690 kept).
     NVFP4-as-trained vs BF16: mean KL 0.301, top-1 81.5% (all positions incl. media pads: 0.360 / 79.7%). Per prompt
     0.13–0.38; image 0.19, video 0.24, in line with text, so the PTQ'd ViT (features 23–29% off BF16's) costs little.
     Choices: dynamic act scale (short prompts 0.295 vs static 0.305); NVFP4 global KV kept (0.301 vs BF16 KV 0.272,
     16k prompt 0.303 vs 0.269: a small cost, and BF16 KV can't fit 1M); ViT MXFP8 as W8A8 or weight-only is a tie
     (media text positions 0.212 vs 0.213), so W8A8 is allowed. Meta's BF16 ViT feeding the NVFP4 text model does not
     help (0.218 vs 0.213) and would cost +2.11 GB VRAM (vision tower 3.71 GB BF16 vs 1.59 GB), so the package's ViT
     stays. The BF16 tensors were range-read one layer at a time rather than as whole shards (≤ 2.6 GB on disk).
3. **The edit.**
   - (a) Range-download o_proj/down_proj of layers 0, 28, 51 from OpenUncensored's BF16 release and Meta's BF16 (~1.3
     GB). Check `W'_theirs == bf16((I − s v vᵀ) W_meta)` within 1 bf16 ulp. This pins the formula and the pre-norm
     placement.
   - (b) `ref.py` with the runtime projection vs `ref.py` with their streamed BF16 W': KL at the bf16-rounding floor.
   - (c) Invariant: |rᵀz| / |z| ≤ 1e-6 (fp32) on every post-norm output.
   - (d) The fused path (epilogue partials + norm apply) == the unfused projection: a torch emulation of the fused
     arithmetic on CPU, then the CUDA kernels against it in window A.
   - (e) On GPU: 20-prompt answer comparison vs stock, and an MMLU-300 subset equal to stock within noise (their
     README: 87.7% both).
4. **Kernels and engine.** CUDA kernels can't run on CPU, so checks split in two:
   - *On CPU, before any window:* every kernel has a torch reference in `tests/kref.py` that emulates its arithmetic
     (NVFP4/e4m3 rounding RTNE, the kernel's reduction order where bit-exactness is claimed, its exp/tanh choice). The
     engine's torch path is built from these references and must pass the KL gate below against `ref.py` on CPU, so
     the math is settled before the GPU sees it. Index math is CPU-tested through its `__host__ __device__` functions.
     The build gate (sm_120a compile, no spills/local memory, smem limit) runs offline.
   - *On the GPU, batched into window A:* one script runs the whole kernel matrix (every kernel × every compiled
     variant × edge shapes: T = 1..64, contexts across page and ring boundaries, ragged batches) against `kref.py`.
     Bit-exact where the math allows: dequant, act/KV quant, copies, sampler with fixed noise, batched == alone,
     verify row == single row. Tolerance elsewhere: GEMMs and attention vs fp32 within bf16-output error. Plus
     `compute-sanitizer` memcheck/racecheck on small shapes, and the engine vs `ref.py` KL gate.
   - KL thresholds: ~~qwengine's mean KL ≤ 0.01, per-stage KL ≤ 0.25, top-1 ≥ 95%~~ replaced for this model (phase 2):
     W4A4 activations everywhere amplify any one-rounding difference (layer 0: attention output 1.4e-3 off ref.py →
     MLP output 2.6%), so ref's own ±1-bf16-ulp self-noise is ~5× qwengine's (chat 0.125 vs 0.025) and the absolute
     thresholds are unreachable. The gate is a noise band instead (tests/kl_gate.py): ref.py with its embeddings nudged
     ±1 bf16 ulp under 8 seeds, each vs plain ref, at text positions. Per prompt the engine passes if its mean KL ≤
     1.05 × the largest seed mean and its top-1 ≥ the smallest seed top-1 − 2
     points. Edit on and off (`--stock`) both run. The summary is the engine's mean KL as a percentile of the 8 seed
     means. Max KL is reported but not gated (a single position; decision 2026-12-19).
5. **Long context and state** (no oracle runs here):
   - 1M needle. The haystack prefix is shared and needles are inserted at depths, so the cost per needle is the
     suffix only; 2 at ~1M, 6 at 256k.
   - chunked == whole; warm == cold bit-exact after GPU-park and disk restores; end-of-generation restore == cold
     re-prefill.
   - spec on == off (greedy + seeded); batched == alone; video prefix restore skips the ViT and gives identical logits.
6. **Video end to end** (GPU): temporal-order and counting questions on 3 synthetic clips with known answers
   (numbered frames, a moving object), and stamp alignment.

Optional, only if a drift question stays open: Meta's `muse-inference` (Apache-2.0, ExecuTorch + Helion) or the vLLM
PR build as a black-box logprob oracle, in a GPU window.

## 11. API surface (inventoried 2026-12-18 from the official references; re-diff at phase 1)
Rules: unknown fields are ignored. A known field we can't honor → 400 naming the field and the reason. "No effect"
fields are accepted because clients send them by default, and are documented here.

**Shared by all four endpoints**
| capability | plan |
|---|---|
| sampling: temperature, top_p, top_k, min_p, seed, presence/frequency/repetition penalty, logit_bias, min_tokens, stop_token_ids | supported (device sampler); defaults = the client's, else Meta's T 1.0 / 0.95 / 64 |
| stops: OpenAI `stop`, Anthropic `stop_sequences` | supported; matched on answer text (not reasoning or tool arguments), held-back tail |
| effort: `reasoning_effort`, Responses `reasoning.effort`, Anthropic `output_config.effort`, `chat_template_kwargs` | none/minimal → low, low, medium, high, xhigh/max → xhigh; default xhigh (decision 14.4). The model has no "off" |
| structured output: `response_format` / `text.format` / `output_config.format` (json_schema, json_object) | supported: xgrammar on the `to=user` body, reasoning free; plus the template's schema line |
| tools: function/custom tools, strict, tool_choice auto/none/required(any)/named/allowed_tools, parallel off | supported. Grammar on the recipient header and the atem body; auto is lazy (lesson 6). "Parallel off" = `<\|eot\|>` forced after the first tool message. Phase 1: with tools the header is always constrained (only declared tools, `self` while the thinking budget lasts); `none` and allowed_tools render every tool (same prompt prefix) and restrict what the header may name; parameters any order (each once, required enforced) up to 4, any order/count above |
| namespaces, `defer_loading`, client-side tool search | supported natively by the template |
| media: images (data:, http(s)), video (`video_url`, `video`, `input_video`: data:, http(s)), PDF/text documents | images, video: supported. PDF → per-page text plus page images (≤ 1,024 tokens each, ≤ 100 pages) |
| extras today: `priority`, `spec: false`, `prediction` (copy drafts), `timings`, `cached_tokens`, `system_fingerprint`, `service_tier` echo | supported (port) |
| audio input or output | 400: the model has no audio |
| hosted/server tools (web search/fetch, file search, code execution/interpreter, image generation, remote MCP, hosted shell, browser/computer toolsets) | 400: needs a hosted service or sandbox; the model has no built-in equivalent |

**OpenAI chat/completions**: messages (system, developer, user, assistant, tool, function; parts text / image_url /
file / video) supported; `input_audio` → 400. Also supported: model (any name), n ≤ 8, logprobs + top_logprobs ≤ 20,
max_tokens / max_completion_tokens, stream + `stream_options.include_usage`, legacy functions/function_call,
parallel_tool_calls, prediction, service_tier. Accepted with no effect: metadata, store, user, safety_identifier
(stateless engine), prompt_cache_key (used only as a park-affinity hint), prompt_cache_retention / prompt_cache_options
(cache policy is server-wide), verbosity (no trained control), `stream_options.include_obfuscation`. 400: audio,
modalities ∋ audio, moderation (no moderation model), web_search_options.

**OpenAI completions**: prompt (string / list / token ids), n, best_of ≤ 8, echo, logprobs, stream(+usage), seed,
penalties, logit_bias, stop all supported. `suffix` → 400: the model has no fill-in-the-middle training.

**OpenAI Responses** (+ `/v1/responses/input_tokens`):
- Supported: input items message / easy message, function_call(+_output), custom_tool_call(+_output), reasoning
  (`encrypted_content` round-trips our reasoning exactly), tool_search_call/output; instructions, max_output_tokens,
  max_tool_calls (`<|eot|>` forced after N tool messages), parallel_tool_calls, reasoning.summary (raw reasoning),
  include (`reasoning.encrypted_content`, `message.output_text.logprobs`), text.format, top_logprobs,
  truncation: auto, tools function / custom / namespace / tool_search (client execution, or run by the engine: decision 14.5), full stream event set.
- No effect: metadata, user, safety_identifier, prompt_cache_*, text.verbosity, stream_options.
- 400 (stateless engine): previous_response_id, conversation, prompt (stored templates), background(+_options),
  store: true, item_reference, compaction / compaction_trigger, context_management (server-side compaction),
  additional_tools (mid-conversation tool injection has no template slot), storage_routing, access_programs, hosted-tool
  items and types (file_search, web_search, code_interpreter, image_generation, mcp, clock, programmatic calling,
  video_read).
- Supported: apply_patch, shell / local shell and computer are client-executed: exposed to the model as functions with
  their published schemas, and the calls come back as their native item types (decision 14.9).

**Anthropic Messages + count_tokens** (the current reference no longer lists temperature/top_p/top_k; older clients
send them, so they are accepted):
- Headers `anthropic-version`, `anthropic-beta`: accepted.
- Supported: max_tokens (reasoning + answer), model, system (string or blocks), stream, stop_sequences.
- Streaming: message_start; content_block_start/delta/stop with text_delta, thinking_delta, signature_delta,
  input_json_delta; message_delta (stop_reason end_turn / max_tokens / stop_sequence / tool_use, usage incl.
  cache_read_input_tokens = restored prefix); message_stop; ping; error. Each assistant message (`to=self` /
  `commentary` / tool / `user`) maps to one content block, in order.
- thinking:
  - enabled + budget_tokens: effort from the budget, plus a hard cap that closes the reasoning message with
    `<|eom|>` at the budget.
  - adaptive: effort from output_config.
  - between_tools: treated as adaptive (no trained equivalent).
  - disabled: effort low, thinking blocks returned as for any request (decision 14.8; phase 1 follows 14.8).
  - display summarized/omitted: omitted is returned as redacted, with the signature.
- tool_choice auto / any / tool / none + disable_parallel_tool_use: supported.
- tools: custom tools (input_schema, description, strict, defer_loading, input_examples appended to the description,
  eager_input_streaming: always streamed) and Anthropic-schema client tools (bash, text_editor, memory, rendered as
  functions with their published schemas) are supported. allowed_callers other than "direct" → 400 (needs hosted code
  execution). tool_search_tool_bm25/regex → run by the engine over the request's own deferred tools (decision 14.5).
  Other server tools → 400.
- Content blocks:
  - Supported: text, image (base64, url), document (PDF base64/url, text/plain, content), search_result (rendered as
    text with source and title), thinking/redacted_thinking (our signatures round-trip the exact reasoning; foreign
    ones are dropped), tool_use, tool_result (text/image/document/search_result content, is_error), tool_reference
    (loads a deferred tool), image `transformations.oversized_image` (downsize is what the processor does anyway).
  - 400: file sources (no Files API); server_tool_use and the *_tool_result blocks of server tools other than our
    tool search (phase 1: its server_tool_use / tool_search_tool_result blocks come back in the history and re-render
    as the tool_search call + output the model saw); container_upload.
  - citations: accepted, none returned (no trained citation format).
- cache_control (top level and per block, ttl): used as snapshot hints (§5), no other effect. (Phase 1: a hint is
  the end of the message holding the block; on tools or system it is the end of the system message. Overload / OOM
  answers 529 overloaded_error, Anthropic's code.)
- No effect: metadata.user_id, service_tier, speed, inference_geo. diagnostics.previous_message_id: no effect at first,
  later cache_miss_reason from our match length. container → 400.
- count_tokens: same rendering; image sizes from headers, video layout from a probe.

The gateway currently bridges `/v1/messages` to `/v1/responses` and drops `top_k` / `stop_sequences` (a hook
re-adds them). musegine serves `/v1/messages` natively and the gateway passes it straight through (decision 14.6).

## 12. What we take from qwengine
| qwengine piece | verdict | why |
|---|---|---|
| server.py (API, Scheduler, Outbox, metrics, Responses/completions) | port, split into api/ + sched.py, read line by line | model-agnostic and carries hard-won fixes (lazy auto tools, VIP rule, Responses round-trip, disconnect cancel); scheduler gains mixed steps |
| kvpool.py | adapt | keep tree, chain-hash keys, disk format, crc, LRU, writer thread, `snap_next`; new payload (NVFP4 global pages, window snapshots), extents, end-of-generation states |
| engine.py | rewrite, keeping the Request step API, park/restore, OOM/VRAM-pressure paths, warm-up | model and state are new; mixed steps are new |
| model.py, ref.py, vision_pre.py | new | Glimmer math |
| chat.py, encoding_qwen4.py | new; keep EncCache and the incremental-parser property test | channel + atem format |
| grammar.py | keep Json, mask_rows, lazy auto, compile cache; rewrite tool grammar | recipient headers + atem XML |
| spec.py | adapt | Gate, Width, Lookup/Copy, exact accept, Gumbel are model-agnostic; the cost model changes (flat verify) |
| dflash2.py | adapt the torch reference; drafter kernels rewritten in CUDA C++ | same DFlash2 family (grouped conv, candidate selector); new dims, taps 1/13/25/37/49, block 16, non-causal block, NVFP4 weights, raw-embedding input |
| kernels/sample.py | logic only, rewritten in CUDA C++ | sampler semantics with the 23-bit fix; no Triton code carries over |
| kernels moe/deltanet/qsa/hc/ple/fp8 | not used | other architecture |
| tests: api, sched, batch_sched, grammar, chat property, kvpool, outbox, slow_log, warm_kernels | adapt | fake-engine suites barely change; compile_sm120 becomes the nvcc/ptxas build gate |
| deploy: Dockerfile, try.sh (auto-rollback), canary.sh, window.sh, cutover.sh | adapt | Dockerfile adds the CUDA 13.2 toolkit (nvcc), the CUTLASS submodule and the AOT extension build |
| gate scripts (image/queue/restore, turns, colddisk) | adapt | add video, native Anthropic, agent-style restore |

**Lessons the code must keep** (from inkgine/qwengine):
1. Cache keys include the weights hash, the edit hash and FORMAT (2026-11-07: a cache file from other weights was
   served).
2. The 2026-11-28 snapshot rule: a snapshot position advances even when its write is skipped.
3. Graph captures use `capture_error_mode='thread_local'`; the disk writer makes no CUDA calls; a failed capture falls
   back to eager, never a 500.
4. Parked states are released under VRAM pressure, with an OOM restart path behind that.
5. A VIP never pauses running prefill or decode; only same-priority short-first pauses, between chunks.
6. `tool_choice: auto` is constrained lazily; a malformed call becomes text, never an empty call; reasoning is never
   banned when tools are present.
7. Pinned memory is exact-size `cudaHostAlloc`.
8. The device sampler's uniform must never round to 1.0 (23 bits). 2026-12: it emitted random tokens on ~1.5% of
   sampled steps.
9. Batched kernels offset every per-sequence buffer, and batched == alone is a standing test (2026-12-05: cross-request
   garbage).
10. Compile and capture every kernel variant at startup; a lazy JIT mid-serving stalls every stream (2026-12-10).
11. Learned cost models skip capture-time samples and cap any one sample's influence (2026-12-10: the spec-gate
    lottery).
12. Restore tests use a fresh cache dir and agent-style chats (single-message prompts are not kept, by design).
13. No CPU suites during GPU windows.
14. Free-VRAM checks count the allocator's cached-but-unused memory.
15. Edit tensors may be strided views: make them contiguous, and give the edit path its own kernel test.
16. Log the matched prefix length per request: client-side prompt rewrites (plugins that edit the system prompt) look
    like cache bugs otherwise.

## 13. Roadmap (CPU first; every GPU window takes prod down and is approved by the user on its own)
Window A is the first time any CUDA code executes, so every kernel (including the drafter, sampler and ViT kernels)
is finished and CPU-checked through its reference before A, and all kernel tests run there at once. Phases 3 and 4 are
both done on CPU before window B, so concurrency, cache and speculation share one window.

| # | phase | exit check |
|---|---|---|
| 0 | reference: `ref.py`, transformers + 1.5-delta check, BF16 streamed oracle file, edit checks (a)–(c), template/tokenizer/processor parity | §10 levels 0–3c pass; drift numbers reported; the three level-2 choices made |
| 1 | plumbing: api/openai + api/anthropic (every row of §11 has a test), chat render/parse, grammar, engine-side tool_search, sched with mixed steps, kvpool, FakeEngine suites | all CPU suites green; jinja parity corpus exact |
| 2 | all CUDA kernels (§6 #1–12) + `kref.py` references + the extension build; engine torch path from the references; DFlash-2 reference and offline acceptance from CPU-recorded taps | build gate clean; CPU engine passes the KL gate; spec targets in §9 re-set |
| 3 | paged pool, batched decode graphs, park/restore, window snapshots, end-of-generation states, disk extents, priority, preemption, batched spec + copy hybrid | CPU: warm == cold bit-exact, restore and scheduler suites, greedy spec == plain on the torch path |
| **A** | GPU window, ~75 min: build smoke, full kernel matrix + sanitizer, graph/PDL capture check, engine vs ref KL, decode/prefill baselines and peak rates, tile sweeps, 256k needle ×2, VRAM with the 2M pool, synthetic-KV decode at 1M | §10.4 passes; first numbers vs §9; ≥ 1.5 GiB free |
| **B** | GPU window, ~90 min: concurrency (8 streams, batched == alone), GPU/disk restores at 60k and 250k, agent-turn timings, spec speed and identity (B = 1..8), long-context spec, gate image + video + json + queue, priority, one 1M prefill + 2 shared-prefix needles, 30-min mixed soak | all pass; within 15% of §9 targets; 0 errors |
| **C** | release gate on the canary build (~45 min): max image → json_schema → ~178k prompt with 6 × 20k queued, 0 restarts; 5-min video; agent turns restored from SSD; VIP while busy; both API families through the gateway | all pass, then **the user says go**, then cutover.sh (auto-rollback to qwengine) |

(Phases 3 and 4 on CPU, as built: tests/test_phase3_spec.py, test_phase3_state.py, test_phase3_sched.py,
test_phase4_graph.py on the tiny target + a tiny drafter (tests/tiny.py). OOM recovery (lesson 4): a CUDA OOM in a
step releases every park and empties the allocator; the prefill chunk, which rewrote ring rows it reads, restarts
from its best restore point once, then fails alone (OutOfMemory); the decode / verify rows write only their own
positions, so they re-run once, then OutOfMemory fails the step; a drafter-round OOM makes the step plain, a park OOM
skips the park. Window B's script is tests/gpu_window_b.py: `--list`, skip without a GPU, `--tiny DIR` = a CPU dry
run of every step at toy sizes. Still GPU-only: the CUDA path in model.py and graph capture over DecodeBuf, device
sampling of verify rows (grammar rows then need their masks up front: the CPU path samples rows in order on the host).
cuda wiring: those are built (§6 "cuda wiring") and CPU-checked with emulated ops; window A's engine script is
tests/gpu_window_a_engine.py (`--list`, skip without a GPU, `--prepare` for the CPU reference tokens, `--tiny DIR`
dry run on the emulated path): load + VRAM, GEMM variant sweep, KL band, tokens vs the CPU path, batched == alone,
GPU drafter drafts == CPU drafts + code spec tok/s at B = 1 (cuda drafter; `--prepare-drafter` first), decode /
prefill speeds on synthetic KV, 256k needle x2. Window B fails fast without the GPU drafter.)

**Windows: 3 planned (A ~75, B ~90, C ~45 min; ~3.5 h of downtime in total), plus one reserve re-run of A (≤ 45 min)**
budgeted because A is the first execution of new CUDA code. Each window runs one script (`window.sh <phase>`): stop
at the first failure, failsafe timer back to qwengine. Fixes happen offline. No CPU suites run during a window.

## 14. Decisions (answered by the user, 2026-12-18)
1. **Kernels all CUDA C++, no Triton; Python host.** The faster option; build time doesn't matter as long as parity
   holds (§3.1, §10.4).
2. **Cold 1M prefill (~10–16 min) is accepted for now**, to be fixed later (§9 known regressions).
3. **No engine-injected date.** The template adds "Current date" only when a date is available (lines 196–198); the
   engine never supplies one. The caller's system prompt carries the date, as with the OpenAI/Anthropic APIs; a caller
   may pass `current_date` via `chat_template_kwargs`. The jinja parity corpus renders with `strftime_now` undefined.
4. **Default effort: xhigh** (Meta's default).
5. **tool_search runs in the engine** (Anthropic `tool_search_tool_bm25`/`_regex`, Responses `tool_search`): the
   search runs over the request's own deferred tools, the result is rendered as the tool output, and generation
   resumes in the same request (reported to the client as the server-tool call + result blocks / items).
6. **`/v1/messages` is served natively by musegine**; the gateway passes it through (no Responses bridge).
7. Earlier: the edit runs at runtime as a fused output-side projection over Meta's NVFP4 weights, never baked (§3.4).
8. **Thinking off → effort low, reasoning shown.** `reasoning_effort: none`/`minimal` and Anthropic
   `thinking: disabled` map to effort low; the reasoning is returned like any other request's, not hidden. No grammar
   ban on the reasoning channel.
9. **OpenAI client-executed built-ins** (apply_patch, shell / local shell, computer) are supported as functions with
   their published schemas, returned as their native item types.
10. **Cutover cleanup:** qwengine's weights (47 GB) and prefix cache are deleted at cutover; musegine's prefix cache is
    capped at **512 GB** with a 30 GB free floor.

## 15. Open questions
None right now.
