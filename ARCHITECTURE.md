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
- (window C fix, 2026-12-22) Pages used to reach SSD only on eviction, so after a restart the SSD held window
  snapshots but none of the pages under them, and nothing restored (window C: `src cold, cached 0 of 61356`). Now
  every SSD state (`save_state`) and every kept park also queues extents for its full pages not on SSD yet
  (`_spill_prefix`; each page is written once, and a chat's tail gives short extents). On graceful shutdown the server's
  lifespan hook stops the scheduler thread between steps, then `Engine.close` → `pool.close` pushes the kept parks to
  SSD (`release_parked`: the end-of-generation state) and waits for every queued write. compose's 60 s
  `stop_grace_period` covers that. After a crash (no close), a chat restores from its deepest mid-prompt snapshot.
  CPU test: `test_restart_restores_from_disk`.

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
                  short-first between chunks, NoRoom requeue, preemption, decode budget (MG_MIX_MS)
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
    `MG_ATTN_COOP=3` (default until decode attn r6: 4) the launcher runs coop with `csel = coop2_from` and coop2 with `csel = -coop2_from`,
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
- **fp8 prefill attention** (`MG_ATTN_FP8`, default 0 = off; CPU-built, gate clean, not yet run on the GPU; window:
  `window_fp8.sh`). Ships only if mode 1 passes the §10.4 band on every prompt below, the needles and the copy.
  - What: `attn_prefill8_kernel<QK8>` (attn.cuh) is attn_prefill_kernel<KS_PAGES> with the MMAs in e4m3
    (`mma.m16n8k32 ... e4m3.e4m3.f32`, fp32 accumulate, twice the bf16 rate on SM120). `MG_ATTN_FP8=1`: QK^T and
    P V in fp8; `=2`: P V only (QK^T stays bf16; the fallback if mode 1 fails the gate). Global layers' eager rows
    only (prefill chunks, and the rare decode group without a buffer row); the decode block (graphs, verify rows)
    and every sliding layer stay bf16. Read at every launch like the other switches; needs MG_ATTN_PREFILL_V2.
  - Scales: fixed powers of two, so each scaling is exact and nothing depends on which rows or keys share a CTA
    or tile. Q x 8: q = rms(q) x 3.87 (no gain), so |q| <= sqrt(128) x 3.87 = 43.8 -> 350 (measured max 42.7 over
    the 13 global layers, a 1.7k-token prompt); a per-row or per-head scale would only move the range, e4m3's
    relative step is the same everywhere in it. K x 32: k = rms(k) without gain, NVFP4 |k| <= 6 x e4m3(11.3 / 6) =
    12 -> 384 (measured 9.0). V x 1: v is not normed, measured |v| <= 36 (rms 0.6-1.2) -> 12x headroom below 448;
    elements under 2^-6 go subnormal with an absolute step of 2^-10, below NVFP4's own step there. P x 256: p in
    [0, 1], normal down to p = 2^-14. Scores take scale / 256, the output o / l / 256 (exact).
  - NVFP4 -> e4m3: e2m1 x e4m3 does not fit e4m3 exactly. Codes {0, .5, 1, 2, 4} times the scale are exact; codes
    {1.5, 3, 6} need up to 6 significant bits (1.5 x 1.875 = 10.1101b) and e4m3 holds 4, and the range reaches 6 x
    448 = 2688. So K / V take one RTNE rounding (relative <= 2^-4, below the e2m1 step) under the fixed per-tensor
    scale above instead of a per-tile scale: a tile scale would depend on which keys a CTA's tile holds (its last
    row), breaking chunked == whole, and cost a CTA-wide reduction. Kernel: e2m1 -> f16 with the hardware cvt (the
    CUDA-core GEMM's, now in common.cuh), times the f16 scale (exact), `cvt.rn.satfinite.e4m3x2.f16x2`.
  - Fragments: K / V sit in smem as e4m3 [64 keys][128 B] (16 KB per sub-chunk instead of 32). The P V MMA-k order is
    permuted (index.h f8_pv_key) so each lane's QK^T accumulators are its P A-fragment with no shuffle; V's B
    fragments come from ldmatrix.trans b16 plus two byte permutes (f8_vfrag); the P V accumulators use f8_o_col's
    column order. host_test emulates ldmatrix (both forms) and the e4m3 MMA on these layouts (tests/
    test_phase2_build.py::test_index_selftest). l comes from fp32 p as in the bf16 kernel.
  - Contract: `kref.attn_prefill_fp8` (G-level folds and 64-key online softmax as the kernel, psum in its lane
    order), exact up to the two dot products' accumulation order and expf; model.py's torch path and kemu use it
    under the same switch, so the CPU suites and `MG_ATTN_FP8=1 tests/kl_gate.py` run the fp8 arithmetic.
  - Sliding layers stay bf16: at 128k they are ~5% of attention MMA work (2,048 keys vs ~130k per row), their K / V
    are bf16 ring rows (no exact e4m3 path) and they are 39 of 52 layers.
  - Expected speed (not measured): the bf16 kernel runs at 146 TFLOPS, ~66% of the bf16 MMA ceiling. If the MMA part
    halves and the rest (softmax, barriers, dequant, + ~10% for the e4m3 packing) stays, a chunk takes ~0.33 + 0.37
    = 0.70 of the time: ~1.4x on the kernel (~200 TFLOPS), mode 2 ~1.2x. At 128k the 0.85 s chunk would drop to
    ~0.65 s and a cold 1M prompt from 921 s to ~700 s. More than that needs more MMA overlap per SM (a 2-m-tile
    warp, perf round 2's "not done").
  - Bit-exact properties with the flag on (CPU: phase 2 / 3 / 4 engine suites + test_cuda_wiring under
    MG_ATTN_FP8=1: 54 pass, 7 fail, each one below). Hold: chunked == whole, batched == alone, verify == single,
    spec == plain (greedy, seeded, grammar; the decode block is bf16 either way), emulated CUDA path == torch path,
    graph == eager, warm == cold for prompt-only prefixes (GPU park, SSD state with the S - 1 re-run, mid-prompt
    snapshot), drafter park / SSD restores. Relax, all from decode == prefill no longer holding:
    - warm == cold when the cached prefix holds generated tokens (end-of-generation states: kept chats, agent
      turns): their K / V came from bf16 decode rows, a cold re-prefill recomputes them in fp8
      (test_phase2_engine::test_warm_equals_cold_park / _disk, test_phase3_state::test_warm_equals_cold_park_spec /
      _disk_spec, each only its end-of-generation prompt; test_parks_released_under_pressure).
    - buffered decode == eager decode (test_phase4_graph::test_buffered_equals_eager): a decode group without a
      buffer row (no slot, or > W injected tool-search rows) rides the eager rows, so it runs fp8.
    - not a bit property: test_phase3_spec::test_grammar_spec's "n_fwd < len / 2" (its tokens / logits still equal
      spec off): the tiny random drafter sees fp8-shifted taps, so the gate picks other widths.
    When the flag ships, those checks become "same tokens up to fp8 noise" for the end-of-generation case and the
    eager decode group. Prefix-cache states written with the flag off and read with it on (or back) mix the two.
  - CPU pre-check (the fp8 arithmetic emulated by kref through the torch path, `MG_ATTN_FP8=1 tests/kl_gate.py`,
    edit on, the 7 short prompts <= 1.6k tokens; data/kl_gate_edit_fp8m1.json): PASS on every prompt, mean KL vs the
    8-seed band max: chat .104 / .117, tools .185 / .197, json .138 / .132 (the edge: limit 1.05x = .1385, above all 8
    seeds), image .111 / .123, video .145 / .172, license .297 / .308, reasoning .082 / .091; top-1 within 2 points
    everywhere. Short contexts only: with more keys per row, score noise has more distractors to promote, so the
    window's long16k / needle / copy decide.
  - Window fp8 #1 (matrix only): real-shaped cases pass; random pages mode 2 failed `close` in 1 head of 19,200
    (err 0.117): a key at p = 168 / 256, an e4m3 midpoint, rounded the other way after a last-ulp score difference
    (bf16 QK^T sums in fp32 in another order; mode 1's e4m3 products sum exactly). Not a kernel bug and not range
    (max |V8| 11): kernel and kref are equally far from an fp64 unrounded reference (rel rms .023984 both). The check
    is now `close_p8` (gpu_kernels.py: <= 0.5% heads outside `close`, each within 2 e4m3 steps of one weight, rel
    rms <= 2^-10); window_fp8.sh goes on after a matrix failure (the flag is default off).
  - Gate (window_fp8.sh): the fp8 kernel matrix cases, `--bench-fp8` (bf16 vs mode 1 / 2 at 0 / 32k / 128k / 256k),
    then the engine with MG_ATTN_FP8=1: needle (2 x 256k), `kl8` (modes 0 / 1 / 2 vs ref.py, 8 seeds, edit on: the
    7 short prompts + long16k scored on its last 2,048 positions; its ref + band come from `tests/kl_gate.py long16k
    --ref-only`, ~8 h on the CPU), `copy` (a ~60k-token record repeated verbatim, fp8 vs bf16) and prefill tok/s.
- **Prefill perf** (prefill GEMMs; CPU-built, gate clean, not yet timed; window: `window_pf.sh`).
  - Ceilings (RTX 5090, 170 SMs, 2.41 GHz boost, dense, fp32 accumulate): bf16 `mma.sync` 209.5 TFLOPS (sure: the
    spec, a published 5090 attention kernel at 92.8% of it, and our q|k|v|gate GEMM at 213 = clocks above boost);
    e4m3 419 (sure: CUTLASS's best SM120 block-scaled FP8 GEMM measures ~417 on a 5090); NVFP4 `mxf4nvf4` **838**
    (fairly sure, not measured alone: 2x FP8 as on every SM120 part, GeForce halving fp32-accumulate rates vs the RTX
    Pro 6000's 2,000 / 500; our down GEMM already runs at 723, so it is not 419, and nothing suggests 1,676 dense).
  - A 2,040-row chunk at context 0 (data from logs/gpu_profile_b2.log, 52 layers): gu 56.4 TFLOP in 146.5 ms = 385
    TFLOPS (46% of 838), down 28.2 in 39.1 = 723 (86%), q|k|v|gate 12.3 in 58.7 = 210 (100% of bf16), o 5.8 in 29.0
    = 200 (95%). gu and down run the same kernel; the difference is the grid order. CTAs were launched row block
    first (grid.x = 156 row blocks of 256), so the ~170 resident CTAs covered all of gate|up's 150 MB of weights
    (codes + scales) for about one 64-token tile, and each of the 32 token tiles re-streamed the whole matrix past
    the 96 MB L2: 32 x 150 MB = 4.8 GB of DRAM a layer = 2.7 ms at 1.79 TB/s, against 2.82 ms measured. down's 75 MB
    stays in L2, so it was compute-bound. Not the limit: smem (fragment reads ~35% of MMA time at 838), scale
    handling (pre-packed, one LDS each), the SwiGLU / amax epilogue (~5% of a CTA), waves (gu 29.4 waves, down 4.9).
  - Change: `MG_GEMM_RASTER` (default 1) puts the token tiles on grid.x for both prefill kernels (#6, #7), so the
    resident CTAs are ~5 row blocks x every token tile and each weight tile leaves DRAM once a chunk (gate|up ~0.16
    GB). `MG_GEMM_OCC2` (bitmask, 1 gate|up, 2 down; default 0): a 3-stage, two-CTAs-per-SM w4a4 kernel (125 / 128
    regs, 37.6 KB) so one CTA's barrier / epilogue / fill hides under the other's MMAs; down at two per SM is 2.45
    waves, hence per GEMM. `--bench-gemm` prints the suggested mask. Both are scheduling only: each output element is
    still one warp's ascending k-step chain of the same MMAs on the same fragments, so prefill == decode, batched ==
    alone and chunked == whole hold by construction, and no decode kernel changes (the matrix checks every switch ==
    default bit for bit, prefill rows == decode alone, and the bench == old at 2,040 rows). MG_GEMM_RASTER=0 and
    MG_GEMM_OCC2=0 restore the old kernels.
  - Expected (not measured): gu ~2.82 -> ~1.5 ms a layer (down's rate; ~80 ms a chunk), down unchanged or a few %:
    chunk at 0 ~0.31 -> ~0.245 s (~8.3k tok/s), 32k ~0.42 -> ~0.36 s (~5.7k), 128k ~0.71 -> ~0.65 s (~3.1k), cold 1M
    ~921 -> ~890 s (attention-bound). GEMM floor of a chunk at the ceilings: 67 + 34 + 59 + 28 = 188 ms; ~241 ms total
    at 86% on the FP4 GEMMs with attention and glue as now (~8.5k tok/s).
  - Not done, and why: CUTLASS SM120 block-scaled mainloop (scales could be repacked at load for the weights, but
    the activation scales come from the act-quant kernels in [T, K/16] and decode reads that layout too; it runs the
    same `mxf4nvf4` m16n8k64 with an ascending k chain, so swap-AB would keep the bits, but our hand mainloop is
    already at 86% on down; the gap was the grid, not the mainloop). q|k|v|gate / o (W4A16) sit at the bf16 ceiling:
    an exact faster form does not exist (e4m3 or fp16-accumulate MMAs change the numerics; splitting bf16 x into
    two e4m3 halves costs 2x the FP8 MMAs = the bf16 rate). Bigger chunks: once the weights leave DRAM once, a chunk's
    GEMMs gain nothing from more rows, and 2,040 keeps the attention waves exact.

- **Cold prefill** (fp8 prefill attention v2 + the cold-prompt analysis; CPU-built, gate clean, not yet timed;
  window: `window_cold.sh`).
  - Physics, exact math on this card. Global attention is 13 x 32 heads x 128 x 4 = 213k FLOP per (query, key) pair,
    x N^2 / 2 for a cold N-token prompt: 7.3 PFLOP at 256k, 29.3 at 512k, 117 at 1M. The linears are 50.3 GFLOP a
    token (q|k|v|gate 6.0 + o 2.8 bf16-activation W4A16, gate|up 27.6 + down 13.8 W4A4), not 59; sliding attention
    1.3. Ceilings: e4m3 419 TFLOPS (unmeasured here; `--bench-cold` measures every kind with `mma_peak`), bf16 210
    (our q|k|v|gate GEMM: 213), NVFP4 >= 895 (our gate|up GEMM measures 895, so 838 is not the ceiling; if the
    peak is 1,676, gate|up / down sit at ~53%). q|k|v|gate / o can't leave the bf16 rate exactly (below), so the
    linear floor is ~42 us a token for them + 25-46 for gate|up / down; today's chunk base is 120 us a token (0.245 s
    a 2,040-row chunk: GEMMs 189 ms, sliding attention 33, glue ~22).
  - Floor (attention at 419, linears at today's rates / at their ceilings) vs today (fp8 v1 at 218, measured 260k
    65 s): 256k 49 / 42 s vs 65; 512k 133 / 120 s vs ~197; 1M 406 / 380 s vs ~663 (921 measured with bf16).
    90 s at 1M is ~4x under the floor: not reachable without approximate attention.
  - What v1 lost (window fp8 #2: 218 TFLOPS = 52% of 419): attn_prefill8_kernel<true> dequantized every NVFP4 K / V
    sub-chunk in every CTA (64 cvt a thread, 255 CTAs per kv head re-doing the same work) between two barriers with
    the tensor pipe idle, and each warp's QK^T -> softmax -> P V chain ran in order (two warps per SM sub-partition,
    both barrier-locked into the same phase).
  - v2 (`attn_prefill8x_kernel`, `MG_ATTN_FP8X`: 2 pipelined, 1 two-stage, 0 = v1, 3 = ping-pong (r2, default);
    mode 1 only): per
    layer, `kv8_fill_kernel` dequantizes the context's K / V once into an e4m3 scratch (blk8: the bytes store_pages8
    writes into smem), and the attention kernel streams it with cp.async: K and V in two stages each (98.5 KB with
    the 8 group states), one barrier per 64-key sub-chunk, no conversions. Pipelined, each warp issues sub-chunk n +
    1's QK^T MMAs before sub-chunk n's softmax (SASS: the 32 MMAs sit ahead of the MUFU block; 252 regs, no spills),
    so the softmax runs under tensor work. The scratch (`MG_KV8_MB`, default 64, caching allocator; 512 B a key per
    sequence) holds a piece of P keys per sequence (a multiple of the 4,096-key group: 128k at one sequence); longer
    contexts take one fill + one attention launch per piece, the row state carrying over in row_ws (each CTA resets it
    in the piece holding its first group, writes its output in the piece holding its last). Model.py passes the
    eager groups as a host table `kvs` (first row, keys); without it, when the scratch can't hold one group per
    sequence, can't be allocated, or the stream is capturing, the op runs v1.
  - Bits: per warp v2 runs v1's arithmetic (the same qk8 / softmax_pv8, split from attend_chunk8, on the same smem
    bytes; the flattened loop visits v1's sub-chunks with v1's resets and folds, CPU-simulated over 3,000 random
    contexts and piece sizes), so outputs equal v1 bit for bit and v1's FP8 gates (kl8, kl8long, needle, copy) carry
    over. Matrix: fp8x 1 / 2 == fp8 whole, chunked, two sequences in one call, 4,096-key pieces; bench: == at every
    context.
  - Expected (not measured): v2 ~330-370 TFLOPS (MMA-bound with the softmax hidden; the barrier and one sub-chunk of
    pipeline fill per CTA remain). Cold 256k ~52 s, 512k ~147 s, 1M ~460 s (+~3% at 1M for kept chats, below).
  - W4A16 (q|k|v|gate 59 + o 29 ms a chunk, at the bf16 rate): no exact faster form. x is bf16 (8 significant bits)
    and e4m3 holds 4; W = e2m1 x e4m3 per 16 needs 6 bits as e4m3 (as K / V above); the mixed f8f6f4 MMA keeps W
    in e2m1 but its block scales are ue8m0 per 32, and the e4m3-per-16 weight scale can't fold into A (it varies with
    n). Splitting x into two e4m3 halves costs two FP8 MMAs = the bf16 rate. Measured inexact variants (CPU, real
    weights of layers 3 / 25 / 51, 1,200 real residual rows; rel rms error of the q|k|v|gate output vs W4A16; bf16
    rounding of x itself is 0.0011-0.0017): e4m3 x (per-token scale) with exact W 0.016-0.025 (no MMA runs it); e4m3 x
    and e4m3 W (plain e4m3 MMA, 2x) 0.022-0.033, worth ~44 ms a chunk (256k -5.6 s, 1M -22 s) but needs its own KL
    gate and 2x the weight bytes or an in-kernel convert; NVFP4 x (W4A4 like gate|up, 4x) 0.051-0.097. Not built.
  - Overlap (chunk n + 1's GEMMs under chunk n's attention, or attention beside another layer's GEMM): both are
    tensor-bound at 85-100% of their pipes, so a second stream only fills the gaps (attention's 3 waves are exact,
    PDL already overlaps prologues); a few % for two in-flight chunks' workspaces and a wavefront schedule. Not done.
  - Bigger chunks when alone: no gain. The GEMMs already read the weights once a chunk (raster) and run at 890-895 /
    210 TFLOPS, attention and glue scale with rows, and 2,040 rows = 3 exact attention waves (4,080 = 6).
  - Cold e2e trace: no host gap (meta staging waits only for the step before last; snapshot SSD writes are async:
    host copy on a side stream + a writer thread). Kept chats cut a 64-row chunk every 16,384 tokens (8 x 2,040 +
    64); at long context that chunk costs one attention wave (16 CTAs, one CTA's full time on 170 SMs: ~1/25 of the
    attention per 16k), but 16,384 rows need 24.1 waves anyway, so it is the wave tail, not the cut. Recovering it
    needs a split-K fp8 path for small chunks (also the prompt's last chunk and 512-row mixed chunks). Not done.
  - Also: `mma_peak` op (bf16 / e4m3 / mxf4nvf4 MMA loops), `--bench-cold`, gpu_window_b.py step `cold` (TTFT at
    64k / 256k / 512k / ~1M, kept chats -> data/window_cold.json).

- **Cold prefill r2** (fp8 prefill attention at 50% of the e4m3 peak -> ping-pong warpgroups; CPU-built, gate clean,
  not yet timed; window: `window_attn8.sh`).
  - Measured (window cold): mma.sync peaks bf16 256, e4m3 510, nvfp4 2,036 TFLOPS; fp8 v2 (`MG_ATTN_FP8X=1`) 255 =
    50% of e4m3 at 32k-512k, v2 pipe 243. Cold TTFT 64k 9.8 s, 256k 61 s, 512k 186 s, 1M 600 s; at 1M global
    attention is ~85% of it.
  - Where the other 50% went (per SM sub-partition = warps w and w + 4, per 64-key sub-chunk): each warp issues 64
    m16n8k32 MMAs (~28 pipe cycles each at 510: ~1,800 cycles a warp, ~3,600 for both) and ~750 other instructions
    (32 ldmatrix, softmax ~450 with 34 expf at ~8 SASS each, P -> e4m3 16 cvt, o rescale 64 FMUL, V permutes 64).
    So issue (~1,500 of 3,600 slots), MUFU (~550 cycles), registers (no spills), smem (swizzled ldmatrix, 16 KB a
    sub-chunk from L2) and cp.async are not the limit. The limit is ordering: mma.sync issues in order, so a warp
    sits on its MMAs until they are queued and only then runs its softmax, which needs all 32 QK^T results; the CTA
    barrier per sub-chunk keeps both warps of a sub-partition in the same phase, so the tensor pipe idles while both
    run their softmax (about as long as it runs: the measured 50%). v2 pipe issued the next QK^T before the softmax: same in-order
    stall, one more score tile of registers, so slower. And ptxas wrapped each of the softmax's 34 expf in its own
    branch (the `live && s != -inf ? expf : 0` guard; BSSY / BRA per exp in the SASS), so the exps ran one latency
    chain at a time.
  - Change 1, ping-pong (`attn_prefill8pp_kernel`, `MG_ATTN_FP8X=3`, the new default; 1 / 2 / 0 keep v2 / v2 pipe /
    v1): FlashAttention-3's ping-pong on mma.sync. Warps 0-3 and 4-7 (one of each per sub-partition) take turns on
    the tensor pipe through two named barriers (bar.sync / bar.arrive, 256 threads); a turn = QK^T of sub-chunk i +
    P V of sub-chunk i - 1 (64 MMAs), and the other group runs its softmax and folds meanwhile. No CTA barrier per
    sub-chunk. Warpgroup 0 issues the cp.async loads at the start of its turn i (K i + 1, V i into the stages the
    other group left in its turn i - 1) and waits for them before its turn i + 1, after which the other group reads
    them; same 98.5 KB of smem. Per warp: the same qk8 / softmax8 / pv8 / folds / resets in v2's order (QK^T i moves
    ahead of P V i - 1 and touches no state), so outputs equal v1 / v2 bit for bit. tests/test_fp8_attn.py::
    test_pingpong_schedule replays the barrier order: arrivals balance syncs, every turn's stages hold its sub-chunks.
  - Change 2, branch-free exps (softmax8, so v1 / v2 / 3 all get it): `expf(live ? s - m : -inf)` and `expf(m_old ==
    -inf ? -inf : m_old - m)`. CUDA's expf maps -inf to +0 exactly (FFMA.SAT range clamp, ex2(-inf) = 0, read off the
    SASS), so the values equal the guarded forms bit for bit; the 32 exps now sit in one straight block.
  - Not done: exp2 with log2e folded into the q scale and ex2.approx instead of expf (changes every p, so kref and the
    gates; with the softmax under the other group's MMAs the ~190 saved issue slots a sub-chunk buy nothing);
    skipping the o rescale when the max holds (bit-exact, 64 FMUL, hidden the same way); larger Q tiles per warp (254
    registers already); a TMA / producer warp (sm_120a has TMA and setmaxnreg, both compile, no wgmma; loads are ~32
    cp.async a warp per sub-chunk of ~750 instructions).
  - Expected (not measured): ~380-420 TFLOPS at >= 32k (tensor pipe busy but for turn hand-offs and the folds every
    512 keys). At 400: attention 7.3 PFLOP at 256k 29 -> 18 s, 1M 117 PFLOP 459 -> 293 s: cold 256k ~51 s, 512k
    ~145 s, 1M ~435 s. Numerics unchanged (outputs == v1), so the fp8 gates carry over; the window re-runs them only
    with MG_ATTN8_GATES=1. Prod compose pins MG_ATTN_FP8X=1: set 3 after the window.
  - Measured (window r2): fp8x 3 313 TFLOPS at 32k-512k (v2 293, pipe 307; peaks e4m3 507, bf16 254); the
    branch-free exps alone took v1 221 -> 288, ping-pong added ~7%. Cold TTFT 256k 56.1 s, 1M 505.6 s.

- **Cold prefill r3** (CPU-built, gate clean, not yet timed; window: `window_attn8.sh`, all exact).
  - Why ping-pong gained only 7% (hypothesis, tested by the window): during a turn only one warp per sub-partition
    issues MMAs, and qk8 runs each score tile's 4-deep accumulate chain nearly back to back (SASS: 2-8 MMAs between
    dependent ones), so if one warp can't keep the pipe full on short chains the turn is latency-bound; in v2 both
    warps issued at once and covered each other. `--bench-cold` now measures one e4m3 warp per sub-partition with
    8 / 4 / 2 / 1 chains (mma_peak kinds 3-6), which settles it.
  - fp8 (`MG_ATTN_FP8X` 4 / 5, default 5; 3 = r2): turn8 interleaves QK^T i and P V i - 1 k-step by k-step (8 QK^T +
    8 P V MMAs per step; every accumulator keeps its MMA order); 5 also skips the o rescale when every live row's
    max held (alpha == 1: o x 1 == o; warp vote). Not done: two Q tiles per warp (o alone would take 128 of 255
    registers), setmaxnreg (compiles on sm_120a, but both warpgroups are consumers with the same needs; no producer
    to take registers from), a third warpgroup (12 warps x 8.3 KB of group state = 100 KB of smem, 170 registers),
    K / V layout (swz8 puts the 8 rows of every ldmatrix phase in 8 different 16-byte chunks: conflict-free).
  - Sliding prefill (bf16 ring, 39 layers, 32.9 ms a 2,040-row chunk at >= 2k context = 81 TFLOPS, 32% of bf16):
    attn_prefill_kernel<KS_RING> loaded K / V with plain loads between two barriers (each thread's 8 loads, then
    the stores, the tensor pipe idle), and attend_chunk had the same per-exp branches. Now (`MG_ATTN_RING_PF`,
    default 1) K / V stream by cp.async in the same 32 KB: V of sub-chunk n lands under its QK^T, K of n + 1 under
    its softmax + P V (attend_chunk split into qk16 / softmax_pv16, same ops), and attend_chunk's exps are branch
    free (all bf16 attention kernels: same bits, so decode == prefill holds). Ping-pong for bf16 not done: its MMA
    work per sub-chunk is twice fp8's for the same softmax, so the lockstep loses less, and r2 showed the exps and
    stalls were the bigger part. Expected ~81 -> ~140-170 TFLOPS: ~33 -> ~17 ms a chunk (ctx 0 chunk 211 -> ~200
    ms; ~2 s at 256k, ~8 s at 1M).
  - Expected fp8 (not measured): 5 vs 3 +5-15% if the latency hypothesis holds (~330-360 TFLOPS); 1M ~505 -> ~460 s.
  - Waves: the ping-pong and sliding kernels run one 256-thread CTA per SM (99 KB smem, 254 registers); a 2,040-row
    chunk is 255 CTAs x 2 KV heads = 510 = 3.0 waves on 170 SMs, also per key piece (each piece is one launch).
  - Measured (window r3): one e4m3 warp per sub-partition reaches 506 / 495 / 455 TFLOPS with 8 / 2 / 1 chains, so
    the chain-latency hypothesis was wrong; fp8x 4 / 5 no gain (code default back to 3); sliding cp.async x1.10.

- **Cold prefill r4** (measurement, not speed; window: `window_ncu.sh`).
  - Nsight Compute 2026.1.0.9 (CUDA 13.2 redist tarball, sha256-checked) under third_party/ncu (gitignored); no pip
    wheel exists. The window profiles one launch each (`gpu_kernels.py --ncu-target`): fp8 ping-pong at 128k, sliding
    at 32k, gate|up W4A4 and q|k|v|gate prefill GEMMs, `--set full` -> logs/ncu_*.ncu-rep / .txt / _raw.csv.
  - Blocked as is: the driver has RmProfilingAdminOnly: 1, and windows run as uid 1000, so ncu would fail with
    ERR_NVGPUCTRPERM; the script detects it and skips. To open it (user's call): `echo 'options nvidia
    NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-profiling.conf`, `sudo update-initramfs -u`,
    reboot (or reload the nvidia modules); or run that one step as root.
  - Fallback, always run: `MG_ATTN_PROF=1` launches clock()-instrumented instances of the ping-pong (`attn_prefill8pp_
    kernel<4>`) and sliding (`attn_prefill_kernel<KS_RING, false, true, true>`) kernels (prod instances unchanged, 254
    registers, no spills); lane 0 of each warp adds per-phase cycles into a device array read by the `attn_prof` op.
    `--attn-prof` prints cycles per warp per sub-chunk by phase (wait for turn / load issue / turn / folds / softmax;
    sliding: wait K, V issue, QK^T, wait V, K issue, softmax + P V) next to the MMA-only cycles at the measured peak
    -> data/gpu_attn_prof.json. GEMMs have no instrumented build (ncu only).

- **Cold prefill r5** (from the r4 clock() profile; CPU-built, gate clean, not yet timed; window: `window_attn8.sh`,
  now with `--attn-prof`; all exact).
  - Measured (r4, cycles per warp per 64-key sub-chunk): ping-pong 128k 6,262 (MMA-only 2,016 a warp, 4,032 the
    sub-partition): turn 3,330, softmax 1,409, load issue 740 (group 0 only: ~1,480 there), folds 672, wait 66.
    Sliding 32k 18,354 (MMA-only 3,818): folds / prologue / epilogue 4,996, softmax + P V 4,794, QK^T 3,264, V issue
    2,650, K issue 2,625.
  - Readings: group 0 issued its loads between its barrier and its turn, so for ~1,480 cycles a sub-chunk neither
    group issued MMAs (the turn time also holds the other group's queued MMAs draining, so the pipe-busy share is
    4,032 / 6,262 = 64%, the measured 62% of peak). Every fold / epilogue did load -> store per element through a
    pointer the compiler can't disambiguate: one serialized round trip per element, 64 per fold (L2 for row_ws,
    which sliding layers fold into every 512 keys) and 32 per output row; the fp8 smem state was also 8-way bank
    conflicted (row stride 128 floats, a lane's columns differ only in t). Sliding issue: kv_src re-read pos /
    row_slot from global (the cp.async asm's memory clobber blocks hoisting) and took an int64 modulo per copy.
  - Changes: (1) `MG_ATTN_FP8X=6`: loads leave the turn path, split by group (group 0 K i + 1, group 1 V i + 1, each
    after its own turn and arrive; the r2 hazards hold, test_pingpong_schedule[ls] replays them with copies in
    flight until the issuer's wait). (2) fold_into_smem and the prefill epilogues (out_row) load a batch of values
    before storing (all kernels; same arithmetic). (3) fp8 group states swizzled (column c ^ 16 (row & 1)) and folded
    with float4 (conflict-free; fold_smem_smem<D, true> reads them). (4) Sliding cp.async with the per-CTA values
    hoisted and one modulo per sub-chunk (issue_ring1_async; same source rows).
  - Expected (not measured): ping-pong 6 ~350-390 TFLOPS; sliding ~18.4k -> ~10-11k cycles a sub-chunk (~1.7x,
    ~33 -> ~19 ms a chunk). --attn-prof profiles 3, 6 and sliding.
  - Window r5: fp8x 6 failed chunked == whole / two sequences (277-16,256 elements; whole passed): group 1 copied
    V i + 1 over V i - 1 right after leaving turn i, while its slower warps (a warp without a row skips the MMAs:
    partial CTAs, which whole runs of 8-row multiples don't have) were still in that turn's P V. Fix: a group-1
    barrier (bar 3, 128 threads) before its V copies; K needs none (K i - 1 was last read in turn i - 1). The replay
    test now models warps leaving a turn at different times and fails on the r5 order
    (test_pingpong_schedule_catches_r5_race). window_attn8.sh leaves matrix-failed fp8x variants out of the bench.
  - Window r5b (rebuilt .so): fp8x 6 still failed with the same counts (deterministic, so not that race) and gained
    ~0.7% (13,101 vs 13,191 us at 128k): deleted (kernel instances, switch, tests, bench rows). fp8 3 / 4 / 5 flat at
    322-326 TFLOPS, 3 kept. Sliding cp.async x1.18-1.20 (94 / 124 TFLOPS). Cold 256k 51.3 s, 1M 482.9 s. Sliding
    phases: QK^T 25%, softmax + P V 30%, folds / prologue / epilogue 28% (4,556 cycles a sub-chunk), V issue 10%, K 6%.

- **Cold prefill r6** (sliding folds; CPU-built, gate clean, not yet timed; window: `window_attn8.sh`; exact).
  - What the 28% was: sliding layers have G = 1, so every 512 keys the PF kernel folded the split into a group state
    in smem and that group state into the row state in row_ws (global, 34 MB at a 2,040-row chunk, often missing
    L2): ~5 global read-modify-write passes of 8 KB per warp per row block, the row state's reset (2,080 global
    stores a warp) and the epilogue's reads of it, all on each warp's path between sub-chunks (the clock() phase
    also absorbs the P V MMAs draining at each fold, which read o).
  - Change (PF kernel, used when G == 1): the row state lives in the warp's smem state (8.3 KB, the old group-state
    slot) and the one-split group state in registers: fold_into_reset applies fold_into_smem's operations to a reset
    state (o 0, m -inf, l 0) in place, then fold_into_smem folds it into the smem row state, which the epilogue
    reads. Same folds, same order, same values: same bits (matrix: ring PF == plain loads == decode). No global
    traffic but the output.
  - Expected: phase 6 from ~4.6k to ~1-1.5k cycles a sub-chunk, sliding ~124 -> ~150 TFLOPS at 32k (~33 -> ~26 ms
    a chunk at the r3 baseline, more with r5's gains).

- **Cold prefill r7** (fp8 global prefill attention; CPU-built, gate clean, not yet timed; window: `window_attn8.sh`,
  which now also runs the fp8 gates: 7 changes numerics).
  - Measured before (r6): ping-pong ~322-326 TFLOPS = 64% of the measured e4m3 `mma.sync` peak (510), flat across
    contexts; variants 4 / 5 / 6 within +-1%.
  - SASS instruction mix of `attn_prefill8pp_kernel<0>` (fp8x 3), per warp per 64-key sub-chunk, unmasked path: turn
    235 (64 QMMA.F32, 32 LDSM, 64 PRMT for the V fragments, ~75 address / barrier); softmax8 663 (34 MUFU, 136 FFMA,
    164 FMUL, 106 FADD, 102 FSEL, 38 FMNMX, 34 SHF, 16 F2FP, 8 PRMT, 8 SHFL: each expf is 8 instructions, the o
    rescale is 64 FMUL + 64 FSEL for the live select, the scale multiply 32 FMUL); group-0 loads ~175 (8 LDGSTS + ~165
    address / predicate incl. LDC of kv8_k0; ~88 averaged over both groups); folds + resets ~70 amortized. ~1,060 a
    warp, 6% of them MMAs.
  - Issue-slot math per sub-partition per sub-chunk (2 warps, one in its turn while the other runs its softmax):
    ~2,120 issue slots, MUFU 68 x 8 = 544 cycles, ALU pipe (FSEL / FMNMX / SHF / PRMT / LOP / F2FP) ~1,100, FMA pipe
    ~800, against 4,008 tensor cycles at the measured peak and 6,122 measured. The two warps do share the dispatch
    port and MUFU, but at ~35% / ~9% busy: not issue-bound and not MUFU-bound. What binds is each warp's serial chain
    (turn + folds + softmax + group 0's loads ~ 3,500 cycles for group 0 vs the other group's 2,004-cycle turn: the
    profile's turn 3,280 / softmax 1,415 / folds 620 / loads 724), so the pipe idles, and the MMA rate itself.
  - The bigger finding: 510 is GeForce's fp32-accumulate rate, half the f16-accumulate rate (RTX Blackwell whitepaper:
    5090 FP8 419 vs 838 dense TFLOPS at boost; the same 2:1 the bf16 GEMMs sit under at 254). So ping-pong ran at ~32%
    of the tensor pipe's fp8 peak. `--bench-cold` now measures it (mma_peak kind 7, e4m3 with f16 accumulate).
  - Change 1, `MG_ATTN_FP8X=6` (exact, == 3 bit for bit): K / V by bulk copies. kv8_fill_kernel<HM> writes the
    scratch head-major in the smem layout (row kp - k0 of head h at ((j nkv + h) P + kp - k0) x 128, chunks at swz8;
    kp & 7 == (kp - k0) & 7 since pieces start at multiples of 4,096), and zero-fills the rows of a covered sub-chunk
    past a sequence's keys, so a sub-chunk of one head is 8 KB contiguous: one `cp.async.bulk` per K / V. Thread 0
    issues each batch (prologue K 0; K i + 1 / V i at group 0's turn i) with `mbarrier.arrive.expect_tx` on mbar[b &
    1]; both groups `try_wait.parity` batch nw ((nw >> 1) & 1) before turn i (group 1's wait is already complete; it
    is the acquire). The loads leave every warp's chain but warp 0's (~70 instructions there, incl. the proxy
    fence). Keys a CTA can't see now carry real (finite) scratch rows instead of zeros: masked to p = 0, so the bits
    are unchanged (P8 = +0 times finite V). tests/test_fp8_attn.py::test_pingpong_bulk_mbarriers replays the parity
    scheme with copies landing at issue and group 1 waiting as late as the barriers allow.
  - Change 2, `MG_ATTN_FP8X=7` (6 + new numerics, `kref.attn_prefill_fp8(fast=True)`, `kref.attn_fp8_fast()` makes
    the torch / emulated paths follow it): QK^T as `mma...f16.e4m3.e4m3.f16` (qk8h: f16 accumulators, rounded each
    k32 step), K x 4 instead of 32 so |raw| <= 32 |q.k| stays far below 65,504 for every row of this model (q =
    rms(q) x 3.87 and k = rms(k) fix the L2 norms at 43.8 / 11.3: worst ~22k incl. NVFP4 / e4m3 rounding; the
    full-range random pages case is out of that range and doesn't run 7). softmax8f works in log2 units on the raw
    scores: m = max(m, max raw x c2), c2 = scale log2(e) / 32; alpha = 2^(m_old - m), spelled 1 when the max held (and for a
    row with nothing yet), so o x 1 / l x 1 + 0 are exact, a sub-chunk a row can't see is a no-op whatever MUFU gives
    for 2^0 (chunked == whole), and there are no live selects; the o rescale is skipped when a warp's alphas are all
    1; P = 2^fma(raw, c2, 8 - m) = 256 p (the P scale rides in
    the exponent; l carries it, out = o / l); psum by a tree; MUFU ex2.approx. Folds use 2^ (fold_ml<L2>, 2^0 spelled 1 for the same reason). P V
    stays fp32-accumulate (long sums of small p). 231 SASS instructions for the softmax, + 64 FMUL when a max moved (was 663), turn 248 (32 of
    the 64 QMMAs at twice the rate: 1,503 MMA cycles a warp at peak, was 2,004).
  - Accuracy (CPU, kref): fast vs the bf16 contract 0.026146 rel rms vs 0.026137 for mode 1 (test_close_to_bf16_contract
    holds it within 1.1x); the f16 sums add ~10x less error than the e4m3 rounding of Q and K. The GPU gates (needle,
    kl8, kl8long 16k / 64k / 128k, copy) run in the window with fp8x 7. Relaxations: as mode 1 (decode stays bf16);
    a fallback to attn_prefill8_kernel (scratch can't be allocated / graph capture) runs mode 1's numerics.
  - Per warp per sub-chunk now ~570-630 instructions (was ~1,060); per sub-partition ~1,200 issue slots vs 3,006
    tensor cycles at peak. Expected (not measured): if the chain still binds as in r6 (turn ~1.6x its MMA time),
    ~3,800 cycles a sub-chunk vs 6,122: ~450-520 TFLOPS in v1-FLOP terms (x1.4-1.6); cold 1M ~481 -> ~330-370 s.
  - Not done: V stored transposed in the scratch so P V's B fragments come from plain ldmatrix (drops the turn's 64
    PRMT; needs the f8_pv_key order in the stored rows); P V in f16 per sub-chunk (2x for the other half of the MMAs,
    but needs a P scale that can't overflow 64 keys x 256 x max|V| and +64 conversions); dropping the 512-key splits
    for a single running state (folds ~10% of the r6 profile; changes the split contract, and pieces would carry the
    raw state). ILV / SKIP not combined with 7.

- **Cold prefill r7b** (after window r7; CPU-built, gate clean, not yet timed; window: `window_attn8.sh`).
  - Window r7 (measured): f16-accumulate e4m3 peak 1,018 TFLOPS (2x 511); fp8x 6 == 3 bit for bit at 325 TF (bulk
    loads alone ~0); fp8x 7 406-413 TF (x1.27 over ping-pong); cold 256k 45.7 s, 1M 400 s (was 51 / 481). Gates
    with 7: needle, copy, kl8long 16k / 64k / 128k pass (0.614 / 0.086 / 0.0066 vs noise 0.628 / 0.088 / 0.0077);
    kl8 license fails (0.3267 vs noise 0.3083 x 1.05; mode 1 had 0.2874), the other 6 short prompts pass (7 vs mode 1:
    3 lower, 4 higher). The matrix's fp8x 7 checks never ran: cached references (data/gpu_ref) predated r['f8f'].
  - Why: kref fast reproduces the GPU (7 vs v1 rel rms 4.9e-3 predicted, 5.05e-3 measured at ctx 0), so the f16
    model is right. On model-shaped rows 7 moves 0.0008 rel rms from mode 1 (all of it the f16 sums; K x 4 and exp2
    0.00003) with the same distance to the bf16 contract (0.02525 both): a different error, not a larger one. Per-k32
    f16 accumulators summed in fp32 (the suggested fix) only take 0.0008 -> 0.0006 for +192 instructions a sub-chunk
    (128 conversions + 96 FADD; no f16 + f16 -> f32 instruction exists), pairs 0.0007 for +64: not worth it.
  - Change: `MG_ATTN_FP8X=8` (VAR bit 5, I8): QK^T as `mma...s32.s8.s8.s32`, GeForce's other full-rate path (same
    2x as f16 accumulate), exact integer sums. Q per row (token, head): Qi = s8(q x fp32(127 / amax)) (load_qi8; the
    row's amax by two shuffles); K = s8(k x fp32(127 / 12)) in kv8_fill_kernel<true, 2> (|k| <= 12 for this model's
    rms-normed keys; saturating); raw (exact in fp32) -> softmax8f with a c2 per row = fp32(scale) fp32(log2 e /
    KI8) x fp32(amax / 127). Everything after the scores is 7's. kref `attn_prefill_fp8(i8=True)` /
    `attn_fp8_i8()`. CPU accuracy vs the bf16 contract: 0.0225 / 0.0227 vs mode 1 0.0253 / 0.0258 (seeds 3 / 7;
    test_close_to_bf16_contract now requires i8 < mode 1): the finer per-row Q steps beat e4m3's 3-bit mantissa and
    nothing is rounded in the sums. `--bench-cold` adds the s8 peak (mma_peak kind 8) and "pp bulk s8qk"; the matrix
    runs 7 and 8 against their krefs with chunked / two sequences / pieces exact; --attn-prof adds 8; the window
    takes 8 for the engine runs and gates (else 7).
  - Harness: get_ref tags each cached reference with a hash of its ref() source and recomputes on a mismatch (the
    three fp8 caches were rebuilt with --prepare -k fp8).
  - VRAM (free 0.50 GiB in kl8long / copy with 7 vs 1.45 in window fp8): not 7. The drop is already there in window
    cold (FP8X=1) after the needle (2.6 vs 3.54 GiB): it came with the v2 scratch, which was allocated at P x 512 B a
    key x sequences, a size that changes with the context in 2 MB steps (likely cause, unverified: the caching
    allocator holding many sizes). The scratch is now always the MG_KV8_MB cap (64 MB): one block, reused (layout unchanged, P x per_key
    <= cap). Expected back to ~1.45 GiB; the window's free-memory lines confirm.

- **Cold prefill r7b gate** (window `window_kl8long.sh`: fp8 matrix cases + kl8long only). Window r7b: s8qk 409 TF
  (f16qk 413; s8 peak 1,018 TOPS), cold 256k 45.8 s / 1M 401 s with 8, VRAM floor back to 1.38 GiB; gates with 8:
  kl8 all 7 pass (license 0.2646 vs noise 0.3083), needle / copy pass, kl8long 64k 0.0615 vs noise 0.0531 (fail),
  16k / 128k pass. The 64k band itself had moved 0.136 / 0.0876 / 0.0531 over three windows: the ~64k / ~128k texts
  were rebuilt each run from the repo's changing source. Now: frozen in data/kl8long_docs.json (65,034 / 127,467
  tokens; gitignored, built once by `_long_docs`), 8 nudge seeds (was 4), and fp8x 3 / 7 / 8 scored against the same
  band in one step (MG_KL8LONG_FP8X; mean_pct = share of seeds with a lower mean KL); mode 2 dropped from this step.

- **Cold prefill r8** (exact only: no output bit changes; CPU-built, gate clean, not yet timed; window: `window_attn8.sh`,
  no accuracy gates). Prod compose runs fp8x 7 since 12-21 (user OK); the code default stays 3.
  - Measured before (r7 / r7b --attn-prof, cycles per warp per 64-key sub-chunk at 128k): 3: turn 3,280 vs 2,005
    MMA-only, softmax 1,415, folds 620, loads 724, wait 65: turn-bound (cycle ~ the two groups' turns). 7: turn 1,945
    vs 1,473, softmax 1,154, folds 577, loads 389, wait 605: chain-bound (the group's own turn + softmax + folds). The
    fold phase is ~0 on 7 of 8 sub-chunks (just the bar.arrive), so a split fold costs ~4,600 cycles for ~260
    instructions: it reads o right after the warp's turn queued its 32 P V MMAs and waits for them to drain
    (inferred, not measured directly; DEFER below tests it).
  - VT (VAR bit 6): kv8_fill_kernel<true, KQ, true> writes each V sub-chunk transposed (index.h f8_vt_off: 128 d
    rows of 64 B, even d first, segment = key / 16 xor (d / 4) & 3, the P V MMA-k order inside a segment; a fill block
    is one sub-chunk of one head, so it transposes through 8 KB of smem and stores 16 B a thread). pv8t then takes each
    B pair from one non-trans ldmatrix at f8_vt_row, the registers pv8 built from ldmatrix.trans + 4 PRMT. SASS: the
    turn falls from 199 to 127 instructions (64 QMMA, 32 LDSM with immediate offsets, 31 other; no PRMT), same in the
    f16qk turn (200 -> 131). Same MMAs on the same accumulators in the same order.
  - LEAN (bit 7, softmax8 only): on a fully visible sub-chunk every raw score is <= 128 x 448^2 (finite in fp32), so
    mnew is finite, every row is live and the live selects are identities: dropped (static FSEL 308 -> 170). Same
    values for finite Q / K (an all-NaN row is NaN either way).
  - DEFER (bit 8): at a split boundary the next sub-chunk's softmax runs first, FRESH (on m -inf / l 0, o untouched,
    m / l returned), then the previous split's fold, the group fold / resets in their usual order, reset o (+0, what
    the rescale of a reset o gives) and the fresh m / l. The fold's wait for the P V drain now sits behind ~1,200-1,400
    cycles of softmax.
  - MG_ATTN_FP8X: 9 = 6 + VT + LEAN (VAR 200, == 3), 10 = 7 + VT (88, == 7), 11 = 9 + DEFER (456, == 3), 12 = 10 +
    DEFER (344, == 7); --attn-prof instances 204 / 92 / 460 / 348. 254 registers, no spills.
  - Bits, CPU: host_test test_f8_vt (every k-step, chunk and lane: the VT registers == ldmatrix.trans + f8_vfrag of
    the swz8 rows; f8_vt_off a bijection on 8 KB; each 8-lane ldmatrix phase hits 8 distinct bank groups; fails on
    mutated layouts), test_fp8_attn::test_lean_softmax_selects_are_identities, ::test_deferred_split_fold_is_exact
    (the kernel loop's state flow replayed in fp32 both ways, 300 random runs a mode, mid-split / mid-group starts,
    partly / not visible sub-chunks; fails on a fresh softmax that rescales the old o, or a dropped group fold). GPU:
    the matrix runs 9 / 11 == v1 and 10 / 12 == 7 (whole, chunked, two sequences in one call, 4,096-key pieces); the
    bench checks the same per context and writes suggested_fp8x_prod (the fastest of 7 / 10 / 12 that equal 7).
  - Expected (not measured; the bottleneck is inferred from clock() laps, not proven): 9 / 11 ~325 -> 340-390 TF
    if part of 3's turn excess is its own PRMT / address stream, ~0 if it is the fp32-accumulate QMMA issue itself. 10
    ~413 -> 420-440 TF, 12 ~440-480 TF if the fold drain explains the fold phase. Cold with prod numerics (7: 256k
    45.7 s, 1M 400 s): ~-2 s at 256k, ~-20-45 s at 1M if 12 lands at 440-480. Sliding unchanged.
  - Not done: 128-key sub-chunks per turn (scores 32 -> 64 registers at 254 used: spills); the sliding kernel's V
    transpose (bf16 ldmatrix.trans is native: no permutes to remove) and bulk K / V copies (a linear bulk copy can't
    produce the swz chunk swizzle, and padded 272-byte rows push the 99 KB smem past 101,376; sliding is ~2-5% of a
    long cold prompt); skipping the first split fold into a reset group state (fold_into_reset-style: saves only the
    group-state loads, and o = -0 would need the exact ops anyway).
  - Window r8 (measured): matrix all pass (9 / 11 == v1, 10 / 12 == 7). VT +1.5-3%: 9 336 TF vs 326, 10 419 vs 413;
    DEFER nothing (12 418). Cold with 10: 256k 45.4 s, 1M 395 s. Prod compose -> MG_ATTN_FP8X=10.
  - Also fixed here (found in r9): kref.attn_fp8_fast() only took MG_ATTN_FP8X=7, so the CPU torch / emulated paths
    ran mode 1's numerics under 10 / 12; now 7 / 10 / 12 / 13 (test_fp8x_numerics_follow_the_kernels).

- **Cold prefill r9** (new numerics; CPU-built, gate clean, not yet timed; window: `window_attn9.sh` with the gates).
  - What's left at half rate in 10: P V (32 of the 64 MMAs a turn, fp32 accumulate at 510; QK^T is already f16
    accumulate at 1,018).
  - MG_ATTN_FP8X=13 (VAR 600 = 10 + bit 9 PVH; --attn-prof 604): pv8th runs pv8t's MMAs as `mma...f16.e4m3.e4m3.f16`
    from 0 per sub-chunk (16 x 2 registers); the partial goes into the fp32 o as o = fma(f32(part), 2^u, o) at the
    start of the next softmax (before its rescale), or before a fold when the sub-chunk closed a split, so the add
    doesn't wait right after the turn. f16 range: P = 256 p and a sub-chunk sums up to 64 keys, so |P V| reaches 64 x
    256 x 448 = 7.3M for e4m3 V (36 x for the model's |V| <= ~36): too big. softmax8f PVH takes psum (its usual tree,
    now before the packing) and u = max(0, ceil(log2(psum / 64))) per row (exact, from the fp32 bits), packs P =
    e4m3(ps x 2^-u) (the multiply skipped when the whole warp has u = 0) and keeps back = 2^u for the add. Then sum P
    <= 64 x 1.0625 (e4m3 rounding up) and |part| <= 30,464 < 65,504 for ANY V8: no overflow, no clamp, no reliance on
    the model's V range. 2^-u only lifts P's e4m3 subnormal edge (by u when the sub-chunk holds keys near the row max).
    254 registers, no spills; SASS: 64 QMMA.F16, 0 QMMA.F32.
  - kref attn_prefill_fp8(fast=True, fast_pv=True) (_psum_tree, pvh_shift, _pv_f16: f16 running sum rounded per 32
    keys, as _qk_f16 models the QK^T MMA); kref.attn_fp8_fast_pv() for MG_ATTN_FP8X=13 in model.py's torch path and
    kemu. Tests: test_fast_pv_f16_cannot_overflow (all 64 keys at the max, sums just past each 64 x 2^u, e4m3 round-up
    values, spikes, 300 random spreads, V8 = +-448: finite and <= 30,464; the u rule at powers of two),
    chunked == whole with fast_pv, emu == torch under 13, 13 != 7.
  - Accuracy (CPU, kref, rel rms vs the bf16 contract, seeds 3 / 7): 13 0.026146 / 0.026236, 10 (= 7) 0.026146 /
    0.026237, mode 1 0.026137 / 0.026237; 13 moves 4.8e-4 from 10 (7 moved ~8e-4 from mode 1): the f16 sums are ~2^-11
    relative, below the e4m3 rounding of P (2^-4). GPU gates in the window: needle, kl8 (7 short), copy with 13, kl8
    with 10, kl8long 16k / 64k / 128k with 3 / 10 / 13 against the same bands.
  - Expected (not measured): turn MMA time 1,500 -> 1,000 cycles a warp; the softmax gains ~100-150 instructions (the
    add: 32 conversions + 64 FFMA; u); 10 is chain-bound (r7 profile: wait 605), so ~4,600 -> ~3,800-4,000 cycles a
    sub-chunk: ~460-510 TF vs 419. Cold ~43 s at 256k (45.4), ~345-370 s at 1M (395).

- **Cold prefill r10** (exact: == 10 == 7 bit for bit; CPU-built, gate clean, not yet timed; window: `window_attn10.sh`,
  no accuracy gates).
  - Measured before (window r9, x10 at 128k, cycles per warp per 64-key sub-chunk): 4,696 = turn 1,936 (MMA-only
    1,470) + softmax 1,178 + folds 571 + loads 377 + wait 613: each warp's non-turn chain (2,126) is longer than a turn.
  - Instruction math (SASS of `attn_prefill8pp_kernel<88>`, unmasked steady state, per warp per sub-chunk): turn 149
    (64 QMMA, 32 LDSM, 53 address / other), softmax8f 233 (HADD2.F32 32, FMNMX 38, MUFU 34, FFMA 34, FADD 38, F2FP
    16, SHFL 8) + 64 FMUL for the o rescale, split fold ~290 / 8, barriers / loop ~60: ~520, 64 of them MMAs. Per
    sub-partition (2 warps) ~1,040 issue slots and 544 MUFU cycles in 4,696: ~22% / 12% busy. Not issue- or
    MUFU-bound; the chain is latency, and one latency doesn't scale with instructions: x3 -> x7 cut the softmax from
    663 to 231 instructions but its phase only 1,415 -> 1,154; x13 halved P V's MMA time and the wall time didn't
    move; DEFER moved the fold behind the softmax and the softmax phase grew by what the fold phase lost. The common
    factor is the first instruction reading o after a turn: it waits for that turn's 32 P V MMAs to drain. In 10 that
    is the o rescale at the end of the softmax, and it runs on almost every sub-chunk (the max restarts every 512-key
    split; P(any of the warp's 16 rows moves its max in sub-chunk j of a split) ~ 1 - (1 - 1/(j + 1))^16 = 0.88-1
    for exchangeable scores), so SKIP (r3) rarely fired (its ~0) and nearly every softmax phase carried the drain.
  - Candidates by the same count. Two m16 tiles a warp (32 rows): K / V fragments and addresses feed 2x the MMAs, turn
    149 -> ~107 a tile, loop ~30, softmax 233 a tile unchanged (per row): ~-15% instructions a tile; but o 128 + Q 32 +
    raw scores 32 + P 16 = 208 registers before softmax temporaries and addresses (> 254: spills, or Q by ldmatrix each
    turn), and 16 group states x 8.3 KB = 133 KB of smem (> 99 KB): the group state would have to live in global
    memory, an L2 read-modify-write every 512 keys a tile (~2.4 TB/s more L2 traffic at the target rate). Not built.
    128-key sub-chunks: exact bits keep the max steps per 64 keys, so P V of the first half has to land before the
    second half's rescale, a drain inside the turn; f16 S accumulators don't change that. A 1,024-key split moves the
    fold boundaries (new numerics). A producer warp: loads are already one thread's two bulk copies (~70 instructions
    on warp 0), and setmaxnreg wants a 4-warp producer group, capping the consumers near 240 registers (254 used).
  - Change, bit 10 DR (`MG_ATTN_FP8X=14`, VAR 1112; --attn-prof 1116): softmax8f DR returns alpha and the warp's
    "some alpha != 1" vote instead of rescaling; the next turn applies o x alpha between its QK^T (i + 1) and its P V
    (i), a period after P V (i - 1) was issued: the same FMULs on the same values, still before P V of the sub-chunk,
    off the softmax chain and under the QK^T MMAs in the pipe. Also in DR: each row half's max on the raw f16 pairs
    (HMNMX2 tree, then fmaxf(-inf, .): f32 conversion is exact and monotonic, NaN skipped as fmaxf skips it) and the
    key group counted instead of a runtime `% GK` per sub-chunk. SASS: softmax 223 instructions, no rescale block;
    the turn's P V block 121 (32 QMMA, 16 LDSM, 64 FMUL, 9 other).
  - bit 11 DRF (`MG_ATTN_FP8X=15`, VAR 3160; --attn-prof 3164): the split fold moves into the next turn too. Sub-chunk i
    opening a split runs its softmax FRESH (DEFER's); turn i + 1 folds split i - 1 into the group state, resets o (+0,
    what the rescale of a reset o gives), takes the fresh m / l, then issues P V i; the group fold and its reset follow
    that turn. 15 beats 14 if the fold's cost (r8: ~4,600 cycles each, on 1 of 8 sub-chunks) is mostly the drain; it
    can lose if it is the fold's own work (in the turn it overlaps only its own QK^T, ~490 cycles, not the other
    group's turn). 254 registers, no spills, for 14 / 15 and their profiling instances.
  - Bits, CPU: tests/test_fp8_attn.py::test_deferred_rescale_is_exact[1 / 2] replays a warp's state flow both ways in
    fp32 (300 random runs a mode: mid-split / mid-group starts, partly / not visible sub-chunks, rows not live yet;
    fails if the rescale lands after P V or the moved fold is dropped), ::test_f16_pair_max_is_the_f32_max (2,000
    vectors with +-0, +-inf, subnormals, NaN, all-NaN), ::test_fp8x_numerics_follow_the_kernels (torch path: 14 / 15
    == 7). GPU: the matrix runs 14 / 15 == 7 (whole, chunked, two sequences in one call, 4,096-key pieces); the bench
    checks == 7 per context and picks suggested_fp8x_prod among 7 / 10 / 14 / 15.
  - Expected (not measured; the drain size is inferred from x7 / x10 / x12 / x13's phases): if ~1,000 drain cycles
    leave the softmax phase, the non-turn chain drops ~2,126 -> ~1,100-1,300, below the turn, and the period becomes
    ~2 turns + hand-offs: ~4,000-4,200 cycles vs 4,696, ~470-500 TF vs 424; cold 1M ~393 -> ~345-360 s, 256k ~45 ->
    ~42 s. If the drain reading is wrong, ~0 (the FMULs sit under QK^T in the turn).

- **Cold prefill r11** (fp8 sliding prefill attention, new numerics, default off: a candidate; CPU-built, gate clean,
  not yet timed; window: `window_slide8.sh` with the gates).
  - Where it stands (window r6 / r9 bench, gemm5 profile): sliding prefill (bf16, cp.async ring PF kernel) 151 TF at
    32k, 453 us a layer at a 2,040-row chunk = ~17.7 ms of 39 layers (the profile's 23.7 ms is at 2,048 rows: 512
    CTAs = 3 waves + 2); ctx 0 305 us (112 TF). Global fp8 (x10) is at ~420 TF.
  - Ranges (CPU, real weights, 384 tokens of 3 prompts, ref.forward with the trained recipe, max over the 39 sliding
    layers): |q| 42.3 (x 8 = 338 < 448), |k| 8.7 (x 4 = 35), |v| 30.1 (< 448; global 30.0), q.k norms 495 (raw f16
    bound 32 x 495 = 15.8k < 65,504); |v| < 2^-6 (e4m3 subnormal) 2.7% of elements (global 11%). RoPE rotates (x_i,
    x_i+64) pairs, so q = rms(q) 3.87 and k = rms(k) keep their L2 norms (43.8 / 11.3) and the global path's fixed
    power-of-two scales fit as they are.
  - `MG_ATTN_SLIDE8=1` (ops_attn.cu run_slide8; eager sliding rows in direct mode with the kvs table, which model.py now
    passes to the sliding call too): per sequence one key piece of whole 512-key splits from first_key(pos0, W) down to
    a split boundary to its last key (kv8_s0[j], <= 4,608 keys at a 2,040-row chunk, ~2.4 MB of e4m3 for one sequence),
    filled by `kv8_ring_fill_kernel` from the bf16 rows kv_src reads (ring below pos0, chunk scratch from pos0): K8 =
    e4m3(k x 4), V8 = e4m3(v), kv8_fill_kernel<true, 1, true>'s head-major layout (K at swz8, V sub-chunks transposed),
    keys outside [first, keys) zero. Then `attn_prefill8pp_kernel<4184>` = variant 10 + bit 12 SL: k0 = kv8_s0[j], the
    window in the full / partial masks (`qpos - kp < W`), and G = 1 handled as attn_prefill_kernel PF does (r6): the row
    state is the warp's smem state, each split folds straight into it (the fold into a reset group state is the
    identity), no row_ws traffic every 512 keys. Declines (bf16 PF runs) when capturing or the piece doesn't fit
    MG_KV8_MB; kemu mirrors the size test. Global launches unchanged (SL off: k0 = kv8_k0 + 0).
  - Contract `kref.attn_prefill_fp8(fast=True, window=W, G=1)` (+ `kref.attn_slide8()`; model.py's torch path and kemu
    follow the flag for the eager sliding rows). CPU rel rms vs the bf16 sliding contract 0.052 on the matrix's
    model-shaped rows (outlier V rows; global fast 0.026 vs its NVFP4 contract): bf16 K / V rounded to e4m3 lose 4 bits
    where NVFP4 -> e4m3 lost ~1-2, so expect a larger KL than fp8x10 alone; the gates decide.
  - Relaxes with the flag on (as MG_ATTN_FP8's list, now also for the 39 sliding layers): decode == prefill (decode rows
    attend to the bf16 ring with the bf16 kernels); so warm == cold when a cached prefix holds generated tokens,
    buffered decode == eager decode (an eager decode group runs fp8), prefix-cache states written with the flag off and
    read with it on mix both, and the drafter sees shifted taps. Holds: chunked == whole and batched == alone (a row's
    arithmetic never depends on its CTA, piece base or neighbours), warm == cold for prompt-only prefixes, spec == plain
    (verify rows are decode rows), graph == eager (graphs are decode-only). The ring keeps bf16 K / V (unchanged).
  - Checks: CPU tests/test_fp8_attn.py slide8 (kref chunked == whole with each part given only its window, close to the
    bf16 contract, the f16 / e4m3 range with RoPE, emu == torch with and without fp8x10, flag live, engine chunked ==
    whole); GPU matrix case 'attn sliding prefill fp8 (MG_ATTN_SLIDE8)' (ctx 0 / window-full / ring wrap in one call:
    vs kref (fp8x 7's tolerance), each sequence alone == batched, chunked == whole, flag off and MG_KV8_MB=0 == bf16 PF,
    error vs bf16 within 1.1x of kref's); --bench-cold sliding rows add fp8 slide8 at 0 / 32k / 128k.
  - Expected (not measured): a sliding CTA walks ~33 sub-chunks (2,048 + 8 keys), between global x10 at ctx 0 (199 TF,
    ~16 a CTA) and at 32k (420): ~280-330 TF, + the fill (~7 MB of traffic, ~5-8 us a layer). 453 -> ~230-260 us a layer
    at 32k+: ~-8 ms a 2,040-row chunk (~3.5% at 32k, ~2.5% at 128k); cold 256k ~-1 s of ~45, 1M ~-4 s of ~395. Small:
    sliding is ~8-11% of a chunk at long context, global attention the rest of the attention.
  - Task 2, the ring round trip (exact, measured from the gemm5 profile): scratch_to_ring is 0.215 ms a chunk (39
    launches, 81 MB written), < 0.1%; the attention reads the same bytes from the ring or the scratch. Skipping the ring
    write for a mid-prompt chunk would need the next step to be the same sequence's next chunk with no snapshot / park /
    decode in between, and the last two chunks' scratch kept (the window's 2,047 keys reach 7 rows into chunk n - 2 at
    2,040-row chunks): at most ~28 ms at 256k / ~110 ms at 1M. Not done.
  - Window s8 (matrix + bench): slide8 138-202 us vs cp.async 306-453 (x2.2, 246-339 TF) but WRONG: 30,871 of 61,760
    heads off kref, rel rms 0.99 = exactly the odd rows. The row state is fold_into_smem<D, true>'s smem state, whose
    columns sit at c ^ 16 (r & 1) (r5 swizzle, read back only by fold_smem_smem<D, true> until now); the epilogue read
    it with out_row's plain indices. Fix: index.h f8_st_col (the one definition; writer and both readers use it),
    out_row / write_out8 SW for SL. host_test test_f8_state_layout checks writer -> reader positions per row and that
    odd rows are swizzled (a plain reader fails it).
  - Gate (window_slide8.sh): matrix (all fp8 + sliding cases) -> --bench-cold -> prefill profile off / on -> cold TTFT
    256k off / on -> MG_ATTN_SLIDE8=1: needle 256k + kl8 (7 short; mode 1 = prod fp8x10 + slide8 the pass, mode 0 =
    slide8 alone) + ~60k copy (bf16 reference with slide8 off), then kl8long 16k / 64k / 128k (8 seeds) scoring 10 and
    10s (= 10 + slide8) against the same band.

- **Cold prefill r12** (new numerics, a candidate; CPU-built, gate clean, not yet timed; window: `window_attn12.sh`
  with the gates). Ideas from FlashAttention-4 on Blackwell, fitted to mma.sync on sm_120a.
  - Where 10 stands (window r9 --attn-prof, 128k, cycles per warp per 64-key sub-chunk): turn 1,936, softmax 1,178,
    folds 571, loads 377. Issue is ~22% busy and MUFU ~12%, so the chain is latency. But inside the softmax the 32
    `ex2` sit back to back on one MUFU at 8 cycles a warp instruction: ~256 cycles of the warp's own chain that no
    other work hides.
  - bit 14 POLY (`softmax8f POLY`, FULL sub-chunks only): the exps of the odd n-tiles (keys 8..15 of every 16, i.e.
    16 of a thread's 32) go through `ex2p` (common.cuh) on the FMA / ALU pipes, the other 16 stay on MUFU. ex2p: clamp
    x at -126, j = rint(x) by adding 1.5 x 2^23, f = x - j in [-0.5, 0.5] (exact), a degree-3 minimax polynomial
    (Lawson fit, coefficients in common.cuh / kref.EX2P_C; max rel err 7.5e-5 including fp32 Horner, under f16's 2^-12
    and far under the e4m3 rounding of P), then j added to the exponent bits (bits(t) << 23 = j << 23 mod 2^32). 9
    instructions with the clamp vs 1 MUFU, so about 1 poly exp issues per MUFU's 8-cycle slot: the 32 exps take ~128
    cycles instead of ~256. Partly visible sub-chunks keep MUFU everywhere: there x can be -inf (masked keys, dead rows)
    and ex2.approx gives the exact 0 that keeps "a sub-chunk a row can't see is a no-op" (chunked == whole).
  - bit 15 CR (`softmax8f CR`, conditional rescale): the row's m moves only if the sub-chunk's max exceeds it by
    more than CR_TAU = 0.75 (log2 units). Otherwise alpha = 1 and P = 2^(raw c2 - m + 8) is taken against the kept m,
    up to 2^8.75 = 430 < 448, so e4m3 never saturates. l, o and the folds use the kept m consistently, so this is
    exact up to the final o / l and changes only rounding. TAU is set by e4m3 headroom, not FA4's 8: P's 2^8 offset
    already uses 8 of e4m3's 8.8 binades, and lowering the offset would push small p into e4m3 subnormals. A larger
    TAU would trade low-end P bits for fewer rescales. The o rescale (64 FMUL, plus this warp's wait for its P V
    drain) then runs only when a max really moves: past the first sub-chunk of a split, P(some of the warp's 16 rows
    gains > 0.75) is roughly 0.3-0.9 a sub-chunk depending on the score spread (10: ~0.9-1).
  - MG_ATTN_FP8X 16 = 10 + POLY + CR (VAR 49240; key split 57432 with attn_gfold8_kernel<true>, so 16 keeps r12's
    short-chunk split; --attn-prof 49244), 17 = 10 + POLY (16472, bench attribution only, no key split). 254
    registers, no spills (key split 225), as 10.
  - Contract: kref.attn_prefill_fp8(fast=True, poly=, cr=) (kref.ex2_poly bit-models ex2p, fma via fp64; CR_TAU);
    kref.attn_fp8_poly() / attn_fp8_cr() make model.py's torch path and kemu follow MG_ATTN_FP8X 16 / 17. CPU, rel rms
    vs the bf16 contract at seeds 3 / 7: 16 0.026165 / 0.026251, 17 0.026146 / 0.026237, 10 0.026146 / 0.026237. 17 is
    9.9e-5 from 10 (the polynomial), 16 8.0e-4 from 10 (nearly all from CR's rounding, the size of 7's move from mode 1).
  - Checks: CPU tests/test_fp8_attn.py test_poly_cr_chunked_equals_whole (poly / cr / both), test_ex2_poly (range
    error, < -126 positive and tiny with e4m3 0, the P <= 448 bound), close_to_bf16 (16 within 1.02x of 10),
    emu == torch under 16, numerics follow the flag (16 / 17 != 7, 16 != 17). GPU matrix: 16 / 17 vs their krefs
    (fp8x 7's tolerance), chunked / two sequences / 4,096-key pieces exact, 16's key split == unsplit (auto / forced S,
    2-group pieces), 16 vs the bf16 contract within 1.1x of mode 1; bench-cold rows 16 / 17 (NUMX: rel rms vs v1).
  - Not built: FA4's correction warpgroup. On Blackwell DC O lives in tensor memory, so a third warpgroup can rescale
    it off the MMA warps' path. With mma.sync O is the MMA warp's own registers (128 of them), so another warp could
    only reach it through smem, which costs more than the 64 FMULs. A third warpgroup also doesn't fit (r3: 12 warps x
    8.3 KB of group state next to the 64 KB of K / V stages > 101 KB of smem; 384 threads cap registers at 170 against
    254 used).
  - Expected (not measured): softmax ~1,178 -> ~1,000-1,080 cycles (POLY ~-120, CR ~-30-60 a sub-chunk on average);
    if the non-turn chain binds as in r9/r10, ~4,700 -> ~4,450-4,550 cycles a sub-chunk: 10's ~424 -> ~435-450 TF.
    Cold 256k ~45 -> ~44 s, 1M ~393 -> ~370-385 s. r10 showed that phase cuts can move into the wait instead, so the
    result may be ~0.
  - Gate (window_attn12.sh): matrix -> --bench-cold (v1 / 10 / 16 / 17) -> --attn-prof (16 next to 10) -> cold TTFT
    256k / ~1M with 16 then 10 in the same window -> needle 256k + kl8 (7 short) + ~60k copy with 16, kl8 with 10,
    kl8long 16k / 64k / 128k (frozen prompts, 8 seeds) scoring 10 / 16 in one step. Adoption is the user's call (7
    went in at a 1.06x kl8 near miss).

- **Cold prefill r13** (exact: == 10 == 7 bit for bit; CPU-built, gate clean, not yet timed; window:
  `window_attn13.sh`, no accuracy gates). The first round driven by Nsight Compute instead of clock() probes.
  - ncu (window ncu root, `logs/ncu_pp128k*`, variant 3, 2,040 rows at 128k, 15.3 ms, 254 registers, 8 warps / SM):
    tensor pipe 70.7%, issue 36%. Warp-state samples (1.56 M) per SASS line: 21.9% sit on the two named-barrier
    waits (group 0's `bar.sync 1` 9.5%, group 1's `bar.sync 2` 12.5%), the turn (QMMA + LDSM + V permutes) ~43% (QMMA
    lines 31%: math throttle 20.7, wait 7.8), the softmax ~19%, the rest loads / folds / loop. So each warp spends
    about a turn waiting for the other group, and the period is two turns at ~71% pipe use inside a turn.
  - SASS control bits (decoded from cuobjdump/nvdisasm of the built .so, variant 10): every QMMA, f16 or f32
    accumulate, issues with an 11-cycle stall (pairs: S11, S1, then an LDSM S10). That is the "wait" reason, and it
    is under both pipe rates (f16 13.5, f32 27 cycles a sub-partition), so one warp can keep the pipe fed. A turn of
    10 is 32 f16 + 32 f32 QMMAs = 1,296 pipe cycles. r9's phases for 10 (turn 1,936, softmax + folds + loads 2,126,
    waiting 613) and 430 TF (~4,150 cycles a sub-chunk per sub-partition, pipe ~62% busy) mean the warp's own chain,
    turn + non-turn work, is longer than two turns.
  - Limiter: the two-group ping-pong itself. There are only 2 warps per sub-partition, and a warp's non-turn work
    outlasts the other group's turn, so the pipe idles between turns. Refuted: math-pipe throttle from mixed f16 / f32
    (r9's all-f16 P V, 13, gained nothing; the pipe is not full), and fixed-latency chains as the cause (QMMA "wait" is
    its issue cadence; the softmax chain matters only because nobody covers it).
  - Change: bit 16 TRI (MG_ATTN_FP8X 18 = 10 + TRI, VAR 65624): three warpgroups, 12 warps, turns in a ring (bar 1:
    group 0 waits, group 2 arrives; bar 2: 1 waits, 0 arrives; bar 3: 2 waits, 1 arrives). Each warp now has two
    turns for its softmax / folds, so turns run back to back: period = max(3 turns, turn + own work). Same K / V
    stage protocol (2 stages suffice: turns are strictly ordered; mbarrier phases checked for 3 groups). r12 said a
    third group doesn't fit; what made it fit:
    - the 12 group states (8,320 B each) live in a global scratch indexed by %smid x warp (TRI_SLOTS 256 x 12 x 8,320
      B = 25.6 MB, caching allocator), plain columns (fold_into_smem PL). One CTA per SM is guaranteed by registers;
      the launcher checks the occupancy is 1 and else runs 10's kernel. The split fold (every 8 sub-chunks) now
      makes an L2 round trip, inside the new slack.
    - Q fragments are parked in smem (24 KB) and reloaded with 4 LDS.128 before each QK^T, which saves 16 registers.
    - the split state is reset right after its fold (it was reset before the next softmax anyway), the group fold
      goes 4 n-tiles at a time (fold_smem_smem_n), and out_row goes 2 n-tiles at a time (the division slow-path call
      had forced spills). 168 registers, no spills, 57,344 B smem. 10's SASS is unchanged (same instruction
      stream, the epilogue's register names aside).
    - model.py: steps with >= G12_MIN (1,024) eager rows give the global layers a 12-row CTA table (behind the 8-row
      one in cta_pre); sliding layers keep 8. For 18, run_prefill8x runs 10's key-split kernel on calls that split (it
      loops over 12 rows).
  - Expected (not measured): turn T between 1,296 (pipe) and 1,936 (r9, includes the previous turn's queue). Per
    warp-sub-chunk 1 / T vs 1 / ~2,075 now: x1.07 (T stays 1,936) to x1.38 (T ~1,500, own work 2.3k < 2T). Best
    guess ~500-550 TF at 128k-512k (10: 420-435). Cold 256k ~45 -> ~38-41 s, 1M ~390 -> ~310-350 s. 2,040 rows = 170
    CTAs x 2 kv heads = exactly 2 waves on 170 SMs (10: 3).
  - Checks: CPU test_pingpong_schedule / test_pingpong_bulk_mbarriers replay 3 groups (barrier balance, stage
    contents, mbarrier phases), numerics follow the flag (18 == 7), emu == torch under 18 on the 12-row table. GPU
    matrix: 18 == 7 on 12-row and 8-row CTAs (whole / chunked / two sequences / 4,096-key pieces), 7 on 12-row CTAs,
    18's key-split fallback; bench-cold 18 (SAMEAS 7).
  - Gate (window_attn13.sh): matrix -> --bench-cold 10 vs 18 (0 / 32k / 128k / 256k / 512k) -> as root, ncu of 10
    and 18 at 128k (source CSVs for the per-line stalls) -> cold TTFT 256k / ~1M with 18 then 10 -> needle 256k with
    18. If ncu shows 18's barrier share still high, the turn itself (pipe backlog / prologue) is the next limiter.

- **Prefill perf r2** (W4A4 prefill GEMM mainloop; CPU-built, gate clean, not yet timed; window: `window_gemm4.sh`).
  - Where v1 stands (window cold, measured): mxf4nvf4 `mma.sync` peak 2,036 TFLOPS; gu 1,211 us = 895 TFLOPS, down
    610 us = 890 (44%), at 2,040 rows with RASTER + OCC2. Both land on the same rate although down's weights sit in
    L2 and gu's stream from DRAM once, so the cap is per CTA tile, not DRAM.
  - Limiter: L2 -> SM bytes. A v1 CTA (256 rows x 64 tokens) loads 36 B (32 codes + 4 scales) per row and per token
    each 64-k step for 2.1 MFLOP: 182 FLOP/B, so 895 TFLOPS already pulls ~4.9 TB/s out of L2 (5,000 CTAs x 1.1 MB =
    5.5 GB a gu call). Not the limit: smem (fragment LDS + cp.async writes ~2.9 clk an MMA vs ~3.6 at peak; ~36% busy
    at today's rate), issue (~100 instructions per 16 MMAs a warp), MMAs in flight (16 independent accumulators a warp,
    4 warps a sub-partition), scales (one LDS per A tile and per n-tile; `scale_vec::4X` = one ue4m3 per 16 values
    is NVFP4 itself: 2X is ue8m0 per 32 (MXFP4), other numerics, so the scales can't be fed coarser), epilogue (~5%).
  - Change: `w4a4_prefill2` (`MG_GEMM_V2`: 0 = v1, default; 1 = 4 stages, 64 KB; 2 = 6 stages, 96 KB): CTA 256 rows
    x 128 tokens, 8 warps as 4 (rows) x 2 (tokens), warp tile 4 row tiles x 8 n-tiles (128 accumulators, 204-213
    regs, one CTA per SM). 303 FLOP/B (-40% L2 bytes per FLOP); a register file of 32k fp32 accumulators per SM caps
    the tile there (max R x N at R + N fixed). Each A fragment feeds 8 MMAs, each B fragment 4 (v1: 2); B fragments
    by ldmatrix.x4 (b0 / b1 of two n-tiles), activation scales stored transposed (one LDS.128 = 4 n-tiles' sb,
    conflict-free 8 WN + 4 word rows), copy pointers precomputed. SASS mainloop: 32 MMAs, 13 shared loads, 4
    LDGSTS, one barrier per k-step. The SwiGLU / amax epilogue is v1's, run per token-warp column (its amax reduction
    takes that column's threads). RASTER applies; OCC2 is v1 only.
  - Bits: every element is still one warp's acc chain over k-steps 0..KS-1 of the same mma on the same fragment
    registers; only the tile and warp layout change, so v2 == v1 == decode, batched == alone, chunked == whole.
    CPU: tests/test_phase2_build.py emulates v2's copies (every thread) and fragment reads (incl. ldmatrix lane
    semantics) for every warp, lane, k-step and CTA and checks each register holds the bytes w4a4_decode loads for
    that (row tile, token, k-step), the warp tiles cover the CTA once, and the epilogue rows / tokens match; GPU:
    the w4a4 matrix runs v2 (4 / 6 stages, both grid orders) == default, and the bench == old.
  - Expected (not measured): at the same ~4.9 TB/s of L2 the cap moves to ~1,480 TFLOPS; with one CTA per SM (no
    epilogue overlap) ~1,200-1,350: gu ~1,211 -> ~850 us, down ~610 -> ~450 (down is 2.45 waves either way). Chunk
    at 0 ~0.231 -> ~0.20 s (~10k tok/s); every chunk at any context ~-28 ms. 1,500+ would need more bytes cut:
    clusters / multicast (not on SM120 GeForce as far as CUTLASS goes) or a bigger register budget per tile.
  - Measured (window r2): v2 gu 985 us = 1,101 TFLOPS, down 544 us = 997, bit-exact -> code default MG_GEMM_V2=1.

- **Prefill perf r3** (prefill GEMMs; CPU-built, gate clean, not yet timed; window: `window_gemm5.sh`).
  - The r2 L2 ceiling, checked. A v2 CTA k-step moves 256 x 36 + 128 x 36 = 13,824 B (codes + scales) for 2 x 256 x
    128 x 64 = 4.19 MFLOP: 303 FLOP/B, so 4.9 TB/s x 303 = ~1,480 TFLOPS is the right arithmetic. But v2 runs gu at
    1,101 TF = 3.6 TB/s of L2 and down at 997 = 3.3 TB/s, while v1 (182 FLOP/B) already pulled 4.9 TB/s: v2 is not
    L2-bound, it sits ~26% under that ceiling for another reason. DRAM is far off too (gu's 149.5 MB of weights once
    a call = 0.15 TB/s; the raster order already reads each weight byte once and a wave's working set is ~18 MB of
    the 96 MB L2), so tile swizzling / rasterisation can't buy anything: not built. smem is ~30% busy at today's rate
    (~410 wavefronts a k-step incl. the cp.async writes vs ~1,450 cycles a k-step). What remains: one CTA per SM
    with a CTA barrier every k-step phase-locks both warps of each sub-partition (wait, barrier, ldmatrix latency
    with no MMA queued), no overlap of epilogue / pipeline fill (one CTA per SM), and down's wave tail (26 x 16 =
    416 CTAs = 2.45 waves of 170: the last wave 45% full, ~18% of down).
  - Bigger tiles: 256 x 256 with fp32 accumulators is 65,536 floats = the whole 256 KB register file; with more warps
    the file is per sub-partition (16k registers each), and 9-12 warps cap a thread at 168 registers, below the 128
    accumulators + fragments. 256 x 128 is the largest fp32-accumulator tile; f16 accumulators would change bits.
  - Clusters / DSMEM: sm_120 has cluster launch (compute capability >= 9.0) and the shared::cluster PTX compiles, but
    CUTLASS's SM120 builders assert cluster size 1 ("no programmatic multicast on this arch"; example 79b: "Multicast
    feature of TMA load. Cluster shape has to be 1x1x1"). A 2-CTA pair sharing the weight tile over two token tiles
    would cut L2 bytes per FLOP by 33% (9,216 B of weights for 2 x 128 tokens), which matters only once a kernel is
    L2-bound; v2 isn't. Not built; DSMEM on GeForce unverified on hardware.
  - Change (`MG_GEMM_V2`, every value == v2 == decode bit for bit; 1 stays the default until a window picks):
    3 = `w4a4_prefill2<.., KSUB 2>`: two k-steps per stage x 2 stages (64 KB): one cp.async group and one barrier per
    two k-steps (half the phase locks); KS odd falls back to 1. 4 / 5 = `w4a4_prefill2mb`: no CTA barrier in the
    mainloop; per stage a full mbarrier (each thread's `cp.async.mbarrier.arrive.noinc`, so it completes when all 256
    threads' copies landed) and an empty mbarrier (each thread arrives after its fragment reads); a thread copies
    k-step s + D (D = stages - 2) into the stage of step s - 2 after waiting for every thread to release it, so warps
    drift up to a k-step apart and one warp's barrier wait no longer drains the pipe. 4 / 5 stages = 66 / 82 KB. A
    dedicated copy warp was built first: 9 warps = 3 on one sub-partition = <= 168 registers, and the SwiGLU instance
    spilled (build gate), so the copies stay on the MMA threads. Both forms keep v2's per-thread copies and run the
    same k-step code (`v2_mma_step`, shared with v2), so stage bytes, fragments and chains are v2's.
  - Bits / checks: tests/test_phase2_build.py::test_w4a4_prefill2mb_barrier_schedule replays the mbarrier protocol
    under random interleavings with exact phase / try_wait.parity semantics (every read sees all threads' copies of
    its step, no copy lands in a stage still read, no parity wait passes on a phase a round old); GPU: the w4a4 matrix
    runs V2 = 3 / 4 / 5 (and 4 with the old grid) == default; --bench-gemm times v2k2 / v2mb4 / v2mb5 next to v2, checks
    each == old and suggests MG_GEMM_V2 among the configs that passed.
  - Dispatch by rows (from window host: batched verify at T = 64 / 128 lost ~15% on v2): w4a4_pre runs the v2 forms
    only from `MG_GEMM_V2_FROM_GU` (default 512) / `MG_GEMM_V2_FROM_DOWN` (1024) rows, v1 + OCC2 below (down at T =
    128 is 26 v2 CTAs on 170 SMs vs 52 v1 CTAs two per SM). Both forms have equal bits, so batched == alone holds and
    engine.py's MG_GEMM_V2_DECODE capture override can go (every decode bucket is <= 256 rows). Defaults are from CTA
    counts; --bench-gemm sweeps occ2 vs v2 at T = 64 / 128 / 256 / 512 / 1024 / 2040 (== checked) and suggests both.
  - Expected (not measured; the limiter is inferred, not profiled): v2mb ~1,250-1,400 TF on gu (~-8 ms a chunk),
    down ~-3 ms (its wave tail stays); ~0 if the phase lock isn't the cost. Down's tail needs a persistent kernel with
    smaller last-wave tiles (exact: tiles still own all of K; ~2.5 instead of 3 waves). Not done.
  - New numerics, `MG_PROJ_FP8=1` (default off; a candidate, the user decides): q|k|v|gate and o_proj prefill rows
    (the step's eager rows; decode block rows keep W4A16, bit for bit as without the flag) through `act_quant8` (x bf16
    -> e4m3, per-token gs = 448 / amax) + `gemm_w4a16_x8` (`w4a16_prefill8`: e4m3 m16n8k32 fp32-accumulate MMAs, 2x
    the bf16 rate; CTA 128 rows x 128 tokens, 8 warps, 4 stages, 166 registers). Weights: NVFP4 can't stay exact at
    the fp8 rate. e2m1 x e4m3-per-16 needs 5 significant bits (e4m3 has 4); `kind::f8f6f4` takes e2m1 x e4m3 operands
    unscaled and `kind::mxf8f6f4.block_scale` (both on sm_120a, CUTLASS SM120_16x8x32_TN / _VS) scales by ue8m0 per
    32, not e4m3 per 16, so the weight scale can't ride the MMA. The kernel rounds W once to e4m3: f16(e2m1) x
    f16(scale x 2^-wsh) is exact (checked for every code / scale / wsh), then cvt.rn.satfinite; wsh (0..3, per tensor,
    set at load by kref.w8_shift) keeps 6 x max scale <= 448. Epilogue alpha = fp32(ws2 2^wsh) / gs[t].
    Contract kref.act_quant8 (bit-exact) / kref.gemm_w4a16_x8 (fp32 accumulation, any order); emulated in kemu;
    scratch = dc / dg (dead from the previous layer's down GEMM to this layer's down_act_quant: no extra VRAM).
    CPU estimate (cold prefill section, real weights): 2.2-3.3% rel rms on q|k|v|gate's output.
  - With MG_PROJ_FP8=1, what relaxes (decode == prefill no longer holds for these two GEMMs; same list as MG_ATTN_FP8):
    warm == cold when a cached prefix holds generated tokens (their K / V came from W4A16 decode rows, a cold re-prefill
    recomputes them with e4m3 projections); buffered decode == eager decode (an eager decode group runs e4m3);
    prefix-cache states written with the flag off and read with it on mix both; the drafter sees shifted taps. Hold:
    chunked == whole and batched == alone (per-row scales, per-element chains), warm == cold for prompt-only prefixes,
    spec == plain, graph == eager (graphs are decode-only).
  - Expected (not measured): w4a16_prefill8 ~380-420 TF (the in-register dequant, ~60 instructions per 32 MMAs a warp,
    and the 4x-staged scale unit cost some): q|k|v|gate 58 -> ~30 ms, o 29 -> ~15 ms, + act_quant8 ~2 ms a chunk.
    With both: 2,040-row chunk at 0 ~0.205 -> ~0.15-0.165 s (~12.5-13.5k tok/s); cold 256k ~45 -> ~38-40 s, 1M ~395
    -> ~365-375 s (attention-bound).
  - Gate (window_gemm5.sh): GEMM matrix -> --bench-gemm -> prefill profile (flag off / on) -> cold TTFT 256k (off / on)
    -> MG_PROJ_FP8=1 accuracy gates on the frozen prompts, prefill only (decode untouched): needle 256k, kl8 (7 short,
    8-seed CPU band; mode 0 = bf16 attention + e4m3 proj alone, mode 1 = prod fp8x10 + e4m3 proj, the pass), ~60k copy
    (its bf16 reference forces the flag off), kl8long 16k / 64k / 128k (8 seeds) scoring `10` and `10p` (= fp8x10 +
    MG_PROJ_FP8=1; the base and band force the flag off) against the same band. fp8x10 alone already failed kl8 short
    license at 1.06x (r7), so mode 0 is the clean read on the projections.

- **Prefill perf r4** (W4A4 prefill GEMMs, exact; CPU-built, gate clean, not yet timed; window: `window_prefill4.sh`).
  - Where they stand: a 2,040-row chunk at 0 spends ~46 ms in gate|up (52 x 1.085 TFLOP: ~885 us a layer = ~1,226
    TFLOPS, 60% of the 2,036 measured peak) and ~24 ms in down (52 x 0.542 TFLOP: ~462 us = ~1,174 TF), MG_GEMM_V2=5.
  - Limiter (logs/ncu_gu.ncu-rep, w4a4_prefill2mb<.., 5> at 2,040 rows, read CPU-side with `ncu --import --page
    source`): warp samples are 46% on the 32 OMMAs, **19.5% in the epilogue**, 14% issuing the k-step's copies, 11%
    in the two mbarrier waits, 6% on fragment loads. The epilogue is the hole: per thread 64 (SwiGLU) / 128 (plain)
    elements each reload gs[tok] (64 LDG a warp: the compiler re-issues the load after the previous element's bf16 /
    fp32 store, which may alias) and wait on it (MUFU.RCP long-scoreboard), then an IEEE divide, so ~13 us of serial
    L2 latency per CTA (19.5% of 14.68 waves x 69 us) with the tensor pipe idle: one CTA per SM, all 8 warps in the
    epilogue at once. Inside the mainloop the tensor pipe is ~92% busy (74% overall / ~80% of the time); L2 at 64% of
    its sector rate (lts throughput 74.5%) with 12% of the reads excess on the activation-code copies (1.5 sectors per
    32 B row per ncu's theoretical sectors; cause not found: rows are 32 B-aligned in the tensor). Not the limit: issue
    (22%), smem (29% of wavefronts), registers (no spill), scale handling (one LDS each).
  - Change (`MG_GEMM_V2`, 5 stays the default until the window picks): 6 = v2mb 5 stages with `epilogue<.., HOIST>`:
    the thread's 2 NT alphas = `__fdiv_rn(ws2, gs[tok])` computed once up front (16 loads in flight together, 16
    divides instead of 64 / 128), the element math and stores unchanged. 7 / 8 = `w4a4_prefill2p`, persistent v2mb
    (5 / 6 stages, min(tiles, SMs) CTAs, tiles L = blockIdx.x + i gridDim.x in v2mb's block order): one copy stream
    over a CTA's tiles (step g = i KS + s in stage g % STAGES), so the next tile's first D steps are in flight during
    this tile's last steps and its epilogue (no per-tile pipeline fill, CTA launch, barrier init, pointer setup), with
    incremental stage / round counters (STAGES 5 cost v2mb two divides by 5 a step on the uniform pipe) and the HOIST
    epilogue. `red` (SwiGLU amax partials) is reused every tile without a barrier: a warp writes tile i + 1's partials
    only after its step D of i + 1, whose copies every thread issues only after leaving tile i's epilogue (KS > D;
    shorter K takes a CTA barrier per tile). 254 / 230 registers (plain / SwiGLU), no spill; 6 stages = 98,144 B smem.
  - Bits: per element the same warp, the same ascending chain of v2_mma_step over k-steps 0..KS-1 on the same stage
    bytes, the same alpha (`__fdiv_rn` of the same operands) and the same epilogue rounding, so 6 / 7 / 8 == 5 == decode
    bit for bit: chunked == whole and batched == alone hold. CPU: tests/test_phase2_build.py::test_w4a4_prefill2p_
    stream_schedule replays the stream under random interleavings (exact mbarrier parity semantics, the kernel's
    incremental cursors, red reuse across tiles; it catches the race when KS <= D without the extra barrier) and checks
    the tile walk covers v2mb's grid once for both orders. GPU: the w4a4 matrix runs 6 / 7 / 8 (and 7 on the old grid)
    == default at T 1..257 incl. ragged rows; --bench-gemm checks each == old at 2,040 and == v2mb5 on the real gu /
    down shapes at 512 / 1,337 rows (random gs); compute-sanitizer memcheck + racecheck over the small cases on v2p.
  - Not done, and why: CUTLASS 4.9's SM120 block-scaled GEMM (TMA + warp-specialized ping-pong) would overlap one
    warpgroup's epilogue with the other's mainloop, but its 128 x 128 per-warpgroup tiles move 33% more L2 bytes per
    FLOP (227 vs 303) with L2 already at 64-75%, and once the epilogue is ~1-2 us a tile there is little left to
    overlap; same MMA, so a port could be exact, but its scale layout differs from the act-quant contract. 2-CTA /
    multicast: no cluster multicast on SM120 GeForce (r3). Down's wave tail (416 tiles = 2.45 waves) stays: splitting
    K changes bits, half-height last-wave tiles run one warp per scheduler.
  - Expected (not measured; the epilogue time is inferred from samples, the prod clock ratio not profiled): gu ~885 ->
    ~720-750 us (6), ~700-730 (7), ~1,450-1,550 TF; down ~462 -> ~390-400 us (~1,360-1,400 TF). Per 2,040-row chunk
    ~-11 to -13 ms: ~0.193 -> ~0.181 s at 0 (~11.3k tok/s), every chunk at any context the same ~-12 ms (cold 256k
    ~-1.5 s); agent-turn suffixes >= 128 rows take the same per-row cut.
  - Gate (window_prefill4.sh): w4a4 matrix -> sanitizer on v2p -> --bench-gemm (picks among 5 / 6 / 7 / 8 only forms
    that passed every bit check) -> prefill profile 0 / 32k / 128k old vs suggested -> cold TTFT 64k / 256k old vs
    suggested -> window A tokens / batched / prefill on the suggested form; `sudo bash window_prefill4.sh ncu` profiles
    gu v2mb5 vs v2p5.
- **Scheduler: decode during prefill** (sched.py `MG_MIX_MS`; CPU-built and tested, not yet timed; window:
  `window_sched.sh`; exact: scheduling only, chunked == whole and batched == alone already hold).
  - *What window C showed* (vip step, 2026-12-26): a 62k prompt, a 20k one and a 331-token priority request, all
    finished at +12.4 s. The cause was not the mixed steps but Outbox: `_step` set `hold = bool(dec)` and cleared it
    for a step with no decodes without a flush, so the events held from the last decode step (the 20k and VIP
    requests' whole responses) waited for the next decode step or idle, i.e. the 62k prefill's end. Fix: a step with no
    decodes calls `Outbox.release()` (qwengine releases before every prefill chunk). CPU:
    `test_sched_mix.py::test_events_flow_while_a_prefill_runs_alone` (fails on the old code).
  - *Cost model* (prefill4 profile: 2,040-row chunk 192 / 220 / 318 ms at 0 / 32k / 128k; ksplit bench: prefill
    attention takes ceil(rows / 680) waves, 680 rows = 85 8-row CTAs x 2 KV heads = 170 CTAs = one wave on 170 SMs, so
    512 rows cost a full wave): step ~= 5 ms + 0.085 ms x rows + waves x A(C), A = 4.8 / 14.1 / 46.8 ms at 0 / 32k /
    128k (~89 at 256k), a decode-only graph step ~11-14 ms. Per-row cost vs 2,040-row chunks [e]: 512 rows -9 / -12 /
    -16% (a wave 3/4 used, 4/3 the GEMM tiles' overhead), 680 rows -5 / -4 / -3%. Mixed step at 680 rows: 67 / 77 / 109
    / ~153 ms at 0 / 32k / 128k / 256k: >= 10 plain tokens/s up to ~100k, under it past that (one attention wave
    alone exceeds 100 ms). Smaller chunks can't help there (one wave either way; r12b: no ksplit gain at 512-1,512).
  - *Policy*: while decodes ride along, the prefill takes `mix_chunk` = `MG_MIX_CHUNK` 680 rows (engine; was 512) and
    the old full-chunk rule for a suffix < `MG_SHORT_MIX` is dropped (an 8k suffix: 12 x 67 ms ~= 4 x 192 ms, and its
    full chunks stalled streams 0.2-0.45 s a step). The scheduler keeps `late` += step ms - `MG_MIX_MS` (100) over the
    steps with a prefill and decodes, credit capped at one budget; when `late` > 0 the next step leaves the prefill out
    (decode-only: a graph replay), never two in a row, so the prefill moves at least every other step and the decode
    every step. A decoding request with a higher priority than the prefill gets `MG_MIX_MS_VIP` (50; prod runs
    `MG_PRIORITY=0`, so all equal). No cost tables: the measured step times drive it, so B, spec and context are in it.
    `MG_MIX_MS=0` restores the old policy (with `MG_MIX_CHUNK=512`: the old engine too). Metric `decode_only_steps`.
  - *Modeled trade-off* (cold prompt under one plain stream vs the same prompt alone in 2,040-row chunks [e]): 64k
    old +13% TTFT, 15.9 tok/s; new +4.8%, 13.0 tok/s, no decode-only steps. 128k old +16%, new +4.3%, 11.5 tok/s.
    256k old +19%, 10.5 tok/s; new +6.0%, 10.6 tok/s (decode-only steps past ~110k). ~1M: new +21%, 10.1 tok/s
    (budget-bound; the alternation cap keeps it to at most every other step). Spec streams get tau tokens a step, so
    ~2-4x these rates. Nothing changes when no request decodes (2,040-row chunks).
  - *Checks*: `test_sched_mix.py` (FakeEngine: alternation with no two decode-only steps in a row, decode every step,
    mean decode gap under the budget, prefill finishes in mix_chunk chunks; cheap steps: no decode-only steps;
    VIP budget only when the decoder outranks the prefill; MG_MIX_MS=0 = old chunks; the Outbox fix);
    `test_phase3_sched.py::test_mixed_spec_and_n_choices` runs the real tiny engine with MG_MIX_MS 1 ms (every other
    step decode-only, spec rounds) and every output == alone. Window: `window_sched.sh` = window B `mix` (cold 64k /
    256k alone, then under a greedy stream: old vs new policy, stream spec on / off; TTFT, stream tok/s, per-step gaps
    p50 / p90 / max, decode-only steps; prompt tokens + logprobs == alone, stream tokens equal across runs ->
    data/window_sched.json) + window B `priority`; then window C `vip` on a rebuilt image (expected [e]: the VIP and
    the 20k request end seconds before the 62k one, not with it).
- **Decode r4** (plain decode step; CPU-built, gate clean, not yet timed; window: `window_decode.sh`; exact).
  - *Where the step goes* (logs/gpu_profile_trace.json, graph replay at 128k B = 1, each kernel's end minus the
    previous end, i.e. its share of the critical path; per sliding layer, us): q|k|v|gate 21.6, qkvg_post 4.3-5.5,
    coop attention 10.7-12.2 + combine 2.4-2.7, o 11.3, post_attn 9.1-9.7, gate|up 86.5, down_act_quant 2.1-2.4, down
    45.5, post_mlp 3.0: ~198 us a layer (step 10.76 ms at short B = 1 = 52 x 198 + lm_head 0.45). Weight bytes 272.2
    MB a layer: 152 us at the 1.79 TB/s spec, 164.5 at the 1.655 TB/s gate|up reaches alone (practical floor ~9.0 ms
    a step with lm_head). gate|up / down already run at that rate (their L2 prefetch covers the glue before them);
    the gap is q|k|v|gate +2 and o +2-3 over it, and ~29 us a layer of latency-bound kernels (~1.5 ms a step), of
    which qkvg_post -> attention -> combine (~17-20 us with DRAM idle) is the longest.
  - *Why o_proj / q|k|v|gate sit above their bytes.* w4a16_decode gives a warp one 16-row tile over all of K: 416 /
    544 warps on 170 SMs, about one per scheduler, and each 64-k step costs that warp ~172 instructions (SASS of
    w4a16_decode<1,1,4,0,8>: 1,380 between the loop's 32 HMMAs; e2m1 -> bf16 byte permutes, 16 HMUL2, the scale) plus
    a dependent x load and 4 chained HMMAs. At single-warp issue (~0.5 IPC) that chain is ~9 us for o (64 steps) and
    ~15 us for q|k|v|gate (104), about their whole run: the window A sweep found every CTA shape / prefetch depth equal
    (21.5-23 / 9.6-10.9 us), and perf round 2's early release + deep prefetch put o's weights in L2 without o getting
    shorter (pair 1.00-1.07x). So the bound is the per-warp issue chain, not DRAM or SM coverage.
  - *Change: `w4a16_decode_ws`* (gemm.cuh; variant bit `GEMM_WS` = 256, n-tiles <= 2, i.e. T <= 16; above, the
    variant's w4a16_decode). A CTA owns one row tile: 4 producer warps dequantize k-steps 4u + w with w4a16_dequant
    into shared memory in A-fragment order (4 x 32 lanes x 16 B a step, conflict-free) and stage the step's x words
    (lane (g, t): row min(8 j + g, T - 1), bytes 32 t ..), x one step ahead in registers after an L1 prefetch of the
    rows; one consumer warp runs w4a16_decode's mma_bf16 calls on those same register values, k-steps ascending
    (LDS.128 + HMMA only). 2 stages x 4 steps, named barriers FULL / EMPTY (160 threads), 24 KB (NT 1) / 32 KB (NT 2):
    four / three CTAs per SM, so o (416 CTAs) and q|k|v|gate (544) fit in one wave, 72 registers. Before its PDL wait
    a CTA loads its first 16 steps of codes, dequantizes the first 2 stages and L2-prefetches p.pre steps (weights
    only). Per SM the dequant work is ~3 us for o, ~7 us for q|k|v|gate (issue spread over 10-13 warps), the
    consumer chain 64 / 104 x 4 HMMAs, so both become DRAM- (or L2-) bound. Bits: every output element is the same
    warp-level chain of the same MMAs on the same fragments: ws == w4a16_decode == prefill, batched == alone,
    verify == single, spec == plain unchanged (matrix: ws == decode at every T <= 16 incl. padding rows, MG_GEMM_WS=0
    == default). model.Cuda._var adds the bit for q|k|v|gate, o_proj and the drafter's W4A16 GEMMs (16-row rounds:
    o / down / fc ran ~0.8 TB/s for the same reason); `MG_GEMM_WS=0` restores the old kernel.
  - *o_proj resident during attention.* `MG_PDL_EARLY_COMB` (default 2; 1 = MG_PDL_EARLY's after-wait release): the
    decode combine releases o_proj before its PDL wait, so o's CTAs start while the attention runs (all coop CTAs
    have triggered by then; o reads only weights before its own wait, which needs the combine complete: perf round
    2's safety argument). With the chain gone, o's codes, first stages and its L2 prefetch (MG_L2_PF_MB 8 MB =
    ~34 of 64 steps; `MG_L2_PF_DEEP_MB=16`: all, the profile A/Bs it) land during the ~17 us of attention.
  - *Expected* [e]: o 11.3 -> ~4-6 us a layer (L2 / smem-bound after the attention), q|k|v|gate 21.6 -> ~19.5
    (DRAM), ~7-9 us a layer = ~0.35-0.45 ms a step: short B = 1 ~10.3-10.4 ms (~96-97 tok/s; round 3 10.76 / 92),
    the same per-step saving at 128k / 1M and in the W = 16 verify (NT 2). Drafter round (2.67 ms at A = 1, W4A16
    1.19 ms of it in window spec #1's profile) ~0.3-0.5 ms shorter [e].
  - *Tree size by batch* (`spec.tree_size`, MG_TREE now the largest tree, default 31): 31 nodes for a lone request
    while (verify 32 rows + drafter + 0.134) / (verify 16 rows + ...) <= `MG_TREE31_GAIN` 1.15 (the offline tokens per
    round gain of 31 over 15 nodes, tilted to live acceptance: 1.14-1.19), from data/verify_cost.json: 1.12 at short
    context, crossing 1.15 near 9k keys; 15 for B >= 2 (window PF+tree: 31 nodes lost batched) and past that
    context. MG_TREE=15 / 0 keep the old fixed behaviour.
  - *Not done.* Split-K for the GEMVs (more CTAs per tile) changes the per-element K order, so prefill would have to
    match: not taken. Glue fusion toward ~300 launches: the in-graph costs above make qkvg_post -> attention ->
    combine the target (~17-20 us a layer at short context, latency-bound: 8 sequential 64-key sub-chunks per
    512-key split); folding the combine into the attention (last CTA folds), qkvg_post into the attention prologue,
    and down_act_quant into the down GEMM each remove a launch and ~1-3 us a layer, each a multi-kernel change across
    coop / coop2 / the verify kernel; left for the next round after this window measures the GEMM side.
  - *Measure* (window_decode.sh): full matrix -> `tests/gpu_kernels.py --bench-decode` (round 3 vs r4 per GEMM /
    edge / layer + A/Bs, r4 graph == old eager x3 layers) -> `tests/gpu_profile.py --r3` vs `--tag decode_r4`
    (+ deep 16 MB, + combine release 1) -k decode tree -> window A engine kl / tokens / batched / drafter / decode ->
    window B concurrency, spec (MG_SPEC_STATS=1).

- **Decode r5** (glue fusion of the plain decode step; CPU-built, gate clean, not yet timed; window:
  `window_decode5.sh`; exact: every switch =0 restores round 4's kernels, same bits).
  - *Starting point* (r4 window: short B = 1 10.9 ms; trace per sliding layer): qkvg_post 4.3-5.5 us, combine
    2.3-2.7, post_attn 9.1-11.3, down_act_quant 2.1-2.4, post_mlp 2.9-3.9 on the critical path, the GEMMs at their
    bytes (floor ~9.0 ms). ws GEMM / early combine release measured ~0 and are off.
  - *q|k|v|gate GEMM + qkvg_post* (`MG_QKVG_FUSE`, op `qkvg_gemm`, ops_gemm.cu `w4a16_qkvg`): w4a16_decode's loop and
    epilogue (acc fp32 as before), then in the same kernel: gate CTAs cast their own columns (bf16 of the value the
    epilogue stored); each head (128 rows = 2 or 4 CTAs) is finished by the last of its CTAs to arrive (threadfence
    + per-head counter, reset by that CTA so it is zero between launches, graphs included), which runs
    qkvg_post_kernel's per-head code (glue.cuh `qkvg_head`, now shared by both kernels) on the head's accumulators
    read back through L2, every row: RMS norm, RoPE, q bf16, ring / page / dense writes. Only the decode MMA kernel
    at T <= `MG_QKVG_FUSE_T` (4: the tail runs a head's rows on 2-4 warps); otherwise, ws, and MG_QKVG_FUSE=0 the op
    launches the two kernels. model.py calls the op for every non-MG_PROJ_FP8 step (emulated in kemu as the two ops).
  - *Combine inside the attention* (`MG_ATTN_FCOMB`, attn.cuh `coop_finish`): a coop / coop2 CTA that owns its row's
    only key group (n == 1: every row at global context < 4,096) writes the row from registers; with n > 1 every CTA
    writes its partial, counts itself on a per-(row, kv head) counter after a threadfence, and the last one folds
    the n partials (L2 reads staged in the K / V buffers it is done with: one round for ring rows, J <= 8; 8 / 5
    groups a round on coop / coop2 pages, all 16 heads' states in registers). Same per-element operations and order
    as attn_combine_kernel (fold_ml from -inf / 0 / 0 ascending, o / l, gate). Off when the call may put rows on
    the 8-warp verify kernel (its partials have no counter). `__maxnreg__` pins attn_coop_kernel near round 4's
    registers: moving the unchanged partial stores into a function alone took the ring kernel 181 -> 234 (now 192;
    pages 193 / 208 tree; coop2 183 / 187), which matters for the GEMM CTAs co-resident under PDL.
  - *post_attn* (glue.cuh): `MG_POST_XPRE` reads the residual x before the PDL wait. x was last written two GEMMs back
    (post_mlp / embed) and every GEMM releases its dependents only after its own wait, so everything before the GEMM
    has completed when the post CTA starts: same values. Hypothesis for post_attn's 9-11 us vs post_mlp's 3 (same
    code but NEXT and the edit): x is cold there (~270 MB of weights since post_mlp wrote it), and its DRAM reads
    queued behind gate|up's ~15 MB of pre-wait weight loads, which post_attn itself releases right after its wait;
    unmeasured. `MG_GLUE_QBLK`: the act-quant of a norm (MODE 2: post_attn's next, prenorm_quant) stages h in smem
    and quantizes each 16-block in one thread (quant16_thread: same amax / scale / divisions as quant16_lane, same
    bytes) instead of 26 rounds of half-warp shuffles with two divisions per element.
  - *Expected* [e] per layer at short B = 1: qkvg_post 4.5 -> ~1.5 us tail (-3), combine -1..-1.5 on sliding layers
    and ~-2.5 on global (n == 1), post_attn -1 (QBLK) to -6 (if the x hypothesis holds): ~-5.5..-11 us a layer,
    -0.29..-0.57 ms a step: short B = 1 ~10.35-10.6 ms (round 4 10.9), the same saving at 128k (global n = 32:
    the fused fold about even with the combine kernel) and less at B = 4 (qkvg tail: 1 row per warp).
  - *Not done.* down_act_quant into the down GEMM: every warp owns all of K, so each of 208 CTAs would requantize
    the whole 19,968-wide row (or the last gate|up CTA does it serially: about the launch it saves). post_attn /
    post_mlp into their GEMMs: the next GEMM's 100+ CTAs would each redo the 6,656-wide norm before streaming
    weights; the same latency as the kernel removed. Sampler + readback ~0.09 ms of the step at B = 1 (one
    1,024-thread CTA per row); lm_head at 1.67 TB/s (0.45 ms) is at its bytes.
  - *Measure* (window_decode5.sh): full matrix (fused == two kernels for every output, counters reset, graph x3;
    fused combine == combine kernel on coop / coop2 / split / tree; glue with the switches off) + sanitizer ->
    `--bench-decode5` (R4D vs R5 per edge L2-cold, layers in graphs, each switch off alone, r5 graph == old eager)
    -> `gpu_profile.py --r4` vs `--tag decode_r5` (decode, tree, trace) -> window A engine kl / tokens / batched /
    drafter / decode -> window B concurrency, spec.
- **Decode attn r6** (long-context global decode attention; CPU-built, gate clean, not yet timed; window:
  `window_dattn.sh`; exact: `MG_ATTN_COOP=3` restores coop / coop2, same bits).
  - *Starting point* (global decode attention a step, 13 layers): 128k B = 1 ~1.35 ms, 1M B = 1 ~4.7 (bytes ~2.1),
    1M B = 4 ~12.4 (~8.4); bench per layer (pool of 1 layer): coop2 1M B = 1 278 us, B = 4 917, coop 128k B = 1 87.
  - *Bottleneck* (from data/attn_variants.json's sweep; no profiler yet): the work unit, not the bytes. coop / coop2
    give one CTA a whole 4,096-key group, 64 sub-chunks in one serial chain (~1.3 us each alone, ~2 us at 2 CTAs /
    SM). Steady state is near the bandwidth: coop2 B = 4 1M moves 1.21 GB in 917 us = 1.32 TB/s over 7 rounds of 340
    CTAs (~1.5 TB/s a full round). The loss is quantization and idle SMs: 1M B = 1 = 512 CTAs on 340 slots (a full
    round + a half round at one CTA per SM, latency-bound: 278 us vs 168 of bytes); B = 4 2,048 = 6.02 -> 7 rounds;
    128k B = 1 64 CTAs = one ~85 us chain each while 106 SMs idle (32k / 64k / 256k B = 1 cost the same ~85 us). Not
    the cause: NVFP4 dequant (~5% of issue slots a sub-chunk), page-table indirection (smem slice), bytes in flight
    (2 x 18 KB per SM covers ~1 us of DRAM latency at 1.8 TB/s). Separate, in-kernel unfixable: the engine's pool is
    [slot][13 layers][2 heads][64 B], so a layer reads 128 B of codes per key at a 1,664 B stride and uses half of
    each 32 B scale sector (+11% bytes): the bench now also runs that layout (Gl 13) to price it.
  - *Fix* (attn.cuh `attn_coop3_kernel`, `MG_ATTN_COOP=4`, the default): the unit is the 512-key split. Splits are
    already independent (the split state restarts at every split); only the split -> group fold is ordered.
    gridDim.x persistent CTAs (2 per SM from the occupancy API, <= 384; `MG_ATTN_COOP3_P` overrides) take contiguous
    ranges of the U = sum over rows of 2 heads x splits units (index.h `c3_lo` / `c3_cta`; split fastest, so a range
    streams consecutive keys of one row and head). The 3-stage cp.async ring of coop2 runs straight across unit /
    head / row boundaries: an issue cursor 2 sub-chunks ahead of the compute cursor, its page-table entry loaded one
    sub-chunk early (no smem slice: any range length), q reloaded only on a (row, head) change. The sub-chunk body
    is coop2's, operation for operation (p moves into its stage's dead K codes, columns swizzled: same values; 45 KB,
    211-219 registers, 2 CTAs / SM). Group fold: a CTA holding a group's first split folds its run of the group in
    registers exactly as coop2 and writes the partial; a group crossing CTAs is handed over through a fixed buffer
    (`g_c3_ws`, 8 records of 16 x 130 fp32 per CTA, 25.6 MB static): the owner's prefix state in slot 0, each later
    split's state in slot 1 + (unit - range start) of its CTA (only a CTA's first group can start before it, <= 7
    splits); after a threadfence each counts on the owner's counter (`g_c3_cnt`, one handed-over group per owner),
    and the last folds prefix then splits ascending (coop2's fold_ml / fadd / fmul per element), writes the partial,
    resets the counter, and `discard.global.L2`s the records (no write-back of dead lines). The combine kernel is
    unchanged (FCOMB is off with coop3). Partials == coop2 == coop bit for bit, so decode == prefill, verify ==
    single, batched == alone and spec == plain hold as before. `MG_ATTN_COOP3_FROM` (keys, default 1 = every row)
    splits rows with coop like coop2_from; above 256 rows a call keeps mode 3. host_test `test_c3` replays the
    unit-end decisions with symbolic states over random ragged row sets, CTA counts and arrival orders.
  - *Profiler*: `MG_ATTN_PROF=1` launches `attn_coop3_kernel<TREE, true>` (clock() laps into g_attn_prof row 2:
    wait + barrier, issue + cursor, K dequant, QK^T + max, V dequant + p, psum + P V, unit end);
    `tests/gpu_kernels.py --attn-prof-decode` prints the shares at 128k / 1M B = 1 and 1M B = 4.
  - *Expected* [e] (per SM ~1 sub-chunk / us at 2 CTAs, as coop2's full rounds; ±1 unit of imbalance): 1M B = 1
    ~200-210 us a layer in the bench (278), engine ~3.3-3.7 ms a step (4.7); 1M B = 4 ~780 (917), engine ~10.5
    (12.4); 128k B = 1 512 units -> ~30-35 us (87), engine ~0.5-0.7 ms (1.35); short contexts gain too (a 4k row
    = 16 units across CTAs instead of 2 serial 64-sub-chunk CTAs). Gap left to the bytes: the per-SM steady state
    (2 chains of 4 barriers a sub-chunk) and the pool layout's strided / half-used sectors.
  - *Measure* (window_dattn.sh): matrix (coop3 == coop at P = 1 / 2 / 3 / 7 / 40 / auto, twice, split with coop,
    with the verify kernel, tree rows; 128k / 512k / 1M rows and ragged B = 3 / 4 with 2 pool layers, coop3 graph
    x3) + sanitizer -> `--bench-dattn` (old = mode 3 vs new, 128k / 512k / 1M x B = 1 / 2 / 4, 8k / 32k, Gl 13 at
    128k / 1M; each point new == old == coop) -> `--attn-prof-decode` -> `gpu_profile.py -k decode` old vs new ->
    window A tokens / batched / decode -> window B spec (128k prompt on == off).

- **Decode attn r7** (layer-major global KV pool; CPU-built, gate clean, not yet timed; window: `window_dattn.sh`;
  exact: same bytes per token, only their order changes; `MG_KV_LAYOUT=token` restores the old pool).
  - *Window dattn (r6)*: coop3 default. Bench x3.9 at 8k, x4.7 at 32k, x2.1 at 128k B = 1, x1.22 at 1M B = 1 with a
    one-layer pool, but with the engine's 13-layer pool 128k x1.56 and 1M only x1.01 (5.16 -> 5.09 ms a step): the
    pool layout caps long context. Engine: 128k B = 1 decode 11.98 -> 11.34 ms, 1M 15.55 -> 15.26, spec at 128k
    299 -> 345 tok/s.
  - *Cause*: pool tensors were [page][slot][13 layers][2 heads][b]: one layer's read is 128 B of codes every 1,664 B
    and 16 B of scales every 208 B (half of each 32 B sector, +11% bytes), poor DRAM row locality.
  - *Layout* (kvpool `LAYOUT`, `MG_KV_LAYOUT=layer` default): [page][layer][slot][head][b], device tensors
    [pages, 13, 256, 2, 64 / 8]. One layer of one page = 32 KB of codes + 4 KB of scales, contiguous. index.h
    `kv_row(slot, Gl, gl, lm)` is the one formula every kernel uses (fetch_pages / fetch_pages_q: decode attn_kernel,
    prefill v1 / v2 / fp8, the kv8 fill, the verify kernel; coop / coop2 / coop3 incl. tree remaps; qkvg_post's and
    the fused qkvg GEMM's page write). The ops pick it from the pool tensor's rank (5-d = layer-major, Gl = size 1;
    4-d as before), so graphs and tests choose per call and both stay selectable. Python: `KVPool.slot_rows /
    set_slot_rows / set_slot_layer / page_head` (put / get, model.py tree K / V moves and the torch path's layer
    writes, partial-page state parts) and kemu's page reads / writes. Whole-page moves (fork's copy-on-write,
    extents, loads) are layout-blind. Disk: FORMAT gets `-lm` (extents hold pages in the device layout, state parts
    [13, n, 2, b]); size unchanged (3,744 B a token, 15.3 MB an extent). An old-layout cache is not matched (cold
    misses once after the switch; the cap evicts the old files).
  - *Expected* [e]: global decode attention at 1M B = 1 from 5.09 ms toward the one-layer bench's ~3.0 ms (r6 x1.22
    over coop2's 278 us a layer), i.e. a 1M step ~15.3 -> ~13.3-13.6 ms; 128k B = 1 ~-0.2 ms (x1.56 -> toward x2.1);
    B = 4 at 1M proportionally more (~-5 ms). Cold prefill's page reads (kv8 fill, attention) get contiguous too
    (compute-bound; small).
  - *Checks*: host_test (kv_row bijective, a page's layer rows contiguous); test_kvpool in both layouts; matrix
    `r7:` rows (decode / prefill / prefill v2 / coop 1, 2, 4 / fp8 kv8 fill + prefill / qkvg_post page write:
    layer-major == token-major bit for bit); `--bench-dattn` adds Gl 13 layer-major rows at 128k / 1M B = 1.

- **r12** (key-split fp8 prefill attention for short chunks at long context; CPU-built, gate clean, not yet timed;
  window: `window_r12.sh`; exact: `MG_ATTN_KSPLIT=0` restores the unsplit launches, same bits).
  - *Where wall time goes* (window kvl / def / attn9 logs; prod config fp8x 10, gaps vs the physical floor):
    1. *Long-context agent turn, suffix prefill.* Global fp8 prefill attention runs one CTA per 8 rows x kv head,
       each CTA over every key (1 CTA / SM: 99 KB smem), so a call of C = 2 ceil(n / 8) CTAs takes ceil(C / 170)
       waves of a full scan: ~21 ns a key a CTA (pp128k x10: 2,040 rows at 128k in ~8.2 ms = 3 waves), i.e. ~5.5 ms
       a layer at 256k, 72 ms a step (13 layers), 143 at 512k, 286 at 1M, whatever n <= 680 is. Agent suffixes (a
       tool result, the next user line) are mostly far below 680 rows: n = 100 fills 26 of 170 SMs (15%), a 1-row
       SSD restore (window kvl: cached 256,879 / 256,880) or a 4-row tail chunk (2,044 = 2,040 + 4) fills 2 (1%).
       Floor: the same FLOPs on all SMs, ~n / 680 of a wave. Gap at 256k: ~60-70 ms per turn for n <= 100 (of a
       TTFT ~0.4-1.1 s, whose remaining 0.1-0.3 s of restore / host overhead is unprofiled), x4 at 1M. Largest
       exact gap on the user's first priority.
    2. *Long-context decode attention* (coop3, 1.07-1.22 TB/s steady): 1M B = 4 12.7 ms of 23.2 vs ~8.4 of bytes
       (-4.3 ms, 18%), 1M B = 1 3.9 vs 2.1 (-1.8 ms, 12%), 128k B = 1 0.77 vs 0.27 (-0.5, 4%). Its clock() profile
       never ran (window dattn crashed on an env() kwarg; fixed, window r12 collects it).
    3. *Short decode / verify step* 10.8 ms vs ~9.0 of bytes: ~29 us a layer of latency-bound glue; decode r4 / r5
       (ws GEMV, fusions) measured ~0; spec round host + sample + extend ~1.5 ms of ~16.6 (9%), drafter 2.6 ms vs
       ~0.9 of bytes.
    4. *Cold long prompts*: global fp8 attention at ~420-435 TF (plateau over 4 structural rounds) ~290 of 393 s at
       1M; linear parts ~0.2 s a chunk (qkvg / o at the bf16 peak; exact W4A16 has no faster form).
  - *Not taken.* Drafter round over the previous verify: round n + 1's first token is verify n's bonus / correction
    and its context ring needs the accepted rows' taps (the extend), so it can only run on a guessed acceptance; the
    verify streams 14.9 GB at full bandwidth, so the overlap could hide only the drafter's latency part (~1.7 ms)
    on a hit, and acceptance varies 1-15 a round: low expected gain for a second scheduler. The 2M-token pool: free
    VRAM after load 3.68 GiB, the kv8 scratch cap (64 MB = 8 pieces a layer at 1M, each still 3 full waves; fills
    ~0.5% of a cold 1M) and the decode partials are not limited by it: nothing slow is forced by its size. The
    "decode layout win" for prefill: kv8_fill moves ~0.2 GB a layer a chunk (~1.8 ms a chunk vs 0.27 s of attention
    at 256k), so contiguity there is noise.
  - *Fix* (attn.cuh `attn_prefill8pp_kernel` VAR bit 13 GP + `attn_gfold8_kernel`, ops_attn.cu `run_prefill8x`,
    index.h `gp_lo` / `gp_splits`). The unsplit kernel folds each closed key group's state (my_grp, restarted at
    every group: it never depends on the row state) into the row state in row_ws, ascending, and writes the output
    on the row's last piece. GP deals a CTA row block's groups of the piece to S CTAs (blockIdx.z, contiguous ranges:
    gp_lo); each runs the unchanged per-warp sequence over its groups and leaves every group state it closes, raw
    (fp8-swizzled columns), in a scratch slot [row][kv head][group of the piece] instead of folding it. Then
    attn_gfold8_kernel (grid ncta x nkv, a warp per row) does the unsplit kernel's row-state work in its order: reset
    on the first piece (init), `fold_smem_smem<D, true, FAST>` of the piece's slots ascending (the same call on the
    same values it would read from my_grp), `write_out8<!FAST>` on the last piece (fin). So outputs == unsplit bit
    for bit, chunked == whole / batched == alone / warm == cold hold as before. Variants 3 (code default) and 10
    (prod) only (VAR 8192 / 8280; 225-254 registers, no spill); others, MG_ATTN_PROF and a failed scratch allocation
    run unsplit. S per call from a wave model (gp_splits: the call's CTAs take ceil(C S / slots) waves of
    ceil(groups / S) groups each at ~86 us a group, plus ~8 us a piece for the fold launch and the slots' round trip
    T nkv 8,320 B a group x 2 at 1.5 TB/s; S = 1 unless >= 10% faster, else the smallest S within 5% of the best,
    S <= 32); slots from the occupancy API. The slot scratch is MG_KV8_MB (64 MB) like the kv8 one: pieces shrink to
    the groups it holds for T rows (T = 100: 32 groups, unchanged; T = 300: 12). `MG_ATTN_KSPLIT_S` forces S (tests).
    A 2,040-row chunk (C = 510 = 3 full waves) never splits.
  - *Expected* [e] per global prefill call (13 layers, the model's numbers; bench to confirm): 1-4 rows at 256k
    72 -> ~3 ms, 100 rows 72 -> ~14, 300 rows 72 -> ~40; at 1M 286 -> ~10 / ~53 / ~157. Agent-turn TTFT at 256k
    with a <= 100-token suffix ~-60 ms, at 1M ~-230 ms; a 2,044-token turn's tail step -69 ms at 256k. Mixed steps
    (512-row chunks while decoding: C = 128) ~-15-20% of their global attention. Cold prefill and decode unchanged.
  - *Checks*: host_test `test_gp` (gp_lo covers each group once; a symbolic replay of pieces x splits: the fold
    kernel's per-row reset / folds / output sequence == the unsplit kernel's; gp_splits picks S = 1 for 2,040-row
    chunks and the modeled gains above); matrix `r12:` rows in the fp8 cases (300 rows at 8,800 with 7-row chunks)
    and a 140k-key case with 1 / 4 / 100 / 195-row chunks (2 pieces): fp8x 3 and 10, auto S and forced S 2 / 3 / 5,
    with 2-group pieces, whole / chunked / two sequences == MG_ATTN_KSPLIT=0 bit for bit. `--bench-ksplit`: old vs
    new per rows (1-2,040) x context (32k-1M), new == old per point. Window B step `agentlong`: 128k / 256k agent
    turns with 1 / 64 / 300 / 1,500-token suffixes, split off vs on: same tokens and logprobs, TTFT each.
  - *Window r12* (all pass): 1M attention 1 row 266 -> 16.5 ms (x16), 4 rows x13, 64 x5.3, 100 x4.4, 300 x1.9;
    agent TTFT at 256k +1 token 0.136 -> 0.072 s, +64 0.165 -> 0.095, +300 0.198 -> 0.156; 128k +1 0.085 -> 0.052.
- **r12b** (window r12b passed; exact).
  - *2,040-row "regression"* (window r12 bench x0.96-0.98 at 256k-1M): those calls never split (2,040 rows x 2 x
    8,320 B = 34 MB a group > half the 64 MB slot cap, so gmax < 2 and gp_splits returns 1; host_test asserts it),
    so with MG_ATTN_KSPLIT=1 they run the same launches; the host adds two env reads. The bench timed old, then
    new, ~40-80 ms calls back to back (clock / thermal drift favours the first); it now interleaves old / new /
    new256 over 3 rounds and takes medians. If the gap survives, it is not the split.
  - *512-1,512 rows*: those calls never split either (slot cap: 512 rows fit 1 group). `MG_KSPLIT_MB` (default =
    MG_KV8_MB) sizes the slot scratch; the bench's new256 (256 MB) shows whether 512-1,512-row calls (mixed steps,
    agent suffixes) gain: the model expects ~15-20% at C = 128 (512 rows), ~10% at 1,000, nothing at 1,512.
  - *coop3 issue* (decode attn; r6 profile 1M B = 4: issue + cursor 13% of 6,600 cycles a warp a sub-chunk, V
    dequant + p 31%, QK^T + max 23%, K dequant 13.5%, P V 13%): a 64-aligned sub-chunk stays in one page, so
    kv_row(slot0 + key) = kv_row(slot0) + key x (1 layer-major, Gl token-major): one kv_row per sub-chunk, not
    five per thread (tree-remapped keys as before; same addresses, host_test checks the identity). [e] ~1/3 of the
    issue phase, ~4-5% of the kernel: 1M B = 4 ~-0.5 ms a step, B = 1 ~-0.2. The barrier-bound body (4 CTA
    barriers a sub-chunk, 8 warps an SM, 213 registers / 45 KB: no third CTA) is the real gap; the profile now also
    runs on the engine's 13-layer layer-major pool to size it before a redesign.
  - *Window r12b* (all pass): interleaved bench 2,040 rows x1.00 (128k x0.98): no regression; 512-1,512 rows no
    gain even at MG_KSPLIT_MB=256 (left inert: the default cap never splits them). Decode 1M B = 1 14.36 -> 14.20 ms,
    1M B = 4 23.24 -> 22.53, 128k 11.22. coop3 on the 13-layer pool: V dequant + p + barrier ~30%, QK^T + max +
    barrier ~22%, K dequant + barrier ~13%, issue ~13%, P V ~12.5%; 0.96 TB/s at 1M B = 1, 1.12 at 512k B = 4.
- **r13** (coop3 decode attention, 2 CTA barriers a sub-chunk; CPU-built, gate clean, not yet timed; window:
  `window_r13.sh`; exact: `MG_ATTN_COOP3_B2=0` restores the r6 body, same bits).
  - *Why 4 barriers were 2 too many.* The r6 body: [stage landed] -> K dequant -> "K in" -> QK^T, row max to red ->
    "max in / K read" -> V dequant into the K rows, p to pf -> "p and V in" -> P V. But the dequant mapping
    (store_pages: thread tid takes key tid / 2) gives warp w exactly keys 16 w .. 16 w + 15, the rows its QK^T
    ldmatrix reads: "K in" is a __syncwarp, and V can overwrite warp w's K rows as soon as warp w is done with them
    (no other warp reads them as K). The max barrier was there for red and pf: instead each warp writes its 16
    keys' scaled, masked scores to SC (4 KB, smem 49,416 B: still 2 CTAs / SM) before V's dequant, one barrier
    covers scores + V, and every warp reduces the max over all 64 (exact in any order) and computes p for all 64
    keys itself, in pf's read order: the same expf(s - mnew) per element, the same psum order and bf16 P
    fragments, the same P V. 4x the expf per lane (32 a sub-chunk; MUFU had headroom) for 2 barriers and red.
  - *Not done (and why).* Warp-specialized dequant warps or register-direct dequant: the 4 warps share each
    sub-chunk's dequant (16 k values); a warp working a whole sub-chunk alone would dequantize 4x as much, and
    producer warps would cost registers that take the second CTA off the SM (213-221 registers / thread now). A
    third CTA does not fit (registers). The V dequant phase's share in r6 was mostly its barrier wait.
  - *Expected* [e]: the barrier waits are most of r6's "QK^T + max + barrier" and "V dequant + p + barrier"
    phases; ~15-25% fewer cycles a sub-chunk: 1M B = 4 ~1.1 -> ~1.3-1.4 TB/s (attention ~-2 ms a step), 1M B = 1
    ~-0.6 ms, 128k ~-0.1. Registers 208 -> 221 (2-barrier, no tree), 219 (tree).
  - *Checks*: matrix `r13:` rows (r6 body == coop at P auto / 1 / 2 / 3 / 7 / 40, tree rows; long-context cases
    run both bodies; every r6 check now runs the 2-barrier default) + sanitizer racecheck over the small cases;
    `--bench-dattn` times old / r6 body / 2-barrier body; `--attn-prof-decode` profiles both bodies (1-layer and
    13-layer layer-major pools; 2-barrier phases: wait + barrier, issue, K dequant, QK^T + scores, V dequant +
    barrier, max + p + psum + P V, unit end).

- **Decode attn r14** (coop3 decode attention toward the bandwidth; CPU-built, gate clean, not yet timed; window:
  `window_dattn14.sh`, ncu: `sudo bash window_dattn14.sh ncu`; exact: `MG_ATTN_COOP3_R14=1` selects it, default 0 =
  the r6 body, same bits).
  - *Starting point*: 1M B = 1 step 14.2 ms, global decode attention ~3.7 ms of it (13 layers, ~1.07 TB/s of K / V);
    1M B = 4 ~12 of 22.5 ms (~1.27 TB/s). At ~1.6 TB/s: ~2.5 / ~9.5 ms.
  - *Limiter* (SASS of the r6 body + the r12b clock() profile; ncu not yet run on it): issue and latency, not bytes,
    smem or tensor. Per 64-key sub-chunk a CTA takes ~6,600 cycles for ~1,500 instructions a warp (2 warps a
    sub-partition: ~45% of issue slots), the bandwidth needs <= ~4,700. Of the loop's 1,765 instructions 525 are
    LOP3 / PRMT / SHF, almost all the e2m1 prmt LUT (16 words a thread a sub-chunk), on the half-rate ALU pipe, and
    they sit between 4 CTA barriers that serialize each CTA's phases. smem traffic (~90 KB a CTA a sub-chunk, ~21% of
    the SM's 128 B / clock) and bf16 MMA (32 m16n8k16 a warp, ~25% of the measured 254 TF peak) have headroom. Not
    the limiter either: occupancy (smem caps it at 2 CTAs: 3 x 9 KB ring + 16 KB tile = 45 KB), DRAM latency (the
    wait phase is < 10%).
  - *Fix* (attn.cuh `attn_coop3_kernel<..., R14>`):
    1. sm_120a has `cvt.rn.bf16x2.e2m1x2` and `cvt.rn.bf16x2.e4m3x2` (F2FP.BF16.E2M1 / .E4M3.UNPACK_B, one
       instruction per 2 elements); the prmt LUT took ~20 for 8. Both conversions are exact (every e2m1 / e4m3 value
       is a bf16, -0 included), so the dequantized values and their bf16 products with the scale are the same bits
       (common.cuh `e2m1x8_to_bf16x8_hw`, `e4m3_bcast_bf16x2_hw`, attn.cuh `store_blocks_hw`). gemm.cuh / vit.cuh
       still use the LUT (not touched here).
    2. Own-warp stages: warp w copies exactly the bytes of keys 16 w .. 16 w + 15 (K / V codes 2 x 16 B a lane, the
       K and V scale words one a lane), which are the only raw bytes its lanes read (QK^T rows; the V dequant's
       store_pages mapping). A stage is ready after the thread's cp.async wait + __syncwarp: the top barrier goes.
       The issue of sub-chunk n + 2 moves behind barrier 1 of sub-chunk n, where every warp is past sub-chunk n - 1
       (its V tile, pf, stage).
    3. K straight to mma B fragments: lane (g, t), key 16 w + 8 n + g, k-step kk needs elements 16 kk + 2 t, + 1 and
       + 8, + 9 = byte t of words 2 kk and 2 kk + 1 of the key's 64 B row: one prmt (index.h `c3k_sel`), two cvts,
       two bf16 multiplies by scale kk (= block kk). The values ldmatrix read from the bf16 tile, in the same
       registers, so each mma gets the same operands. K's 16 B chunks are xor-swizzled by (key >> 1) & 3
       (`c3k_chunk`) so the 8 keys of an LDS.128 hit 8 bank groups. No K tile, no "K in" barrier.
    4. The rest is the r6 body: row max through red, barrier 1, V dequant into the bf16 tile, p into pf (one expf a
       score; r13's 4x expf is what made it slower), barrier 2, psum + P V by ldmatrix.trans. So partials == r6 ==
       coop2 bit for bit: decode == prefill, verify == single, batched == alone and spec == plain hold.
    Not taken: K scale folded into q (q x s rounds to bf16, and scaling after the mma changes the accumulation
    order: not exact); packed half2 P V (P and V are bf16 MMA operands already; any other accumulation order breaks
    the bits); 3 CTAs / SM (smem, not registers, caps it); producer warps + mbarriers (the issue is ~5 cp.async a
    thread, now behind a barrier that already exists; extra warps cost registers).
  - *Static counts* (sm_120a SASS, loop body): 1,765 -> 1,256 instructions, LOP3 + PRMT + SHF 525 -> 157, CTA
    barriers 4 -> 2, LDSM 16 -> 8, STS 22 -> 14; registers 208 -> 200 (tree 207 -> 197), no spills, smem unchanged.
  - *Expected* [e]: ~6,600 -> ~4,600-5,000 cycles a sub-chunk, 1.07 -> ~1.4-1.5 TB/s (DRAM caps it near 1.55):
    1M B = 1 attention ~3.7 -> ~2.7-2.9 ms (step ~-0.8-1.0 ms, 6-7%), 1M B = 4 ~12 -> ~10-10.5 (step ~-1.5-2 ms),
    128k B = 1 ~-0.1 ms. Long-context verify rows on coop3 gain the same per key.
  - *Checks*: host_test `test_c3k` (register fragments == ldmatrix of the r6 tile per warp / lane / k-step over random
    codes incl. -0, and the bank-group spread); matrix `r14:` rows (P auto / 1 / 2 / 3 / 7 / 40, second call, split
    with coop, + verify kernel, layer-major, 128k / 512k / 1M and ragged B = 3 / 4, graph replay x3, tree rows) and
    sanitizer memcheck + racecheck with every coop3 call on r14; `--bench-dattn` old / r6 / r14 per point (new == r6
    == coop); `--attn-prof-decode` r6 vs r14 phases; `--ncu-target dattn1m | dattn512k4`; decode profile r6 vs r14;
    window A tokens / batched / decode on r14.

- **Decode r6** (plain B = 1 decode step toward its bytes; CPU-built, gate clean, not yet timed; window:
  `window_decode6.sh`; exact: prefetches are hints, `MG_XPF=0` restores r5's launches, same bits).
  - *Bytes.* A text decode step reads **14.91 GB** (§2 card fact 2), not 15.68: the 0.76 GB embedding table is read
    one row per token. Floor 8.33 ms at the 1.79 TB/s spec, **9.01 ms** at the 1.655 TB/s gate|up reaches alone
    (window A sweep: 90.2-90.7 us for every warps / prefetch-depth config, i.e. DRAM, not the kernel).
  - *Per op, short B = 1* (window r13 profile, kernel time summed over the step; graph 10.75 ms, ops sum 12.37: PDL
    already overlaps ~1.6 ms):

    | op | GB / step | ms | TB/s | floor ms (1.79) | gap ms | gap to 1.655 |
    |---|---|---|---|---|---|---|
    | gate\|up W4A4 | 7.775 | 4.868 | 1.60 | 4.344 | 0.52 | 0.17 |
    | down W4A4 | 3.888 | 2.563 | 1.52 | 2.172 | 0.39 | 0.21 |
    | q\|k\|v\|gate W4A16 | 1.695 | 1.359 | 1.25 | 0.947 | 0.41 | 0.34 |
    | o_proj W4A16 | 0.797 | 0.822 | 0.97 | 0.445 | 0.38 | 0.34 |
    | lm_head W4A16 | 0.756 | 0.454 | 1.67 | 0.423 | 0.03 | 0 |
    | sliding attention (39) | 0.08 | 0.622 | 0.13 | 0.04 | 0.58 | |
    | global attention (13, short) | ~0 | 0.418 | | ~0 | 0.42 | |
    | post_attn / qkvg_post / post_mlp / down_act_quant / misc | ~0.01 | 1.26 | | ~0 | 1.26 | |

    On the critical path (r4 / r5 traces, per sliding layer): gate|up 86.3 us vs 83.5 of bytes, down 45.4 vs 41.8,
    q|k|v|gate ~21.6 vs 18.2, o 11.5 vs 8.6, and ~33 us of latency-bound kernels with DRAM mostly idle (qkvg_post
    4.5, attention + combine ~15, post_attn 8, post_mlp 3, down_act_quant 2.4): 198 us a layer vs 165 at 1.655 TB/s.
    So the step's gap (~1.75 ms to 9.0) is DRAM idling under the glue and attention, not GEMM bandwidth.
  - *Nsight Compute* (logs/ncu_decode.txt; a 16-row step, NT = 2, base clocks locked, so % not us): gate|up 83.8% of
    DRAM peak, 156 CTAs x 512 on 170 SMs, long-scoreboard stalls, issue 4% busy; down (4-warp config at 16 rows: 104
    CTAs) 74.2%; post_edit_residual_v2 7.8 us at 16 CTAs. Read against the unlocked sweep: gate|up / down time is the
    same for 2 / 4 / 16 warps and register prefetch 4 / 8 (gu 90.2-90.7 us = 1.655 TB/s; down 47.4-47.8 = 1.58 at
    T = 1 and 16), so more CTAs or deeper register prefetch don't move them: 14 idle SMs don't matter when the
    other 156 already hold DRAM at ~92.5% of spec. down's last ~4% (~2 us a layer) is the only GEMM headroom;
    `--bench-decode6` re-sweeps down's 2 / 4 warps x PF 4 / 8 at T = 1 / 16 to confirm. Split-K (every SM busy on a
    16-row tile) changes each element's k chain, so decode != prefill: not exact, not taken; persistent CTAs without
    it are today's one-wave grid.
  - *The edit's cost.* Rank 1 per (layer, attn | mlp), s = 1, applied inside post_edit_residual_v2 to the raw writer
    output: no extra weight matrix (the file's `B` = r is never loaded), 26.6 KB of v per call = 2.77 MB a step
    (~1.5 us of DRAM, 0.02% of the bytes). Serial work: 52 per-warp 128-element dot partials from smem, one extra
    barrier, a 52-add chain per thread (~0.1 us), 26 FMUL / FSUB per thread: estimated ~0.3-0.5 us of the 3-8 us post
    kernels, ~30-50 us a step (~0.4%). post_attn's 8 us is the norm + act-quant latency chain (two tree256
    reductions, ~10 barriers), not the edit. `--bench-decode6` times post_attn / post_mlp / a layer with v and with
    v = None to measure it.
  - *Change: cross-kernel L2 prefetch* (`MG_XPF`; perf round 2's "not done: prefetch the next GEMM from inside the
    previous one"). Until now a GEMM's weights could be prefetched only by its own CTAs before their PDL wait, i.e.
    during the one kernel before it (8 MB, ~4.5 us of DRAM). A link (ops_gemm.cu `xpf_link`, a host registry keyed
    by the weight pointer, set by model.Cuda._xpf_links at load, applied at every decode launch so graphs capture
    it) makes a decode GEMM also prefetch the first n k-steps of every row tile of the *next* GEMM's weights
    (gemm.cuh `xpf_issue`: tiles dealt across every warp of the grid, `prefetch.global.L2::evict_last`,
    `MG_XPF_HINT=0` plain), and extends the next GEMM's own prefetch past those steps. Links: o_proj -> gate|up
    before o's wait, i.e. during the attention + combine (~15-20 us of idle DRAM = ~25-30 MB): o prefetches all of
    its own 15.3 MB (`MG_XPF_O_MB` 16) + gate|up's first `MG_XPF_GU_MB` 12 MB (8 k-steps of every tile). Tail links
    (`MG_XPF=2`, after the mainloop, before the epilogue: the stall-unsafe form if prefetch issue back-pressures,
    hence opt-in): gate|up -> down (`MG_XPF_DOWN_MB` 8), down -> the next layer's q|k|v|gate (`MG_XPF_QKVG_MB` 32 =
    102 of 104 steps; the last layer: lm_head), so post_mlp / q|k|v|gate / qkvg_post overlap DRAM. With o and
    q|k|v|gate in L2, their w4a16_decode chain (~9 / ~15 us of single-warp issue, decode r4) binds, which is what
    the warp-specialized kernel removes: the window runs `MG_GEMM_WS=1` with the links. MG_XPF=1 is the code
    default; the fused q|k|v|gate kernel (MG_QKVG_FUSE, off) takes pre-wait links only.
  - *Bits.* A prefetch has no architectural effect, so every config equals MG_XPF=0 bit for bit by construction;
    checks: host_test `test_xpf` (the line ranges cover exactly the k-steps' bytes, never past the buffer); matrix
    rows "xpf tail t hint h == default" on every decode W4A4 / W4A16 config (a weight linked to itself, MG_XPF=2);
    bench: a 4-layer chain under x2ws in a graph == MG_XPF=0 eager.
  - *Expected* [e]: MG_XPF=1: gate|up reads ~12 MB a layer from L2 that DRAM moved during the attention: ~-7 us a
    layer (~-0.35 ms); o fully in L2 gains only with ws (~-5-7 us). MG_XPF=2 + ws: q|k|v|gate / o chain-free from
    L2 (~-6-12 us a layer) as long as the tail prefetch doesn't stall the GEMM tails. Range: short B = 1 10.75 ->
    ~10.2 (x1) / ~9.6-10.0 ms (x2ws) if the hints land; ~0 if L2 prefetches are dropped under load (deep prefetch
    of round 2 measured 0 on o for the chain reason above, not proof either way). Floor 9.0.
  - *Not built, and why.* gate|up + SwiGLU + down in one kernel with a grid sync: removes down_act_quant (2.4 us)
    and one ramp, costs a grid-wide barrier (~2 us) and a cooperative launch beside PDL; ≤ ~0.1 ms. L2 access-policy
    windows (cudaAccessPolicyWindow / persisting carve-out): one window per kernel node, and the step's working set
    (15 GB) is 150x the L2, so only per-access hints (above) fit. More CTAs / bulk-copy stages for gate|up / down:
    see ncu above (DRAM-bound at the sweep's ceiling). Glue fusions into GEMM tails: decode r5 measured them ~0.
  - *Measure* (window_decode6.sh): GEMM / decode / graph matrix -> `--bench-decode6` -> `gpu_profile.py -k decode`
    with MG_XPF=0 / default / MG_XPF=2 MG_GEMM_WS=1 -> window A tokens / batched / decode (default and x2ws) ->
    window B spec. Pick the default from the profile (adopt x2ws only if short and 1M B = 1 / 4 all gain).

- **Decode megakernel** (`MG_MEGA=1`, default off; plain B = 1 decode, bucket (1, 1); **SHELVED after window #5**:
  bit-exact (matrix equal at 512 / 3k / 33k / 128k, 94 greedy steps equal) but 16.97 ms vs the graph's 10.69 at
  ctx 512; per-CTA profile: ~7.1 ms of dependency waits (a grid-wide hand-off at each of ~520 GEMV ops, set by the
  slowest CTA), ~4.6 ms of ring waits (a 69 KB ring drains at every hand-off), refill try-lock contended 2x as often
  as taken; L2 lookahead 64 / 192 chunks made it worse (25.7 / 26.2 ms). Graph + PDL already overlaps the launch
  edges this design was meant to remove; window: `window_mega.sh`; exact: every output is computed by the graph path's own code, MG_MEGA=0 is the
  graph). Files: csrc/mega_plan.h (table contract + index math), csrc/mega.cuh (kernel), csrc/ops_mega.cu (records,
  launch), mega.py (record, plan, scheduler model), tests/kemu_mega.py, tests/test_mega.py, tests/gpu_mega.py.
  - *Why.* Decode r6's table: the GEMVs stream at ~1.6 TB/s, but per layer DRAM idles ~33 us under qkvg_post,
    attention + combine, post_attn, down_act_quant and post_mlp (~1.7 ms of the 10.78 ms step; floor ~9.0). Kernel
    boundaries + PDL serialize those gaps, and the L2 hints that were to fill them (MG_XPF) measured neutral. Hazy
    Research's low-latency Llama megakernel showed the fix at B = 1: keep streaming the next op's weights into
    on-chip memory while the current op finishes, with an on-GPU schedule and counters instead of launches.
  - *Plan* (mega.py, once per bucket at graph capture). `record`: model.Cuda._run runs with a recording ops object,
    so the plan is the graph step's op sequence with its tensors, scalars and variants (nothing restated). The calls
    before the first GEMM (embed_rows, prenorm) stay launches; every later call is one instruction (attention: the
    body + the combine): 526 a step (52 x 10 + 5 taps + lm_head). Dependencies come from the calls' tensors: RAW /
    WAW / WAR over byte ranges (reg.cpp's `(x!)` marks the written arguments), reduced to the direct ones (max 2
    in practice, <= 4 allowed); `hazards_covered` re-checks that every hazardous pair is ordered. CTA mapping:
    GEMVs split their 16-row tiles evenly over all 170 CTAs (`mega_range`); every other instruction runs one virtual
    block per CTA, rotating through the CTAs (`MG_MEGA_C3P` = 64 virtual blocks for coop3). One int32 row per
    instruction (`MF_*`: kind, items, CTA range, need, deps, virtual grid, threads, exclusive, k-steps, param slot)
    and one 512 B record built by `mega_rec_<op>(rec, i, *the call's arguments)`, which fills the struct the op's
    launcher would have passed its kernel (QkvgArgs through ops_glue's `qkvg_args`, AttnArgs / PostArgs / HeadArgs
    as attention() / post_edit_residual() / head_norm_rope() build them, the same checks). The SwiGLU amax partials
    move to per-layer slices of the plan's workspace (behind the counters; both zeroed by mega_step's one memset).
  - *Kernel* (one CTA of 8 warps per SM, cooperative launch so all are resident; dynamic smem 98,560 B + 1,024 static,
    254 registers, no spill / stack). Each CTA walks the table in order and runs what maps to it; thread 0 waits for an
    instruction's deps (`ld.acquire.gpu` on the counters), every task ends with a CTA barrier, `__threadfence` and one
    atomicAdd on its counter. GEMVs: warp w takes tiles w, w + 8, ...; each 16-row tile's weights arrive in chunks of
    8 k-steps (4,096 B codes + 512 B scales, contiguous in the repacked order) through a ring of 15 chunks (69 KB)
    filled by `cp.async.bulk` + mbarriers (full / empty per slot); x is staged once in shared memory. The consumer is
    w4a4_decode / w4a16_decode_main at T = 1: the same mma.sync calls on the same fragments, k-steps ascending, then
    gemm.cuh's `epilogue`; the SwiGLU 128-column amax partial (an exact max of non-negative, non-NaN floats) folds
    with an int atomicMax instead of the CTA reduction. Every other instruction runs the kernel's own source: glue.cuh,
    attn.cuh, drafter.cuh are included under macros that turn `__global__` into an inlined `__device__` function and
    redirect blockIdx / gridDim / blockDim / `__syncthreads` to the instruction's virtual block (named barrier 1 over
    its threads), so qkvg_post_kernel, attn_coop_kernel<KS_RING>, attn_coop3_kernel, attn_combine_kernel,
    down_act_quant_kernel and head_norm_rope_kernel are the same code. post_edit_residual_v2 alone is restated
    (`mega_post`, same operations and order, its per-layer constants read where used): its 28 KB of static smem per
    instantiation would not fit twice next to the ring. The attention bodies' AttnArgs also travel in the kernel
    parameters (`__grid_constant__`, 56 slots): as kernel parameters their fields are constant-bank operands, a copy
    in shared memory would be held in registers through the body; attn_coop_kernel<KS_RING> is a separate
    (`__noinline__`) function, because inlined next to coop3 ptxas spilled 8 B that neither needs alone.
  - *The issuer* (the point of the design). Thread 0 issues the CTA's chunks in table order (`mega_seq`: tile
    fastest, then chunk, then wave of 8 tiles), chunk F into the slot chunk F - 15 freed, whenever it would otherwise
    wait (dependency spins, its own warp's chunk waits, the end of a GEMV) and after each chunk its warp consumes. So
    the ring is full with the next GEMVs' weights while the CTA waits for, or runs, attention and glue: ~7.4 us of
    DRAM time per SM ahead of every gap (15 x 4.6 KB at 9.4 GB/s per SM). An attention body uses the ring's memory
    (coop<KS_RING> needs 98.5 KB): such an instruction is *exclusive*; the cursor stops at it until the CTA's task
    warps are done with it, so the ring is empty while it runs (coop blocks whose key group is past the row's keys
    touch no shared memory and don't stop it; coop3 blocks always do, hence the separate MG_MEGA_C3P). A dedicated
    producer warp was the first version: with 9 warps one SM sub-partition holds 3, capping registers at 168 and
    spilling the attention bodies; with thread 0 as the issuer the CTA has 8 warps and 255 registers. All named
    barriers are `barrier.sync` (non-aligned): thread 0 may still be issuing when the rest of its warp arrives. Any
    wait (counters, chunks, a GEMV's warps) longer than 2^34 SM clocks (~8 s) traps: a protocol fault surfaces as a
    CUDA error in the window instead of a hung GPU.
  - *Bits.* GEMV elements are the graph kernels' chains (only the bytes' route changes), every other instruction is
    the graph kernels' source, and the plan's dependencies order every hazard: so megakernel == graph step bit for
    bit, and decode == prefill, batched == alone, spec == plain hold as before.
  - *When it runs.* model.Cuda.capture_all plans and captures it after the ordinary graphs (bucket (1, 1) keeps its
    graph); forward replays it for a pure decode step of one request with one row below `MG_MEGA_CTX` keys (default
    32,768: its global attention runs on MG_MEGA_C3P = 64 CTAs, the graph's coop3 on 340). Anything else (verify
    buckets, B > 1, eager rows, hidden / tap outputs outside the drafter's buffer, tree rows, MG_GRAPHS=0) takes the
    graph path; a planning or capture failure is logged and leaves the bucket on its graph.
  - *Checks* (CPU, tests/test_mega.py): mega_host_test (ranges partition, ring order bijective and per-warp
    ascending, chunk offsets tile the weights) == mega.py's mirror; the tiny model's plan == the graph step's op list,
    hazards covered, direct deps, mappings; `mega.simulate` (the device protocol: per-CTA task order, counters, the
    issuer's in-order chunks into the ring, exclusive stops, asserting an empty ring at every exclusive start) over
    random interleavings, 13 / 33 / 40 / 170 CTAs and rings of 1 / 2 / 8 / 15 chunks: no deadlock, no task before its
    inputs; engine on emulated ops (kemu runs mega_step's records in a simulated order): MG_MEGA=1 tokens and logits
    rows == MG_MEGA=0, with the drafter's taps, the context gate. GPU (window_mega.sh, tests/gpu_mega.py): megakernel
    step == graph step bit for bit (logits, residual, every K / V row written, counters) over 6 positions at 512 /
    3,000 (ring wrapped) / 33k / 128k; bench; greedy tokens on == off; sanitizer racecheck / synccheck; window A / B.
  - *Expected* [e] at short B = 1: the gaps after o and down (post glue, down_act_quant) are covered by the ring;
    of qkvg_post + attention + combine (~20 us) ~7 us is; o's single-warp W4A16 chain (~5 us from smem) partly
    overlaps the next weights. ~13-18 us exposed per layer instead of ~33: 52 x ~180 us + lm_head 0.46 + ~0.1 =
    ~9.6-10.2 ms (~98-104 tok/s; graph 10.78 / 93). 128k (gate raised): global attention on 64 CTAs costs back
    ~0.3-0.8 ms, hence the 32k gate; spec / verify unchanged (W > 1 stays on the graphs).
  - *Risks.* The ring-fed GEMVs reaching ~1.6 TB/s (bulk copies of 4.6 KB, 7-15 in flight per SM; the graph kernels
    hold more bytes in flight in registers); thread 0's issue latency between its own chunks; o / q|k|v|gate chains
    on single warps (o's 64 steps are on the critical path after the combine); the cooperative launch inside a graph
    capture (a failure leaves the bucket on its graph); 25.6 MB more VRAM (coop3's handover buffer in this module).
  - *L2 hints past the ring* (`MG_MEGA_L2` chunks, default 0, read at plan time): a second cursor in thread 0 runs up
    to that many chunks ahead of the issue cursor, through exclusive instructions, and `prefetch.global.L2`s them,
    so DRAM can keep moving the next weights during the attention gap beyond the ring's 69 KB (32 chunks = 147 KB a
    SM, 25 MB in all; L2 96 MB). Hints only: same bits. MG_XPF found cross-kernel hints neutral; the window A/Bs 32 /
    96 here, where the hint comes from a CTA that is idle anyway.
  - *Window mega #1* (2026-12-23): the first launch faulted (719, unspecified launch failure) in every load, and the
    "bucket keeps its graph" fallback could not work (a device fault poisons the context). Not yet located: offline
    audit found co-residency (1 CTA / SM: 254 x 256 registers, 98,560 + 1,024 B smem <= the opt-in limit, both now
    checked at launch), smem opt-in, virtual block sizes (each body runs at its kernel's thread count), the barriers
    (barrier 1 over the body's threads, 2 over the CTA's, both non-aligned), plan indices (now validated on the host,
    `Mega.validate`) and the restated post's smem all consistent. Diagnosis added: `MG_MEGA_TRACE=1` (thread 0 of
    every CTA leaves (instruction, phase, aux) in host-mapped memory, `Mega.trace_report` prints it after a fault),
    the watchdog records what it waited on (`MG_MEGA_HANG_S`, default 8), tests/gpu_mega.py loads the engine without
    the megakernel and runs it alone (step `mega`, `MG_MEGA_N` = a prefix), window_mega.sh runs memcheck first and the
    engine with MG_MEGA=1 only after the matrix passes. MG_MEGA stays off everywhere else (never in prod).
  - *Window mega #2*: the trace put it in gate|up (instruction 6): 160 CTAs had finished it, 6 were still in it,
    0.5 s in (no watchdog). Cause: the ring's slots are shared by 8 warps out of order, so a warp could reach chunk
    s while the slot's previous use (another warp's chunk s - 15) had not landed or not even been issued; a parity
    wait cannot tell phase u from u - 2, so it passed, read stale bytes and released the slot early, and thread 0
    then armed a slot twice in one phase (mbarrier misuse: the fault). `mega.ring_replay` models one CTA's ring at the
    mbarrier level with the hardware's parity test and reproduces it on the real gate|up shares; fix: a warp first
    waits until thread 0 has issued its chunk (the issue count in shared memory, written after the slot is armed),
    so the previous use was consumed and the parity names this use (replay clean on every CTA). simulate had modelled
    one in-order consumer per CTA, which cannot show it. The memcheck step had not attached (venv python path).
  - *Window mega #3*: correct (no fault; matrix all equal at 512 / 3,000 / 33k / 128k; 94 greedy steps equal; window
    A passes) but slow: 16.73 ms vs the graph's 10.70 (59 tok/s), 25.6 with MG_MEGA_L2=32, measured with the trace
    on (2-3 `__threadfence_system` writes to host memory per instruction per CTA: likely ms of it; now off by
    default). Changes for #4: every warp's lane 0 refills the ring slot it frees under a shared try-lock (thread 0
    alone refilled only after its own chunks, so the ring drained between its turns; the issue itself was already one
    `cp.async.bulk` per 4.6 KB chunk); dependency spins back off 16 -> 256 ns; `MG_MEGA_PROF=1` keeps thread 0's
    clock64 totals per phase (deps, gemv, ring wait, warps wait, attention, glue, issue, total, ns, chunks) per CTA
    in device memory (`Mega.prof_report`, in gpu_mega's bench). o_proj's single-warp chain is unchanged.
  - *Window mega #4*: still correct, still 16.9 ms vs 10.7 (the trace was not it). Profile at 512 (thread 0, median
    over CTAs, overlapping): dependency waits 6,980 us, GEMV 8,899 (of which waiting for chunks 4,562), issuer 6,505
    (mostly its polling inside those waits), warps 707, attention 20, total 16,806. The GEMV phases themselves move
    the 14.9 GB at ~1.67 TB/s; the loss is ~13 us per hand-off (520 a step) where DRAM idles past the ring. Read:
    (a) every CTA walked all 526 table rows from L2 and each mapped instruction cost ~10 dependent L2 loads (row
    fields, its deps one by one, each dep's need, the record) on the critical path of every hand-off; (b) the ring
    (69 KB a SM) covers ~7 us; (c) per-op imbalance of one tile (o / down: 2 vs 3 tiles a CTA = 50%; q|k|v|gate 3
    vs 4) adds the slowest CTA's extra tile to each hand-off. Changes for #5: per-CTA task lists in shared memory
    (only the instructions a CTA works in), the next task's row and record prefetched into L1, each dep's need
    carried in the row (MF_NEED0..3, one round of loads per wait); the L2 hint cursor uses one
    `cp.async.bulk.prefetch.L2` per chunk part (was 36 line prefetches); issuer try-lock taken / contended counts in
    MG_MEGA_PROF. Not done: chunk-level balance would split a tile's k chain across CTAs (exact with an fp32
    hand-off, but the tail's wait holds ring slots of its CTA: a serial chain across CTAs unless the tail runs in
    a separate last wave, which adds a single-warp tail per op), left for the profile to justify.
  - *Not done.* Verify buckets (T = 16 / 32: NT = 2 / 4 consumers, the 8-warp verify attention); o / q|k|v|gate
    dequant split over warps (decode r4's ws kernel structure) to shorten their chains.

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
  CTA per row since spec perf, §8; J global key groups per bucket, window A perf below; 6 sliding). Padding rows
  repeat the last real position (position 0 with one CTA per row), write no ring row and send their page writes to a trash page-table row (all page 0, the pool's zero
  page) and a trash ring (rings are [slots + 1, ...]), so they never touch live state. Per-step values go through one
  pinned int32 meta buffer and one H2D copy (staging reuse waits on that copy's event). The prenorm of layer i + 1
  (and the final norm) is fused into layer i's MLP post-norm kernel, the pre-FFN act-quant into the attention
  post-norm: 9 launches per layer + the decode combines (decode r5, decode-sized steps: 7, qkvg_post inside the
  q|k|v|gate GEMM and the combine inside the coop attention).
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
  `prenorm` (gain w) / fp32 adds / `vit_gemm` VE_F32_DEC (conv projection, bf16 x bf16 fp32 acc = kref.mm; the
  few-row kernel of §8 "spec perf") / `drafter_conv` / W4A16 GEMMs / `head_norm_rope` / `swiglu_bf16`, then raw lm_head into the decode logits buffer, `topk_rows`, the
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

- **Sparse global attention** (SHELVED after windows sparse r1-r5: default off, `MG_SPARSE=0` in code and compose;
  the code stays; window: `window_sparse.sh`). New numerics. Conclusion and results table at the end of this entry.
  - *Why.* Six exact restructures of global prefill attention plateaued at ~415-435 TF (cold prefill r1-r13): a
    cold 1M prompt is ~390 s, ~75% of it global fp8 attention; long agent turns pay global attention in the suffix
    prefill and every decode step (1M B = 4: 12.7 of 22.5 ms). The remaining lever is computing less.
  - *Literature, what fits pages of 256 with NVFP4 K.* Quest (per-page elementwise K min / max, the bound
    sum_d max(q_d min_d, q_d max_d) >= every q.k in the page, top-K pages per query) for decode / verify; MoBA / NSA
    (block top-K with the current block and a local window always kept) with a pooled query (MInference / FlexPrefill
    estimate block patterns from pooled queries) for prefill; StreamingLLM's sink. XAttention's antidiagonal scoring
    and DuoAttention's per-head split need per-head key sets, and the pool shares one page table across both kv heads
    and all 13 layers' attention calls: not taken. A cumulative-score threshold budget (FlexPrefill / XAttention) makes
    the key counts data-dependent, and the prefill kernel's scratch table (kvs) and the graphs' launches need them on
    the host: fixed page budgets only.
  - *The trick: no kernel change.* The 13 global layers are NoPE, so a key's position only enters the causal mask.
    Attending to a subset of whole pages is the dense kernel over a *virtual page table* listing only the kept pages,
    with every query row's position shifted down by the dropped tokens (D, a multiple of 256: in-page offsets keep).
    coop3 decode, the fp8 ping-pong prefill + kv8 fill + key split, the tree remap (index.h tree_key is
    shift-invariant) all run unchanged on (virtual table row, virtual position). A full budget gives the identity
    table and D = 0: dense bit for bit.
  - *Units and the plan* (sparse.py `plan`). A decode / verify row is a unit (c = its position); a prefill chunk is
    cut into `MG_SPARSE_QB`-row units (default 128) at absolute multiples (c = the chunk's first position). A unit at
    positions [a, b] keeps: the first `MG_SPARSE_SINK` pages (1), the top-K candidates (`MG_SPARSE_PAGES`, default
    256), then every page from rs = min(page(a - `MG_SPARSE_RECENT`), page(c)) (2,048) to its last readable page
    (a verify tree's storage rows: pos0 + n - 1). Candidates are the full pages between the sinks and rs, so their
    summaries are final and the chunk's own rows (pages summarized only at the end of the step) are always attended
    densely. A unit is dense (real table, real positions) below `MG_SPARSE_FROM` keys (65,536) or when the candidates
    fit the budget; `MG_SPARSE_FORCE=1` sends those through the selection too (the identity table: the matrix's
    full-budget check). All knobs are read per step; a captured graph reads them from the meta buffer.
  - *Summaries* (csrc/sparse.cuh `kv_summary_kernel`, kref.sparse_summary): per page, layer, kv head and dim, the min
    and max of the dequantized K (bf16: exact, e2m1 x e4m3 has <= 6 bits; -0 -> +0). model.Cuda keeps them in `km`
    [pool pages, 13, 2, 2, 128] bf16 (13,312 B a page, 109 MB at the 2M pool, only under MG_SPARSE=1 at load) and
    writes them at the end of every step for the pages the step wrote (`sum` list in the meta: graph-safe), after SSD
    loads (kvpool `on_pages`) and after tree K / V moves. Not on disk: they are derived from K, so no FORMAT bump, the
    512 GB cache stays valid and extents stay 15.3 MB; a restore recomputes them (~1 ms a GB of pages). A page's
    final summary is always written: the step that writes its last slot with accepted tokens touches it (a verify
    step's rejected rows are rewritten, and resummarized, by the next step).
  - *Selection* (`sparse_select` op, 4 launches a global layer when a block has sparse units; kref sparse_pool /
    sparse_scores / sparse_pick, bit-exact: the choice is discrete). Pool: the unit's queries summed in row order, /
    n (a decode row: itself). Score pass 1: the Quest bound per (candidate, q head), sequential over d, each head's max
    over the candidates (atomicMax of an order-preserving key: order-independent). Pass 2: s = max over heads of (bound
    - head max): a page counts if it is near its best page for any head (top-K per head, unioned by the max).
    Persistent CTAs over 32-candidate tiles (a unit found by binary search over nondecreasing tile starts). Pick: one
    1,024-thread CTA a unit, a 32-step radix select of the K-th key, the K largest (ties to the lower index) compacted
    in index order, written with the sinks and the recent pages into the unit's virtual table row (tbl32 rows after
    the eager rows: one per decode row, then the eager units).
  - *Wiring* (model.py). Torch path `_layer`: the same plan / kref selection, keys gathered, the attention on
    virtual positions. Cuda `_sp_fill`: vpos / vrst meta rows (= pos / rst for dense rows), descriptor blocks (decode
    rows at fixed slots: graph-safe; eager units), the eager calls (<= 4 units a call: the fp8 kernel's kvs table holds
    4 sequences; each unit is a pseudo-sequence whose CTAs never straddle it), the summary list. Each decode bucket
    gets a second graph with the selection (`sgraphs`), replayed when a decode row is sparse that step; the dense graph
    adds only the per-step summary launch. Sparse decode turns the verify kernel off (its 8-row groups share one table
    row; coop3 reads row_slot per one-row CTA) and multi-row decode CTAs (MG_VERIFY_CTA 0 / 4) stay dense.
  - *Bit properties, sparse on.* Hold: batched == alone, spec == plain (a verify row selects exactly as the plain
    decode row at its position: same q, same final summaries, same plan from its own position), graph == eager,
    emulated CUDA path == torch path, below FROM / full budget == dense. Relaxed: chunked == whole and warm == cold
    (the prefill units' recent window reaches back to the chunk's start), decode == prefill (as fp8).
  - *Expected* [e] (bench + window measure): per row ~K x 256 + ~3.3k keys (sink, recent, in-chunk) against ~512k on
    average for a cold 1M prompt; the 4-unit calls run ~60-70% of the dense kernel's efficiency (key split folds,
    waves). Cold 1M (~100 s of linears + ~290 s attention): K 64 ~120 s (x3.2), 256 ~160 s (x2.4), 1,024 ~330 s. Cold
    256k (45.4 s; sparse rows only past 64k): K 64 ~33 s, 256 ~40 s. Decode 1M: B = 1 global attention 3.9 -> ~0.9 ms
    incl. ~0.3 ms of selection (step ~14.2 -> ~11.2 ms), B = 4 12.7 -> ~2 ms (step ~22.5 -> ~12 ms) at K 256. The
    1M suffix prefill of an agent turn shrinks the same way (~16.5 ms of global attention for one row -> ~1-2 ms).
  - *Checks.* CPU (tests/test_sparse.py): the plan (candidates, recent window incl. tree rows, D), the kernels'
    selection algorithm replayed in numpy == kref (ties, K = all, 8,192 candidates) and the tile -> unit search, kemu's
    kv_summary == kref in both layouts, the SSD-load hook, torch path below FROM / full budget == dense bit for bit,
    emulated CUDA == torch (tokens + top-5 logprobs, prefill units in several calls, sparse graphs), full budget ==
    dense on the CUDA path, verify rows == plain, an SSD restore. GPU matrix (`-k sparse`): kv_summary and
    sparse_select == kref (eager and in a graph), virtual tables == compacted pools (the kept pages copied into a
    fresh pool, dense kernels: decode coop3 rows, fp8x 10 / 3 prefill units in 4-unit calls) and full budget == dense,
    bit for bit. `--bench-sparse`: one layer dense vs select + sparse attention at 128k / 512k / ~1M, K 64 / 256 /
    1,024 (decode B = 1 / 4, a 2,040-row prefill chunk).
  - *Gate* (window_sparse.sh; prod numerics fp8x 10 underneath; ~110 min): matrix -> bench -> cold TTFT 256k / ~1M
    dense and per budget -> decode at 1M B = 1 / 4 per budget -> per budget: needle 256k, ~60k copy (sparse from 16k
    keys, bf16 dense reference), kl8 (7 short prompts: below every threshold, == dense) -> kl8long 16k / 64k / 128k
    + a frozen ~256k doc (MG_KL8LONG_256), 8 seeds, every budget in one step (`10kK` entries, sparse from 8k keys) ->
    the ~1M needle through the server (haystack prefill + 2 restored agent turns) per budget. Adoption (budget, FROM)
    is the user's call on those numbers.
  - *Not done.* Per-head page sets (DuoAttention-style; one page table per call), a cumulative-score budget (host
    key counts), cached selections across prefill units or decode steps (Quest reselects every step; the selection is
    ~0.3 ms a step at 1M B = 1), sparse sliding layers (2,048 keys already).
  - *Window sparse (r1, measured).* Matrix all bit-exact. K 1,024 passes every gate (<= 256k it is dense; 1M needle
    OK): cold 1M 394 -> 272 s, decode 1M B = 1 14.2 -> 12.3 ms, B = 4 22.5 -> 15.0; adopted in compose.musegine.yaml
    (MG_SPARSE=1, MG_SPARSE_PAGES=1024). K 256: cold 1M 159 s, 256k 38 s, needles 256k / 1M and copy pass, kl8long
    fails at 128k (mean KL 1.13x noise, top-1 0.973 vs 0.977) and 256k (3.7x, 0.923 vs 0.963). K 64 fails the 256k
    needle, kl8long >= 64k and the 1M needle (cold 1M 126 s). Decode selection at 128k: 31 us vs 23 us of attention a
    layer.
  - *Sparse r2 (selection quality; CPU-built, gate clean, not yet run; window: `window_sparse.sh`, now the r2 sweep).*
    Knobs, all read per step (graph-safe: score kind and rows a pooled query ride in the unit descriptor, SD 14):
    `MG_SPARSE_SUB` (rows a pooled query inside a prefill unit, <= 8 sub-queries a unit: a page counts if it is near
    its best page for any (sub-query, head); kref sparse_pool(q, sub)), `MG_SPARSE_SCORE=1` (the page's box centre
    sum_d q (min + max) / 2 instead of Quest's bound, which a few outlier dims of a page dominate; same summaries, exact
    halving), `MG_SPARSE_FRAC` (K = max(MG_SPARSE_PAGES, ceil(FRAC x candidates)): a budget proportional to context
    with a floor), plus the existing MG_SPARSE_RECENT / SINK / QB. Decode blocks skip the pool launch (a one-row unit's
    pooled query is the row itself, read by the score kernel; `sparse_select(..., inrow)`), and the pick kernel resets
    the unit's head maxima after use (no reset in the pool). Per-kv-head page sets stay out: the attention kernels take
    one page-table row per query row (row_slot[cta.x]) for both kv heads, so per-head tables need a kernel change.
    The window runs kl8long 16k-256k for K 256 / 512 plain and with variants A (recent 8k, 4 sinks, centre, 32-row
    sub-queries), B (A with Quest's bound), C (recent 16k, 4 sinks, centre, 64-row units of 16-row sub-queries) in one
    step, then takes K 512 plain and the smallest-K config that passed every kl8long prompt through cold TTFT, decode
    1M, needle 256k + copy and the 1M needle.
  - *Window sparse r2 (failed): `misaligned address` in every engine run* (kl8long at 128k, cold, decode, the 1M
    needle), matrix all pass. Cause: the descriptor grew 12 -> 14 ints, so the meta regions after it moved by 8 bytes
    and the sparse prefill calls' CTA table (`csp`), which the attention kernels read as int4, sat 8 bytes off 16; the
    matrix cases built their own (aligned) tensors. Fix: `Cuda._views` starts every region after the per-row arrays on
    16 bytes (the dense layout's offsets are unchanged: they already were). Guards: the global-attention block of a
    step is now `Cuda._gattn`, and the matrix case 'sparse engine shapes' drives it on a weightless backend attached
    to the real pool (2M tokens, 13 layers, layer-major), meta buffer and tables: a 2,040-row chunk at 300k and decode
    B = 1 / 4 (eager and captured), dense / full budget (== dense) / K 1,024 / K 256 / K 256 variant A, plus the
    alignment of every int4-read region; tests/test_sparse.py runs it on the CPU with emulated ops. K 1,024 plain
    computes what r1 did (whole-unit pooled query, Quest bound: the r2 defaults); the window re-measures it first.
  - *Window r2b / r3 quick sweep (measured).* K 512 plain: cold 1M 198 s, needles / copy pass, kl8long 256k 0.0785 vs
    noise 0.047. Variant C (recent 16k, 4 sinks, centre score, 64-row units of 16-row sub-queries) is the best
    selection: K 512@C 256k 0.0566 (1.2x); K 640@C passes every gate (kl8long 256k 0.0457 vs 0.047; needles 256k / 1M,
    copy), cold 1M 241.6 s, decode 1M B = 1 12.02 ms, B = 4 13.94 ms; cold 256k 47.6 s vs dense 45 (no gain there).
    Adopted in compose.musegine.yaml: PAGES 640, RECENT 16384, SINK 4, SCORE 1, SUB 16, QB 64, FROM 393216.
  - *Sparse r3 (per-kv-head page sets; CPU-built, gate clean, not yet run).* `MG_SPARSE_HEADS=1`: each kv head keeps
    its own K pages, picked from its own 16 q heads' scores (score pass 2 reduces per half-warp; the pick runs one CTA
    per (unit, kv head)). Kernel change, the only one sparse needed: a negative row slot r names kv head h's page
    table row ~r + h (index.h `tbl_row`), applied at every page-table read of the attention kernels (fetch_pages, coop,
    coop2, coop3 via C3Row.hs, the prefill v1 / v2 / verify kernels, kv8_fill); r >= 0 reads as before, so every dense
    and shared-table path keeps its bits (registers: coop3's default instance and the fp8 ping-pong / kv8 fill
    unchanged, coop3 variants within -6 / +4, prefill v1 fallback 248 -> 255, no spills). The two heads keep the same
    key count, so the virtual positions stay shared; each unit owns two adjacent virtual table rows. kref
    sparse_pick(nkv=2), the torch path and kemu gather keys per head. Checks: emulated == torch with heads on, the
    matrix selection case with a per-head unit, the engine-shapes case with per-head K and full budget (== dense).
    Profiling: `tests/gpu_profile.py -k prefill` takes MG_PROF_PREFILL_CTX (the cold 1M cost split per op, dense vs
    sparse); kl8long gains a frozen ~512k doc (MG_KL8LONG_512, a 4-seed bf16 band). Not built: a cheaper selection
    (fused into the attention prologue, or 2-level summaries): at 256k the budget, not the selection, makes sparse a
    loss (640 pages = 164k keys against ~128k dense on average), and the profile sizes the selection at 512k / 1M
    first.
  - *Windows sparse4 / sparse5 / book1m (measured).* Per-op profile of a 2,040-row chunk (sparse 640@C, the adopted
    r2b config): at 1M dense 1,233 ms (global attention 1,042) vs sparse 486 (attention 284, selection 7.6-14.7); at
    512k 717 vs 470. The selection is cheap; attention dominates. The ~512k doc (4-seed band, noise 0.0219) failed
    640@E (0.0400) and 384-512@E (~0.047), so compose went back to MG_SPARSE=0. The code-text ~1M doc was degenerate
    (noise 0.0003, top-1 1.000: ~93% of its scored tail continues an earlier 8-gram), so it was replaced by book1m
    (8 Project Gutenberg novels, 1,000,744 tokens, the first novel's ending scored ~1M tokens after its start; 1% of
    the tail copyable; 2-seed band: noise 0.0582, top-1 0.89).
  - *Results (kl8long mean KL vs the noise band's worst seed; pass = <= 1.05x and top-1 within 2 points).*

    | config | 128k | 256k | 512k | 1M (book1m) | cold 256k / 512k / 1M (s) | decode 1M B = 1 / 4 (ms) |
    |---|---|---|---|---|---|---|
    | noise band | 0.0198 | 0.047 | 0.0219 | 0.0582 | | |
    | dense (prod fp8x 10) | pass | pass | 0.0221 pass | 0.0559 pass | 45 / - / 394 | 14.2 / 22.5 |
    | K 64 (r1) | - | needle 256k / 1M fail | | | - / - / 126 | |
    | K 256 (r1) | 0.0223 fail | 0.172 fail | | | 38 / - / 159 | |
    | K 512 (r1) | 0.0161 | 0.0785 fail | | | 44 / - / 198 | |
    | K 1,024 (r1, adopted then) | dense | dense | | needle pass | 45 / - / 272 (269 r2b) | 12.3 / 15.0 |
    | K 256@A / @C (r2) | 0.0197 / 0.0190 | 0.181 / 0.153 fail | | | | |
    | K 512@A / @B / @C (r2) | 0.0161 | 0.0824 / 0.0772 / 0.0566 fail | | | | |
    | K 640@C (r2, adopted then, FROM 393k) | pass | 0.0457 pass | | needle pass | 47.6 / - / 241.6 | 12.02 / 13.94 |
    | K 768@C | | 0.0436 pass | | | | |
    | K 384-512@E (per kv head, r3) | | ~0.062-0.065 fail | ~0.047 fail | | | |
    | K 640@E | | 0.0426 pass | 0.0400 fail | | | |
    | K 1,024@C / @E | | | 0.0293 / 0.0297 fail | | | |
    | K 640@F (40% of candidates) | | | 0.0313 fail | | | |
    | K 640@G (50%) | | | 0.0266 fail | 0.0710 fail | | |
    | K 1536@E (~75% of pages) | | | 0.0229 pass | | | |
    | K 640@H (80%, FROM 393k) | | | | 0.0615 fail (1.06x) | - / 133 / 436 | 14.16 / 21.4 |

    Variants: A = recent 8k, 4 sinks, centre score, 32-row sub-queries; B = A with Quest's bound; C = recent 16k, 4
    sinks, centre score, 64-row units of 16-row sub-queries; E = C per kv head; F / G / H = E with K = max(640,
    0.4 / 0.5 / 0.8 x candidates). Needles (256k, 1M) and the ~60k copy passed for every config from K 256 up.
  - *Conclusion.* Under the strict gates (kl8long on natural far-context text, not just needles), the global layers
    need ~75-80% of their pages from 512k to 1M: the KL budget scales with context, it does not stay a fixed page
    count. At 80%, the selection plus the prefill's fragmentation (<= 4 units a call, key-split folds, smaller waves)
    cost more than the 20% of keys skipped: cold 1M 436 s vs 394 dense, decode at parity. Budgets that save time
    (16-50% of pages: cold 1M 126-242 s, decode 1M B = 4 22.5 -> 14 ms) pass the needles and copy but fail kl8long
    at >= 256k. So sparse global attention cannot save time at 512k-1M on this model within the accuracy gates:
    shelved, MG_SPARSE default 0. Kept: the kernels (kv_summary, sparse_select), the per-kv-head table read
    (tbl_row: dense bits unchanged), the matrix and engine-shapes cases, the frozen 512k and book1m docs (good long
    gates for any future approximate-attention work). What would reopen it: a selection that reaches dense KL at
    <= ~50% of pages (e.g. learned / trained retrieval heads), or a sparse kernel without the per-call fragmentation
    (per-CTA page lists inside the fp8 kernel instead of virtual tables, 4-unit calls).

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

**Lossless weights (entropy coding), studied 2026-12-23, not built.** We asked whether decode could read fewer
weight bytes per step without changing any bit (DFloat11-style). The measurement covered layers 0/3/13/26/39/51
and a row sample of lm_head and embed, on CPU. The e2m1 codes are nearly incompressible: order-0 entropy is 3.899
bits per code for every matrix type. Conditioning on position-in-block gives 3.899, on the block scale 3.886, and
on the code pair 3.898. A Huffman code with a ≤8-bit table reaches 3.925 bits, and a byte-pair code with a ≤12-bit
table reaches 3.915. Every block contains a ±6 code (QAT uses the full e2m1 range), so the codes carry little
structure. The e4m3 scales compress better. Per matrix they come to 3.57-3.84 bits; pooled across matrices
4.1-4.25. A neighbour in K, the row above, or both together gives ≤0.1 bit more. The codes are 8/9 of the step
bytes and save about 1.9%. The scales are 1/9 and save about 5.9%. The practical total is about 7.5% of 14.91
GB, and the ideal entropy bound is about 8.6%. That is under the 8% bar. Kernel time would gain less than bytes,
because the decode GEMMs are long-scoreboard bound at about 1.6 TB/s and a variable-length decode adds dependent
latency to the load path. The one cheap leftover is scales-only: 4 bits relative to the row maximum, with
escapes. 90-98% of the scales fall within 15 codes of their row max, which would save about 5% of bytes. Built as
scale4 below.

**scale4 (compact block scales, built 2026-12-23, MG_SCALE4=1; shelved after window scale4: exact but slower, default off, code kept).** The decode
GEMMs read each weight's e4m3 scales from a 4-bit form and rebuild the exact bytes in registers, so every output bit is
unchanged. *Scheme (fixed length, no variable streams).* One base byte per physical row, plus a 36-byte record per
(16-row tile, 64-k step), which is exactly the 64 B of scales one decode k-step reads today. The record holds 32 bytes
of nibbles, and nibble v < 15 is the scale byte base + v. The other 4 bytes are escape slots. Nibble 15 takes the next
slot in a fixed lane rank (`kref.scale4_order`). A record with more than 4 escapes is an overflow record, and the
kernel reads those 64 scales from the full repacked array. That array stays in memory for prefill (+0.95 GB of
VRAM, which shrinks the pool by about 250k tokens when free memory binds). *Group size from the real weights* (CPU, scales only,
layers 0 / 13 / 26 / 39 / 51). A base taken as the row max covers only 84-96% of the scales.
The best 15-wide window per row covers 96.8% (q|k|v|gate), 97.7% (o), 99.1% (gate|up) and 98.7% (down). That is ≈ the
row's 15 most frequent values (the distribution is unimodal, so a value table buys nothing over base + v). The same
window per 16 rows covers 95-98%, per matrix 93-98%. Per row costs 1 B per 208-624 B of nibbles and halves the escape
rate, so the base is per row. With per-row bases a step record sees 0.6 (gate|up), 0.8 (down), 0.9 (q|k|v|gate) and
1.5 (o) escapes on average. Expected bytes per record, 32 + E + 64 P(> E escapes), are lowest at E = 4 for every
type (36.1 / 36.2 / 38.4 / 38.8 B), so E = 4 everywhere: one kernel form. *Bytes (scale4.py report,
data/scale4_convert.json, overflow records counted at their full 64 B).* Per step 1.657 GB of scales become 0.947 GB
read (-0.710 GB = 4.8% of 14.91 GB). By type, scales saved / step saved: gate|up 43.4% / 4.8%, down 43.4% / 4.8%,
q|k|v|gate 41.8% / 4.6%, o 36.9% / 4.1%, lm_head 42.9% / 4.8%. Overflow records run 0.1-0.9% of the MLP records
and up to 16% of q|k|v|gate in the last layers. *Kernels* (`csrc/scale4.cuh`, launchers `csrc/scale4_ops.cuh`).
w4a4_decode_s4 and w4a4_skinny_s4 (gate|up, down) and w4a16_s4 (q|k|v|gate, o, lm_head; the decode kernel is its
G = 1) copy w4a4_decode / w4a4_skinny / w4a16_skinny with only the scale loads swapped. Each lane loads its u16 / u8 of
nibbles and the record's escape word (one broadcast transaction). A record is decoded PF / 2 k-steps after its load
into a ring of decoded words, so the decode work and an overflow record's dependent load land several k-steps ahead
of the MMA that uses them. A record without escapes costs ~5 ALU ops: byte-permute spread, carry-free add of the
bases. One with escapes adds a vote, 2-4 ballots and popcounts. Gate|up at 4 n-tiles runs PF 4 and the skinny gate|up
at 8 n-tiles PF 2, because an 8 / 4-deep ring spills at 128 registers; the prefetch depth changes no bit. *Wiring.*
gemm_w4a4 / gemm_w4a16 hand their decode and skinny launches to scale4 when MG_SCALE4=1 (read at launch) and the
weight is linked. The variant, warps, PF, n-tile and token-group choices are the old launcher's. The cc / ws / fused
q|k|v|gate / megakernel / prefill paths keep the full scales. model.Cuda links a matrix from the sidecar
(`<model_dir>/scale4.bin`, MG_SCALE4_PATH) only after `scale4_check` has decoded every record on the device
with the GEMMs' own function and matched the repacked scales, so a stale sidecar links nothing. *Correctness.*
tests/test_scale4.py (CPU) covers the kref round trip, physical order == the index.h repack, and the kernels' lane
algorithm emulated bit for bit against kref on real-shaped, edge and overflow-heavy records; through kemu it covers
the converter → link → reject-stale path on the tiny model. tests/gpu_scale4.py checks every matrix of the model on
the device, then the GEMM matrix MG_SCALE4=1 == 0 for T = 1..64 × variants + xpf (with a check that the scale4 kernel
really ran), then the per-GEMM bench. *Expected* [e]: the GEMMs are DRAM-bound at ~1.5 TB/s, so -4.8% of their bytes
is ≈ -0.45 ms of the ~10.75 ms step at B = 1 (93 → ~97 tok/s) if the extra loads and ALU work stay hidden.
*Window scale4 (2026-12-23) [m]: exact, slower; shelved.* Exactness held everywhere: 209 matrices passed
scale4_check, 2,812 GEMM matrix cases were bit-equal, and engine tokens / batched / spec matched plain. The step got
slower: short B = 1 10.79 → 15.21 ms, 128k 11.22 → 15.70 ms, 1M 14.19 → 18.73 ms; spec code tok/s 263 → 226. Per op,
gemm:down went 2.56 → 5.66 ms, gate|up 4.86 → 4.81 ms (about no gain), and q|k|v|gate also rose. The deciding
result is gate|up: it read 43% fewer scale bytes for the same time. So the decode GEMMs are bound by load latency, not
by bytes. Saving bytes then cannot pay, and the extra per-step loads (nibbles + escape word in place of one scale
word) and the decode ALU work only add, so scale4 cannot beat the baseline even with down fixed. MG_SCALE4 stays off
and the code stays in. *Open item:* the isolated bench (gpu_scale4.py, L2-cold, one GEMM) projected a step saving
(projected_ms), while the engine's down got 2.2× slower. Either the engine's down links a slower config than the one
benched (suspects: the PF 4 / PF 2 spill workarounds, or the variant / warp choice at the engine's T), or the engine's
down path differs from the benched launch (graph capture, xpf links, PDL neighbours). Unresolved; check with ncu on
the engine's down launch before reusing any of this.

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
- **Spec perf (after window B #2; CPU-built, build gate clean, not yet timed: `window_spec.sh`).**
  - *Accounting.* tok/s = tokens per round / (drafter round + verify + sampler + drafter extend + host ms per round).
    Measured [m]: plain step 10.8 ms (B = 1 short); drafter round 5.0 ms at A = 1 (graph replay), of which
    `vit_gemm` 2.18 ms: the 10 conv kernel projections (1,664 × 6,656 bf16) and the selector projection ran on the
    ViT's 128 × 128 CTA, 13 and 2 CTAs at M = 16, ~100 GB/s; the rest is attention 0.54, W4A16 GEMMs 1.19 (o + down
    only ~0.8 TB/s), raw lm_head 0.47, top-16 0.19. Not measured in window B: the 16-row verify, extend and host time.
    With an assumed ~11.8 ms verify [e] and ~1.4 ms of the rest, a round is ~18 ms, so window B's 149 / 104 / 258 /
    233 tok/s (code / prose / tools / reasoning) imply ~2.7 / 1.9 / 4.6 / 4.2 tokens per round against the offline
    4.47 / 3.14 / 7.66 / 7.94 at w = 16 (offline: short, reasoning-heavy outputs; see the caveats above).
  - *Few-row drafter projections.* `vit_gemm(..., VE_F32_DEC)` = `bf16_skinny_kernel` (csrc/vit.cuh): swap-AB like
    `w4a16_decode` (weight rows = MMA M, the same per-lane k layout), one CTA per 16 weight rows, 8 warps on fixed K
    slices summed in warp order, 64-row chunks; a row's value never depends on M (checked: rows alone == in a
    batch). 104 CTAs for the conv projections: ~22 MB each at ~1.4 TB/s ≈ 16 µs [e], so the round drops ~2.0 ms to
    ~2.9 ms [e]. Same contract as VE_F32 (fp32 accumulation in any order), so the emulated path is unchanged.
  - *Gate costs.* Flat inside a verify bucket (1..15 drafts cost the 16-row bucket, 16..31 the 32-row one) and per
    context: `spec.verify_cost(n, ctx)` interpolates data/verify_cost.json (`{"<ctx>:<W>": W-row step / plain
    step}`, written by `tests/gpu_profile.py -k verify drafter` like gemm_variants.json / attn_variants.json;
    without it window_spec #1's 1.82 / 2.77 at short, 2.64 / 4.47 at 128k), DRAFT from the same run (0.29 =
    3.08 / 10.6 ms). The engine sets `Spec.ctx` each round; with flat costs the stopping rule verifies all 15 drafts
    whenever it drafts, and the gain-based drafter-off switch prices the real round at that context.
  - *Instrumentation.* `MG_SPEC_STATS=1`: Engine.step records, per decode step, CUDA events around the drafter
    round, the verify forward, the sampler and the extend (model.Cuda.mark), wall and scheduler gap, and per request
    the step kind, drafts verified and tokens emitted; `Engine.spec_report()` / `engine.spec_summary` give ms per
    step, host = wall + gap − GPU spans, tokens per step, mean m / kept / W by kind (draft / copy / plain). Window B's
    spec step prints it per category; `tests/gpu_profile.py -k verify` times B = 1 steps at W = 1 / 16 / 32.
  - *Window spec #1* [m] (window_spec.sh): drafter round 5.0 → 3.08 ms; B = 1 tok/s code 156, prose 108, tools 270,
    reasoning 305; per drafting round d 2.7, verify v 15.2–16.3, sampler 0.25–0.6, extend 0.35, host 1.1–1.5 ms
    (of which ~0.45 ms the window's per-step cudaMemGetInfo, now every 32 steps); tokens per drafting round 3.2 /
    2.3 / 5.5 / 6.0. The verify was 1.82× (W = 16) / 2.77× (W = 32) a plain step at short context, 2.64× / 4.47× at
    128k: sliding decode attention 7.6 ms and global 2.1 ms (short) / 14.2 ms (128k) at W = 16.
  - *Verify attention: one CTA per row.* A W-row group was one CTA per (kv head, key group) on attn_kernel: 4 warps =
    4 tokens per pass, so W / 4 serial passes over the keys on nkv × J CTAs (12 for sliding, 64 at 128k), latency-
    bound. Now (model.VERIFY_CTA, `MG_VERIFY_CTA`, default 1) every decode row gets its own CTA in every bucket: a
    verify row runs exactly as a W = 1 row (coop / coop2, the same key range, so verify == single by construction;
    the kernel matrix also checks 1-row and 4-row verify CTAs == one CTA per sequence), and the W CTAs of one
    (kv head, key group) are consecutive in the grid, so they read the same K / V tile at the same time through L2
    (DRAM ~1×). Padding rows of a group get position 0 (one key). `MG_VERIFY_CTA=4`: 4-row attn_kernel CTAs (one
    pass), 0: the old layout (the profiler's verify step benches all three). Expected [e]: sliding 7.6 → ~0.8 ms
    (192 CTAs); global at 128k bound by compute: 16 rows × 32 heads × 128k keys × 13 layers = 0.45 TFLOP, ~3–4 ms
    at the prefill kernel's 146 TFLOPS, ~5–7 ms on the decode kernels (vs 14.2); short W = 16 ≈ 1.2× a plain step,
    128k ≈ 1.5×. Loading a K / V tile once for all W rows in one CTA would save L2 traffic, not DRAM or tensor work
    (the bound at long context), so it is not built; at 1M a W = 16 verify costs ~16× the W = 1 attention compute
    whatever the kernel, which is why the costs are per context.
  - *Window spec #2* [m]: W = 16 verify / plain step 1.05 (short), 1.50 (128k), 3.57 (1M: 55.5 ms, global attention
    43.6 ms); B = 1 tok/s code 174, prose 148, tools 352, reasoning 407; 128k spec 295 vs off 78; B = 2 / 4 / 8 spec
    259 / 380 / 469.
  - *Verify kernel for global layers at long context (attn_verify = `attn_prefill_kernel<KS_PAGES, true>`).* The
    per-row coop CTAs split one token's chunk over 4 warps (smem exchange, barriers): ~80 TFLOPS at 1M. The 8-warp
    prefill kernel (146 TFLOPS) runs attn_kernel's per-warp sequence for 8 tokens sharing each K / V sub-chunk; in
    decode mode (grid ncta / 8 × nkv × J, attn_kernel's partial writes, attn_combine after) it takes the 8-entry groups
    of one request in the per-row table from context `mma_from` (data/verify_cost.json, measured by the profiler;
    32k [e] before). Bits: the MMA is the same in both (every kernel's warp computes one token's 16 heads as the
    m16n8k16 rows over the same 64-key sub-chunks, splits and key groups; a sub-chunk past a row's position is masked
    and leaves its state unchanged), so a verify row's partials equal the W = 1 coop kernel's: verify == single and
    spec == plain stay exact with no change to W = 1 decode (matrix: "attn_verify == verify rows"). Device-side split
    (`mma_owns`: 8 entries with one (z, w) and pos[z] + 1 >= vsel), so one captured graph serves every context; the
    threshold rides in attention's coop2_from argument, bits 32+. Expected [e]: 1M W = 16 global 43.6 → ~25 ms.
  - *Host.* Per drafting round ~0.85 ms inside Engine.step (two readbacks: the drafter's drafts, the sampler's
    tokens): the biggest pieces (CPU profile of the emulated path) are DevSampler.run's per-row staging and
    logprob lists (~0.2 ms; the lists now one tolist per block), Cuda._fill / Engine._prep (~0.15 ms) and the
    drafter meta (~0.06 ms).
  - *Not done.* Overlapping the next drafter round with the verify: under acceptance by equality the next anchor is
    the verify's own sample (qwengine's early-round pipe gave +0.5–1.5%, NOTES 12-10). Next levers: drafter attention
    (0.54 ms; 6 key groups × 2 passes for the dummy row), a per-matrix variant sweep for the drafter's W4A16 GEMMs at
    T = 16, a multi-token MMA verify kernel only if the window shows long-context verify still far above its compute.
- **Tree spec (CPU-built, CPU-proved, not yet timed: `window_spec.sh` round 4).** On this dense target verify rows are
  nearly free (W = 16 / 32 cost 1.06 / 1.23 plain steps at short context, 1.15 / 1.53 at 32k, 1.30 / 1.83 at 128k),
  and tokens per round limit B = 1 speed (live code ~2.7, prose ~1.9). The drafter's lattice already scores every
  row's 16 candidates after each candidate of the row before, so a verify can take a tree of its best nodes at no extra
  drafter work. (inkgine dropped tree drafting because MoE verify rows cost 2.25x at 16 rows; here they don't.)
  - *Shape.* `spec.tree`: best-first over the lattice by path log-probability (log softmax of the walk's scores z per
    row: S greedy, S / T + the target's Gumbel noise of each step at T > 0, the walk's own rows, so the walk's path is
    the likeliest), the n best nodes (a node never outranks its parent), reordered depth-first with the best child
    first, so the walk's path takes rows 1, 2, ... (row == depth). `MG_TREE` = n: the largest tree, 31 (default
    since decode r4: 31 nodes at B = 1 below ~9k keys, else 15; spec.tree_size), 15 (the 16-row bucket), 0 = linear drafts. `MG_TREE_CTX` (512k): past it linear drafts on the 8-warp verify kernel (tree rows
    stay on the per-row coop kernels at every context). Requests with a grammar, penalties, > 6 stop ids or > 20
    logprobs, or no decode-buffer slot verify linear drafts (their rows carry sampler state between them).
  - *Offline acceptance* [m, CPU: `spec_eval.py lattice` + `trees`, the phase-2 recordings teacher-forced at every
    anchor, 10 prompts]. Tokens per round greedy / T = 1 (noise-free trees over the sampled text: a lower bound):

    | shape | code | prose | tools | reasoning |
    |---|---|---|---|---|
    | linear 15 | 5.93 / 4.73 | 4.54 / 3.89 | 9.46 / 9.22 | 9.33 / 7.47 |
    | tree 15 nodes | 6.45 / 5.20 | 5.11 / 4.33 | 9.76 / 9.46 | 9.65 / 8.03 |
    | tree 31 nodes | 7.23 / 5.88 | 5.53 / 4.75 | 10.35 / 9.81 | 10.31 / 8.96 |
    | every row's top-16 holds the token (bound) | 8.74 / 7.27 | 6.76 / 6.04 | 11.81 / 11.46 | 12.15 / 11.13 |

    The recordings are short and echo their prompts, so most anchors keep 6+ drafts linearly, where a tree adds
    little (+0.08 tokens; 31 nodes +0.66). Where the linear round keeps 0-4 drafts a 15-node tree adds +0.7-1.2 tokens
    (31 nodes +1.4-1.8). Tilted to the live tokens per round (anchors weighted exp(-b x linear tokens) until linear 15
    averages window spec #3's 2.7 / 1.9 / 4.6 / 5.0), a 15-node tree keeps 3.57 / 2.72 / 5.27 / 5.65 and a 31-node
    tree 4.14 / 3.09 / 6.29 / 6.50. Calibrating the scores (z x 0.5 or x 2) and merging a prompt-lookup chain into
    the tree (copy budgets 8 / 16) both lose: copies keep their own linear verify (strong copies skip the drafter).
  - *Expected* [e]: round = drafter 2.67 + verify + 1.45 ms (sampler, extend, host; window spec #3) with
    data/verify_cost.json. 15 nodes: +32% code, +43% prose, +15% tools, +13% reasoning over linear at every context
    up to 128k; B = 1 short ~235 / ~210 / ~405 / ~455 tok/s (code / prose / tools / reasoning, scaling the live 178 /
    148 / 354 / 401). 31 nodes: +4-8% more at short context, behind 15 nodes from 32k (its verify grows faster): the
    window measures both (window_spec.sh runs MG_TREE=15, 0, 31).
  - *Exactness.* A tree row at depth d sits at logical position P + d (RoPE, key range, sampler step len(out) + d,
    min_tokens ban by it), its K / V at storage position P + row (qkvg_post: row_flags bits 8-13 = row - depth, writes
    there; reserved like the linear verify's rows). `tmask` (one int32 per decode row, model.Cuda meta 'tmk', the
    new optional `attention(..., tmask)` argument) has bit i set for the request's row i that is the row or one of its
    ancestors. The coop / coop2 kernels read logical key kp >= anchor (= pos - popc(mask) + 1) from storage position
    anchor + (index of the (kp - anchor)-th set bit) (index.h `tree_key`; a page-table lookup per such key, at most 32
    keys); every other key in place. So a tree row reads exactly the key sequence of the W = 1 decode of its path, at
    the same logical positions: the same splits, groups, sub-chunks, masks and folds, hence the same bits; rows with
    mask 0 (linear requests, padding) are untouched. `mma_owns` hands no tree request to the 8-warp verify kernel
    (it shares K / V tiles across 8 rows). Acceptance (`Engine._take_tree`): from the anchor, sample the current
    node's row and keep the child equal to the sample, so every emitted token is plain decoding's sample of that path
    (greedy or seeded: equality acceptance). Afterwards `model.tree_move` copies the kept rows' K / V from storage to
    path positions (sliding ring rows of every sliding layer, global page slots of every global layer; one gather +
    scatter per tensor; none when the kept path is the walk's, the common case); the drafter context extends from
    the kept rows' taps at their path positions (the extend's per-row ring slots). Checks: tests/test_cuda_wiring.py
    (emulated ops) `tree_spec_equals_plain` (the drafter's own trees: greedy, seeded top-k / top-p, logprobs +
    min_tokens, batched with a prefill riding along: tokens and every logits row == spec off) and
    `tree_spec_off_branch_paths` (oracle trees hiding the true path behind decoy subtrees and siblings: every kept
    node off the diagonal, moves every round; == spec off; a warm turn restored from the moved K / V == cold);
    host_test `tree_key`; GPU matrix `attn tree verify` (global at a page / group edge and short, sliding across a
    ring wrap: tree rows == each row's path decode bit for bit on coop / coop2 / their split / with the verify kernel
    on; linear masks == no tmask), window B's spec on == off gates.
  - *Plain path pays nothing (after window A: short B = 1 10.74 -> 11.44 ms).* The remap in one coop / coop2 kernel raised
    every decode step's registers (coop pages 192 -> 243, ring 181 -> 216, coop2 179 -> 216), which crowds out the
    o / gate|up GEMM CTAs that PDL launches early to prefetch weights during attention (short context: +0.5 ms on those
    GEMMs). Now `attn_coop_kernel<KS, TREE>` / `attn_coop2_kernel<TREE>`: the launcher takes TREE only when a tmask is
    passed, model.Cuda passes it only for W > 1 buckets (a tree never sits in a W = 1 bucket), and tree_key uses
    __popc / __fns on the device. Plain instantiations are back to 192 / 181 / 179; TREE ones 221 / 190 / 183.
    `tests/gpu_profile.py -k tree` times it (graph W = 1 step; eager W = 1 / 16 with the tree flag off vs on and
    logits on == off).
- **Host + tools spec (CPU-built, CPU-proved, not yet timed: `window_host.sh`).**
  - *Where batched decode goes (window TF).* Through the scheduler, spec off: B = 1 / 2 / 4 / 8 = 86 / 164 / 303 /
    524 tok/s vs the engine-direct graph step (short B = 4 10.97 ms = 365). Window B's rate() sums each request's
    first-token-to-end rate, so it also counts the other requests' staggered 2k prefills (~0.21 s steps; request i of
    B sees B - 1 - i of them): a model of that alone gives 177 / 331 / 588 at a 10.9-11 ms step [e]. What is left is
    an implied decode step of 11.8 / 12.1 / 12.5 ms (B = 2 / 4 / 8) vs ~11.0: the 2k context, the sampler (0.23-0.3
    ms GPU, outside the graph) and host time. Host time with every op a no-op (the emulated path, this host's CPU):
    0.23 / 0.34 / 0.46 ms per plain step at B = 1 / 4 / 8 (feed ~13 us and fill ~8 us per request, the rest fixed),
    0.39 / 0.66 / 0.92 ms per 15-node tree round; window TF's spec rounds measured 0.65 / 1.21 / 1.96 ms (B = 1 / 4 /
    8: CUDA launch costs and the drafter readback on top). So in the plain B = 4 / 8 gap (~1.1 / ~1.5 ms a step), the
    host is ~0.4-0.5 ms at most; most of it is the prefill steps in the metric, the context and the sampler.
  - *Instrumentation.* `MG_STEP_STATS=1`: Engine.step marks propose / prep / launch / stage / wait / feed / extend /
    poll (perf_counter), wait = the sampler's synchronize (the GPU still on the step), host = wall + scheduler gap -
    wait; `Engine.step_report()` / `engine.step_summary` by (prefill riding along, B). Window B prints it per B and
    per spec category, with a steady rate (decode steps only) next to rate().
  - *Host cuts.* The CUDA path no longer copies DecodeBuf's ids / floats to the device (model.Cuda reads host ids and
    positions); a decode page-table row is copied only when its (table, pages) changes (tables only grow); sampler
    staging is one slice write per field per request instead of per row; token lists in one tolist. Exactness is
    untouched (the same values reach the same buffers). Not done: overlapping the next step's host prep with the GPU
    step (the next ids are this step's samples, grammar / stops / spec need the host's feed first; the bound is the
    host time above, ~3-4% of a plain step).
  - *Batched verify GEMMs (window host).* Spec B = 4 / 8 fell 458 / 566 -> 388 / 514 tok/s with the same drafts and
    tokens: verify v 15.2 -> 19.0 ms (B = 4), 24.2 -> 27.9 (B = 8), host unchanged. Decode buckets past 32 rows
    (gate|up at T = 64, gate|up + down at T = 128) run the w4a4 prefill kernel, which MG_GEMM_V2=1 (window r2, after
    window TF) made the 256 x 128-tile v2, built for 2k-row chunks. The extension reads MG_GEMM_V2 at every launch,
    so Engine captures the decode graphs under MG_GEMM_V2_DECODE (default 0: v1 + OCC2, window TF's kernels, the
    same bits); prefill chunks keep v2.
  - *Grammar requests verify trees.* A grammar.Turn request now takes the tree path (`Engine._tree_ok`; still no
    penalties, <= 6 stop ids, <= 20 logprobs). Each round `grammar.Drafts` forks the request's Turn (its own state
    never moves); `spec.tree(..., gram)` skips lattice candidates the grammar refuses after their path (never sampled,
    nor their subtrees), follows every node with its one-token-mask run (tokens the sampler must pick) at the node's
    value, and records each row's state (anchor, then each node after its path); DevSampler masks row i with that
    state's mask, so every row is sampled exactly as plain decoding samples that path (spec == plain stays by
    construction; acceptance is still sample equality). Linear grammar rows (DevSampler.masks) use the same forks.
  - *Jump-forward drafts.* When a grammar request has no drafter or copy drafts this round, the tokens the grammar
    forces next (one-token masks, then xgrammar's `find_jump_forward_tokens` of the forced string) are verified as
    point-mass drafts (`Spec.take`, kind 'jump'). Inside trees only one-token-mask runs are inserted: xgrammar
    tokenizes forced strings its own way ('<a' 'tem' where the model writes '<' 'atem'), and inserting those at the
    parent's value took the rows of the model's own path (offline tools 9.2 -> 6.7 tokens per round).
  - *Offline* [m, CPU: `spec_eval.py gtrees`, the constrained recordings (tool_call, tool_result, json_extract greedy,
    json cut where the unconstrained recording leaves its schema) under their grammar, teacher-forced at every
    anchor]. Tokens per round json / call / result / all: linear 15 (what grammar requests verified before) 5.90 /
    11.62 / 9.75 / 8.59; jump-forward alone 1.05 / 2.07 / 2.00 / 1.60; tree 15 without grammar 6.41 / 11.74 / 10.00 /
    8.91; tree 15 over grammar states 6.49 / 11.74 / 10.00 / 8.95 (+4% over linear, json +10%); tree 31 over grammar
    7.26 / 12.41 / 10.33 / 9.58. 15 of 335 anchors have a one-token mask (the drafter predicts the forced text anyway).
    Tree build with grammar 0.54 ms per round (CPU, mean). Window B's 'tools' prompt (391 tok/s vs 450) carries no
    grammar, so none of this moves it; window B adds 'call' (forced tool call) and 'json' (json_schema) cases with
    spec on == off gates and their tok/s.
  - *Checks.* tests/test_phase1_grammar.py `draft_states` (forks never move the Turn, jump(), tree nodes all allowed
    and their states chained), tests/test_cuda_wiring.py `tree_spec_grammar_equals_plain` (json_object + forced call,
    greedy / seeded, batched with an unconstrained tree request: tokens and logits rows == spec off; trees and jump
    rounds both ran; every row device-sampled).
- **Spec r5: calibrated trees and a per-round tree size (CPU-built, CPU-proved, not yet timed: `window_spec5.sh`).**
  - *Where tokens per round can come from.* With equality acceptance any draft set is exact, so the policy is free;
    the round is drafter 2.6 + 16-row verify 11.5 + sampler / extend / host 1.3 ms (window host: 15.4 ms vs an 11.1 ms
    plain step), and a best-first tree is already the n-node subtree with the most expected tokens *if* its node
    values are the true acceptance probabilities. So the levers are calibration and n. Checked offline (`spec_eval.py
    adapt`, every anchor of lattice.pt teacher-forced, leave-one-prompt-out fits; tilted to window host's live tokens
    per round by an outcome-free variable, the drafter's own predicted linear length: the old tilt by tree 15's
    realised tokens credits any other shape by regression to the mean, e.g. +6% for calibration that is really +1%):
    - *Skip / draft-length policy*: 0 of 1,523 greedy anchors have a calibrated tree-15 expectation below the 1.46
      tokens a round must beat a plain step by; the Gate's gain switch already covers text that never drafts. Not built.
    - *Second drafter pass* (re-draft from the first draft's end): only rounds that keep all 15 could gain, 2-14% of
      them (tilted: code 3%, prose 2%, tools 8%, reasoning 14%), for ~3 ms more every time it fires, and the drafter
      would condition on positions without target taps (never trained). Not built.
    - *Prompt lookup vs the tree*: even an oracle max(tree 15, a 15-token copy) per anchor adds <= 1% tilted (the
      drafter already copies what lookup finds; where the match is >= 8 tokens the tree keeps more than the copy in
      every category). Strong copies keep skipping the drafter (unchanged). Not built.
  - *Built (MG_SPEC_ADAPT=1, default 0 until the window).* `spec.cal_logp`: node values = log sigmoid of a logistic
    over 8 per-edge features (lp = log softmax of the lattice row, lp x depth, depth, head-rank-0 flag, the row's
    entropy, p, row-argmax flag, log(1 + head rank); `spec.CAL_W`, fitted by `spec_eval.py adapt`), replacing raw log
    softmax in the best-first tree, for greedy requests (z at T > 0 carries the target's Gumbel noise, which the fit
    never saw: seeded trees keep the old shape). A lone greedy request (`tree_size(..., adapt)`) builds 31 nodes and
    `spec.adapt_cut` keeps all of them only when (1 + their expected kept count) / round_cost(31, ctx) beats the first
    15's / round_cost(15, ctx) (round_cost = verify_cost.json + DRAFT + ROUND_REST, + TREE31_REST 0.017 for the
    32-row round's extra extend and host, window decode); otherwise the first 15 popped, the 15-node tree exactly (a
    subtree: parents pop first). Flat lattices, where the extra nodes hold real mass, get 32 rows; peaked ones 16.
    Batched requests keep 15 calibrated nodes (32-row buckets of several requests lost in window PF+tree). Host:
    tree build 0.13 -> 0.27 ms per round (CPU).
  - *Offline* [m, CPU, `spec_eval.py adapt`, T = 0, tilted tok/round and B = 1 tok/s at 15.4 ms x round_cost]:

    | shape | code | prose | tools | reasoning |
    |---|---|---|---|---|
    | tree 15 (live policy) | 4.03 / 262 | 2.82 / 183 | 6.16 / 400 | 7.25 / 471 |
    | tree 31 | 4.44 / 256 | 3.17 / 183 | 6.91 / 398 | 8.01 / 462 |
    | calibrated 15 | 4.07 / 265 | 2.90 / 188 | 6.20 / 402 | 7.27 / 472 |
    | calibrated + cut (r5) | 4.37 / 267 | 3.08 / 192 | 6.83 / 411 | 7.99 / 480 |

    Tree 31's row matches window decode's measured MG_TREE=31 (254 / 171 / 403 / 441 with that window's slower
    drafter), which is the check on the cost model. Expected live: +2% code, +5% prose, +3% tools, +2% reasoning
    (greedy, B = 1); seeded and batched unchanged but for the calibrated 15-node shape on batched greedy.
  - *Checks.* tests/test_phase3_spec.py `spec_r5_calibrated_cut` (cal_logp == the logistic over cal_feats, a 31-node
    tree cut to 15 == the 15-node tree, pop order best first, the cut rule's two ends, tree_size), tests/
    test_cuda_wiring.py `tree_spec_adapt_equals_plain` (MG_SPEC_ADAPT on, the cut forced to alternate 32 / 16 rows,
    greedy and seeded alone: tokens and logits rows == spec off); window B's spec on == off gates under both flags.

- **Drafter r2: a faster DFlash-2 round, exact (CPU-built, CPU-proved, not yet timed: `window_drafter.sh`).**
  - *Why.* A spec round is ~14-16 ms: verify ~11.3 + drafter round ~2.6-3.0 (A = 1, graph replay) + host / sampler /
    extend ~1.5. The round's bytes: 5 layers x (q|k|v 22.6 + o 15.3 + gate|up 141 + down 75 MB) of W4A16, 10 conv
    projections x 22 MB bf16 and the target's raw lm_head 756 MB: ~2.4 GB, ~1.35 ms at 1.79 TB/s, so ~1.5-1.8 ms is the
    realistic floor (the lm_head alone is ~0.46 ms and already ~1.6 TB/s). The last per-op profile (window s2): attention
    0.60 ms (two 16-row passes per key chunk for one anchor row), gate|up 0.56, o + down 0.51 (down ~0.85 TB/s), raw
    lm_head 0.47, vit_gemm 0.21, top-16 0.19 (15 CTAs of radix passes over 202k logits), head_norm_rope 0.18, conv 0.13,
    plus ~110 torch ops of draft selection and ~50 torch copies / adds inside the graph (~250 graph nodes a round).
  - *Built (all exact: every change keeps each value's arithmetic and order; MG_DRAFTER_R2=0 = the old round, and
    MG_DR2_GLUE / WALK / TOPK / GEMM / ATTN=0 each piece; model.dr2):*
    - *Anchor-free attention pass* (csrc attn.cuh, AttnArgs.block = 2): the leading row of a request's 17 attention
      rows only gives the CTA its first key (cta_keys reads pos[x]); attn_kernel now starts its row loop at the
      sequence's first row (cta z), so the 16 block rows take one pass of 4 warps x 4 tokens instead of two, and the
      combine skips the anchor row. A row's MMA / softmax / fold sequence doesn't depend on its slot in the warp or
      on the other rows: same partials, same outputs.
    - *Two-stage top-16* (topk_rows with a scratch): per (row, chunk of <= 4,096 logits) the 16 best under (key
      desc, id asc) on 64 x rows CTAs, then per row the 16 best of the 64 lists and topk_rows_kernel's own insertion
      sort. Same set (every key above the 16th plus the lowest ids at it), same order.
    - *One-kernel walk* (op drafter_walk, one warp per request): kref.drafter_walk's torch ops (now shared by the old
      path and the emulation) bit for bit: the same integer hash, logf / expf (torch 2.15 cu132 and nvcc 13.2 share
      libdevice), torch's persistent-softmax order at 16 elements (xor shuffles 8, 4, 2, 1 in 16 lanes, e / sum),
      NaN-propagating amax, ATen's GreaterOrNan argmax, IEEE divisions / subtractions for z.
    - *Glue* (ops drafter_resnorm / drafter_qkv_post, drafter_conv's bf16 output, codebook_scores' x0): residual add +
      RMSNorm + the fp32 copy in one kernel (prenorm_kernel's norm_out arithmetic), the three head_norm_rope calls +
      three copies as one launch writing the attention's 17-row groups, the conv writing the next GEMM's bf16 input,
      the predecessor ids built inside codebook_scores; at A = 1 the o GEMM / lm_head / selector read the attention
      output and the final norm rows in place (contiguous views) instead of copies. ~250 -> ~95 graph nodes a round.
      The conv / swiglu kernels release their dependents right after their PDL wait (the next GEMM's weight
      prologue and L2 prefetch overlap them).
    - *Per-matrix GEMM configs* (dr2 'GEMM'): the round's GEMMs look up 'dqkv' / 'do' / 'dgu' / 'ddown' / 'dlm' (the
      raw lm_head) per n-tile bucket in data/drafter_variants.json (`tests/gpu_kernels.py --bench-drafter`: every decode
      config + the ws kernel, L2 cold, bit-equal across configs; model.load_variants merges it, window A's sweep
      rewrites gemm_variants.json alone; unmeasured entries fall back to the old 'drafter' / 'lm_head' configs). Variant bit 512 (GEMM_WS_ON, with 256) runs the warp-specialized kernel
      whatever MG_GEMM_WS (default 0 since decode r4): the drafter's T = 16 shapes differ from the target's T <= 4
      (down K = 19,968: 312 serial k-steps on one warp per 16-row tile). Missing entries = the old config.
  - *Checks.* tests/test_cuda_wiring.py `drafter_r2_equals_old` (MG_DRAFTER_R2 0 vs 1, tree on, batched greedy /
    seeded: same drafts, conf and tokens; the new ops ran) and the existing drafter tests (drafts == RingDrafter's,
    restores with a restricted context, graphs == eager) on the new path; tests/gpu_kernels.py 'drafter r2' (each
    piece == the old ops on the device, ties / restricted contexts / T > 0 / A = 1 and 4, every GEMM config == decode);
    tests/gpu_profile.py -k drafter: eager old == eager new == replay drafts on the real weights, and the replay's
    per-kernel GPU time (torch.profiler).
  - *Expected* [e]: attention 0.60 -> ~0.3 ms, top-16 0.19 -> ~0.03, walk + copies ~0.3 -> ~0.05, GEMMs 0-0.3 ms from
    the configs (down / q|k|v most): round ~2.7 -> ~1.9-2.2 ms at A = 1, i.e. ~4-5% on every spec category.
  - *Window drafter* [m]: all checks pass, drafts new == old == replay, engine 100%; round 2.96 -> 2.34 ms (A = 1),
    4.55 -> 3.93 (A = 4); top-16 190 -> 37 us, walk 207 -> 25 us; ws configs: q|k|v 33 -> 22, o 21 -> 14, down
    101 -> 77 us at 16 rows (gate|up, lm_head unchanged). Spec code 272, prose 199, tools 462, reasoning 495, call 456,
    json 504; B = 2 / 4 / 8 347 / 497 / 621; 128k 362.

- **Spec r6: the round's sampler / extend / host, exact (CPU-built, CPU-proved, not yet timed: `window_spec6.sh`).**
  - *Where it goes* (window drafter, B = 1, ms per drafting round): drafter 2.13-2.16, verify 11.3-12.4, sampler s
    0.25 (greedy) / 0.62 (T = 1; plain steps pay the same: 0.23 / 0.58 of a 10.4 ms step), extend e 0.34-0.43, host
    (GPU idle) 0.66 (T = 1) to 0.9-1.6 (greedy, calibrated 31-node trees). The GPU idles twice a round: drafter
    readback -> Draft lists, Spec.take / spec.tree (CPU 0.13 ms at 15 nodes, 0.27 at 31 calibrated + cut), _prep,
    forward meta + launch; and sampler readback -> feed / acceptance -> extend launch.
  - *Built:*
    - *Multi-CTA sampler* (csrc sampler.cuh sampler2_kernel, `sample(..., ws, mode)`, MG_SAMPLE_V2): sampler_kernel ran
      one 1,024-thread CTA per row through ~10 passes over 202k logits. Every reduction it makes is order-free (first-
      index argmax / Gumbel max under a total order, integer radix counts, 2^-40 fixed-point masses in u64), and each
      serial decision (radix bin, top-p bin with its double running sum, ties at the k-th added as before) is made by
      one thread from the complete histogram in the old order. So 64 CTAs per row over chunks, one launch per pass
      (process + argmax + radix level 0 | radix 1-3 | level 3 + mass level 0 + total | mass 1-3 | threshold + Gumbel
      | merge), CTA 0 storing each pass's state for the next, give the same token / threshold / processed row. mode
      (DevSampler.run knows every row's parameters) skips the passes no row needs: greedy = 2 launches. Steps with
      logprobs keep sampler_kernel (its log-sum-exp is an ordered fp32 sum).
    - *Early extend* (Engine._early_extend, CudaDrafter.extend_dev / grow): the extend of the rows the device tokens
      keep (equality with the drafts / tree path) launches before the host feeds them; the feed can only keep those
      rows or fewer (stop, end, injected output), and then the step extends the kept rows again (early rows past the
      context end lie >= R - 2048 - 32 slots from any row a round or a 'dwin' park reads). Feed time hides under the
      extend and the next drafter round. Not with a prefill riding along or host-sampled rows.
    - *Extend GEMM configs*: the extend's fc (6656 x 33280) and k|v (2048 x 6656) look up 'dfc' / 'dkv' in
      data/drafter_variants.json (--bench-drafter sweeps them at 4-64 rows).
    - *Fixes:* gpu_profile -k verify (the tree mask went to the profiler's VERIFY_CTA 0 / 4 layouts, flipped after
      load: model passes tmask only on the per-row layout), --bench-drafter's attention inputs (H2D inside a capture).
  - *Expected* [e]: sampler 0.25 -> ~0.04 / 0.62 -> ~0.1 ms every decode step (plain decode +2-5% too), feed
    ~0.05-0.15 ms off the critical path, extend 0-0.1 ms: ~0.3-0.7 ms of a ~14.5 ms round (+2-5% spec tok/s).
  - *Window spec6* [m]: all checks pass; speed neutral to worse vs window drafter (code 267 / 272, B = 8 584 / 621),
    but its window B never ran the new sampler: every request asks logprobs=5 and r6 kept logprob steps on
    sampler_kernel (s unchanged). r6b: logprob steps run the passes, then sampler2_lp_kernel (sampler_kernel's logprob
    section on its own 1,024-thread layout: same ordered log-sum-exp); MG_EARLY_EXTEND=0 turns the early extend off,
    MG_VERIFY_COST points at another cost table; `window_spec6b.sh` ablates the three changes (Engine.early counts
    early extends launched / redone).
  - *Not built.* The tree on the device (its node values would come from GPU log_softmax / cal_logp, not the CPU
    torch values: other near-tie shapes, so not exact); host prep in the drafter's shadow (~0.05 ms).
  - *Checks.* tests/gpu_kernels.py 'sampler v2' (== sampler_kernel: processed rows, tokens, thresholds, every
    parameter kind, V 202,048 / 5,000 / 300, greedy-only mode); tests/test_cuda_wiring.py (emulated: the early extend
    in every spec / tree / restore test, spec == plain); window A tokens (the CPU reference) and window B spec == off.

- **Spec r7: where acceptance is lost (CPU analysis; one Python flag, not yet timed: `window_spec7.sh`).**
  - *Live (window spec6b, B = 1, drafting rounds)*: tokens per round greedy / T = 1: code 4.54 / 4.40, prose 3.10 /
    2.97, tools 7.70 / 6.70, reasoning 7.81 / 6.12, call 8.0 / 10.3, json 8.78 / 6.25. Round (code, greedy) 15.9 ms =
    drafter 2.14 + verify 12.16 (mean W 24.6: the r5 cut picks 32 rows in ~half the rounds) + sampler 0.26 + extend
    0.37 + host 0.97. 2x today's tok/s at this round cost needs code 9.1, prose 6.2 tokens per round; tools / json
    would need > 16, past what a 32-row verify of 15-deep paths can give.
  - *Live-round replay* (`/tmp/mg_r7/sim.py`, not committed: the greedy recordings walked round by round through
    Spec.prep / take with the next anchor at p + 1 + kept, so only visited anchors count; round ms = verify_cost.json
    x 10.5 ms + DRAFT + ROUND_REST). Tokens per round / tok/s: r5 (31 calibrated + cut) code 5.17 / 322, prose 3.87 /
    243, tools 8.37 / 518, reasoning 9.58 / 587; tree 15 4.99 / 326, 3.72 / 242, 7.86 / 513, 8.47 / 558; tree 31
    5.36 / 316 (+7% tokens, +16% verify: tree 31 lost at B = 1 on verify cost, not acceptance); linear 4.42 / 289.
    Larger calibrated trees keep growing (63 nodes 5.64 code, 127 nodes 5.72) but there is no 64-row bucket.
  - *Where a round ends* (r5 replay): code: truth outside the drafter's top-16 at the failing row 30% (depth 0 5%,
    1-2 9%, 3+ 16%), inside the top-16 but not in the tree 65%, depth cap 5%; prose 35 / 62 / 4%; tools 16 / 61 /
    23%; reasoning 16 / 69 / 14%. First-draft rejection 11% code, 17% prose, 0-7% tools / reasoning. The top-16
    bound (every row's top-16 holds the token) is 5.70 kept for code vs 4.09 live: the most any lattice policy can add
    is ~+30%, and only with ~4x the rows. Block length is fixed at 16 by training and caps only 5-23% of rounds.
  - *Tried, lost or neutral:* prompt lookup merged into the tree as a competing chain (values (i + 1) x log c_b from
    Copy's EMA, or fixed 0.5 / 0.85): code 322 -> 322 / 319 / 310, tools 518 -> 515 / 502 / 464 (the drafter already
    copies what lookup finds; strong copies keep skipping the drafter). CAL_W refit on live-visited anchors only (LOPO):
    code +2%, tools -1%, reasoning -2%. Multi-round drafting: r5's finding stands (only full-accept rounds could gain).
  - *Built: MG_SPEC_ADAPT_T=1* (default 0 until the window). Sampled requests ran fixed 15-node trees (window spec6b
    T = 1: W 16.0 every round, m 14.6), while greedy ones take r5's 31-node tree + per-round cut (W 24-28). Now a lone
    T > 0 request takes the cut too, on uncalibrated values (z carries the target's Gumbel noise, which CAL_W never saw;
    Spec.cal = False). Exact: any tree is (equality acceptance against the target's own seeded sample). Expected [e]:
    what r5 gave greedy (window spec5: code +3%, prose +4%, tools +11%) on T = 1, i.e. code ~290 -> ~300, tools ~435
    -> ~470, reasoning ~425 -> ~450; the T = 1 trees can't be replayed offline (no coupled noise in the recordings).
    Check: tests/test_cuda_wiring.py `tree_spec_adapt_equals_plain[True]` (the seeded request cuts, == spec off).
  - *Fine-tune revisited.* The recordings are Glimmer's own greedy outputs, and the live replay on them (code 5.17)
    sits above the live window (4.54; different, longer prompts), so there is no sign that drafting on Glimmer's own
    text is the gap: misses split between the drafter's top-16 (30%) and tree width (65%). FINETUNE_PLAN's
    +2-5% (on-policy) stands; no-go unchanged.

- **Spec r8: cheap wide verify (CPU-built, gate clean, not yet timed: `window_spec8.sh`).**
  - *Where verify time goes* (data/gpu_profile.json `verify`, short context, B = 1, kernel ms summed over the step;
    graph = the replayed step; W = 64 columns [e]: a model of each kernel, below):

    | op | W=1 | W=16 | W=32 | W=64 old [e] | W=32 r8 [e] | W=64 r8 [e] |
    |---|---|---|---|---|---|---|
    | gate\|up W4A4 | 4.87 | 5.04 | 5.25 | ~5.4 (prefill v1 kernel) | ~5.05 | ~5.2 |
    | down W4A4 | 2.55 | 2.59 | 2.75 | ~3.3 | ~2.62 | ~2.85 |
    | q\|k\|v\|gate W4A16 | 1.36 | 1.40 | 1.86 | ~2.65 | ~1.40 | ~1.87 |
    | o_proj W4A16 | 0.83 | 0.83 | 1.14 | ~1.6 | ~0.84 | ~0.95 |
    | lm_head W4A16 | 0.45 | 0.47 | 0.49 | ~0.9 | 0.49 | ~0.70 |
    | sliding attention (39) | 0.63 | 1.11 | 1.14 | 1.2-2.2 | 1.14 | ~1.4 |
    | global attention (13) | 0.35 | 0.43 | 0.45 | ~0.51 | 0.45 | ~0.51 |
    | glue (post_attn, post_mlp, qkvg_post, down_act_quant, misc) | 1.22 | 1.33 | 1.35 | ~1.4 | 1.35 | ~1.4 |
    | ops sum / graph | 12.26 / 10.69 | 13.18 / 11.72 | 14.44 / 13.22 | ~17 / ~15.5 | ~13.35 / ~12.1 | ~14.9 / ~13.5 |

    Outside the graph a round adds the sampler (greedy 0.25 ms at ~25 rows, ~0.3 at 64), the extend (0.38, ~0.5 at
    64 rows) and host (0.97, ~1.3 with a 63-node tree build). So the +1.06 ms of W = 16 is attention (+0.56: per-row
    coop CTAs, sliding +0.49) and gate|up / glue (+0.3); W = 32 adds GEMMs (+1.45: q|k|v|gate +0.50, gate|up +0.39,
    o +0.31, down +0.20); the live 24.6-row mean (12.16 ms) is half each.
  - *What the W = 16 / 32 / 64 GEMMs did.* Decode kernels at T > 1, not prefill kernels, except gate|up at T > 32
    (the smem-staged prefill v1, 156 CTAs, one barrier a k-step). w4a16_decode gives one warp a 16-row tile over all
    of K: q|k|v|gate is 544 tiles on 680 sub-partitions, and each k-step the warp runs its dequant (~170 instructions)
    and then 4 NT bf16 HMMAs in series, each ~26 cycles of its sub-partition's tensor pipe at the GeForce bf16 rate
    (256 TF): ~760 cycles a k-step at NT = 4 vs 470 of DRAM time, so W = 32 runs q|k|v|gate / o 35-40% over W = 1.
    w4a4_decode at NT = 4 / 8 loads 3 NT scattered 32-bit activation words per lane and k-step (lane g reads token
    8 j + g: 8 lines a load): ~1,500 / ~3,000 L1 wavefronts per SM and k-step for gate|up against ~2,400 cycles of
    DRAM time, which is why gate|up / down grow at 32 rows and gate|up left for the prefill kernel at 64.
  - *The floor at 64 rows is not a 1-row step.* The W4A4 MLP (11.7 GB, 2.65 TFLOP at 64 rows) hides under its
    bytes at the 2,036 TF mxf4nvf4 rate, but the W4A16 projections and lm_head (3.25 GB, 5.8 B params) must stay bf16
    HMMAs for the bits: 64 x 2 x 5.8 B = 0.74 TFLOP = 2.9 ms at 256 TF vs 2.0 ms of their bytes, ~+0.25 ms over
    today's W = 1 at a perfect spread and ~+0.6 with q|k|v|gate's 544 tiles on 680 sub-partitions (the busiest holds
    two warps of 4 n-tiles: 832 cycles a k-step vs 666 average). Attention for 64 tree rows is the other +0.6-1.6 ms.
  - *Built (exact: every output element keeps the same warp's ascending k-step chain of the same MMA on the same
    fragment registers, so skinny == decode == prefill, verify == single, batched == alone):*
    - `w4a4_skinny` (csrc/skinny.cuh): w4a4_decode's register-streamed weights (PF-deep prefetch, L2 prefetch before
      the PDL wait, xpf hooks), but the CTA stages its tokens' activations for 8 k-steps at a time in shared memory
      (cp.async, double buffered, one barrier per 8 k-steps; codes 272 B and scales 48 B per token row: conflict-free
      b0 / b1 / sb words) and every warp reads its fragments there. gate|up: 16 warps x 256 rows (one amax partial),
      4 / 8 n-tiles, PF 4 at 8 n-tiles (8 spills at 128 registers); down: the decode config's 2 / 4 warps. Needs K %
      512 (both MLP matrices); else the old kernels.
    - `w4a16_skinny`: w4a16_decode's loop with the token columns split over G CTAs per row block (block b = row block
      b / G, token group b % G, consecutive ids: the G copies of a weight line are co-resident, so DRAM reads it once
      and L2 serves the rest). G per matrix from a sub-partition model (ops_gemm.cu `sk_groups`: the busiest
      sub-partition's warps x max(104 cycles per n-tile, ~200 issue slots), a lone warp serial): q|k|v|gate and o 2 at
      32 rows; at 64 rows q|k|v|gate 2, o 4, lm_head 1. Dequant of the extra copies hides under the other warps' HMMAs.
    - Dispatch: decode-kind launches of `MG_SKINNY_FROM` (17) .. 64 rows (the 32 / 64-row verify buckets, batched B = 2
      / 4 x 16 rows, the extend's 17-64 rows) take them; `MG_SKINNY=0` the old kernels, variant kind `GEMM_SKINNY` (4)
      forces them, `MG_SKINNY_G` the W4A16 group count. ws / fused-q|k|v|gate paths (T <= 16 / 4) untouched.
    - 64-row bucket: model.BUCKETS_W (1, 16, 32, 64), (1, 64) only (`Cuda.wide`, when MG_TREE >= 63 or MG_WIDE=1;
      bucket_list, jb, CTA tables, capture, extend graph); engine rows max(B 32, 64), DecodeBuf.WIDE id columns. The
      ring margin holds: a step writes storage rows [P, P + 64) while its rows read back to P - 2047, and 64 + 2047 <=
      R = 2112 (test_constants: R - 2048 >= max(BUCKETS_W)); qkvg_post's row - depth field (6 bits) reaches 63.
    - 64-bit tree masks: attention's `tmask` is int64 (meta tmk + tmh rows viewed as one int64 row), index.h
      `tree_key(.., uint64_t)` (__popcll, __fns on the word holding the k-th set bit; a path is still <= 16 rows), the
      coop / coop2 / coop3 TREE instantiations read 64 bits (coop3 tree 219 -> 245 registers, still two CTAs per SM;
      plain instantiations unchanged), kemu / host_test / the GPU tree cases follow.
    - 63-node trees (`MG_TREE=63`): spec.tree_size gives a lone adaptive request 63 nodes when the bucket exists;
      adapt_cut picks 15 / 31 / 63 by calibrated expected tokens per round cost (round_cost: + TREE63_REST 0.04 [e]);
      Spec.tcap keeps nodes + 1 within the reserved rows; verify_cost reads '512:64' (until measured: linear in rows).
  - *Not built.* Shared-context tree attention (64 rows reading one request's 2,047 sliding keys each: one MMA pass
    over the common keys + per-row path tails, exact only if it keeps the coop kernels' split / fold order per row);
    the sampler at 64 rows (multi-CTA greedy passes already scale with rows: ~+0.05 ms [e]).
  - *Expected* [e, spec_eval.py `live r8`: spec r7's live-round replay, now committed, with the modeled table W = 16 /
    32 / 64 = 1.059 / 1.125 / 1.25]: 31 calibrated + cut code 322 -> 331, prose 243 -> 247, tools 518 -> 540,
    reasoning 587 -> 616 replay tok/s (+3 / +2 / +4 / +5%; live ~290 / ~202 / ~482 / ~519 from 282 / 199 / 462 /
    495); batched B = 2 / 4 (32 / 64 verify rows) +5-8%. 63 + cut at W64 1.25: code 331, prose 251, tools 523,
    reasoning 595 (no gain: tools / reasoning lose); 63 beats 31 only from W64 <= ~1.18 (1.15: code 349, prose 254,
    tools 575, reasoning 612; 1.10: 351 / 262 / 588 / 624). So MG_TREE stays 15 (31 + cut) unless the window measures
    W64 near 1.15, i.e. tree attention is the next lever. Fixed-63 trees keep 5.64 / 4.19 / 9.39 / 9.96 tokens per
    round vs 5.30 / 3.94 / 8.56 / 9.77 for 31 + cut.
  - *Checks.* tests/test_spec_r8.py (every thread's stage copies and every lane's b0 / b1 / sb reads == w4a4_decode's
    global words, conflict-free banks, smem fits; W4A16 groups cover each token once with decode's x rows; the
    sk_groups picks), host_test `tree_key 64`, tests/test_cuda_wiring.py `tree63_wide_bucket_equals_plain` (63 / 31
    / 15-node rounds forced, the 64-row bucket ran: tokens and logits rows == spec off; then batched), GPU matrix
    (`r8: skinny == old` at every decode width / config / G, `GEMM_SKINNY == decode`, K = 1,024 small cases, `r8:
    attn tree64` global / sliding == path decode on every coop kernel), --bench-skinny (bits new == old per GEMM),
    window A tokens / batched with MG_TREE=63, window B spec == off under all three configs.
  - *Window spec8* [m]: matrix all pass; --bench-skinny at T = 64 old -> new q|k|v|gate x1.46, o x1.19, gate|up
    x1.13, down x1.96, lm_head x0.97, bits equal; engine tokens / batched pass. Both verify profiles and window A
    MG_TREE=63 failed `load` only on its hard-coded (1, 16, 32) graph count (13 with the 64-row bucket; fixed, load
    now prints why), so data/verify_cost_r8.json == r7's and the r8 runs priced 64 rows by extrapolation (1.56).
    Window B on a loaded host (r7 / r8 / r8 + MG_TREE=63, same window): code 247 / 249 / 275, prose 186 / 174 / 192,
    tools 382 / 426 / 444, reasoning 458 / 458 / 496, B = 2 / 4 / 8 323-465-541 / 317-487-560 / 336-521-590: 63 + cut
    beat the replay's prediction. `window_spec8b.sh` re-measures (verify W = 1 / 16 / 32 / 64, interleaved window B).

- **Drafter retrain (drafter r3; plan and CPU-built code, not yet run: DRAFTER_PLAN.md, `window_drafter_train.sh`).**
  - *Why this shape.* The drafter is ~15% of a 15.9 ms round, so depth / width / block length cost bytes about in step
    with what they buy (7 layers +0.7 ms for +1–3%; DFlash-2's conv already absorbed most of depth's gain), and every
    per-round candidate loses at B = 1 (DRAFTER_PLAN §1). r3 keeps the 5-layer block-16 round (2.34 ms) and changes only
    what is free per round: per-layer context K / V projections (`ctx_kv`) and the weights.
  - *ctx_kv.* `layers.i.self_attn.ctx_k_proj` / `ctx_v_proj` (NVFP4) + `ctx_k_norm` project the context rows c into
    each layer's ring K / V (extend only); block rows keep k_proj / v_proj. dflash2.Drafter / RingDrafter read them when
    present; model.Cuda.load_drafter repacks them as the extend's k|v GEMM (own tiles instead of q|k|v views, +38 MB),
    `_extend_run` uses ctx_k_norm. No new kernel instantiation. Checks: tests/test_train_drafter.py (emulated
    CudaDrafter == RingDrafter on a ctx_kv export; trainer forward == dflash2.Drafter on the export).
  - *Training.* train/: public prompts → musegine's own answers (edit on) → per-epoch tap records (c rows + the target's
    top-32) in a 75 GB ring → TrainDrafter (exact init: NVFP4 QAT with the checkpoint's block scales frozen, so export ==
    the trained forward bit for bit): position-decayed CE to the target argmax + KL to its top-32 + a path-listwise
    selector loss on the true path; MLPs, fc and the target tables frozen. ~25.5 GPU-h in 5 windows; gates: per-window
    held-out live replay (`train/eval_accept.py`, spec_eval.live_sim), then window B spec on == off and tok/s vs base
    (with the new drafter's CAL_W: `MG_CAL_W`). Expected +4–10% tokens per round at an unchanged round.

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
| decode while another request runs a long prefill | ~3 tok/s [e] (interleaved 4k chunks) | – | ≥ 10 tok/s plain to 256k (mixed steps, MG_MIX_MS 100: §6 "decode during prefill") | 25 |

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

**Parity vs qwengine (window C prep, 2026-12-20).** The cutover rule: no feature loss vs prod; a small speed loss is
OK, it must stay fast. Inventory of what prod qwengine (server.py, deploy/, gate scripts) exposes and real clients use
(the gateway: OpenAI chat + Responses, its `/v1/messages` → Responses bridge with `extra_body` priority / top_k / stop;
pi: chat with tools, reasoning_effort, stream + usage; Claude Code through that bridge; the deploy and gate scripts:
/health, /metrics). have = same behaviour; diff = deliberate or harmless difference; fixed = closed in window C prep.

| area | qwengine (prod) | musegine | status |
|---|---|---|---|
| endpoints | /health, /metrics, /v1/models(/id), chat/completions, completions, responses(+/input_tokens); debug /debug/kbench (QW_BENCH) | same + /v1/messages(+count_tokens); no kbench (gpu_profile.py instead) | have |
| /health | `{"ok"}` after load + warm-up | after load + graph capture | have |
| /metrics | qwengine_* incl. running, queue_depth, ooms_total, disk_state_total, kv_free_pages, parked_bytes, vram, spec_*, turn-latency sums | musegine_*: running, queue_depth, ooms, errors, preemptions, slow_steps, kv_free_pages, parked_bytes, vram_allocated_bytes, gpu_restores / disk_restores | fixed (pool gauges, restore counters); spec_* and latency sums missing (no client reads them) |
| sampling | T, top_p, top_k, min_p, penalties, logit_bias, min_tokens, seed (+i per choice), stop ≤ 4, stop_token_ids; defaults 1.0 / 1.0 / 0 | same; defaults Meta's 1.0 / 0.95 / 64 | diff (§11 shared row) |
| effort | none → thinking off (reply starts as content), default high | none / minimal / enable_thinking false → low, reasoning shown; default xhigh | diff (decisions 14.4, 14.8): a client sending thinking-off with a small max_tokens can get empty content |
| tools | function + custom (regex pattern, Lark in the description), tool_choice incl. allowed_tools (renders only the allowed), parallel, legacy functions | same; allowed_tools renders all, restricts the callable (same prompt prefix) | have / diff |
| custom tool input streaming | decoded incrementally (chat + Responses) | sent whole at the call's end | diff (clients still get the same input; no live display) |
| structured output | json_schema / json_object | same + the template's schema line | have |
| media | images (data:, http) | images, video, PDF / text documents | have (+) |
| n, logprobs, prediction, spec, timings | n ≤ 8, top_logprobs ≤ 20, prediction (copy drafts; accepted / rejected counts), `spec: false`, `timings: true` | same; prediction counts always 0 | fixed (`timings`, src cold / gpu / disk); prediction counts diff |
| priority | read from body / extra_body, ignored since 2026-12-05 (QW_PRIORITY=0) | MG_PRIORITY (code 1, compose 0 = prod's arrival order) | fixed |
| chat response | id, model echo, system_fingerprint = weights id, service_tier, reasoning_content, refusal, tool_calls / function_call, usage (cached, reasoning) | same | fixed (fingerprint was a constant) |
| finish_reason | tool_calls whenever a call was made | tool_calls when the turn ended normally after calls; length if cut | diff (minor) |
| completions | prompt str / ids / lists ≤ 16, n, best_of, echo, logprobs, suffix → 400 | same | have |
| Responses input | message, reasoning (encrypted_content `qw1:`), function / custom calls + outputs | same + tool_search, apply_patch, shell, computer items; `mg1:` | have (qwengine-era encrypted reasoning is dropped once at cutover, as any foreign one) |
| Responses hosted tools | dropped silently (the bridge declares web_search_preview) | 400 | fixed: dropped, as prod |
| Responses store: true, context_management, compaction_trigger, storage_routing, access_programs | ignored | 400 (§11) | **diff, decision**: a 400 here fails every bridged turn if the gateway ever forwards one |
| Responses max_tool_calls | ignored | enforced on function calls (§11) | diff |
| Responses stream | full event set, reasoning summary on request, encrypted_content | same + message `phase` | have |
| errors | 400 invalid_request_error, 503 on OOM, mid-stream error chunk / response.failed | same (+ `param`; Anthropic 529) | have |
| scheduling | continuous batching ≤ 4, short-first, VIP rule, NoRoom head of line, disconnect cancel | mixed steps, 8 slots in compose (window B soak), same rules | have |
| context / cache | 1M, SSD prefix cache keyed by weights + edit + FORMAT | 1M (pool 2M), same keying, 512 GB / 30 GB floor | have |
| env knobs | QW_MAX_CTX, QW_MIX_CHUNK, QW_DECODE_SHARE, QW_PARK_AUTO, KV formats, QW_WARMUP, debug traces | no MG_MAX_CTX (min(1M, pool)), MG_MIX_CHUNK + MG_MIX_MS (decode budget, not a time share), park cap by bytes, KV format fixed, capture always on | diff (none set by prod except MAX_CTX = 1M = musegine's) |
| speed (B = 1, HTTP / engine) | plain 310 tok/s, spec code 981, B4 763; 962k prefill 71 s | plain 92, spec code 178, B4 288; 997k prefill 921 s (decision 14.2) | **diff, decision**: 3-13x slower, not a small loss |

Native Anthropic: server tools other than tool search (e.g. `web_search_20250305`) are a 400; once the gateway passes
`/v1/messages` through (decision 14.6), a client that declares one gets the 400 where the bridge drops it today.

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
| deploy: Dockerfile, try.sh (auto-rollback), canary.sh, window.sh, cutover.sh | adapt (done, window C prep: deploy/) | Dockerfile builds the AOT extension in a build stage with the pip CUDA 13.2 toolkit (CUTLASS isn't a build input: no csrc file includes it) and records the csrc sha; musegine_ext refuses a mounted tree with other csrc. compose.musegine.yaml answers under the alias `qwengine`, so cutover / rollback = stop one container, start the other, gateway config unchanged |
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
| | window C prep: `deploy/window_c.sh` runs inside qwengine/deploy/window.sh (engine/swap_test.sh: GPU lock, qwengine stopped and restored, failsafe timer), so users see downtime, never musegine (12-22: canary.sh had put musegine behind the prod gateway under the alias `qwengine`; before the cutover canary.sh now refuses). Inside the window a private compose project `musegine-wc` starts musegine:local on a snapshot (compose.musegine.yaml minus the alias, 127.0.0.1:30401) and a LiteLLM (prod's image, no DB, a config generated in a temp dir from prod's chat model entries pointed at musegine, a throwaway master key, 127.0.0.1:4401) on their own network; both are removed on exit (trap, plus a timer at max + 3 min), the temp dir deleted. `deploy/window_c.py` runs the gateway steps against :4401, the native ones against :30401: image, gateway, video, vip, queue, restore (a container restart drops the GPU parks: the next agent turn comes from the SSD), needle (1M through the gateway, longest byte gap < 60 s); ~32 min + ~4 min of swaps. `deploy/check.sh` is the dry run | |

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
    (window C prep: cutover.sh deletes nothing; deleting qwengine's container, image, weights and ./qwcache is a
    separate step after the cutover, on the user's word.)

## 15. Open questions
None right now.
