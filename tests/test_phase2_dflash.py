"""dflash2.Drafter against a literal restatement of SGLang's DFlash2 draft path (CPU, the real drafter weights, fp32).

The reference follows sglang PR #59492's head (models/dflash.py blob 1e7c06e3, Apache-2.0, Copyright the SGLang Team)
line by line where it is plain torch: `_grouped_conv`, `_score_edges`, `_follow_maps` and
`CandidateSelector.sample_path`'s CPU branch are copied (minus torch.compile / dynamo marks);
`DFlashDecoderLayer.forward` / `DFlashDraftModel.forward` keep their (hidden, residual) fused add + RMSNorm flow;
context rows go through `project_target_hidden` + `kv_proj_only` + `apply_k_norm` / `apply_k_rope`; attention is the
layer's ENCODER_ONLY type (is_causal false) with window_left = sliding_window - 1 (FlashInfer: causal=False,
window_left), written with SDPA over the full context. Weights come from ref.Checkpoint.linear (not dflash2.dq).
The candidate head is the target's raw lm_head (dflash2.Drafter.head) on both sides; _transform_unary_logits uses the
checkpoint's dflash_config (no output_multiplier, no softcap: the identity).
Needs the drafter and target checkpoints; skipped without them."""
import json
import os

import pytest
import torch
import torch.nn.functional as F

import dflash2
import ref

pytestmark = pytest.mark.skipif(not (os.path.exists(os.path.join(dflash2.PATH, "model.safetensors"))
                                     and os.path.isdir(dflash2.TARGET)), reason="drafter / target weights not present")
H, BS, EPS = 6656, 16, 1e-5


# ------------------------------------------------------------------ copied from sglang (see the module docstring)
def _grouped_conv(hidden_states, delta, base, block_size, num_groups, group_size, taps):
    blocks = hidden_states.unflatten(-1, (num_groups, group_size))
    coefficients = base.view(1, taps, num_groups, group_size) + delta.unsqueeze(-1)
    out = coefficients[:, 0] * blocks
    position = torch.arange(hidden_states.shape[0], device=hidden_states.device)
    if block_size & (block_size - 1) == 0:
        position = position & (block_size - 1)
    else:
        position = position % block_size
    for tap in range(1, taps):
        shifted = F.pad(blocks[:-tap], (0, 0, 0, 0, tap, 0))
        shifted = torch.where((position >= tap).view(-1, 1, 1), shifted, 0)
        out = out + coefficients[:, tap] * shifted
    return out.flatten(-2)


def _score_edges(*, predecessor_table, successor_table, candidate_ids, unary_logits, hidden, anchor_token_ids, top_k):
    keys = successor_table[candidate_ids]
    predecessor_ids = torch.cat(
        [anchor_token_ids[:, None, None].expand(-1, 1, top_k), candidate_ids[:, :-1]],
        dim=1,
    )
    predecessors = predecessor_table[predecessor_ids]
    return unary_logits[:, :, None] + torch.einsum(
        "blpr,blcr->blpc", predecessors * hidden[:, :, None], keys
    )


def _follow_maps(maps, initial_indices, edges: int):
    index = initial_indices
    path = [index]
    for edge in range(edges):
        index = maps[:, edge].gather(-1, index[:, None])[:, 0]
        path.append(index)
    return torch.stack(path, dim=1)


def sample_path(*, top_k, candidate_ids, scores, uniforms, temperatures, greedy_mask):
    temps = temperatures.view(-1, 1)
    initial_probs = torch.softmax(scores[:, 0, 0].float() / temps, dim=-1)
    initial_indices = (
        uniforms[:, :1]
        .ge(initial_probs.cumsum(dim=-1))
        .sum(dim=-1)
        .clamp_max(top_k - 1)
    )
    transition_probs = torch.softmax(
        scores[:, 1:].float() / temps[:, :, None, None], dim=-1
    )
    local_maps = (
        uniforms[:, 1:, None, None]
        .ge(transition_probs.cumsum(dim=-1))
        .sum(dim=-1)
        .clamp_max(top_k - 1)
    )
    initial_indices = torch.where(
        greedy_mask, scores[:, 0, 0].argmax(dim=-1), initial_indices
    )
    local_maps = torch.where(
        greedy_mask[:, None, None], scores[:, 1:].argmax(dim=-1), local_maps
    )
    path_indices = _follow_maps(
        local_maps, initial_indices, int(scores.shape[1]) - 1
    )
    tokens = candidate_ids.gather(-1, path_indices.unsqueeze(-1))[:, :, 0]
    realized_rows = transition_probs.gather(
        2, path_indices[:, :-1, None, None].expand(-1, -1, 1, top_k)
    )[:, :, 0]
    q_rows = torch.cat((initial_probs.unsqueeze(1), realized_rows), dim=1)
    q_rows = torch.where(
        greedy_mask[:, None, None], F.one_hot(path_indices, top_k).float(), q_rows
    )
    return tokens, q_rows


# ------------------------------------------------------------------ the rest of the reference, restated
def norm(x, w, residual=None):
    """sglang RMSNorm (weight x, not 1 + x); with residual: the fused add -> (out, new residual)."""
    if residual is not None:
        x = x + residual
    out = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w
    return out if residual is None else (out, x)


def rotary(pos, x):
    """get_rope, neox, rotary_dim = head_dim 128, base 5e5 (rope_parameters): x [T, heads * 128]."""
    inv = 1.0 / (500000.0 ** (torch.arange(0, 128, 2).float() / 128))
    f = pos.float()[:, None] * inv
    cos, sin = f.cos()[:, None], f.sin()[:, None]
    x = x.view(len(pos), -1, 128)
    x1, x2 = x[..., :64], x[..., 64:]
    return torch.cat((x1 * cos - x2 * sin, x2 * cos + x1 * sin), -1).flatten(1)


def reference(dr, taps, anchors):
    """SGLang's DFlash2 block forward for anchors [(p, x0)] of one request whose taps [n, 5 x H] are positions
    0..n-1 (anchor at p sees taps[:p]). -> [h [16, H]] per anchor."""
    W = dr.ck.linear
    f32 = dr.ck.f32
    cfg = json.load(open(os.path.join(dflash2.PATH, "config.json")))
    window_left = cfg["sliding_window"] - 1
    ctx_all = norm(taps.float() @ W("fc").T, f32("hidden_norm.weight"))  # project_target_hidden
    st = []
    for p, x0 in anchors:
        pos = torch.arange(p, p + BS)
        hidden_states = ref.Checkpoint.linear(dr.tk, ref.LM + "embed_tokens",
                                              rows=torch.tensor([x0] + [dflash2.MASK] * (BS - 1)))
        kpos = torch.cat((torch.arange(p), pos))
        # ENCODER_ONLY (causal=False), window_left: key j visible to query i iff i - j <= window_left
        mask = pos[:, None] - kpos[None] <= window_left
        st.append(dict(p=p, pos=pos, h=hidden_states, r=None, mask=mask))
    for L in range(5):
        pre = f"layers.{L}."
        Wq, Wk, Wv, Wo = (W(pre + "self_attn." + n) for n in ("q_proj", "k_proj", "v_proj", "o_proj"))
        Wgu = torch.cat([W(pre + "mlp." + n) for n in ("gate_proj", "up_proj")])  # gate_up_proj (merged)
        Wd = W(pre + "mlp.down_proj")
        dr.ck._maps.clear()
        for s in st:
            hidden_states, residual, p, pos = s["h"], s["r"], s["p"], s["pos"]
            if residual is None:
                residual, hidden_states = hidden_states, norm(hidden_states, f32(pre + "input_layernorm.weight"))
            else:
                hidden_states, residual = norm(hidden_states, f32(pre + "input_layernorm.weight"), residual)
            coef = (hidden_states @ f32(pre + "attention_conv.kernel_projection.weight").T).reshape(BS, 2, 2, 416)
            hidden_states = _grouped_conv(hidden_states, coef[..., 0, :, :], f32(pre + "attention_conv.base_kernel")[0],
                                          BS, 416, 16, 2)
            attention_kernel = coef[..., 1, :, :]
            ctx = ctx_all[:p]
            ck = (ctx @ Wk.T).view(p, 8, 128)  # kv_proj_only, apply_k_norm, apply_k_rope
            ck = rotary(torch.arange(p), norm(ck, f32(pre + "self_attn.k_norm.weight")).flatten(1)).view(p, 8, 128)
            cv = (ctx @ Wv.T).view(p, 8, 128)
            q = norm((hidden_states @ Wq.T).view(BS, 32, 128), f32(pre + "self_attn.q_norm.weight"))
            k = norm((hidden_states @ Wk.T).view(BS, 8, 128), f32(pre + "self_attn.k_norm.weight"))
            v = (hidden_states @ Wv.T).view(BS, 8, 128)
            q, k = rotary(pos, q.flatten(1)).view(BS, 32, 128), rotary(pos, k.flatten(1)).view(BS, 8, 128)
            keys = torch.cat((ck, k)).repeat_interleave(4, 1).transpose(0, 1)
            vals = torch.cat((cv, v)).repeat_interleave(4, 1).transpose(0, 1)
            attn = F.scaled_dot_product_attention(q.transpose(0, 1), keys, vals, attn_mask=s["mask"])
            attn_out = attn.transpose(0, 1).reshape(BS, -1) @ Wo.T
            attn_out = _grouped_conv(attn_out, attention_kernel, f32(pre + "attention_conv.base_kernel")[1], BS, 416,
                                     16, 2)
            hidden_states, residual = norm(attn_out, f32(pre + "post_attention_layernorm.weight"), residual)
            coef = (hidden_states @ f32(pre + "mlp_conv.kernel_projection.weight").T).reshape(BS, 2, 2, 416)
            hidden_states = _grouped_conv(hidden_states, coef[..., 0, :, :], f32(pre + "mlp_conv.base_kernel")[0],
                                          BS, 416, 16, 2)
            gate_up = hidden_states @ Wgu.T
            hidden_states = F.silu(gate_up[:, :19968]) * gate_up[:, 19968:]  # SiluAndMul
            hidden_states = hidden_states @ Wd.T
            hidden_states = _grouped_conv(hidden_states, coef[..., 1, :, :], f32(pre + "mlp_conv.base_kernel")[1],
                                          BS, 416, 16, 2)
            s["h"], s["r"] = hidden_states, residual
    return [norm(s["h"], f32("norm.weight"), s["r"])[0] for s in st]


def ref_select(dr, h, x0, uniforms, temperature):
    """_SelectorDraftSampler for one anchor: rows 1..15, candidates from the head, lattice, walk."""
    cfg = json.load(open(os.path.join(dflash2.PATH, "config.json")))["dflash_config"]
    unary, cand = dr.head(h[1:]).topk(16, -1)
    mult, cap = float(cfg.get("output_multiplier", 1.0)), float(cfg.get("final_logit_softcapping") or 0.0)
    unary = unary * mult if mult != 1.0 else unary  # _transform_unary_logits
    unary = torch.tanh(unary / cap) * cap if cap > 0 else unary
    scores = _score_edges(predecessor_table=dr.ck.f32("candidate_selector.predecessor_codebook"),
                          successor_table=dr.ck.f32("candidate_selector.successor_codebook"), candidate_ids=cand[None],
                          unary_logits=unary[None],
                          hidden=(h[1:] @ dr.ck.f32("candidate_selector.hidden_projection.weight").T)[None],
                          anchor_token_ids=torch.tensor([x0]), top_k=16)
    tokens, q_rows = sample_path(top_k=16, candidate_ids=cand[None], scores=scores, uniforms=uniforms[None],
                                 temperatures=torch.tensor([max(temperature, 1e-5)]),
                                 greedy_mask=torch.tensor([temperature <= 0]))
    return cand, scores[0], tokens[0], q_rows[0]


@pytest.fixture(scope="module")
def dr():
    torch.set_num_threads(4)
    return dflash2.Drafter()


def test_dq_is_checkpoint_linear(dr):
    for name in ("layers.0.mlp.down_proj", "fc"):
        assert torch.equal(dflash2.dq(dr.ck, name), dr.ck.linear(name))
    rows = torch.tensor([0, 7, 201818])
    assert torch.equal(dflash2.dq(dr.tk, ref.LM + "embed_tokens", rows), dr.tk.linear(ref.LM + "embed_tokens", rows))


def test_config_is_what_dflash2_assumes():
    cfg = json.load(open(os.path.join(dflash2.PATH, "config.json")))
    d = cfg["dflash_config"]
    assert (cfg["hidden_size"], cfg["num_attention_heads"], cfg["num_key_value_heads"], cfg["head_dim"],
            cfg["num_hidden_layers"], cfg["sliding_window"], cfg["rms_norm_eps"]) == (6656, 32, 8, 128, 5, 2048, 1e-5)
    assert cfg["is_causal"] is False and cfg["rope_parameters"]["rope_theta"] == dflash2.THETA
    assert (d["block_size"], d["mask_token_id"], tuple(d["target_layer_ids"]), d["conv_kernel_size"],
            d["conv_group_size"], d["selector_rank"], d["selector_top_k"]) == (16, dflash2.MASK, dflash2.TAPS, 2, 16,
                                                                               256, 16)
    assert "output_multiplier" not in d and "final_logit_softcapping" not in d and "shift_label" not in d


@pytest.mark.parametrize("n", [37, 2100])
def test_block_matches_sglang(dr, n):
    """Teacher-forced batch (several anchors in one hidden() pass) and the live State API (window-trimmed context)
    both equal SGLang's block for each anchor; then the selector lattice and walks."""
    g = torch.Generator().manual_seed(n)
    taps = torch.randn(n, 5 * H, generator=g) * 3
    anchors = [(5, 9707), (n - 3, 31), (n, 1234)]
    want = reference(dr, taps, anchors)
    c = dr.project(taps)
    got = dr.hidden([(c, 0, torch.tensor([p for p, _ in anchors]), [x for _, x in anchors])])[0]
    for (p, _), h, rh in zip(anchors, got, want):
        err = float((h - rh).abs().max() / rh.abs().max())
        print("n", n, "p", p, "max |h - ref| / max |ref|", err)
        assert err < 1e-4
    st = dr.state()
    for a in range(0, n, 500):  # in chunks, as prefill would
        dr.extend(st, taps[a:a + 500])
    assert st.n == n and len(st.c) == min(n, dflash2.WIN)
    rh, x0 = want[-1], anchors[-1][1]
    u = torch.rand(15, generator=g)
    rc, rs, rt, rq = ref_select(dr, rh, x0, u, 0.0)
    cand, S = dr.lattice(rh[None, 1:], [x0])  # the selector on the same rows (a near-tie in top-16 must not flip it)
    assert torch.equal(cand[0], rc) and (S[0] - rs).abs().max() < 1e-4 * rs.abs().max()
    d = dr.walk(rc, rs, 0.0)
    assert d.ids == rt.tolist() and torch.equal(d.q, rq)
    mc, mS = dr.lattice(got[-1][None, 1:], [x0])  # the live (State) round == the batched pass on its own rows
    assert dr.draft(st, x0).ids == dr.walk(mc[0], mS[0]).ids
    for T in (0.7, 1.0):  # sampled walks: same uniforms -> same tokens and the same realized q rows
        _, _, rt, rq = ref_select(dr, rh, x0, u, T)
        d = dr.walk(rc, rs, T, u)
        assert d.ids == rt.tolist() and (d.q - rq).abs().max() < 1e-6


def test_conv_matches_grouped_conv():
    g = torch.Generator().manual_seed(1)
    y, delta, base = torch.randn(48, H, generator=g), torch.randn(48, 2, 416, generator=g), torch.randn(2, H, generator=g)
    assert torch.allclose(dflash2.conv(y, delta, base), _grouped_conv(y, delta, base, 16, 416, 16, 2), atol=1e-6)
