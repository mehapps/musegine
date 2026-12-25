"""DFlash-2 drafter for Muse Glimmer 1.5 (Muse-Glimmer-1.5-30B-NVFP4-assistant): exact fp32 torch reference.

The math restates SGLang's DFlash2 draft path at the head of PR #59492 (https://github.com/sgl-project/sglang,
Apache-2.0, Copyright the SGLang Team): models/dflash.py `DFlashGroupedConv`, `DFlashDecoderLayer`,
`DFlashDraftModel`, `CandidateSelector`, `DFlash2DraftModel`; speculative/dflash_worker_v2.py (block input,
`_append_target_hidden_sequential`, `_selector_lattice`); model_runner_components/spec_aux_hidden_state.py (taps).
tests/test_phase2_dflash.py checks it against a line-by-line restatement of that code.

TAP SPEC (what the target must expose; model.py / engine.py):
    tap_t = concat(x_t after target layer L for L in TAPS)            [5 x 6656] per position t, in this order
  x_t after layer L = the residual stream once layer L has added both of its sandwich outputs (attention and MLP, the
  uncensored edit included), i.e. the input of layer L + 1: the inputs of layers 2, 14, 26, 38, 50. Source: the
  checkpoint's `target_layer_ids` 1, 13, 25, 37, 49 are HF layer-output ids; SGLang captures before a layer and maps
  them to i + 1 for DFlash2DraftModel drafts of a muse_glimmer target (`_map_muse_target_layer_ids`), and
  MuseGlimmerModel.forward appends `hidden_states` before running layer i. Not normed, not scaled. bf16 storage is
  fine (the drafter's fc is W4A16). A position's taps exist once the target ran that token: the prompt's rows after
  prefill, then each verify's anchor + kept drafts.
  The target also lends the drafter two read-only tables:
    embed(ids) = the target's embed_tokens rows as stored (NVFP4 dequant), WITHOUT the target's weightless RMSNorm
                 (SGLang hands the drafter `get_input_embeddings()` = embed_tokens; the norm lives in the model's
                 forward). Used for the block [x0, MASK x 15].
    head(h)    = h @ lm_head^T, raw: no output_multiplier, no softcap (the drafter's dflash_config has neither, so
                 `_transform_unary_logits` is the identity). Only the top-16 ids + those raw logits are used.

One round, anchor x0 at sequence position p (the last emitted token; its own taps are not in the context yet):
    context row t < p:  c_t = rms(fc(tap_t)) * hidden_norm                                                [6656]
                        per layer: K_t = rope(rms(c_t Wk) * k_norm, t), V_t = c_t Wv   (no input norm, no conv)
    block:              X = embed([x0, MASK x 15]) at positions p .. p + 15
    5 layers (SGLang's fused add + RMSNorm flow; RMSNorm = x * rsqrt(mean x^2 + 1e-5) * w, gain w not 1 + w):
        h = in_norm(X + r); a = conv_in(h); o = attn(a); h = post_norm(conv_out(o Wo) + r)
        m = conv_in'(h); X = conv_out'(SwiGLU(m))          (r: the running residual, updated by each fused add)
    attention: 32 q heads / 8 kv heads, head_dim 128, q/k RMSNorm per head, NeoX RoPE theta 5e5 over all 128 dims,
        scale 1/sqrt(128). is_causal false: a block row sees all 16 block rows, and context key t iff
        (p + i) - t <= 2047 (SGLang ENCODER_ONLY attention with window_left = sliding_window - 1, no right bound).
    conv (kernel 2, groups of 16 channels) along the block rows only: out_i = c_i0 * y_i + c_i1 * y_(i-1) (i >= 1),
        c_ij[ch] = base[side, j, ch] + delta_i[side, j, ch // 16], delta = (sublayer's normed input) @ kernel_proj^T;
        side 0 convolves the sublayer input, side 1 its output.
    h = norm(X + r); block rows 1..15 propose positions p + 1 .. p + 15.
    selector, per row j: the top-16 of head(h_j) (ids cand_j, raw logits u_j); g_j = h_j P^T [256];
        S_j[a, c] = u_j[c] + <A[pred_a] * g_j, B[cand_j,c]>, pred = x0 for row 1, row j-1's candidates after;
        walk: i_1 from S_1[0], i_j from S_j[i_(j-1)]: argmax (greedy), or inverse-CDF draws from softmax(S / T).
    draft d_j = cand_j[i_j]; q_j = softmax(S_j[i_(j-1)] / T) over cand_j is the law d_j was drawn from (a point
    mass when greedy), so speculative sampling with it is exact (spec.accept).

    dr = Drafter()                                    # drafter weights from PATH, target tables from TARGET
    st = dr.state(); dr.extend(st, taps)              # taps [n, 5 x 6656] of positions 0..n-1 (any chunks, in order)
    d = dr.draft(st, x0)                              # Draft: ids [15], cand [15, 16], q [15, 16], conf [15]
    ... target verifies [x0] + d.ids, n drafts kept ...
    dr.extend(st, verify_taps[:n + 1])                # the anchor + kept drafts only

Weights are dequantized exactly to fp32 one layer at a time (dq: e2m1 code x e4m3 scale x fp32 scale, the same
products as ref.Checkpoint.linear, bit for bit), so a round costs ~5 layer loads on the CPU; hidden() and
draft_batch() run many anchors / requests per load.
"""
import os
from dataclasses import dataclass

import torch
import torch.nn.functional as F

import ref
from tests import kref

H, NQ, NKV, HD, NL, WIN, BLOCK, K, R = 6656, 32, 8, 128, 5, 2048, 16, 16, 256
THETA, MASK, EPS, GROUP, TAPS = 500000.0, 201818, 1e-5, 16, (1, 13, 25, 37, 49)
NG = H // GROUP
PATH = os.environ.get("MG_DRAFTER", os.path.expanduser("~/llm/models/Muse-Glimmer-1.5-30B-NVFP4-assistant"))
TARGET = os.environ.get("MG_MODEL", os.path.expanduser("~/llm/models/Muse-Glimmer-1.5-30B-NVFP4"))

_LUT = torch.stack([ref.E2M1[torch.arange(256) & 15], ref.E2M1[torch.arange(256) >> 4]], -1)  # byte -> (lo, hi)


def dq(ck, prefix, rows=None):
    """fp32 weight [out, in] of a linear layer, == ref.Checkpoint.linear bit for bit (same products, same order), ~3x
    faster for NVFP4 (one byte -> two values table lookup)."""
    if prefix + ".weight_scale_2" not in ck:
        return ck.linear(prefix, rows)
    w, sc = ck.raw(prefix + ".weight"), ck.raw(prefix + ".weight_scale")
    if rows is not None:
        w, sc = w[rows], sc[rows]
    out = torch.empty(w.shape[0], w.shape[1] * 2)
    torch.index_select(_LUT, 0, w.reshape(-1).int(), out=out.view(-1, 2))
    out.view(w.shape[0], -1, 16).mul_(sc.float()[..., None]).view(-1).mul_(ck.f32(prefix + ".weight_scale_2"))
    return out


def rms(x, w):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + EPS) * w


def rope(x, pos):
    """NeoX RoPE over all 128 dims: x [..., heads, 128], pos [...] (same leading dims)."""
    inv = THETA ** (-torch.arange(0, HD, 2, dtype=torch.float32) / HD)
    f = pos.float()[..., None, None] * inv
    c, s = f.cos(), f.sin()
    a, b = x[..., : HD // 2], x[..., HD // 2:]
    return torch.cat((a * c - b * s, b * c + a * s), -1)


def conv(y, delta, base):
    """The block conv over rows laid out as whole blocks of 16: y [n, H], delta [n, 2 taps, NG], base [2 taps, H]."""
    c = base.view(1, 2, NG, GROUP) + delta[..., None]  # [n, tap, group, 16]
    yb = y.view(-1, NG, GROUP)
    prev = torch.cat((torch.zeros_like(yb[:1]), yb[:-1]))
    prev = prev.view(-1, BLOCK, NG, GROUP)
    prev[:, 0] = 0  # the first row of a block has no predecessor
    return (c[:, 0] * yb + c[:, 1] * prev.view_as(yb)).view(-1, H)


@dataclass
class Draft:
    ids: list  # the k drafted ids (positions p + 1 .. p + k)
    cand: torch.Tensor  # [k, 16] candidate ids per row
    q: torch.Tensor  # [k, 16] the law each draft was drawn from, over its row's candidates
    conf: list  # [k] max of softmax(row / 1) a draft was drawn from (the width gate's feature)
    z: torch.Tensor = None  # [k, 16, 16] the lattice scores the walk ranks (S, at T > 0 S / T + the target's Gumbel
    #                         noise of each step): spec.tree's input (engine drafters only)

    def dense(self, V=ref.VOCAB):
        """q as [k, V] rows (spec.accept)."""
        return torch.zeros(len(self.ids), V).scatter_(1, self.cand, self.q)


class State:
    """One request's drafter context: the projected rows c of its last positions (at most WIN are ever visible)."""

    def __init__(self):
        self.c, self.c0 = torch.zeros(0, H), 0  # c[i] is position c0 + i

    @property
    def n(self):
        return self.c0 + len(self.c)


class Drafter:
    def __init__(self, path=PATH, target=TARGET, head=None):
        """head: (w bf16 [V, H], s) of the target's lm_head (ref.LMHead's .w/.s; shared to save 2.7 GB), else loaded."""
        self.ck = ref.Checkpoint([os.path.join(path, "model.safetensors")])
        self.tk = target if isinstance(target, ref.Checkpoint) else ref.Checkpoint.from_dir(target)
        self.head_w, self.head_s = head if head is not None else self.tk.nvfp4_scaled_bf16("lm_head")
        self.P = self.ck.f32("candidate_selector.hidden_projection.weight")  # [256, H]
        self.A = self.ck.raw("candidate_selector.predecessor_codebook")  # [V, 256] bf16 (gathered rows only)
        self.B = self.ck.raw("candidate_selector.successor_codebook")
        self.norm_w, self.hnorm_w = self.ck.f32("norm.weight"), self.ck.f32("hidden_norm.weight")

    # --- target tables
    def embed(self, ids):
        return dq(self.tk, ref.LM + "embed_tokens", rows=torch.as_tensor(ids))

    def head(self, h, chunk=32768):
        out = torch.empty(len(h), len(self.head_w))
        for i in range(0, len(self.head_w), chunk):
            out[:, i : i + chunk] = h @ self.head_w[i : i + chunk].float().T
        return out * self.head_s

    def layer(self, i):
        p = f"layers.{i}."
        W = {n: dq(self.ck, p + n) for n in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
                                             "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")}
        for n in ("attention_conv", "mlp_conv"):
            W[n + ".proj"] = self.ck.f32(p + n + ".kernel_projection.weight")
            W[n + ".base"] = self.ck.f32(p + n + ".base_kernel")  # [side, tap, H]
        for n in ("input_layernorm", "post_attention_layernorm", "self_attn.q_norm", "self_attn.k_norm"):
            W[n] = self.ck.f32(p + n + ".weight")
        # drafter r3 (ctx_kv, DRAFTER_PLAN.md): context rows get their own K / V projections and k norm; without them the
        # context shares the block's (the original DFlash-2)
        c = p + "self_attn.ctx_"
        ctx = c + "k_proj.weight" in self.ck
        W["ctx_k"] = dq(self.ck, c + "k_proj") if ctx else W["self_attn.k_proj"]
        W["ctx_v"] = dq(self.ck, c + "v_proj") if ctx else W["self_attn.v_proj"]
        W["ctx_k_norm"] = self.ck.f32(c + "k_norm.weight") if ctx else W["self_attn.k_norm"]
        return W

    def project(self, taps, rows=1024):
        """taps [n, 5 x H] -> context rows c [n, H] (project_target_hidden: fc then hidden_norm)."""
        fc = dq(self.ck, "fc")
        return torch.cat([rms(taps[i : i + rows].float() @ fc.T, self.hnorm_w) for i in range(0, len(taps), rows)]
                         or [torch.zeros(0, H)])

    # --- the backbone
    @torch.no_grad()
    def hidden(self, groups, chunk=32):
        """groups: [(c [n, H] context rows of positions c0..c0+n-1, c0, pos [A] anchor positions, x0 [A] anchor ids)],
        each anchor at pos p needs rows max(0, p - 2047) .. p - 1 present. -> [h [A, 16, H]] final normed block rows.
        One pass over the 5 layers for all groups (weights loaded once)."""
        X = torch.cat([self.embed(torch.tensor([[int(x), *[MASK] * (BLOCK - 1)] for x in x0]).flatten())
                       for _, _, _, x0 in groups]).view(-1, H)
        bpos = torch.cat([torch.as_tensor(p)[:, None] + torch.arange(BLOCK) for _, _, p, _ in groups]).flatten()
        res = None
        for i in range(NL):
            W = self.layer(i)
            # fused add + norm: (hidden, residual) -> (norm(hidden + residual), hidden + residual)
            res = X if res is None else X + res
            h = rms(res, W["input_layernorm"])
            coef = (h @ W["attention_conv.proj"].T).view(-1, 2, 2, NG)  # [n, side, tap, group]
            a = conv(h, coef[:, 0], W["attention_conv.base"][0])
            q = rms((a @ W["self_attn.q_proj"].T).view(-1, NQ, HD), W["self_attn.q_norm"])
            k = rms((a @ W["self_attn.k_proj"].T).view(-1, NKV, HD), W["self_attn.k_norm"])
            v = (a @ W["self_attn.v_proj"].T).view(-1, NKV, HD)
            q, k = rope(q, bpos), rope(k, bpos)
            o = torch.empty(len(q), NQ, HD)
            s = 0
            for c, c0, pos, _ in groups:
                ck_ = rope(rms((c @ W["ctx_k"].T).view(-1, NKV, HD), W["ctx_k_norm"]), torch.arange(c0, c0 + len(c)))
                cv = (c @ W["ctx_v"].T).view(-1, NKV, HD)
                pos = torch.as_tensor(pos)
                for a0 in range(0, len(pos), chunk):
                    pc = pos[a0 : a0 + chunk]
                    r = slice(s + a0 * BLOCK, s + (a0 + len(pc)) * BLOCK)
                    o[r] = self._attend(q[r], k[r], v[r], ck_, cv, c0, pc)
                s += len(pos) * BLOCK
            o = o.view(-1, NQ * HD) @ W["self_attn.o_proj"].T
            res = conv(o, coef[:, 1], W["attention_conv.base"][1]) + res
            h = rms(res, W["post_attention_layernorm"])
            coef = (h @ W["mlp_conv.proj"].T).view(-1, 2, 2, NG)
            m = conv(h, coef[:, 0], W["mlp_conv.base"][0])
            m = (F.silu(m @ W["mlp.gate_proj"].T) * (m @ W["mlp.up_proj"].T)) @ W["mlp.down_proj"].T
            X = conv(m, coef[:, 1], W["mlp_conv.base"][1])
            del W
            self.ck._maps.clear()  # unmap: touched checkpoint pages otherwise stay in our RSS (live views keep theirs)
        h = rms(X + res, self.norm_w).view(-1, BLOCK, H)
        out, s = [], 0
        for _, _, pos, _ in groups:
            out.append(h[s : s + len(pos)])
            s += len(pos)
        return out

    @staticmethod
    def _attend(q, k, v, ck_, cv, c0, pos):
        """Block rows of anchors pos [a] (q [a*16, 32, 128], k/v [a*16, 8, 128]) over the context keys (ck_/cv rows of
        positions c0..) visible to them, plus their own block."""
        a = len(pos)
        lo = max(0, int(pos.min()) - (WIN - 1) - c0)
        hi = int(pos.max()) - c0
        kc, vc = ck_[lo:hi], cv[lo:hi]
        t = torch.arange(c0 + lo, c0 + hi)
        qp = pos[:, None] + torch.arange(BLOCK)  # [a, 16]
        vis = (t[None, None] < pos[:, None, None]) & (qp[..., None] - t[None, None] <= WIN - 1)  # [a, 16, nk]
        q = q.view(a, BLOCK, NKV, NQ // NKV, HD) * HD**-0.5
        kb, vb = k.view(a, BLOCK, NKV, HD), v.view(a, BLOCK, NKV, HD)
        sc = torch.einsum("aihgd,thd->ahgit", q, kc).masked_fill(~vis[:, None, None], float("-inf"))
        sb = torch.einsum("aihgd,ajhd->ahgij", q, kb)
        p = torch.cat((sc, sb), -1).softmax(-1)
        o = torch.einsum("ahgit,thd->aihgd", p[..., : len(t)], vc) + torch.einsum("ahgij,ajhd->aihgd", p[..., len(t):], vb)
        return o.reshape(a * BLOCK, NQ, HD)

    # --- the selector
    def candidates(self, rows):
        """rows [..., H] -> (raw logits, ids) of the head's top-16, [..., 16] each."""
        flat = rows.reshape(-1, H)
        u, cand = (torch.cat(x) for x in zip(*[self.head(flat[i : i + 256]).topk(K, -1)
                                               for i in range(0, len(flat), 256)]))
        return u.view(*rows.shape[:-1], K), cand.view(*rows.shape[:-1], K)

    @torch.no_grad()
    def lattice(self, rows, x0, unary="raw", top=None):
        """rows [A, 15, H] (block rows 1..15), x0 [A] -> (cand [A, 15, 16], S [A, 15, 16, 16]). top: candidates(rows)
        if already computed. unary='target' scores the candidates with the target's softcapped logits instead
        (offline comparison only)."""
        A_, n = rows.shape[:2]
        u, cand = top if top is not None else self.candidates(rows)
        if unary == "target":
            u = ref.SOFTCAP * torch.tanh(u * (ref.OUT_MULT / ref.SOFTCAP))
        u, cand = u.view(A_, n, K), cand.view(A_, n, K)
        g = rows @ self.P.T  # [A, n, 256]
        pred = torch.cat((torch.as_tensor(x0).view(-1, 1, 1).expand(-1, 1, K), cand[:, :-1]), 1)
        keys = self.B[cand].float()  # [A, n, 16 c, 256]
        prev = self.A[pred].float()  # [A, n, 16 p, 256]
        return cand, u[:, :, None] + torch.einsum("anpr,ancr->anpc", prev * g[:, :, None], keys)

    @staticmethod
    def walk(cand, S, temperature=0.0, u=None):
        """One anchor's path: cand [n, 16], S [n, 16, 16], u [n] uniforms (temperature > 0) -> Draft.
        SGLang CandidateSelector.sample_path's CPU branch for one row (inverse-CDF draws, argmax when greedy)."""
        n = len(cand)
        rows, path = [S[0, 0]], []
        for j in range(n):
            row = S[j, path[-1]] if j else S[0, 0]
            if j:
                rows.append(row)
            if temperature > 0:
                pr = torch.softmax(row / temperature, -1)
                path.append(min(int((u[j] >= pr.cumsum(-1)).sum()), K - 1))
            else:
                path.append(int(row.argmax()))
        R_ = torch.stack(rows)
        idx = torch.tensor(path)
        q = torch.softmax(R_ / temperature, -1) if temperature > 0 else F.one_hot(idx, K).float()
        conf = R_.softmax(-1).max(-1).values.tolist()
        return Draft(cand[torch.arange(n), idx].tolist(), cand, q, conf)

    # --- the live API
    def state(self):
        return State()

    def extend(self, st, taps=None, c=None):
        """Append the next positions' context rows (taps [n, 5 x H], or already projected c [n, H]); keeps WIN."""
        c = self.project(taps) if c is None else c
        st.c = torch.cat((st.c, c))
        if len(st.c) > WIN:
            st.c0 += len(st.c) - WIN
            st.c = st.c[-WIN:]

    def draft(self, st, x0, k=BLOCK - 1, temperature=0.0, gen=None):
        return self.draft_batch([st], [x0], [temperature], [gen], k)[0]

    @torch.no_grad()
    def draft_batch(self, sts, x0s, temps, gens, k=BLOCK - 1, unary="raw"):
        """One round for several requests (one pass over the weights): anchor x0s[i] at position sts[i].n."""
        hs = self.hidden([(st.c, st.c0, torch.tensor([st.n]), [x]) for st, x in zip(sts, x0s)])
        rows = torch.cat([h[:, 1:] for h in hs])
        cand, S = self.lattice(rows, torch.tensor(x0s), unary)
        out = []
        for i, (t, g) in enumerate(zip(temps, gens)):
            u = torch.rand(BLOCK - 1, generator=g) if t > 0 else None
            d = self.walk(cand[i], S[i], t, u)
            out.append(Draft(d.ids[:k], d.cand[:k], d.q[:k], d.conf[:k]))
        return out


# ---------------------------------------------------------------------------------------------------- engine drafter

def coupled_u(seed, step, ids):
    """kref.gumbel_u(seed, step, V)[ids] without the other V - len(ids) hashes: the device sampler's uniforms of the
    target row that will check a draft (the drafter draws with them, so a draft equals the target's own sample whenever
    both laws put the noise's winner on the same token)."""
    M = 0xFFFFFFFF
    key = kref._fmix((((step & M) * 0x9E3779B1) + int(kref._fmix(torch.tensor(seed & M)))) & M)
    h = kref._fmix((ids.long() * 0x85EBCA77 + key) & M)
    return ((h >> 9).float() + 0.5) * kref.f32(1.1920928955078125e-07)


class RingDrafter:
    """The engine's DFlash-2 drafter (phase 3): the math of the module doc in kref #11 arithmetic (W4A16 GEMMs with bf16
    inputs, drafter_conv / drafter_qk / drafter_residual_norm / drafter_swiglu, attention(block=p), drafter_head,
    codebook_scores), dims from the drafter's config.json, so the CPU drafts are the GPU's. A context row's per-layer
    K / V are computed once (extend) into the sequence's drafter ring bf16 [R, layers, 2 (K post-RoPE, V), kv heads,
    128] (kvpool state 'dwin'; ARCHITECTURE §5) instead of re-projecting c every round. Target tables: model.embed_raw /
    model.head_raw. Drafts at T > 0 use the target's own Gumbel uniforms (coupled_u); acceptance in the engine is
    "the target's sample equals the draft", so drafts only decide how much a round verifies, never what is emitted.

        dr = RingDrafter(path, model)
        dr.extend([(seq, pos0, taps)])          # taps [n, 5, H] of positions pos0.. -> seq.dring, seq.dlo / dn
        dr.draft([(seq, x0, temperature, seed, step)], k) -> [Draft]   anchor x0 at position seq.dn
    """

    def __init__(self, path, model):
        import json

        import kvpool
        from model import R, TAP_LAYERS, Weights
        with open(os.path.join(path, "config.json")) as f:
            c = json.load(f)
        dc = c["dflash_config"]
        self.H, self.nq, self.nkv, self.hd = c["hidden_size"], c["num_attention_heads"], c["num_key_value_heads"], \
            c["head_dim"]
        self.L, self.ffn, self.eps = c["num_hidden_layers"], c["intermediate_size"], c["rms_norm_eps"]
        self.theta, self.win = float(c["rope_parameters"]["rope_theta"]), c["sliding_window"]
        self.block, self.mask, self.group = dc["block_size"], dc["mask_token_id"], dc["conv_group_size"]
        assert (self.L, self.nkv, self.hd, self.win) == (kvpool.DL, kvpool.DKV, kvpool.HD, kvpool.W), c
        assert tuple(dc["target_layer_ids"]) == TAP_LAYERS and self.H == model.d.H, (dc, self.H)
        self.R, self.m, self.w = R, model, Weights(path)
        self.ws2 = {n[: -len(".weight_scale_2")]: float(self.w.f32(n)) for n in self.w.loc
                    if n.endswith(".weight_scale_2")}
        f = self.w.f32
        self.norm, self.hnorm = f("norm.weight"), f("hidden_norm.weight")
        self.ln = [{n: f(f"layers.{i}.{n}.weight") for n in ("input_layernorm", "post_attention_layernorm",
                                                              "self_attn.q_norm", "self_attn.k_norm")}
                   for i in range(self.L)]
        self.ctx = "layers.0.self_attn.ctx_k_proj.weight" in self.w  # drafter r3: the context's own K / V (extend only)
        for i, ln in enumerate(self.ln):
            ln["ctx_k_norm"] = f(f"layers.{i}.self_attn.ctx_k_norm.weight") if self.ctx else ln["self_attn.k_norm"]

    def state(self):
        """(spec.Spec only checks it for presence: the context lives in the sequence's drafter ring.)"""
        return True

    def ring(self):
        return torch.zeros(self.R, self.L, 2, self.nkv, self.hd, dtype=kref.BF)

    def _nv(self, *names):
        """(codes, scales, ws2) of linear(s), rows concatenated (model.Cuda repacks them: one GEMM when ws2 is shared)."""
        return (torch.cat([self.w.get(n + ".weight") for n in names]),
                torch.cat([self.w.get(n + ".weight_scale") for n in names]), self.ws2[names[0]])

    def _lin(self, x, name):
        return kref.gemm_w4a16(x.to(kref.BF), self.w.get(name + ".weight"), self.w.get(name + ".weight_scale"),
                               self.ws2[name])

    @torch.no_grad()
    def extend(self, items):
        """items [(seq, pos0, taps [n, 5, H])]: context rows c = bf16(rms(fc(taps)) * hidden_norm), then per layer
        K = drafter_qk(c Wk, k_norm, pos), V = c Wv into seq.dring (slots pos % R; the last R rows of a long chunk).
        One pass over the weights for every item. A 4th element rows (tree spec): the kept rows of taps, in order."""
        items = [(it[0], it[1], it[2][list(it[3])] if len(it) > 3 else it[2]) for it in items]
        items = [(s, p + len(t) - len(t[-self.R:]), t[-self.R:]) for s, p, t in items if len(t)]
        if items:
            taps = torch.cat([t.reshape(len(t), -1) for _, _, t in items])
            c = kref.drafter_residual_norm(self._lin(taps, "fc"), None, self.hnorm, self.eps)[1]
            self.extend_rows([(s, p, len(t)) for s, p, t in items], c)

    @torch.no_grad()
    def extend_rows(self, items, c):
        """extend() from the projected context rows c bf16 [sum n, H] of items [(seq, pos0, n)] (offline replays)."""
        pos = torch.cat([torch.arange(p, p + n) for _, p, n in items])
        sl, o = [], 0
        for _, _, n in items:
            sl.append(slice(o, o + n))
            o += n
        for i in range(self.L):
            a = f"layers.{i}.self_attn." + ("ctx_" if self.ctx else "")
            k = kref.drafter_qk(self._lin(c, a + "k_proj").view(-1, self.nkv, self.hd), self.ln[i]["ctx_k_norm"],
                                pos, self.eps, self.theta).to(kref.BF)
            v = self._lin(c, a + "v_proj").view(-1, self.nkv, self.hd).to(kref.BF)
            for (s, _, _), q in zip(items, sl):
                slot = kref.ring_slot(pos[q], self.R)
                s.dring[slot, i, 0], s.dring[slot, i, 1] = k[q], v[q]
        self._grow(items)

    def _grow(self, items):
        for s, p, n in items:  # positions [dlo, dn) valid: contiguous growth, else the context restarts here
            end = p + n
            s.dlo = min(s.dlo, p) if s.dlo <= p <= s.dn or p <= s.dlo <= end else p
            s.dn = end
            s.dlo = max(s.dlo, end - self.R)

    @torch.no_grad()
    def draft(self, items, k=BLOCK - 1):
        """items [(seq, x0, temperature, seed, step)]: one round for every anchor (x0 at position seq.dn, the drafter
        context [max(dlo, p - 2047), p) from seq.dring). step = the request's output count: the target row checking
        draft j samples output step + j. -> [Draft] with ids, cand, conf (q is None: the engine accepts by equality)."""
        B, A = self.block, len(items)
        bpos = torch.cat([s.dn + torch.arange(B) for s, *_ in items])
        X = self.m.embed_raw([t for _, x0, *_ in items for t in [x0] + [self.mask] * (B - 1)])
        res, NG = None, self.H // self.group
        for i in range(self.L):
            p, ln = f"layers.{i}.", self.ln[i]
            res, h = kref.drafter_residual_norm(X, res, ln["input_layernorm"], self.eps)
            h = h.float()
            coef = kref.mm(h, self.w.f32(p + "attention_conv.kernel_projection.weight").T).view(-1, 2, 2, NG)
            base = self.w.f32(p + "attention_conv.base_kernel")
            a = kref.drafter_conv(h, coef[:, 0], base[0], self.group, B)
            q = kref.drafter_qk(self._lin(a, p + "self_attn.q_proj").view(-1, self.nq, self.hd), ln["self_attn.q_norm"],
                                bpos, self.eps, self.theta).to(kref.BF)
            kk = kref.drafter_qk(self._lin(a, p + "self_attn.k_proj").view(-1, self.nkv, self.hd),
                                 ln["self_attn.k_norm"], bpos, self.eps, self.theta).to(kref.BF)
            vv = self._lin(a, p + "self_attn.v_proj").view(-1, self.nkv, self.hd).to(kref.BF)
            att = torch.empty(A * B, self.nq, self.hd, dtype=kref.BF)
            for j, (s, *_) in enumerate(items):
                r, P = slice(j * B, (j + 1) * B), s.dn
                cp = torch.arange(max(s.dlo, P - (self.win - 1)), P)
                ctx = s.dring[kref.ring_slot(cp, self.R), i]
                att[r] = kref.attention(q[r], bpos[r], torch.cat([ctx[:, 0], kk[r]]), torch.cat([ctx[:, 1], vv[r]]),
                                        torch.cat([cp, bpos[r]]), window=self.win, block=P)
            o = self._lin(att.view(A * B, -1), p + "self_attn.o_proj")
            res, h = kref.drafter_residual_norm(kref.drafter_conv(o, coef[:, 1], base[1], self.group, B), res,
                                                ln["post_attention_layernorm"], self.eps)
            h = h.float()
            coef = kref.mm(h, self.w.f32(p + "mlp_conv.kernel_projection.weight").T).view(-1, 2, 2, NG)
            base = self.w.f32(p + "mlp_conv.base_kernel")
            mi = kref.drafter_conv(h, coef[:, 0], base[0], self.group, B)
            gu = torch.cat([self._lin(mi, p + "mlp.gate_proj"), self._lin(mi, p + "mlp.up_proj")], -1)
            X = kref.drafter_conv(self._lin(kref.drafter_swiglu(gu, self.ffn), p + "mlp.down_proj"), coef[:, 1],
                                  base[1], self.group, B)
        rows = kref.drafter_residual_norm(X, res, self.norm, self.eps)[1].view(A, B, self.H)[:, 1:].reshape(-1, self.H)
        u, cand = self.m.head_raw(rows)                                       # [A (B - 1), 16]
        g = kref.mm(rows.float(), self.w.f32("candidate_selector.hidden_projection.weight").T)
        x0 = torch.tensor([x for _, x, *_ in items])
        cv = cand.view(A, B - 1, K)
        pred = torch.cat([x0.view(-1, 1, 1).expand(-1, 1, K), cv[:, :-1]], 1).reshape(-1)
        rk = g.shape[1]
        S = kref.codebook_scores(u, g, self.w.rows("candidate_selector.predecessor_codebook", pred).view(-1, K, rk),
                                 self.w.rows("candidate_selector.successor_codebook", cand.reshape(-1)).view(-1, K, rk))
        S = S.view(A, B - 1, K, K)
        return [self._walk(cv[j, :k], S[j, :k], t, seed, step) for j, (_, _, t, seed, step) in enumerate(items)]

    @staticmethod
    def _walk(cand, S, temperature, seed, step):
        ids, conf, prev = [], [], 0
        z = S
        if temperature > 0:  # (row j of z = the walk's noisy row, same ops: its argmax chain is the walk's)
            nz = torch.stack([torch.log(-torch.log(coupled_u(seed, step + j, cand[j]))) for j in range(len(cand))])
            z = S / kref.f32(temperature) - nz[:, None, :]
        for j in range(len(cand)):
            conf.append(float(S[j, prev].softmax(-1).max()))
            prev = int(z[j, prev].argmax())
            ids.append(int(cand[j, prev]))
        return Draft(ids, cand, None, conf, z)


class CudaDrafter(RingDrafter):
    """RingDrafter on model.py's CUDA backend (ARCHITECTURE §6 "cuda drafter"; model.Cuda load_ / attach_drafter):
    weights repacked on the device, context K / V in the engine's device drafter rings, taps read in place from the
    tap buffer the target forward writes, the round and its draft selection on the device (one graph per bucket).
    Same drafts as RingDrafter, bit for bit under emulated ops (tests/test_cuda_wiring.py). Sequences whose drafter
    ring isn't one of the engine's (a standalone ring()) and taps that aren't the last forward's run on RingDrafter.

        dr = CudaDrafter(path, model)      # weights on the device (before the pool is sized)
        dr.attach(drings)                  # after model.cuda.attach: drings [slots + 1, R, 5, 2, 8, 128] (last = trash)
    """

    def __init__(self, path, model):
        super().__init__(path, model)
        self.c = model.cuda
        self.c.load_drafter(self)

    def attach(self, drings):
        self.c.attach_drafter(drings)

    def _mine(self, s):
        return self.c.dring_slot(s.dring) is not None

    @torch.no_grad()
    def extend(self, items):
        dev, host = [], []
        for it in items:
            ok = len(it[2]) and self._mine(it[0]) and self.c.tap_rows(it[2]) is not None
            (dev if ok else host).append(it)
        if host:
            super().extend(host)
        if dev:  # (a tree item's kept rows: it[3], offsets into its taps; their positions are the rows' pos meta)
            self.c.drafter_extend([(it[0], it[1], self.c.tap_rows(it[2]), list(it[3]) if len(it) > 3 else len(it[2]))
                                   for it in dev])
            self._grow([(it[0], it[1], len(it[3]) if len(it) > 3 else len(it[2])) for it in dev])

    @torch.no_grad()
    def extend_dev(self, items):
        """spec r6 (Engine.step's early extend): the device part of extend() for items that are all on the device (no
        _grow); -> False (nothing launched) when one isn't."""
        if not items or not all(len(it[2]) and self._mine(it[0]) and self.c.tap_rows(it[2]) is not None for it in items):
            return False
        self.c.drafter_extend([(it[0], it[1], self.c.tap_rows(it[2]), list(it[3]) if len(it) > 3 else len(it[2]))
                               for it in items])
        return True

    def grow(self, items):
        """The bookkeeping half of extend() (after extend_dev)."""
        self._grow([(it[0], it[1], len(it[3]) if len(it) > 3 else len(it[2])) for it in items])

    @torch.no_grad()
    def draft(self, items, k=BLOCK - 1):
        mine = [self._mine(it[0]) for it in items]
        out = [None] * len(items)
        for flag, fn in ((True, self.c.drafter_round), (False, super().draft)):
            ix = [i for i, m in enumerate(mine) if m == flag]
            if ix:
                for i, d in zip(ix, fn([items[i] for i in ix], k)):
                    out[i] = d
        return out
