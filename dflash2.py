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
                ck_ = rope(rms((c @ W["self_attn.k_proj"].T).view(-1, NKV, HD), W["self_attn.k_norm"]),
                           torch.arange(c0, c0 + len(c)))
                cv = (c @ W["self_attn.v_proj"].T).view(-1, NKV, HD)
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
