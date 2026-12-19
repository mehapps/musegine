"""Level 1 (ARCHITECTURE.md section 10): ref.py vs transformers' own muse_glimmer modules (pinned commit 35e0f8a) plus
the two Glimmer 1.5 deltas, same dequantized NVFP4 weights, fp32 on CPU.

The 1.5 deltas are patched into transformers' vision tower exactly as the vLLM reference PR (#75696, Apache-2.0)
implements them: position-table sampling with `indexing="ij"` (the 1.0 code swaps h and w), and a contiguous 2x2
average pool of video features after ln_post, before the pixel shuffle.

Text: each HF decoder layer is built on the meta device and given the layer's weights, then run teacher-forced on
ref.py's input to that layer, and free-running on its own previous output (for the logit KL). Gates: per-layer
relative error <= 1e-4 (on the layer's update, out - in) and logit KL <= 1e-4. The ViT is gated alone (features
rel <= 1e-4). The sliding-window mask is checked separately at T = 3000 > 2048 (a sliding and a global layer).

    python oracle/level1.py --model $MG_MODEL --prompts data/prompts.pt
"""

import argparse
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prompts as P  # noqa: E402
import ref  # noqa: E402

from transformers import AutoConfig  # noqa: E402
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask  # noqa: E402
from transformers.models.muse_glimmer import modeling_muse_glimmer as hf  # noqa: E402

GATE_REL, GATE_KL = 1e-4, 1e-4


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


def kl_stats(lp_logits, lq_logits):
    lp, lq = lp_logits.log_softmax(-1), lq_logits.log_softmax(-1)
    return (lp.exp() * (lp - lq)).sum(-1), (lp_logits.argmax(-1) == lq_logits.argmax(-1)).float()


# --- the 1.5 deltas on top of transformers' 1.0 vision tower ---------------------------------------------------------
_interp = hf.get_vision_interpolation_indices_and_weights


def _interp_ij(grid_thw, *a, **k):
    # HF 1.0 passes grid_thw[:, [0, 2, 1]] (the `xy` swap); 1.5 samples row-major, so undo the swap
    return _interp(grid_thw[:, [0, 2, 1]], *a, **k)


hf.get_vision_interpolation_indices_and_weights = _interp_ij


def pool_then_shuffle(vt, factor):
    """vLLM's `_pool_video_features` + pixel shuffle on the pooled grid, as a replacement for vt.pixel_shuffle."""
    orig = vt.pixel_shuffle

    def shuffle(hidden_states, grid_thw, **kwargs):
        dim = hidden_states.shape[-1]
        chunks, grids, off = [], [], 0
        for t, h, w in grid_thw.tolist():
            for _ in range(t):
                n = h * w
                chunks.append(hidden_states[off : off + n].view(h // factor, factor, w // factor, factor, dim)
                              .float().mean(dim=(1, 3)).reshape(-1, dim))
                off += n
            grids.append([t, h // factor, w // factor])
        return orig(torch.cat(chunks), torch.tensor(grids), **kwargs)

    return shuffle


# --- building HF modules from the checkpoint -------------------------------------------------------------------------
def hf_vision(config, ckpt):
    vc = config.vision_config
    vc._attn_implementation = "eager"
    with torch.device("meta"):
        vt = hf.MuseGlimmerVisionModel(vc)
        adapter = hf.MuseGlimmerVisionAdapter(config)
        proj = torch.nn.Linear(config.projector_hidden_size, config.text_config.hidden_size, bias=False)
    # linear() dequantizes NVFP4 / MXFP8 and returns plain tensors (norms, tables) as fp32
    sd = {n: ckpt.linear(ref.VT + n[:-7]) if n.endswith(".weight") else ckpt.f32(ref.VT + n) for n in vt.state_dict()}
    vt.load_state_dict(sd, strict=True, assign=True)
    inv = vt.rotary_emb.compute_axial_rope_parameters(vc)[0]  # non-persistent buffers stay on meta otherwise
    vt.rotary_emb.inv_freq, vt.rotary_emb.original_inv_freq = inv, inv.clone()
    adapter.load_state_dict({"fc1.weight": ckpt.linear("model.vision_adapter.fc1"),
                             "fc2.weight": ckpt.linear("model.vision_adapter.fc2")}, strict=True, assign=True)
    proj.load_state_dict({"weight": ckpt.linear("model.vision_projection")}, strict=True, assign=True)
    norm = hf.MuseGlimmerRMSNorm(eps=config.text_config.rms_norm_eps, with_scale=False)
    return vt.eval(), adapter.eval(), proj.eval(), norm


def hf_features(mods, media):
    vt, adapter, proj, norm = mods
    out = []
    for px, g, video in media:
        vt.pixel_shuffle = pool_then_shuffle(vt, ref.VIDEO_POOL) if video else type(vt).pixel_shuffle.__get__(vt)
        h = vt(pixel_values=px, grid_thw=torch.tensor([g])).last_hidden_state
        out.append(norm(proj(adapter(h))))
    return torch.cat(out)


def hf_layer(tc, layer, W):
    with torch.device("meta"):
        m = hf.MuseGlimmerTextDecoderLayer(tc, layer)
    sd = {f"self_attn.{n}.weight": W[n] for n in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj")}
    sd.update({f"mlp.{n}.weight": W["mlp." + n] for n in ("gate_proj", "up_proj", "down_proj")})
    sd.update({f"{n}.weight": W[n] for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                                              "post_feedforward_layernorm")})
    m.load_state_dict(sd, strict=True, assign=True)
    return m.eval()


def masks(tc, T):
    x = torch.zeros(1, T, 1)
    kw = dict(config=tc, inputs_embeds=x, attention_mask=None, cache=None, position_ids=torch.arange(T)[None],
              allow_is_causal_skip=False)
    return {"full_attention": create_causal_mask(**kw), "sliding_attention": create_sliding_window_causal_mask(**kw)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=P.MODEL)
    ap.add_argument("--prompts", default=os.path.join(ROOT, "data/prompts.pt"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data/level1.json"))
    ap.add_argument("--layers", type=int, default=ref.LAYERS)
    ap.add_argument("--only", nargs="*", help="run just these prompts")
    ap.add_argument("--hf-vision-in-chain", action="store_true",
                    help="start the free-running HF text chain from HF's own media features (the ViT is gated alone; "
                         "its fp32 noise, ~6e-5 rel vs fp64, then shows up in the logit KL of media prompts)")
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    t0 = time.time()

    ckpt = ref.Checkpoint.from_dir(args.model)
    config = AutoConfig.from_pretrained(args.model)
    tc = config.text_config
    tc._attn_implementation = "eager"
    prompts = [p for p in torch.load(args.prompts, weights_only=False) if p["name"] in (args.only or P.LEVEL1)]
    report = {"hf_vision_in_chain": args.hf_vision_in_chain, "notes": {}, "vision": {}, "layers": [], "prompts": {p["name"]: len(p["ids"]) for p in prompts}}
    notes = report["notes"]

    # vision alone
    vmods = hf_vision(config, ckpt)
    feats_ref, feats_hf = [], []
    with torch.no_grad():
        for p in prompts:
            if not p["media"]:
                feats_ref.append(None)
                feats_hf.append(None)
                continue
            fr = ref.media_features(ckpt, p)
            fh = hf_features(vmods, p["media"])
            report["vision"][p["name"]] = {"tokens": len(fr), "rel": rel(fr, fh), "max_abs": (fr - fh).abs().max().item()}
            print(f"vision {p['name']}: {len(fr)} tokens rel {report['vision'][p['name']]['rel']:.2e} "
                  f"{time.time() - t0:.0f}s", flush=True)
            feats_ref.append(fr)
            feats_hf.append(fh)
    del vmods

    # embeddings and rotary tables
    rotary = hf.MuseGlimmerTextRotaryEmbedding(tc)
    emb_norm = hf.MuseGlimmerRMSNorm(eps=tc.rms_norm_eps, with_scale=False)
    xs_ref, xs_hf, pes, mks = [], [], [], []
    for p, fr, fh in zip(prompts, feats_ref, feats_hf):
        ids = p["ids"]
        T = len(ids)
        xs_ref.append(ref.embed(ckpt, ids, fr))
        mm = (ids == ref.IMAGE_PAD) | (ids == ref.VIDEO_PAD)
        x = emb_norm(ckpt.linear(ref.LM + "embed_tokens", rows=torch.where(mm, 0, ids)))
        f = fh if args.hf_vision_in_chain else fr
        if f is not None:
            x = x.masked_scatter(mm[:, None], f)
        xs_hf.append(x)
        cos, sin = rotary(torch.zeros(1), torch.arange(T)[None])
        rc, rs = ref.text_rope(T)
        notes[f"rope_maxdiff_{p['name']}"] = max((cos[0] - rc).abs().max().item(), (sin[0] - rs).abs().max().item())
        pes.append((cos, sin))
        mks.append(masks(tc, T))
    notes["embed_rel"] = rel(torch.cat(xs_hf), torch.cat(xs_ref))

    worst = 0.0
    with torch.no_grad():
        for i in range(args.layers):
            W = ref.load_layer(ckpt, i)
            m = hf_layer(tc, i, W)
            kind = tc.layer_types[i]
            pe = (lambda j: pes[j]) if tc.layer_rope_theta[i] else (lambda j: None)
            num, den, row = 0.0, 0.0, {"layer": i, "per_prompt": {}}
            for j, p in enumerate(prompts):
                x_in = xs_ref[j]
                out_hf = m(x_in[None], position_embeddings=pe(j), attention_mask=mks[j][kind])[0]
                out_ref = ref.run_layer(W, i, x_in.clone(), ref.Opts())
                d = ((out_hf - x_in) - (out_ref - x_in)).norm().item()
                u = (out_ref - x_in).norm().item()
                row["per_prompt"][p["name"]] = d / u
                num, den = num + d * d, den + u * u
                xs_ref[j] = out_ref
                xs_hf[j] = m(xs_hf[j][None], position_embeddings=pe(j), attention_mask=mks[j][kind])[0]
            row["update_rel"] = (num / den) ** 0.5
            row["chain_rel"] = rel(torch.cat(xs_hf), torch.cat(xs_ref))
            worst = max(worst, row["update_rel"])
            report["layers"].append(row)
            print(f"layer {i:2d} {kind[:7]} update rel {row['update_rel']:.2e} chain rel {row['chain_rel']:.2e} "
                  f"{time.time() - t0:.0f}s", flush=True)
            del W, m

        # logits: HF final norm (plain gain) + HF softcap formula vs ref
        fnorm = hf.MuseGlimmerRMSNorm(ref.HIDDEN, eps=tc.rms_norm_eps)
        fnorm.weight.data = ckpt.f32(ref.LM + "norm.weight")
        head = ref.LMHead(ckpt)
        kls, top1, report["logits"] = [], [], {}
        for p, xr, xh in zip(prompts, xs_ref, xs_hf):
            lr = head(ref.final_hidden(ckpt, xr))
            hh = fnorm(xh)  # HF's lm_head is a plain matmul with the same weights
            lh = torch.empty_like(lr)
            for s in range(0, ref.VOCAB, 32768):
                lh[:, s : s + 32768] = hh @ head.w[s : s + 32768].float().T * head.s
            c = tc.final_logit_softcapping
            lh = torch.tanh(lh * tc.output_multiplier / c) * c
            kl, t1 = kl_stats(lr, lh)
            report["logits"][p["name"]] = {"mean_kl": kl.mean().item(), "max_kl": kl.max().item(), "top1": t1.mean().item()}
            kls.append(kl)
            top1.append(t1)
        kl = torch.cat(kls)
        report["logit_kl_mean"], report["logit_kl_max"] = kl.mean().item(), kl.max().item()
        report["top1"] = torch.cat(top1).mean().item()

        # sliding-window mask beyond 2048 (T = 3000): one sliding and one global layer, random-ish input
        T = 3000
        g = torch.Generator().manual_seed(0)
        x = torch.randn(T, ref.HIDDEN, generator=g)
        mk = masks(tc, T)
        cos, sin = rotary(torch.zeros(1), torch.arange(T)[None])
        report["window_check"] = {}
        for i in (0, 3):
            W = ref.load_layer(ckpt, i)
            m = hf_layer(tc, i, W)
            out_hf = m(x[None], position_embeddings=(cos, sin) if tc.layer_rope_theta[i] else None,
                       attention_mask=mk[tc.layer_types[i]])[0]
            out_ref = ref.run_layer(W, i, x.clone(), ref.Opts())
            report["window_check"][f"layer{i}"] = rel(out_hf - x, out_ref - x)
            del W, m

    report["gates"] = {
        "layer_update_rel_max": worst,
        "vision_rel_max": max([v["rel"] for v in report["vision"].values()] or [0.0]),
        "window_rel_max": max(report["window_check"].values()),
        "logit_kl_max": report["logit_kl_max"],
    }
    report["pass"] = (worst <= GATE_REL and report["gates"]["vision_rel_max"] <= GATE_REL
                      and report["gates"]["window_rel_max"] <= GATE_REL and report["logit_kl_max"] <= GATE_KL)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: report[k] for k in ("gates", "pass", "top1", "logit_kl_mean")}, indent=1), flush=True)


if __name__ == "__main__":
    main()
