"""Level 3(a): OpenUncensored's published BF16 writers equal Meta's BF16 writers with the runtime edit folded in,
W'_theirs == bf16((I - s v v^T) W_meta) within 1 bf16 ulp, for o_proj and down_proj of the chosen layers. Only those
tensors are fetched (HTTP Range reads of the safetensors headers and tensor bytes, never whole shards).

Also reported, to pin the placement: the same check with the file's bare direction r (`layers.N.B`, i.e. editing
as if no post-norm gain existed) and a few untouched tensors of the same layers compared byte for byte.

    python oracle/check_edit.py --layers 0 28 51 --edit $MG_EDIT
"""

import argparse
import json
import os
import sys

import torch
from safetensors import safe_open

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import ref  # noqa: E402
from remote import Remote  # noqa: E402

META = ("meta-models/Muse-Glimmer-1.5-30B", "4bc2b4050e6e7ea0d989131dbe55d7eb5b1a72aa")
THEIRS = ("OpenUncensored/Muse-Glimmer-1.5-30B-Uncensored", "c3dfca9ffb812d77a89ea5976565de8da79242dc")
WRITERS = {"attn": "self_attn.o_proj", "mlp": "mlp.down_proj"}


def compare(want, got):
    """want: fp32 target, got: their bf16 tensor."""
    w16 = want.to(torch.bfloat16).float()
    g = got.float()
    ulp = torch.exp2(torch.floor(torch.log2(want.abs().clamp_min(1e-30))) - 7)  # bf16 ulp at the fp32 target
    d = (g - want).abs() / ulp
    return {"exact_vs_rtne_fraction": (w16 == g).float().mean().item(), "max_ulps": d.max().item(),
            "within_1ulp_fraction": (d <= 1).float().mean().item(), "rel_err": ((g - want).norm() / want.norm()).item()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layers", type=int, nargs="+", default=[0, 28, 51])
    ap.add_argument("--edit", default=os.environ.get("MG_EDIT"))
    ap.add_argument("--out", default=os.path.join(ROOT, "data/level3a.json"))
    args = ap.parse_args()
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    edit = ref.load_edit(args.edit)
    with safe_open(args.edit, "pt") as f:
        r = f.get_tensor("direction").float().flatten()
        bare = {L: (f.get_tensor(f"layers.{L}.B").float().flatten(), float(f.get_tensor(f"layers.{L}.s").float().flatten()[0]))
                for L in args.layers}
        gains = {(L, k): f.get_tensor(f"gain.{L}.{k}").float() for L in args.layers for k in WRITERS}
    meta, theirs = Remote(*META), Remote(*THEIRS)
    out = {"repos": {"meta": "@".join(META), "theirs": "@".join(THEIRS)}, "writers": {}, "untouched_identical": {}}
    for L in args.layers:
        p = f"{ref.LM}layers.{L}."
        for kind, w in WRITERS.items():
            name = p + w + ".weight"
            Wm, Wt = meta.tensor(name).float(), theirs.tensor(name)
            v, s = edit[(L, kind)]
            post = p + ("post_attention_layernorm" if kind == "attn" else "post_feedforward_layernorm") + ".weight"
            gain_bf16 = 1 + meta.tensor(post).float()
            row = {
                "s": s,
                "v_unit_norm": v.norm().item(),
                "cos(v, gain*r)": torch.nn.functional.cosine_similarity(v, gains[(L, kind)] * r, dim=0).item(),
                "file_gain_vs_bf16_norm_max_abs": (gains[(L, kind)] - gain_bf16).abs().max().item(),
                "pre_norm_with_V": compare(Wm - s * torch.outer(v, v @ Wm), Wt),
            }
            B, sb = bare[L]
            Bn = B / B.norm()
            row["bare_B_cos_r"] = torch.nn.functional.cosine_similarity(B, r, dim=0).item()
            row["bare_B_instead"] = compare(Wm - sb * torch.outer(Bn, Bn @ Wm), Wt)
            row["refusal_component_left"] = ((v @ Wt.float()).norm() / (v @ Wm).norm()).item()
            out["writers"][f"{L}.{kind}"] = row
            print(f"layer {L} {kind}: {json.dumps(row['pre_norm_with_V'])} bare-B max ulps "
                  f"{row['bare_B_instead']['max_ulps']:.1f}", flush=True)
            del Wm, Wt
        for n in ("input_layernorm.weight", "self_attn.q_proj.weight", "post_attention_layernorm.weight"):
            out["untouched_identical"][p + n] = torch.equal(meta.tensor(p + n), theirs.tensor(p + n))
    out["pass"] = all(w["pre_norm_with_V"]["max_ulps"] <= 1 for w in out["writers"].values()) and all(
        out["untouched_identical"].values())
    with open(args.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({"pass": out["pass"], "untouched_identical": all(out["untouched_identical"].values())}), flush=True)


if __name__ == "__main__":
    main()
