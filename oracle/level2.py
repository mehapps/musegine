"""Level 2 (ARCHITECTURE.md section 10) and level 3(b)/(c): stream Meta's BF16 checkpoint through ref.py next to the
NVFP4 package, write the BF16 oracle file (top-256 logits per position) and the drift report that settles the three
level-2 choices.

The BF16 model never sits on disk whole. Its tensors are fetched with HTTP Range reads (oracle/remote.py), one layer
at a time (~1 GB, the next layer prefetched while the current one runs), and deleted after use: at most ~2.6 GB of
BF16 weights are on disk at any time. The same goes for OpenUncensored's edited o_proj / down_proj (level 3b).

Chains (all fp32 math in ref.py):
    bf16         BF16 weights, unquantized                                  -> the oracle
    nv           NVFP4 package run as trained: W4A4 MLP with dynamic per-token scales, NVFP4 global KV
    nv_kvbf16    as nv but BF16 global KV                                   (choice: global KV format)
    nv_static    as nv but the package's static input_scale                 (choice: MLP activation scale)
    nv_vit8      as nv but the ViT's MXFP8 linears run W8A8                 (choice: ViT; media prompts only)
    nv_bf16vit   as nv but fed Meta's BF16 vision tower (media prompts only)
    bf16_edit    bf16 + runtime edit (y - s v v^T y before the post-norm)   (3b, 3c)
    bf16_theirs  bf16 with OpenUncensored's published W' for o/down_proj    (3b)
    nv_edit      nv + runtime edit                                          (3c on the NVFP4 path)

KL / top-1 are scored at text positions by default: a position whose next token lies inside a media span
(<|image_start|> ... <|image_end|>, <|vid_start|> ... <|vid_end|>, incl. stamps and separators) is never sampled, so it
is excluded; the all-positions numbers are kept next to them under "all_positions".

Progress survives a restart (state saved after every layer).

    python oracle/level2.py --nvfp4 $MG_MODEL --edit $MG_EDIT
"""

import argparse
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from safetensors.torch import save_file

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import prompts as P  # noqa: E402
import ref  # noqa: E402
from check_edit import META, THEIRS  # noqa: E402
from remote import Remote  # noqa: E402

SHORT = [n for n in P.LEVEL2 if n != "long16k"]
MEDIA = ["image", "video"]
CHAINS = {  # name: (weights, opts kwargs, prompt subset)
    "bf16": ("bf16", {}, P.LEVEL2),
    "nv": ("nv", ref.TRAINED, P.LEVEL2),
    "nv_kvbf16": ("nv", dict(act="dynamic", kv="bf16"), P.LEVEL2),
    "nv_static": ("nv", dict(act="static", kv="nvfp4"), SHORT),
    "nv_vit8": ("nv", dict(ref.TRAINED, vit_act="mxfp8"), MEDIA),
    "nv_bf16vit": ("nv", ref.TRAINED, MEDIA),  # media features from the BF16 checkpoint's vision tower
    "bf16_edit": ("bf16", {"edit": True}, SHORT),
    "bf16_theirs": ("theirs", {}, SHORT),
    "nv_edit": ("nv", dict(ref.TRAINED, edit=True), SHORT),
}
PAIRS = [  # (report name, reference chain, compared chain)
    ("nvfp4_as_trained_vs_bf16", "bf16", "nv"),
    ("nvfp4_bf16kv_vs_bf16", "bf16", "nv_kvbf16"),
    ("nvfp4_static_act_vs_bf16", "bf16", "nv_static"),
    ("nvfp4_vit_w8a8_vs_bf16", "bf16", "nv_vit8"),
    ("nvfp4_text_bf16_vit_vs_bf16", "bf16", "nv_bf16vit"),
    ("edit_runtime_vs_published_bf16", "bf16_theirs", "bf16_edit"),
    ("edit_effect_bf16", "bf16", "bf16_edit"),
    ("edit_effect_nvfp4", "nv", "nv_edit"),
]


def fetch(remote, names, path):
    """Range-download `names` into one local safetensors file (atomic)."""
    if not os.path.exists(path):
        save_file({n: remote.tensor(n).contiguous() for n in names}, path + ".tmp")
        os.replace(path + ".tmp", path)
    return path


def layer_names(remote, L):
    p = f"{ref.LM}layers.{L}."
    return sorted(n for n in remote.weight_map if n.startswith(p))


def opts_for(chain, edit):
    kw = dict(CHAINS[chain][1])
    if kw.pop("edit", False):
        kw["edit"] = edit
    return ref.Opts(**kw)


def text_positions(ids):
    """Bool [T]: positions whose next token is outside every media span (the last position is kept)."""
    t = P.tok()
    opens = {t.token_to_id("<|image_start|>"), t.token_to_id("<|vid_start|>")}
    closes = {t.token_to_id("<|image_end|>"), t.token_to_id("<|vid_end|>")}
    inside, depth = torch.zeros(len(ids), dtype=torch.bool), 0
    for i, x in enumerate(ids.tolist()):
        depth += x in opens
        inside[i] = depth > 0
        depth -= x in closes
    return torch.cat([~inside[1:], torch.tensor([True])])


def rel(a, b):
    return ((a - b).norm() / b.norm()).item()


class Probe:
    """Level 3(c): |r^T z| / |z| of every post-norm output z, worst per (layer, kind); also against u, the direction the
    edit actually removes after the checkpoint's own post-norm gain (u ∝ v / (1 + w_ckpt))."""

    def __init__(self, r):
        self.r, self.u, self.worst = r, {}, {}

    def __call__(self, layer, kind, z):
        n = z.norm(dim=-1).clamp_min(1e-30)
        k = f"{layer}.{kind}"
        vals = [((z @ self.r).abs() / n).max().item()]
        if k in self.u:
            vals.append(((z @ self.u[k]).abs() / n).max().item())
        old = self.worst.get(k, [0.0] * len(vals))
        self.worst[k] = [max(a, b) for a, b in zip(old, vals)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--nvfp4", default=P.MODEL)
    ap.add_argument("--edit", default=os.environ.get("MG_EDIT"))
    ap.add_argument("--prompts", default=os.path.join(ROOT, "data/prompts.pt"))
    ap.add_argument("--scratch", default=os.environ.get("MG_SCRATCH", "/models/Muse-Glimmer-1.5-30B-bf16-stream"))
    ap.add_argument("--oracle", default=os.path.join(ROOT, "data/oracle_bf16.pt"))
    ap.add_argument("--report", default=os.path.join(ROOT, "data/level2.json"))
    ap.add_argument("--only", nargs="*", help="run just these prompts (oracle files are then not rewritten)")
    args = ap.parse_args()
    if args.only:
        for c in list(CHAINS):
            w, o, names = CHAINS[c]
            names = [n for n in names if n in args.only]
            if names:
                CHAINS[c] = (w, o, names)
            else:
                del CHAINS[c]
        PAIRS[:] = [x for x in PAIRS if x[1] in CHAINS and x[2] in CHAINS]
    torch.set_num_threads(int(os.environ.get("THREADS", "4")))
    S = args.scratch
    os.makedirs(S, exist_ok=True)
    state_path = os.path.join(S, "state.pt")
    t0 = time.time()

    meta, theirs = Remote(*META), Remote(*THEIRS)
    nv = ref.Checkpoint.from_dir(args.nvfp4)
    prompts = {p["name"]: p for p in torch.load(args.prompts, weights_only=False)
               if any(p["name"] in CHAINS[c][2] for c in CHAINS)}
    edit = ref.load_edit(args.edit)
    from safetensors import safe_open

    with safe_open(args.edit, "pt") as f:
        r = f.get_tensor("direction").float().flatten()
    probes = {c: Probe(r) for c in ("bf16", "bf16_edit", "nv", "nv_edit")}
    pool = ThreadPoolExecutor(1)

    if os.path.exists(state_path):
        st = torch.load(state_path, weights_only=False)
        print(f"resuming at layer {st['layer']}", flush=True)
        for c, p in st["probes"].items():
            probes[c].worst = p
    else:
        st = {"layer": 0, "x": None, "report": {"layers": [], "vision": {}}}
    report = st["report"]

    if st["x"] is None:  # vision + embeddings
        vnames = [n for n in meta.weight_map if n.startswith(("model.vision_tower.", "model.vision_adapter.",
                                                               "model.vision_projection."))]
        vck = ref.Checkpoint([fetch(meta, vnames, os.path.join(S, "vision.safetensors"))])
        vt_bytes = lambda ck: sum(ck.raw(n).numel() * ck.raw(n).element_size() for n in ck.loc  # noqa: E731
                                  if n.startswith("model.vision_tower."))
        report["vision_tower_bytes"] = {"bf16": vt_bytes(vck), "nvfp4_package": vt_bytes(nv)}
        feats = {}
        for name in set().union(*(CHAINS[c][2] for c in CHAINS)):
            p = prompts[name]
            if not p["media"]:
                continue
            ref_f = ref.media_features(vck, p)
            feats[("bf16", name)] = ref_f
            for c in ("nv", "nv_vit8"):
                if c in CHAINS and name in CHAINS[c][2]:
                    feats[(c, name)] = ref.media_features(nv, p, opts_for(c, edit))
                    report["vision"][f"{c}.{name}"] = rel(feats[(c, name)], ref_f)
            print(f"vision {name}: nv rel {report['vision'].get('nv.' + name, 0):.3e} vit8 rel "
                  f"{report['vision'].get('nv_vit8.' + name, 0):.3e} {time.time() - t0:.0f}s", flush=True)
        del vck
        os.remove(os.path.join(S, "vision.safetensors"))
        emb = meta.tensor(ref.LM + "embed_tokens.weight")  # 2.7 GB bf16, gathered then dropped
        st["x"] = {}
        for c, (w, _, names) in CHAINS.items():
            st["x"][c] = {}
            for name in names:
                p = prompts[name]
                fk = (c, name) if (c, name) in feats else (("bf16" if w != "nv" or c == "nv_bf16vit" else "nv"), name)
                f = feats.get(fk)
                if w == "nv":
                    st["x"][c][name] = ref.embed(nv, p["ids"], f)
                else:
                    ids = p["ids"]
                    mm = (ids == ref.IMAGE_PAD) | (ids == ref.VIDEO_PAD)
                    x = ref.rms(emb[torch.where(mm, 0, ids)].float(), ref.EPS)
                    if f is not None:
                        x[mm] = f
                    st["x"][c][name] = x
        del emb
        if "nv" in st["x"] and "bf16" in st["x"]:
            report["embed_rel_nv_vs_bf16"] = rel(torch.cat(list(st["x"]["nv"].values())),
                                                 torch.cat(list(st["x"]["bf16"].values())))
        print(f"embedded {time.time() - t0:.0f}s", flush=True)

    def files_for(L):
        a = fetch(meta, layer_names(meta, L), os.path.join(S, f"layer{L}.safetensors"))
        p = f"{ref.LM}layers.{L}."
        b = fetch(theirs, [p + "self_attn.o_proj.weight", p + "mlp.down_proj.weight"],
                  os.path.join(S, f"theirs{L}.safetensors"))
        return a, b

    nxt = pool.submit(files_for, st["layer"]) if st["layer"] < ref.LAYERS else None
    cs = ref.text_rope(max(len(p["ids"]) for p in prompts.values()))
    while st["layer"] < ref.LAYERS:
        L = st["layer"]
        fa, fb = nxt.result()
        nxt = pool.submit(files_for, L + 1) if L + 1 < ref.LAYERS else None
        bck, tck = ref.Checkpoint([fa]), ref.Checkpoint([fb])
        W = {"bf16": ref.load_layer(bck, L), "nv": ref.load_layer(nv, L)}
        W["theirs"] = dict(W["bf16"], o_proj=tck.f32(f"{ref.LM}layers.{L}.self_attn.o_proj.weight"),
                           **{"mlp.down_proj": tck.f32(f"{ref.LM}layers.{L}.mlp.down_proj.weight")})
        for c in ("nv", "nv_edit"):  # u ∝ v / (1 + w) for the NVFP4 package's own post-norm gains
            for kind, norm in (("attn", "post_attention_layernorm"), ("mlp", "post_feedforward_layernorm")):
                u = edit[(L, kind)][0] / (1 + W["nv"][norm])
                probes[c].u[f"{L}.{kind}"] = u / u.norm()
        for c in ("bf16", "bf16_edit"):
            for kind, norm in (("attn", "post_attention_layernorm"), ("mlp", "post_feedforward_layernorm")):
                u = edit[(L, kind)][0] / (1 + W["bf16"][norm])
                probes[c].u[f"{L}.{kind}"] = u / u.norm()
        row = {"layer": L, "weight_rel_nv_vs_bf16": {n: rel(W["nv"][n], W["bf16"][n]) for n in
                                                     ("q_proj", "o_proj", "mlp.gate_proj", "mlp.down_proj")}}
        for c, (w, _, names) in CHAINS.items():
            o = opts_for(c, edit)
            for name in names:
                ref.run_layer(W[w], L, st["x"][c][name], o, cs, probes.get(c))
        for pname, a, b in PAIRS:
            common = [n for n in CHAINS[b][2] if n in CHAINS[a][2]]
            row[f"residual_rel.{pname}"] = rel(torch.cat([st["x"][b][n] for n in common]),
                                               torch.cat([st["x"][a][n] for n in common]))
        report["layers"].append(row)
        print(f"layer {L:2d} nv-vs-bf16 residual rel {row.get('residual_rel.nvfp4_as_trained_vs_bf16', 0):.3e} "
              f"edit-vs-theirs {row.get('residual_rel.edit_runtime_vs_published_bf16', 0):.2e} {time.time() - t0:.0f}s",
              flush=True)
        del W, bck, tck
        nv._maps.clear()  # unmap the NVFP4 shards so their pages leave this process's RSS
        os.remove(fa)
        os.remove(fb)
        st["layer"] = L + 1
        st["probes"] = {c: p.worst for c, p in probes.items()}
        torch.save(st, state_path + ".tmp")
        os.replace(state_path + ".tmp", state_path)

    final(meta, nv, prompts, st, report, None if args.only else args.oracle)
    report["probe_3c"] = {c: summarize_probe(p.worst) for c, p in probes.items()}
    with open(args.report, "w") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: v for k, v in report.items() if k not in ("layers",)}, indent=1), flush=True)
    shutil.rmtree(S, ignore_errors=True)


def summarize_probe(worst):
    r = max(v[0] for v in worst.values())
    out = {"max_abs_rTz_over_z": r, "per_writer_r": {k: v[0] for k, v in worst.items()}}
    if all(len(v) > 1 for v in worst.values()):
        out["max_abs_uTz_over_z"] = max(v[1] for v in worst.values())
    return out


def drift_stats(per):
    """per: {prompt: (kl [n], top1 [n])} -> summary (all prompts, the short ones, and per prompt)."""
    kl = torch.cat([v[0] for v in per.values()])
    t1 = torch.cat([v[1] for v in per.values()])
    short = [v for k, v in per.items() if k in SHORT]
    return {
        "mean_kl": kl.mean().item(), "median_kl": kl.median().item(), "max_kl": kl.max().item(),
        "top1": t1.mean().item(), "tokens": len(kl),
        "short_mean_kl": torch.cat([v[0] for v in short]).mean().item() if short else None,
        "short_top1": torch.cat([v[1] for v in short]).mean().item() if short else None,
        "per_prompt": {k: {"tokens": len(v[0]), "mean_kl": v[0].mean().item(), "max_kl": v[0].max().item(),
                           "top1": v[1].mean().item()} for k, v in per.items()},
    }


def final(meta, nv, prompts, st, report, oracle_path):
    """Final norm + lm_head for every chain; the BF16 oracle files and KL / top-1 per pair."""
    heads = {}
    bf_norm = meta.tensor(ref.LM + "norm.weight").float()
    w = meta.tensor("lm_head.weight")
    heads["bf16"] = (w, 1.0)
    heads["nv"] = ref.LMHead(nv)
    report["lm_head_rel_nv_vs_bf16"] = rel(heads["nv"].w[:20000].float() * heads["nv"].s, w[:20000].float())

    def logits(c, x):
        if CHAINS[c][0] == "nv":
            return heads["nv"](ref.final_hidden(nv, x))
        h = ref.rms(x, ref.EPS) * bf_norm
        out = torch.empty(len(h), ref.VOCAB)
        for i in range(0, ref.VOCAB, 32768):
            out[:, i : i + 32768] = h @ w[i : i + 32768].float().T
        return ref.SOFTCAP * torch.tanh(out * (ref.OUT_MULT / ref.SOFTCAP))

    acc = {n: {} for n, _, _ in PAIRS}
    oracles = {"bf16": [], "bf16_edit": []}
    for name, p in prompts.items():
        tops = {c: ([], [], []) for c in oracles if name in CHAINS[c][2]}
        per = {n: ([], []) for n, a, b in PAIRS if name in CHAINS[a][2] and name in CHAINS[b][2]}
        for j in range(0, len(p["ids"]), 256):
            lg = {c: logits(c, st["x"][c][name][j : j + 256]) for c in CHAINS if name in CHAINS[c][2]}
            for c in (tops if oracle_path else ()):
                v, idx = lg[c].topk(256, -1)
                tops[c][0].append(v)
                tops[c][1].append(idx.int())
                tops[c][2].append(lg[c].logsumexp(-1))
            for n, a, b in PAIRS:
                if n in per:
                    la, lb = lg[a].log_softmax(-1), lg[b].log_softmax(-1)
                    per[n][0].append((la.exp() * (la - lb)).sum(-1))
                    per[n][1].append((lg[a].argmax(-1) == lg[b].argmax(-1)).float())
        for c in tops:
            if not oracle_path:
                continue
            oracles[c].append({"name": name, "ids": p["ids"], "text_positions": text_positions(p["ids"]),
                               "top_logits": torch.cat(tops[c][0]),
                               "top_ids": torch.cat(tops[c][1]), "logsumexp": torch.cat(tops[c][2])})
        keep = text_positions(p["ids"])
        for n in per:
            acc[n][name] = (torch.cat(per[n][0]), torch.cat(per[n][1]), keep)
        print(f"logits {name} done", flush=True)
    report["drift"] = {}
    for n, per in acc.items():
        report["drift"][n] = dict(drift_stats({k: (v[0][v[2]], v[1][v[2]]) for k, v in per.items()}),
                                  all_positions=drift_stats({k: v[:2] for k, v in per.items()}))
    if not oracle_path:
        return
    for c, rows in oracles.items():
        path = oracle_path if c == "bf16" else oracle_path.replace(".pt", "_edit.pt")
        torch.save({"model": "@".join(META) + (" + runtime edit" if c != "bf16" else ""),
                    "dtype": "bf16 weights, fp32 ref.py math", "topk": 256, "prompts": rows}, path)


if __name__ == "__main__":
    main()
