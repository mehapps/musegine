"""Offline DFlash-2 acceptance on the CPU with ref.py as the target (ARCHITECTURE §8 / §13 phase 2).

    python spec_eval.py gen [--steps 56]   speculative generation, ref.py target (NVFP4 as trained + the edit), batched
                                           over the prompts x {greedy, T=1}: every round verifies the anchor + 15
                                           drafts; saves ids, the drafter context rows and per-round kept counts
    python spec_eval.py tau                acceptance tables from that run (+ teacher-forced greedy replay at every
                                           anchor: widths 4/8/16, the gate + copy policy, the PR's unary vs the
                                           target's softcapped logits, the gate's bin rates)
    python spec_eval.py check [names]      teacher-forced ref.forward over greedy outputs: == the argmax chain?
    python spec_eval.py ring [names]       phase 3: the engine's drafter (dflash2.RingDrafter, kref #11 arithmetic)
                                           teacher-forced on the recorded greedy runs, vs the fp32 drafter's replay
    python spec_eval.py lattice            the selector lattice (cand, S) at every anchor of every run (greedy and T=1),
                                           teacher-forced -> lattice.pt (one drafter pass per chunk of anchors)
    python spec_eval.py trees              tree speculation (ARCHITECTURE §8 "tree spec") from lattice.pt: tokens per
                                           round of linear vs best-first trees of 16 / 32 rows (+ prompt-lookup chains)
                                           and the expected B=1 tok/s from data/verify_cost.json and window spec #3
    python spec_eval.py gtrees             host + tools spec: the constrained recordings (tool calls, json) under their
                                           grammar: linear vs jump-forward vs trees with / without grammar states
    python spec_eval.py adapt              spec r5: fits spec.CAL_W (calibrated node values), then tokens per round and
                                           B=1 tok/s of tree 15 / 31 / calibrated / per-round 15-31 cut (leave-one-
                                           prompt-out), full-accept rates, skip and copy-vs-tree checks
    python spec_eval.py live [r8]          spec r7 / r8: live-round replay of the greedy recordings (Spec.prep / take
                                           round by round, the next anchor at p + 1 + kept: only visited anchors count)
                                           -> tokens per round and B=1 tok/s per category for tree 15 / 31 / 63 and the
                                           per-round cut, under data/verify_cost.json and (r8) spec r8's modeled costs

Target is ref.py's layer math with a KV cache (run_layer_cached mirrors ref.run_layer; tests check it equals
ref.forward), so verify rows and their taps come out of the same fp32 reference. Files go to $MG_SPEC_DIR
(default /tmp/mg_spec; recordings are large and never committed).
"""
import math
import os
import sys
import time

import torch
import torch.nn.functional as F

import dflash2
import ref
import spec
from dflash2 import dq

OUT = os.environ.get("MG_SPEC_DIR", "/tmp/mg_spec")
EOS = (200001, 200008)  # <|end_of_text|>, <|eot|> (<|eom|> 200007 ends a message, not the turn)


def load_layer(ck, layer):
    """ref.load_layer with dflash2.dq (bit-identical, faster)."""
    p = f"{ref.LM}layers.{layer}."
    W = {n: dq(ck, p + "self_attn." + n) for n in ("q_proj", "k_proj", "v_proj", "gate_proj", "o_proj")}
    W.update({"mlp." + n: dq(ck, p + "mlp." + n) for n in ("gate_proj", "up_proj", "down_proj")})
    for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
        W[n] = ck.f32(p + n + ".weight")
    for n in ("gate_proj", "up_proj", "down_proj"):
        W["in_scale." + n] = ck.opt(p + f"mlp.{n}.input_scale")
    return W


_CS = {}


def rope_cs(n):
    if n not in _CS:
        _CS.clear()
        _CS[n] = ref.text_rope(n)
    return _CS[n]


def attend(q, K, V, pos, window):
    """q [n, 32, d] at positions pos [n] over keys K/V [Tk, 2, d] at positions 0..Tk-1: causal (+ window)."""
    t = torch.arange(len(K))
    vis = t[None] <= pos[:, None]
    if window:
        vis &= pos[:, None] - t[None] < window
    g = q.shape[1] // K.shape[1]
    out = torch.empty_like(q)
    for h in range(K.shape[1]):
        sc = (q[:, h * g:(h + 1) * g].transpose(0, 1) @ K[:, h].T) * q.shape[-1] ** -0.5
        sc = sc.masked_fill(~vis, float("-inf")).softmax(-1)
        out[:, h * g:(h + 1) * g] = (sc @ V[:, h]).transpose(0, 1)
    return out


def run_layer_cached(W, layer, xs, jobs, opts, mlp_chunk=1024):
    """ref.run_layer over several sequences' new rows at once: xs [sum n, H] (updated in place), jobs [(kv, pos)]:
    kv a per-layer list of (K, V) holding positions 0..pos[0]-1 (extended here), pos the new rows' positions."""
    T = len(xs)
    h = ref.rms(xs, ref.EPS) * (1 + W["input_layernorm"])
    q = (h @ W["q_proj"].T).view(T, ref.HEADS, ref.HEAD_DIM)
    k = (h @ W["k_proj"].T).view(T, ref.KV_HEADS, ref.HEAD_DIM)
    v = (h @ W["v_proj"].T).view(T, ref.KV_HEADS, ref.HEAD_DIM)
    gate = h @ W["gate_proj"].T
    q = ref.rms(q, ref.EPS) * ref.QK_SCALE
    k = ref.rms(k, ref.EPS)
    a = torch.empty_like(q)
    s = 0
    for kv, pos in jobs:
        r = slice(s, s + len(pos))
        s += len(pos)
        qj, kj, vj = q[r], k[r], v[r]
        if ref.is_global(layer):
            if opts.kv == "nvfp4":
                kj, vj = ref.nvfp4_fake(kj, 1.0), ref.nvfp4_fake(vj, 1.0)
            win = None
        else:
            cos, sin = rope_cs(4096 * (int(pos[-1]) // 4096 + 1))
            qj, kj = ref.rope(qj, cos[pos], sin[pos]), ref.rope(kj, cos[pos], sin[pos])
            win = ref.WINDOW
        K, V = kv[layer] if kv[layer] is not None else (kj[:0], vj[:0])
        assert len(K) == int(pos[0]), (len(K), int(pos[0]))
        K, V = torch.cat((K, kj)), torch.cat((V, vj))
        kv[layer] = (K, V)
        a[r] = attend(qj, K, V, pos, win)
    y = (a.reshape(T, -1) * torch.sigmoid(gate)) @ W["o_proj"].T
    del q, k, v, gate, a, h
    xs += ref.rms(ref.apply_edit(y, layer, "attn", opts), ref.POST_EPS) * (1 + W["post_attention_layernorm"])
    for s in range(0, T, mlp_chunk):
        x = xs[s:s + mlp_chunk]
        h = ref.rms(x, ref.EPS) * (1 + W["pre_feedforward_layernorm"])
        hg = ref.act_quant(h, opts.act, W["in_scale.gate_proj"])
        hu = hg if opts.act != "static" else ref.act_quant(h, opts.act, W["in_scale.up_proj"])
        m = F.silu(hg @ W["mlp.gate_proj"].T) * (hu @ W["mlp.up_proj"].T)
        y = ref.act_quant(m, opts.act, W["in_scale.down_proj"]) @ W["mlp.down_proj"].T
        x += ref.rms(ref.apply_edit(y, layer, "mlp", opts), ref.POST_EPS) * (1 + W["post_feedforward_layernorm"])
    return xs


class Target:
    """ref.py's text model with per-request KV caches; run() also returns the drafter taps (dflash2 TAP SPEC)."""

    def __init__(self, ck, opts, layers=ref.LAYERS, taps=dflash2.TAPS):
        self.ck, self.opts, self.layers, self.taps = ck, opts, layers, taps
        self.head = ref.LMHead(ck)

    def new(self):
        return [None] * self.layers

    @torch.no_grad()
    def run(self, jobs, rows=None):
        """jobs [(kv, ids)]: new ids appended after each kv's cached positions. -> per job (logits [m, V] of its
        last `rows` rows (all if None), taps [n, 5 x H])."""
        pos = []
        for kv, ids in jobs:
            p0 = 0 if kv[0] is None else len(kv[0][0])
            pos.append(torch.arange(p0, p0 + len(ids)))
        x = torch.cat([ref.embed(self.ck, torch.as_tensor(ids)) for _, ids in jobs])
        snap = {}
        for i in range(self.layers):
            run_layer_cached(load_layer(self.ck, i), i, x, [(kv, p) for (kv, _), p in zip(jobs, pos)], self.opts)
            self.ck._maps.clear()  # unmap the shards: touched pages otherwise stay in our RSS
            if i in self.taps:
                snap[i] = x.clone()
        taps = [snap[i] for i in self.taps]
        h = ref.final_hidden(self.ck, x)
        out, s = [], 0
        for (kv, ids), p in zip(jobs, pos):
            n = len(ids)
            m = n if rows is None else min(rows, n)
            out.append((self.head(h[s + n - m:s + n]), torch.cat([t[s:s + n] for t in taps], -1)))
            s += n
        return out

    @staticmethod
    def truncate(kv, n):
        for i, e in enumerate(kv):
            if e is not None:
                kv[i] = (e[0][:n], e[1][:n])


# ------------------------------------------------------------------------------------------------------------ prompts
WEATHER = {"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {
        "city": {"type": "string", "description": "City name"},
        "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}}, "required": ["city"]}}}
SEARCH = {"type": "function", "function": {
    "name": "search_files", "description": "Search the repository for a regex; returns matching lines.",
    "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}},
                   "required": ["pattern"]}}}
_EDIT = '''def tokens_per_round(rounds):
    total = 0
    steps = 0
    for drafted, kept in rounds:
        total += kept + 1
        steps += 1
    if steps == 0:
        return 0.0
    return total / steps


def best_width(costs, rates):
    best, best_value = 0, 1.0
    expected, reach = 1.0, 1.0
    for width, rate in enumerate(rates, start=1):
        reach *= rate
        expected += reach
        value = expected / costs[width]
        if value > best_value:
            best, best_value = width, value
    return best
'''
_TEXT = ("Order #A-4471 was placed on 3 March 2026 by Dana Whitfield (dana.w@example.com). She bought two ceramic mugs "
         "at $14.50 each and one walnut serving board at $62.00, shipped to 18 Larch Street, Portland, Oregon 97214. "
         "Standard shipping was $7.95 and she used the code SPRING10 for 10% off the items.")


def prompts():
    """name -> (category, messages, tools, render kwargs). Code / prose / tools at effort low (a short reasoning
    message, then the answer), reasoning at high."""
    U = lambda s: [{"role": "user", "content": s}]  # noqa: E731
    low, high = dict(reasoning_effort="low"), dict(reasoning_effort="high")
    return {
        "code_fn": ("code", U("Write a Python function `parse_ini(text: str) -> dict[str, dict[str, str]]` that parses "
                              "INI-file text into a dict of sections. Include a docstring and handle comments and "
                              "blank lines."), None, low),
        "code_edit": ("code", U("Here is a Python module:\n\n```python\n" + _EDIT + "```\n\nAdd type hints to both "
                                "functions and rename `rates` to `keep_rates` everywhere. Reply with the full updated "
                                "module only."), None, low),
        "code_js": ("code", U("Write `debounce(fn, wait)` and `throttle(fn, wait)` in modern JavaScript with JSDoc "
                              "comments, plus a short usage example."), None, low),
        "prose_essay": ("prose", U("Write a three-paragraph essay about the history of the bicycle."), None, low),
        "prose_email": ("prose", U("Write a warm, short email to my neighbour Priya asking whether she has seen our "
                                   "grey cat, Biscuit, who went missing on Tuesday evening."), None, low),
        "tool_call": ("tools", U("Is it warm enough for a picnic in Lisbon right now?"), [WEATHER], low),
        "tool_result": ("tools", [
            {"role": "user", "content": "Where do we set the sliding window size in this repo?"},
            {"role": "assistant", "tool_calls": [{"id": "c1", "type": "function", "function": {
                "name": "search_files", "arguments": {"pattern": "WINDOW"}}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "ref.py:30: VOCAB, WINDOW, ROPE_THETA, QK_SCALE = 202048, "
             "2048, 500000.0, 3.87\nref.py:331:        a = attention(rope(q, cos[:T], sin[:T]), rope(k, cos[:T], "
             "sin[:T]), v, window=WINDOW)\ndflash2.py:58:H, NQ, NKV, HD, NL, WIN, BLOCK, K, R = 6656, 32, 8, 128, 5, "
             "2048, 16, 16, 256"}], [SEARCH], low),
        "json_extract": ("tools", U("Extract the order details from this text:\n\n" + _TEXT), None, dict(
            low, response_format={"type": "json_schema", "json_schema": {"name": "order", "schema": {
                "type": "object", "properties": {
                    "order_id": {"type": "string"}, "date": {"type": "string"}, "customer": {"type": "string"},
                    "email": {"type": "string"}, "items": {"type": "array", "items": {"type": "object", "properties": {
                        "name": {"type": "string"}, "quantity": {"type": "integer"}, "unit_price": {"type": "number"}}}},
                    "shipping": {"type": "number"}, "discount_code": {"type": "string"}, "total": {"type": "number"}},
                "required": ["order_id", "items", "total"]}}})),
        "reason_math": ("reasoning", U("A tank holds 1,200 litres. Pipe A fills it in 6 hours, pipe B in 9 hours, and a "
                                       "drain empties it in 12 hours. Starting empty with all three open, after 2 hours "
                                       "pipe B is closed. How long in total until the tank is full?"), None, high),
        "reason_logic": ("reasoning", U("Five friends (Ana, Ben, Cy, Dee, Eli) sit in a row. Ana is not at either end. "
                                        "Ben sits immediately right of Cy. Dee is at the left end. Eli is not next to "
                                        "Ana. Who sits in the middle seat? Explain."), None, high),
    }


def prompt_ids(tok, spec_):
    from chat.render import render
    _, messages, tools, kw = spec_
    return tok.encode(render(messages, tools, add_generation_prompt=True, **kw))


# --------------------------------------------------------------------------------------------------------- generation
def gen(steps=56, max_len=1500, seed=0):
    from chat.tok import Tok
    torch.set_num_threads(int(os.environ.get("MG_THREADS", 4)))
    os.makedirs(OUT, exist_ok=True)
    ck = ref.Checkpoint.from_dir(dflash2.TARGET)
    tok = Tok(dflash2.TARGET)
    tgt = Target(ck, ref.Opts(**ref.TRAINED, edit=ref.load_edit(os.environ.get("MG_EDIT") or os.path.expanduser(
        "~/llm/models/Muse-Glimmer-1.5-30B-Uncensored-edit/abliteration_edit.safetensors"))))
    assert tgt.opts.edit, "the edit file is required"
    dr = dflash2.Drafter(target=ck, head=(tgt.head.w, tgt.head.s))
    P = prompts()
    if os.environ.get("MG_SPEC_ONLY"):  # comma-separated prompt names (smoke runs)
        P = {k: v for k, v in P.items() if k in os.environ["MG_SPEC_ONLY"].split(",")}
    jobs = []
    for i, (name, sp) in enumerate(P.items()):
        ids = prompt_ids(tok, sp)
        for T in (0.0, 1.0):
            jobs.append(dict(name=name, cat=sp[0], T=T, ids=list(ids), P=len(ids), kv=tgt.new(), st=dr.state(),
                             c=[], rounds=[], gen=torch.Generator().manual_seed(seed * 1000 + i * 2 + int(T))))
    log = lambda m: print(time.strftime("%H:%M:%S"), m, flush=True)  # noqa: E731
    log(f"{len(jobs)} jobs, prompt tokens {[j['P'] for j in jobs[::2]]}")

    def settle(js, outs):  # project taps (one fc load), extend the drafter states
        cs = dr.project(torch.cat([t for _, t in outs]))
        s = 0
        for j, (_, t) in zip(js, outs):
            c = cs[s:s + len(t)]
            s += len(t)
            j["c"].append(c)
            dr.extend(j["st"], c=c)

    t0 = time.time()
    outs = tgt.run([(j["kv"], j["ids"]) for j in jobs[::2]], rows=1)  # each prompt once; its T=1 twin shares it
    settle(jobs[::2], outs)
    for j, t1, (lg, _) in zip(jobs[::2], jobs[1::2], outs):
        t1["kv"], t1["c"] = list(j["kv"]), list(j["c"])  # (never mutated in place: run/truncate make new tensors)
        t1["st"].c, t1["st"].c0 = j["st"].c, j["st"].c0
        j["ids"].append(int(lg[-1].argmax()))
        t1["ids"].append(int(torch.multinomial(spec.probs(lg[-1:], t1["T"])[0], 1, generator=t1["gen"])))
    log(f"prefill {time.time() - t0:.0f} s")
    for step in range(steps):
        act = [j for j in jobs if j["ids"][-1] not in EOS and len(j["ids"]) < max_len - 16]
        if not act:
            break
        t0 = time.time()
        ds = dr.draft_batch([j["st"] for j in act], [j["ids"][-1] for j in act], [j["T"] for j in act],
                            [j["gen"] for j in act])
        t1 = time.time()
        outs = tgt.run([(j["kv"], [j["ids"][-1]] + d.ids) for j, d in zip(act, ds)])
        t2 = time.time()
        kept_rows = []
        for j, d, (lg, taps) in zip(act, ds, outs):
            if j["T"] == 0:
                out = spec.accept_greedy(lg, d.ids)
            else:
                out = spec.accept(spec.probs(lg, j["T"]), d.ids, d.dense(), j["gen"])
            n = len(out) - 1
            Target.truncate(j["kv"], len(j["ids"]) + n)  # positions up to the anchor + kept drafts
            j["rounds"].append(dict(kept=n, conf=d.conf, top=lg.argmax(-1).tolist()))
            j["ids"] += out
            kept_rows.append(taps[:n + 1])
        settle(act, [(None, t) for t in kept_rows])
        log(f"step {step}: draft {t1 - t0:.0f} s, verify {t2 - t1:.0f} s, kept " +
            " ".join(f"{j['rounds'][-1]['kept']}" for j in act))
        save(jobs)
    save(jobs)
    for j in jobs:
        log(f"{j['name']} T={j['T']}: {len(j['ids']) - j['P']} tokens, tau {tau_live(j['rounds'], 16):.2f}\n    "
            + repr(tok.decode(j["ids"][j["P"]:])[:400]))


def save(jobs):
    torch.save([dict(name=j["name"], cat=j["cat"], T=j["T"], ids=j["ids"], P=j["P"], rounds=j["rounds"],
                     c=torch.cat(j["c"])) for j in jobs], os.path.join(OUT, "gen.pt"))


def tau_live(rounds, w):
    """Tokens per round at verify width w (anchor + w - 1 drafts) from 16-wide rounds: min(kept, w - 1) + 1 (coupled:
    the first w - 1 drafts and their accept draws are the same)."""
    return sum(min(r["kept"], w - 1) + 1 for r in rounds) / max(1, len(rounds))


# ------------------------------------------------------------------------------------------------------------ replay
@torch.no_grad()
def replay(dr, job, chunk=64):
    """Teacher-forced greedy drafts at every anchor p in [P, L - 16]: the drafter (context = rows < p) drafts 15 from
    ids[p]. -> dict(anchors, ids_raw [A, 15], ids_tgt [A, 15] (unary = target's softcapped logits), conf [A, 15])."""
    ids, P, c = job["ids"], job["P"], job["c"]
    L = len(ids)
    out = dict(anchors=list(range(P, L - 15)), raw=[], tgt=[], conf=[])
    for a0 in range(0, len(out["anchors"]), chunk):
        pos = torch.tensor(out["anchors"][a0:a0 + chunk])
        x0 = [ids[p] for p in pos]
        h = dr.hidden([(c[:int(pos[-1])], 0, pos, x0)])[0]
        rows = h[:, 1:]
        top = dr.candidates(rows)
        for key in ("raw", "tgt"):
            cand, S = dr.lattice(rows, x0, "raw" if key == "raw" else "target", top=top)
            ds = [dr.walk(cand[i], S[i]) for i in range(len(pos))]
            out[key] += [d.ids for d in ds]
            if key == "raw":
                out["conf"] += [d.conf for d in ds]
        print(time.strftime("%H:%M:%S"), job["name"], f"anchors {a0 + len(pos)}/{len(out['anchors'])}", flush=True)
    return out


def kept(ids, p, d):
    n = 0
    while n < len(d) and p + n + 1 < len(ids) and d[n] == ids[p + n + 1]:
        n += 1
    return n


def policy(job, rp):
    """The Spec policy (gate + copy, estimated costs) teacher-forced on a greedy text with the replayed drafts.
    -> (tokens per round, tokens per unit cost)."""
    ids, P = job["ids"], job["P"]
    at = {p: i for i, p in enumerate(rp["anchors"])}

    class Rec:  # the drafter: the replayed draft at p
        def state(self):
            return None

        def draft(self, st, x0, k, t, gen):
            i = at[self.p]
            return dflash2.Draft(rp["raw"][i][:k], None, None, rp["conf"][i][:k])

        def extend(self, st, taps, c):
            pass

    rec = Rec()
    sp = spec.Spec(rec, ids[:P])
    sp.st = object()
    p, tokens, rounds, cost = P, 0, 0, 0.0
    while p in at and p < len(ids) - 15:
        rec.p = p
        d, _ = sp.propose(ids[p], left=len(ids) - p)
        n = kept(ids, p, d)
        out = ids[p + 1:p + n + 2]
        src = sp.last[0] if sp.last else None
        cost += spec.cost("draft" if src == "draft" else "copy", len(d)) if d or src == "draft" else 1.0
        sp.commit(None, d, out)
        tokens, rounds, p = tokens + len(out), rounds + 1, p + len(out)
    return tokens / max(rounds, 1), tokens / max(cost, 1e-9)


def tau_cmd():
    torch.set_num_threads(int(os.environ.get("MG_THREADS", 4)))
    jobs = torch.load(os.path.join(OUT, "gen.pt"), weights_only=False)
    for j in jobs:  # cut at the end of the turn; 'ans' = the first position after the first reasoning message
        out = j["ids"][j["P"]:]
        j["ids"] = j["ids"][:j["P"] + next((i + 1 for i, t in enumerate(out) if t in EOS), len(out))]
        j["ans"] = j["P"] + next((i + 1 for i, t in enumerate(out) if t == 200007), len(out))
        p = j["P"]
        for r in j["rounds"]:
            r["p"], p = p, p + r["kept"] + 1
        j["rounds"] = [r for r in j["rounds"] if r["p"] < len(j["ids"]) - 1]  # not past the end of the turn
    path = os.path.join(OUT, "replay.pt")
    rps = torch.load(path, weights_only=False) if os.path.exists(path) else {}
    greedy = [j for j in jobs if j["T"] == 0]
    if any(j["name"] not in rps for j in greedy):
        ck = ref.Checkpoint.from_dir(dflash2.TARGET)
        dr = dflash2.Drafter(target=ck)
        for j in greedy:
            if j["name"] not in rps:
                rps[j["name"]] = replay(dr, j)
                torch.save(rps, path)
    cats = ["code", "prose", "tools", "reasoning"]
    print("\nper prompt (greedy teacher-forced tau at widths 4/8/16 over every anchor | live rounds tau16 greedy / T=1)")
    rows = {}
    for j in greedy:
        rp, ids = rps[j["name"]], j["ids"]
        ks = [kept(ids, p, d) for p, d in zip(rp["anchors"], rp["raw"]) if p < len(ids) - 15]
        ka = [kept(ids, p, d) for p, d in zip(rp["anchors"], rp["raw"]) if j["ans"] <= p < len(ids) - 15]
        kt = [kept(ids, p, d) for p, d in zip(rp["anchors"], rp["tgt"])]
        t1 = next(x for x in jobs if x["name"] == j["name"] and x["T"] == 1.0)
        r = dict(cat=j["cat"], A=len(ks), tf={w: 1 + sum(min(k, w - 1) for k in ks) / max(1, len(ks)) for w in (4, 8, 16)},
                 tgt16=1 + sum(kt) / max(1, len(kt)), lg={w: tau_live(j["rounds"], w) for w in (4, 8, 16)},
                 l1={w: tau_live(t1["rounds"], w) for w in (4, 8, 16)}, pol=policy(j, rp), Aa=len(ka),
                 ans={w: 1 + sum(min(k, w - 1) for k in ka) / max(1, len(ka)) for w in (4, 8, 16)},
                 l1a={w: tau_live([x for x in t1["rounds"] if x["p"] >= t1["ans"]], w) for w in (4, 8, 16)},
                 R1a=sum(x["p"] >= t1["ans"] for x in t1["rounds"]),
                 n=len(ids) - j["P"], n1=len(t1["ids"]) - t1["P"], R=len(j["rounds"]), R1=len(t1["rounds"]))
        rows[j["name"]] = r
        print(f"{j['name']:13s} {r['cat']:9s} out {r['n']:4d} ({r['A']} anchors)  tf "
              + " ".join(f"{r['tf'][w]:.2f}" for w in (4, 8, 16)) + f"  [unary=target {r['tgt16']:.2f}]  live g "
              + " ".join(f"{r['lg'][w]:.2f}" for w in (4, 8, 16)) + f" ({r['R']} rds)  T=1 "
              + " ".join(f"{r['l1'][w]:.2f}" for w in (4, 8, 16)) + f" ({r['R1']} rds, {r['n1']} tok)  policy "
              f"{r['pol'][0]:.2f} tok/rd {r['pol'][1]:.2f} tok/cost\n{'':23s} after reasoning: tf "
              + " ".join(f"{r['ans'][w]:.2f}" for w in (4, 8, 16)) + f" ({r['Aa']} anchors)  T=1 "
              + " ".join(f"{r['l1a'][w]:.2f}" for w in (4, 8, 16)) + f" ({r['R1a']} rds)")
    print("\nper category (mean over prompts): greedy tf 4/8/16 | T=1 live 4/8/16 | speed vs plain at w=16 (tok / est. "
          "round cost) greedy, T=1 | policy tok/cost")
    for c in cats:
        rs = [r for r in rows.values() if r["cat"] == c]
        if not rs:
            continue
        m = lambda f: sum(f(r) for r in rs) / len(rs)  # noqa: E731
        mf = lambda f, n: sum(f(r) for r in rs if r[n]) / max(1, sum(1 for r in rs if r[n]))  # noqa: E731
        print(f"{c:9s} " + " ".join(f"{m(lambda r: r['tf'][w]):.2f}" for w in (4, 8, 16)) + " | "
              + " ".join(f"{m(lambda r: r['l1'][w]):.2f}" for w in (4, 8, 16)) + " | "
              + f"{m(lambda r: r['tf'][16]) / spec.cost('draft', 15):.2f}x {m(lambda r: r['l1'][16]) / spec.cost('draft', 15):.2f}x"
              + f" | {m(lambda r: r['pol'][1]):.2f}x\n{'':9s} after reasoning: greedy tf "
              + " ".join(f"{mf(lambda r: r['ans'][w], 'Aa'):.2f}" for w in (4, 8, 16)) + " | T=1 "
              + " ".join(f"{mf(lambda r: r['l1a'][w], 'R1a'):.2f}" for w in (4, 8, 16)))
    # the gate's bins: P(draft kept | drafts before it kept, conf bin), greedy, every anchor
    g = spec.Gate()
    seen, kp = [0] * (len(g.EDGES) + 1), [0] * (len(g.EDGES) + 1)
    for j in greedy:
        rp = rps[j["name"]]
        for p, d, cf in zip(rp["anchors"], rp["raw"], rp["conf"]):
            n = kept(j["ids"], p, d)
            for i in range(min(n + 1, len(d))):
                b = g.bin(cf[i])
                seen[b] += 1
                kp[b] += i < n
    print("\ngate bins", g.EDGES, "\nn   ", seen, "\nrate", [round(k / max(s, 1), 2) for k, s in zip(kp, seen)])


def check(names=None):
    """Teacher-forced ref.forward (the plain path, no cache) over greedy outputs: its argmax chain == the output?"""
    torch.set_num_threads(int(os.environ.get("MG_THREADS", 4)))
    jobs = [j for j in torch.load(os.path.join(OUT, "gen.pt"), weights_only=False) if j["T"] == 0]
    ck = ref.Checkpoint.from_dir(dflash2.TARGET)
    opts = ref.Opts(**ref.TRAINED, edit=ref.load_edit(os.environ.get("MG_EDIT") or os.path.expanduser(
        "~/llm/models/Muse-Glimmer-1.5-30B-Uncensored-edit/abliteration_edit.safetensors")))
    for j in jobs:
        if names and j["name"] not in names:
            continue
        ids, P = torch.tensor(j["ids"]), j["P"]
        lg = ref.forward(ck, ids, opts=opts)
        top = lg[P - 1:-1].argmax(-1)
        same = int((top == ids[P:]).sum())
        first = next((i for i in range(len(top)) if top[i] != ids[P + i]), None)
        gap = None
        if first is not None:
            v = lg[P - 1 + first].topk(2).values
            gap = float(v[0] - v[1])
        print(f"{j['name']}: {same}/{len(top)} output tokens == ref.forward argmax; first diff {first} "
              f"(top-2 gap there {gap})", flush=True)


def ring(names=None, chunk=48):
    """Greedy teacher-forced tau of the engine drafter on gen.pt's greedy jobs (the anchors of replay.pt), next to the
    fp32 reference drafter's. Context rows: the recorded fp32 c (rms(fc(taps)) * hidden_norm) rounded to bf16, so the
    fc GEMM's bf16 input rounding is the one kref #11 step this replay leaves out."""
    import model as model_
    torch.set_num_threads(int(os.environ.get("MG_THREADS", 4)))
    jobs = [j for j in torch.load(os.path.join(OUT, "gen.pt"), weights_only=False) if j["T"] == 0]
    rps = torch.load(os.path.join(OUT, "replay.pt"), weights_only=False)
    m = model_.Model(dflash2.TARGET)
    dr = dflash2.RingDrafter(dflash2.PATH, m)
    for j in jobs:
        if names and j["name"] not in names or j["name"] not in rps:
            continue
        out = j["ids"][j["P"]:]
        ids = j["ids"][:j["P"] + next((i + 1 for i, t in enumerate(out) if t in EOS), len(out))]
        rp = rps[j["name"]]
        if len(ids) > model_.R:
            print(j["name"], "skipped: longer than the ring")
            continue
        s = model_.Seq.__new__(model_.Seq)
        s.dring, s.dlo, s.dn = dr.ring(), 0, 0
        n = min(len(ids), len(j["c"]))
        dr.extend_rows([(s, 0, n)], j["c"][:n].to(torch.bfloat16))
        anchors = [p for p in rp["anchors"] if p < len(ids) - 15]
        mine, ref_ = [], [d for p, d in zip(rp["anchors"], rp["raw"]) if p < len(ids) - 15]
        for a0 in range(0, len(anchors), chunk):
            views = [type("V", (), dict(dring=s.dring, dlo=0, dn=p))() for p in anchors[a0:a0 + chunk]]
            mine += [d.ids for d in dr.draft([(v, ids[v.dn], 0.0, 0, 0) for v in views])]
            print(time.strftime("%H:%M:%S"), j["name"], f"anchors {a0 + len(views)}/{len(anchors)}", flush=True)
        km = [kept(ids, p, d) for p, d in zip(anchors, mine)]
        kr = [kept(ids, p, d) for p, d in zip(anchors, ref_)]
        tau = lambda ks, w: 1 + sum(min(k, w - 1) for k in ks) / max(1, len(ks))  # noqa: E731
        agree = sum(a == b for x, y in zip(mine, ref_) for a, b in zip(x, y)) / max(1, 15 * len(mine))
        print(f"{j['name']} ({len(anchors)} anchors) greedy tf tau w=4/8/16: engine drafter "
              + " ".join(f"{tau(km, w):.2f}" for w in (4, 8, 16)) + " | fp32 drafter "
              + " ".join(f"{tau(kr, w):.2f}" for w in (4, 8, 16)) + f" | draft tokens equal {agree:.1%}", flush=True)


# ------------------------------------------------------------------------------------------------------------- trees
def _turn(j):
    out = j["ids"][j["P"]:]
    return j["ids"][:j["P"] + next((i + 1 for i, t in enumerate(out) if t in EOS), len(out))]


@torch.no_grad()
def lattice_cmd(chunk=64):
    """Teacher-forced lattice at every anchor p in [P, L - 2] of every run (the drafter's context = recorded rows < p,
    anchor ids[p]): cand [A, 15, 16] int32, S [A, 15, 16, 16] fp32 -> $MG_SPEC_DIR/lattice.pt {(name, T): dict}."""
    torch.set_num_threads(int(os.environ.get("MG_THREADS", 3)))
    jobs = torch.load(os.path.join(OUT, "gen.pt"), weights_only=False)
    path = os.path.join(OUT, "lattice.pt")
    lat = torch.load(path, weights_only=False) if os.path.exists(path) else {}
    dr = dflash2.Drafter(target=ref.Checkpoint.from_dir(dflash2.TARGET))
    for j in jobs:
        key = (j["name"], j["T"])
        if key in lat:
            continue
        ids, P, c = _turn(j), j["P"], j["c"]
        anchors = list(range(P, len(ids) - 1))
        cs, Ss = [], []
        for a0 in range(0, len(anchors), chunk):
            pos = torch.tensor(anchors[a0:a0 + chunk])
            x0 = [ids[p] for p in pos]
            h = dr.hidden([(c[:int(pos[-1])], 0, pos, x0)])[0]
            cand, S = dr.lattice(h[:, 1:], x0)
            cs.append(cand.int())
            Ss.append(S.float())
            print(time.strftime("%H:%M:%S"), key, f"anchors {a0 + len(pos)}/{len(anchors)}", flush=True)
        lat[key] = dict(anchors=anchors, cand=torch.cat(cs), S=torch.cat(Ss))
        torch.save(lat, path)


def _round_ms(W, ctx=512):
    """Window spec #3 B=1 round (code T=0): drafter 2.67 + verify + sampler 0.25 + extend 0.35 + host 0.85 ms; verify
    = the 11.18 ms short-context W=16 step scaled by data/verify_cost.json's ratios (W, context; the plain step grows
    ~10.6 -> 11.8 ms by 128k, window P3, ignored)."""
    v16 = 11.18
    return 2.67 + v16 * spec.verify_cost(15 if W <= 16 else 31, ctx) / spec.verify_cost(15) + 0.25 + 0.35 + 0.85


def trees_cmd():
    """Tokens per round, teacher-forced at every anchor (greedy runs: the target's argmax chain; T=1 runs: the sampled
    text with noise-free trees, a lower bound for trees built on the target's own noise), per category, for: linear
    15 drafts (the gate's usual pick), best-first trees of n rows, and trees with a prompt-lookup chain merged in."""
    lat = torch.load(os.path.join(OUT, "lattice.pt"), weights_only=False)
    jobs = {(j["name"], j["T"]): j for j in torch.load(os.path.join(OUT, "gen.pt"), weights_only=False)}
    shapes = [("linear 15", 16, None, 0, 1), ("linear 31 (copy only)", 32, None, 0, 1), ("tree 16", 16, 15, 0, 1),
              ("tree 16 a=0.5", 16, 15, 0, 0.5), ("tree 16 a=2", 16, 15, 0, 2), ("tree 16 + copy 8", 16, 15, 8, 1),
              ("tree 32", 32, 31, 0, 1), ("tree 32 a=0.5", 32, 31, 0, 0.5), ("tree 32 + copy 16", 32, 31, 16, 1),
              ("tree 24", 32, 23, 0, 1), ("top-16 bound", 16, -1, 0, 1)]
    res, res_by = {}, {}
    for key, L in lat.items():
        j = jobs[key]
        ids = _turn(j)
        look = spec.Lookup(ids[:j["P"]])
        for i, p in enumerate(L["anchors"]):
            look.extend([ids[p]])  # (anchors are consecutive from P: the lookup sees prompt + text up to p)
            truth = ids[p + 1:]
            cand, S = L["cand"][i], L["S"][i]
            jm, nm = look.match()
            span = look.span(jm, 31) if jm is not None else []
            ref_lin = Drafter_walk(cand, S)
            for name, W, n, ccap, al in shapes:
                if n == -1:  # every row's top-16 holds the target's token: the most any lattice tree can keep
                    k = 0
                    while k < len(cand) and k < len(truth) and truth[k] in cand[k].tolist():
                        k += 1
                elif n is None:  # linear: the greedy walk (or, at W 32, a longer copy when it beats it)
                    d = ref_lin[:15]
                    k = kept_list(truth, d)
                    if W == 32 and span:
                        k = max(k, kept_list(truth, span[:31]))
                else:
                    t_ids, par, dep = spec.tree(cand, S * al, n, chain=span[:ccap])
                    k = len(spec.tree_accept(par, t_ids, lambda node: truth[0] if node < 0 else
                                             (truth[dep[node] + 1] if dep[node] + 1 < len(truth) else -1)))
                res.setdefault((j["cat"], j["T"], name), []).append(1 + k)
                res_by.setdefault((key, name), []).append(1 + k)
    cats = ["code", "prose", "tools", "reasoning"]
    live = {"code": (178, 2.7), "prose": (148, 1.9), "tools": (354, 4.6), "reasoning": (401, 5.0)}
    # the recorded runs are short and echo their prompts (ARCHITECTURE §8 caveats): live rounds keep fewer drafts.
    # Tilt the anchors (weight exp(-b x linear tokens)) until linear 15 averages the live tokens per round, then read
    # every shape under the same weights: B=1 tok/s = tok/round / round ms at short context, 32k and 128k
    print("tilted to the live linear tokens per round (greedy runs): tok/round, then B=1 tok/s at short / 32k / 128k")
    for c in cats:
        keys = [k for k in lat if k[1] == 0.0 and jobs[k]["cat"] == c]
        lin = [x for k in keys for x in res_by[(k, "linear 15")]]
        if not lin:
            continue
        lo, hi = 0.0, 5.0
        for _ in range(60):
            b = (lo + hi) / 2
            w = [math.exp(-b * x) for x in lin]
            m = sum(a * x for a, x in zip(w, lin)) / sum(w)
            lo, hi = (b, hi) if m > live[c][1] else (lo, b)
        line = []
        for name, W, n_, _, _ in shapes:
            if name not in ("linear 15", "tree 16", "tree 24", "tree 32", "top-16 bound"):
                continue
            v = [x for k in keys for x in res_by[(k, name)]]
            tau = sum(a * x for a, x in zip(w, v)) / sum(w)
            tps = [tau * 1000 / _round_ms(W, ctx) for ctx in (512, 32768, 131072)]
            line.append(f"{name} {tau:.2f} ({' / '.join(f'{t:.0f}' for t in tps)})")
        print(f"  {c:9s} " + " | ".join(line))
    print("extra tokens per round over linear 15, by the linear round's tokens (greedy runs, all categories):")
    for name in ("tree 16", "tree 32"):
        by = {}
        for key, L in lat.items():
            if key[1] != 0.0:
                continue
            cat = jobs[key]["cat"]
            for a, b in zip(res_by[(key, "linear 15")], res_by[(key, name)]):
                by.setdefault(min(a, 6), []).append(b - a)
        print(f"  {name}: " + "  ".join(f"lin {k}{'+' if k == 6 else ''}: +{sum(v) / len(v):.2f} (n {len(v)})"
                                       for k, v in sorted(by.items())))
    print("tokens per round, teacher-forced at every anchor (mean over anchors of the category); expected B=1 tok/s "
          "= tok/round / round ms (window spec #3 short ctx), scaled to the live linear tok/round")
    live = {"code": (178, 2.7), "prose": (148, 1.9), "tools": (354, 4.6), "reasoning": (401, 5.0)}
    for T in (0.0, 1.0):
        print(f"\nT = {T}" + ("" if T == 0 else " (noise-free trees over sampled text: lower bound)"))
        print(f"{'shape':24s} " + " ".join(f"{c:>18s}" for c in cats))
        for name, W, n, ccap, _ in shapes:
            row = []
            for c in cats:
                v = res.get((c, T, name))
                base = res.get((c, T, "linear 15"))
                if not v:
                    row.append(f"{'-':>18s}")
                    continue
                tau, tau0 = sum(v) / len(v), sum(base) / len(base)
                tps = live[c][1] * tau / tau0 * 1000 / _round_ms(W)
                row.append(f"{tau:6.2f} ({tau / tau0:4.2f}x) {tps:4.0f}")
            print(f"{name:24s} " + " ".join(row))


def gtrees_cmd():
    """Host + tools spec (ARCHITECTURE §8): the constrained recordings (tool calls: the header + call grammar of their
    tools; json_extract: its response_format), teacher-forced at every anchor from lattice.pt, tokens per round of:
    linear 15 (what a grammar request verified before), the jump-forward run alone (no drafter), a 15-node tree
    without the grammar, and a 15-node tree over grammar states (refused candidates pruned, forced runs inserted)."""
    import grammar
    from chat.tok import Tok
    tok = Tok(dflash2.TARGET)
    lat = torch.load(os.path.join(OUT, "lattice.pt"), weights_only=False)
    jobs = {(j["name"], j["T"]): j for j in torch.load(os.path.join(OUT, "gen.pt"), weights_only=False)}
    P = prompts()
    shapes = ("linear 15", "jump only", "tree 15", "tree 15 + grammar", "tree 31 + grammar")
    res, forced, ms = {}, [0, 0], []
    for key, L in lat.items():
        name, T = key
        if T != 0.0 or name not in ("tool_call", "tool_result", "json_extract"):
            continue
        _, _, tools, kw = P[name]
        ts = grammar.compile_turn(tok, tools={t["function"]["name"]: t["function"]["parameters"] for t in tools or ()},
                                  response_format=kw.get("response_format"))
        j = jobs[key]
        ids = _turn(j)
        chk = grammar.Turn(ts)  # (recorded without the grammar: the text ends where it leaves it)
        for e, t in enumerate(ids[j["P"]:]):
            try:
                chk.accept(t)
            except RuntimeError:
                print(f"{name}: leaves the grammar at output token {e}")
                ids = ids[:j["P"] + e]
                break
        turn = grammar.Turn(ts)
        for p in range(j["P"], L["anchors"][0] + 1):  # the state after the first anchor
            turn.accept(ids[p])
        for i, p in enumerate(L["anchors"]):
            if p + 1 >= len(ids):
                break
            if i:
                turn.accept(ids[p])
            truth = ids[p + 1:]
            cand, S = L["cand"][i], L["S"][i]
            g = grammar.Drafts(turn)
            forced[0] += grammar.single(g.mask(g.root)) is not None
            forced[1] += 1
            for sh in shapes:
                if sh == "linear 15":
                    k = kept_list(truth, Drafter_walk(cand, S)[:15])
                elif sh == "jump only":
                    k = kept_list(truth, g.jump(g.root, 15))
                else:
                    t0 = time.perf_counter()
                    n = 31 if "31" in sh else 15
                    t_ids, par, dep = spec.tree(cand, S, n, gram=g if "grammar" in sh else None)
                    if sh == "tree 15 + grammar":
                        ms.append((time.perf_counter() - t0) * 1e3)
                    k = len(spec.tree_accept(par, t_ids, lambda node: truth[0] if node < 0 else
                                             (truth[dep[node] + 1] if dep[node] + 1 < len(truth) else -1)))
                res.setdefault((name, sh), []).append(1 + k)
    print(f"anchors whose next token is grammar-forced (one-token mask): {forced[0]} / {forced[1]}")
    print(f"tree 15 + grammar build: {sum(ms) / len(ms):.2f} ms mean, {max(ms):.2f} max (host, CPU)")
    names = sorted({n for n, _ in res})
    print(f"{'shape':20s} " + " ".join(f"{n:>14s}" for n in names) + f" {'all':>8s}")
    for sh in shapes:
        allv = [x for n in names for x in res[(n, sh)]]
        print(f"{sh:20s} " + " ".join(f"{sum(res[(n, sh)]) / len(res[(n, sh)]):14.2f}" for n in names) +
              f" {sum(allv) / len(allv):8.2f}")


# ------------------------------------------------------------------------------------------------------------ spec r5
def _fit(X, Y):
    w = torch.zeros(X.shape[1] + 1, requires_grad=True)
    opt = torch.optim.LBFGS([w], max_iter=300)
    Xb = torch.cat([X, torch.ones(len(X), 1)], 1)

    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(Xb @ w, Y) + 1e-3 * (w[:-1] ** 2).sum()
        loss.backward()
        return loss
    opt.step(closure)
    return w.detach()


def adapt_cmd():
    """spec r5 offline (ARCHITECTURE §8 "spec r5"): every anchor of lattice.pt, teacher-forced. Tilt: the recordings
    are short and echo their prompts, so anchors are weighted exp(-b x the drafter's own predicted linear length) (an
    outcome-free variable: tilting by a shape's realised tokens favours any other shape by regression to the mean)
    until tree 15 averages window host's live tokens per round. Round ms: window host tree 15 (15.4 ms), others scaled
    by spec.round_cost."""
    torch.set_num_threads(int(os.environ.get("MG_THREADS", 3)))
    lat = torch.load(os.path.join(OUT, "lattice.pt"), weights_only=False)
    jobs = {(j["name"], j["T"]): j for j in torch.load(os.path.join(OUT, "gen.pt"), weights_only=False)}
    recs = []
    for key, L in lat.items():
        ids = _turn(jobs[key])
        for i, p in enumerate(L["anchors"]):
            recs.append((key, jobs[key]["cat"], ids[p + 1:p + 17], L["cand"][i], L["S"][i].float(), ids[:p + 1]))

    def samples(rs):
        X, Y = [], []
        for _, _, truth, cand, S, _ in rs:
            Fe, a = spec.cal_feats(S), 0
            for j in range(min(len(cand), len(truth))):
                row = cand[j].tolist()
                X.append(Fe[j, a])
                Y.append(torch.tensor([float(t == truth[j]) for t in row]))
                if truth[j] not in row:
                    break
                a = row.index(truth[j])
        return torch.cat(X), torch.cat(Y)

    greedy = [r for r in recs if r[0][1] == 0.0]
    w_all = _fit(*samples(greedy))
    print("spec.CAL_W (all greedy recordings):", tuple(round(x, 4) for x in w_all.tolist()))
    names = sorted({r[0][0] for r in recs})
    W = {nm: _fit(*samples([r for r in greedy if r[0][0] != nm])) for nm in names}  # leave-one-prompt-out

    def kept(t_ids, par, dep, truth):
        return len(spec.tree_accept(par, t_ids, lambda node: truth[0] if node < 0 else
                                    (truth[dep[node] + 1] if dep[node] + 1 < len(truth) else -1)))
    ms15 = 15.4
    c15 = spec.round_cost(15)
    rows = []
    for r in recs:
        key, cat, truth, cand, S, pre = r
        w = W[key[0]]
        L = torch.log_softmax(S, -1)
        a, pl, pr = 0, 0.0, 1.0  # the drafter's predicted linear length (walk path probabilities)
        for j in range(len(cand)):
            c = int(L[j, a].argmax())
            pr *= float(L[j, a, c].exp())
            pl, a = pl + pr, c
        x = dict(key=key, cat=cat, pl=pl)
        cut_n = []
        for name, n, cal, cut in (("tree 15", 15, None, None), ("tree 31", 31, None, None),
                                  ("calibrated 15", 15, w, None),
                                  ("r5: calibrated + cut", 31, w, lambda v: cut_n.append(spec.adapt_cut(v)) or cut_n[-1])):
            t = spec.tree(cand, S, n, cal=cal, cut=cut)
            x[name] = 1 + kept(*t, truth)
            x["ms " + name] = ms15 * spec.round_cost(len(t[0])) / c15
        x["full"] = x["tree 15"] >= min(16, len(truth) + 1)
        lk = spec.Lookup(pre[:-1])
        lk.extend(pre[-1:])
        jm, nm = lk.match()
        span = lk.span(jm, 15) if jm is not None else []
        x["copy"] = 1 + kept_list(truth, span)
        rows.append(x)

    live = {"code": 4.03, "prose": 2.82, "tools": 6.16, "reasoning": 7.25}  # window host tree 15, T = 0

    def tilted(rs, f, target):
        lo, hi = 0.0, 5.0
        for _ in range(60):
            b = (lo + hi) / 2
            wt = [math.exp(-b * r["pl"]) for r in rs]
            m = sum(a * r["tree 15"] for a, r in zip(wt, rs)) / sum(wt)
            lo, hi = (b, hi) if m > target else (lo, b)
        return sum(a * f(r) for a, r in zip(wt, rs)) / sum(wt)
    shapes = ("tree 15", "tree 31", "calibrated 15", "r5: calibrated + cut")
    for T in (0.0, 1.0):
        print(f"\nT = {T}{'' if T == 0 else ' (noise-free trees over sampled text; r5 runs greedy only)'}: tokens per "
              "round (untilted) | tilted tok/round, ms/round -> B=1 tok/s")
        for c in ("code", "prose", "tools", "reasoning"):
            rs = [r for r in rows if r["key"][1] == T and r["cat"] == c]
            if not rs:  # (other recordings, e.g. train/eval_accept.py's held-out set: the CAL_W fit above is the point)
                continue
            line = []
            for sh in shapes:
                tk = tilted(rs, lambda r: r[sh], live[c])
                ms = tilted(rs, lambda r: r["ms " + sh], live[c])
                line.append(f"{sh} {sum(r[sh] for r in rs) / len(rs):.2f} | {tk:.2f} {ms:.1f} -> {1000 * tk / ms:.0f}")
            print(f"  {c:9s} " + "  ||  ".join(line))
            full = tilted(rs, lambda r: float(r["full"]), live[c])
            orc = tilted(rs, lambda r: max(r["tree 15"], r["copy"]), live[c])
            print(f"  {'':9s} tree 15 keeps all 15 (2nd drafter pass could add): {full:.1%}; oracle max(tree 15, "
                  f"prompt-lookup copy) {orc:.2f} vs {live[c]:.2f}")
    print("\nskip check (T=0): anchors whose calibrated tree 15 expects < round / plain step = "
          f"{c15:.2f} tokens (a plain step would win):", end=" ")
    lo = 0
    for r in recs:
        if r[0][1] == 0.0:
            _, _, truth, cand, S, _ = r
            v = []
            spec.tree(cand, S, 15, cal=w_all, cut=lambda val: v.extend(val) or len(val))
            lo += 1 + sum(math.exp(-x) for x in v) < c15
    print(f"{lo} / {len(greedy)}")


# spec r8 [e]: modeled verify cost ratios (W rows / W = 1 step) with the skinny GEMMs (ARCHITECTURE §8 "spec r8": W = 16
# unchanged, W = 32 -1.1 ms of GEMMs, W = 64 ~13.5 ms; long contexts: the r7 table's attention growth, linear in rows)
R8_MODEL = {'512:16': 1.059, '512:32': 1.125, '512:64': 1.25, '32768:16': 1.146, '32768:32': 1.423, '32768:64': 1.98,
            '131072:16': 1.295, '131072:32': 1.729, '131072:64': 2.6, '1048512:16': 2.603, '1048512:32': 4.238,
            '1048512:64': 7.5}


class _LiveRec:
    """live_sim's drafter: the lattice's own walk at each anchor (cand / S recorded teacher-forced)."""

    def __init__(self, L):
        self.at = {p: i for i, p in enumerate(L["anchors"])}
        self.L = L

    def state(self):
        return None

    def extend(self, st, taps, c):
        pass

    def draft(self, p):
        i = self.at[p]
        d = dflash2.Drafter.walk(self.L["cand"][i], self.L["S"][i].float())
        d.z = self.L["S"][i].float()
        return d


def live_sim(j, L, tree_n, adapt, plain=10.5):
    """One greedy recording j (ids, P) walked round by round through Spec.prep / take with lattice L (anchors, cand,
    S) as the drafter, the next anchor at p + 1 + kept (only visited anchors count). -> (tokens, rounds, ms) under
    spec.round_cost (verify table + DRAFT + ROUND_REST), copies plain x verify_cost + 0.9, plain steps plain + 0.4.
    (spec r7 / r8's replay; train/eval_accept.py runs it on new drafters' lattices.)"""
    PLAIN = plain
    ids = _turn(j)
    rec = _LiveRec(L)
    sp = spec.Spec(rec, ids[:j["P"]])
    sp.st = object()
    p, tok, ms, rounds = j["P"], 0, 0.0, 0
    while p in rec.at:
        sp.tree_n, sp.adapt = tree_n, adapt
        go, plan = sp.prep(ids[p], left=len(ids) - p)
        d = rec.draft(p) if go else None
        dr, _ = sp.take(d, plan)
        truth = ids[p + 1:]
        if sp.tree is not None:
            par, dep = sp.tree
            k = len(spec.tree_accept(par, dr, lambda nd: truth[0] if nd < 0 else
                                     (truth[dep[nd] + 1] if dep[nd] + 1 < len(truth) else -1)))
        else:
            k = kept_list(truth, dr)
        kind = sp.last[0] if sp.last else "plain"
        if kind == "draft" and sp.last[2] == 0 and not dr:
            ms += PLAIN * (1 + spec.DRAFT) + 0.6
        elif kind == "plain":
            ms += PLAIN + 0.4
        elif kind == "copy":
            ms += PLAIN * spec.verify_cost(max(len(dr), 1)) + 0.9
        else:
            ms += PLAIN * spec.round_cost(len(dr))
        out = ids[p + 1:p + k + 2]
        sp.commit(None, dr, out)
        tok += len(out)
        rounds += 1
        p += len(out)
    return tok, rounds, ms


def live_cmd(model_costs=False):
    """Live-round replay (spec r7's /tmp sim, now here): every greedy recording walked round by round through
    Spec.prep / take with the lattice's own walk as the drafter, the next anchor at p + 1 + kept. Round ms = 10.5 x
    spec.round_cost(nodes) (verify table + DRAFT + ROUND_REST + the 32 / 64-row extras), copies 10.5 x verify_cost +
    0.9, plain 10.9."""
    import collections

    lat = torch.load(os.path.join(OUT, "lattice.pt"), weights_only=False)
    jobs = {(j["name"], j["T"]): j for j in torch.load(os.path.join(OUT, "gen.pt"), weights_only=False)}
    PLAIN = 10.5
    if model_costs:
        tab = {}
        w64 = os.environ.get("MG_R8_W64")  # (sensitivity: the short-context 64-row ratio)
        for k, v in dict(R8_MODEL, **({"512:64": float(w64)} if w64 else {})).items():
            c, w = (int(x) for x in k.split(":"))
            tab.setdefault(w, []).append((c, v))
        spec.VERIFY = {w: sorted(p) for w, p in tab.items()}

    def sim(key, tree_n, adapt):
        return live_sim(jobs[key], lat[key], tree_n, adapt, PLAIN)

    print(f"verify costs: {'spec r8 model' if model_costs else spec.COST_FILE}: "
          + ", ".join(f"W{w} {spec.verify_cost(w - 1):.3f}" for w in (16, 32, 64)))
    cut0 = spec.adapt_cut
    for name, tn, ad, fixed in (("tree 15 raw", 15, False, 0), ("tree 31 raw", 31, False, 0),
                                ("tree 63 raw", 63, False, 0), ("calibrated 31 + 15/31 cut (r5)", 31, True, 0),
                                ("calibrated 63, always 63", 63, True, 63), ("calibrated 63 + 15/31/63 cut (r8)", 63, True, 0)):
        spec.adapt_cut = (lambda v, ctx=0, f=fixed: min(f, len(v))) if fixed else cut0
        agg = collections.defaultdict(lambda: [0, 0, 0.0])
        for key in lat:
            if key[1] != 0.0:
                continue
            t, r, m = sim(key, tn, ad)
            a = agg[jobs[key]["cat"]]
            a[0] += t
            a[1] += r
            a[2] += m
        print(f"{name:36s} " + "  ".join(f"{c} {a[0] / a[1]:.2f} / {1000 * a[0] / a[2]:4.0f}" for c, a in agg.items()),
              flush=True)


def kept_list(truth, d):
    n = 0
    while n < len(d) and n < len(truth) and d[n] == truth[n]:
        n += 1
    return n


def Drafter_walk(cand, S):
    return dflash2.Drafter.walk(cand, S).ids


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "gen":
        a = sys.argv[2:]
        gen(steps=int(a[a.index("--steps") + 1]) if "--steps" in a else 56)
    elif cmd == "tau":
        tau_cmd()
    elif cmd == "check":
        check(sys.argv[2:] or None)
    elif cmd == "ring":
        ring(sys.argv[2:] or None)
    elif cmd == "lattice":
        lattice_cmd()
    elif cmd == "trees":
        trees_cmd()
    elif cmd == "gtrees":
        gtrees_cmd()
    elif cmd == "adapt":
        adapt_cmd()
    elif cmd == "live":
        live_cmd(model_costs=sys.argv[2:3] == ["r8"])
