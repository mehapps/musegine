"""Speculative decoding policy and exact acceptance (ARCHITECTURE §8): DFlash-2 drafts, prompt-lookup copies, the
width gate and the per-request off switch. Pure host / torch code (the CPU reference; phase 3 batches it). Adapted
from qwengine's spec.py (Lookup, Copy, Gate, accept; same authors, Apache-2.0), where NOTES shows each paid off:
copies 12.2 tokens/round on edits, the gate's stopping rule 2.07x on code once its costs were right.

A verify step feeds k + 1 rows at positions P .. P + k: the anchor x0 (the last emitted token, not yet run through the
target) and the drafts d_1..d_k. Target row i predicts position P + i + 1, so row i checks d_(i+1) and the row after
the last kept draft gives the bonus token. One round:

    sp = Spec(dr, prompt_ids, temperature, top_p, top_k, enabled=req.spec)    # dr: dflash2.Drafter or None
    sp.prefill(prompt_taps)                       # [T, 5 x 6656] (any chunks, in order)
    d, q = sp.propose(x0, left=max_tokens - n)    # [] -> a plain step
    rows = target.verify([x0] + d)                # logits [k + 1, V] + taps [k + 1, 5 x 6656]
    out = sp.accept(rows, d, q, gen)              # emitted ids: kept drafts + 1
    sp.commit(taps, d, out)                       # drafter context += anchor + kept rows; the policies learn

Exactness: a draft verified at row j was drawn from q_j given d_1..d_(j-1) (the drafter's walk, or a point mass for a
copy), and every choice of how many drafts to verify depends only on the drafts before the cut (Gate.pick is a
stopping rule), so accept() emits tokens distributed exactly as plain sampling from the target rows; greedy emits the
argmax chain. tests/test_phase2_dflash_spec.py checks both.
"""
import json
import math
import os

import numpy as np
import torch

# Relative cost of a verify round with n drafts (n + 1 rows) vs a plain step, at context ctx. Verify rows run in the
# decode buckets W in {1, 16, 32, 64} (model.BUCKETS_W; 64 rows: a lone request's 63-node tree, spec r8), so 1..15
# drafts cost the 16-row bucket, 16..31 the 32-row one and 32..63 the 64-row one: flat inside a bucket. The W-row step grows with context faster than a plain one (every verify row reads
# its own keys: attention compute is W x), so the ratio comes per context from data/verify_cost.json, written by
# `tests/gpu_profile.py -k verify drafter` (window_spec.sh): {"ratio": {"<ctx>:<W>": step ms / W = 1 step ms},
# "draft": drafter round / plain step}, linear in ctx between measured contexts, clamped outside (ARCHITECTURE §8
# "spec perf"). Without the file: window_spec #1's numbers (before the per-row verify CTAs).
COPY_K, DRAFT_K = 31, 15
COST_FILE = os.environ.get('MG_VERIFY_COST') or os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data',
                                                              'verify_cost.json')  # (env: A/B windows)
DEFAULT_COSTS = {'ratio': {'512:16': 1.82, '512:32': 2.77, '131072:16': 2.64, '131072:32': 4.47}, 'draft': 0.29}


def load_costs(path=COST_FILE):
    """-> ({W: [(ctx, ratio)] ascending}, draft) from path, else DEFAULT_COSTS."""
    try:
        with open(path) as f:
            js = json.load(f)
    except (OSError, ValueError):
        js = DEFAULT_COSTS
    tab = {}
    for k, v in js['ratio'].items():
        ctx, w = (int(x) for x in k.split(':'))
        tab.setdefault(w, []).append((ctx, float(v)))
    return {w: sorted(p) for w, p in tab.items()}, float(js['draft'])


VERIFY, DRAFT = load_costs()


def verify_cost(n, ctx=0):
    """A verify step of n drafts at context ctx, in plain steps (n = 0: a plain step)."""
    if n == 0:
        return 1.0
    if n >= 32 and 64 not in VERIFY and 32 in VERIFY:  # spec r8: no measured 64-row bucket yet: linear in rows
        return verify_cost(31, ctx) + 2.0 * (verify_cost(31, ctx) - verify_cost(15, ctx))
    pts = VERIFY[16 if n < 16 or 32 not in VERIFY else 32 if n < 32 or 64 not in VERIFY else 64]
    if ctx <= pts[0][0]:
        return pts[0][1]
    for (c0, r0), (c1, r1) in zip(pts, pts[1:]):
        if ctx <= c1:
            return r0 + (r1 - r0) * (ctx - c0) / (c1 - c0)
    return pts[-1][1]


def cost(kind, n, ctx=0):
    return verify_cost(n, ctx) + (DRAFT if kind == "draft" else 0.0)


class Lookup:
    """Prompt lookup over prompt + generated ids. match(): the longest suffix (<= n tokens) that occurred earlier with a
    follower, most recent occurrence -> (j, len); the copied continuation starts at j. While the text keeps copying,
    the match just moves along."""

    def __init__(self, ids=(), n=32):
        self.n, self.a, self.L, self.last = n, np.zeros(max(1024, 2 * len(ids)), np.int64), 0, None
        self.extend(ids)

    def extend(self, ids):
        ids = np.asarray(ids, dtype=np.int64).reshape(-1)
        if self.L + len(ids) > len(self.a):
            self.a = np.concatenate((self.a[:self.L], np.zeros(max(len(self.a), len(ids)), np.int64)))
        self.a[self.L:self.L + len(ids)] = ids
        self.L += len(ids)

    def find(self, tail):
        a, L = self.a, self.L
        if L < 2 or not len(tail):
            return None, 0
        c, n = np.flatnonzero(a[:L - 1] == tail[-1]) + 1, 1
        while n < len(tail) and len(c):
            c2 = c[c > n]
            c2 = c2[a[c2 - n - 1] == tail[-n - 1]]
            if not len(c2):
                break
            c, n = c2, n + 1
        return (int(c[-1]), n) if len(c) else (None, 0)

    def match(self):
        if self.last is not None:
            L0, j, n = self.last
            dl = self.L - L0
            if dl == 0:
                return j, n
            if j is not None and j + dl < self.L and np.array_equal(self.a[j:j + dl], self.a[L0:self.L]):
                self.last = (self.L, j + dl, min(n + dl, self.n))
                return self.last[1:]
        self.last = (self.L, *self.find(self.a[max(0, self.L - self.n):self.L]))
        return self.last[1:]

    def span(self, j, k, stop=()):
        """Up to k ids from j (never past the end); ends at the first stop id."""
        d = self.a[j:min(j + k, self.L)].tolist()
        for i, t in enumerate(d):
            if t in stop:
                return d[:i + 1]
        return d


class Copy:
    """c[b] = EMA of P(next copied token kept | the ones before kept) per bucket b of the match length (1, 2-3, 4-7,
    8-15, 16+). shortcut: qwengine's priors; they adapt per request."""
    EDGES, PRIOR = (2, 4, 8, 16), (0.05, 0.2, 0.45, 0.7, 0.85)

    def __init__(self, ema=0.1, cost=cost):
        self.c, self.ema, self.cost = list(self.PRIOR), ema, cost

    def bucket(self, n):
        return sum(n >= e for e in self.EDGES)

    def best(self, b, mcap):
        """-> (m, expected tokens) for the m in 0..mcap copied drafts with the most expected tokens per unit cost."""
        tok = reach = 1.0
        best, bv, c = (0, 1.0), 1.0 / self.cost("copy", 0), self.c[b]
        for m in range(1, mcap + 1):
            reach *= c
            tok += reach
            if tok / self.cost("copy", m) > bv:
                best, bv = (m, tok), tok / self.cost("copy", m)
        return best

    def update(self, b, drafted, kept):
        for i in range(min(drafted, kept + 1)):
            self.c[b] += self.ema * ((i < kept) - self.c[b])


class Gate:
    """How many of the drafter's 15 drafts to verify, from conf_j = max softmax of the row d_j was drawn from (T = 1):
    a[b] = EMA of P(draft kept | drafts before it kept, conf in bin b). pick() is a stopping rule: widening from m
    drafts looks only at conf[0..m] (conf[m] depends on d_1..d_m, never on d_(m+1)), so the cut cannot select on the
    drafted tokens and sampling stays exact. It maximises E[tokens] - lam x cost (lam = the tokens per unit cost rounds
    have been yielding). gain: EMA of drafting rounds' tokens per unit cost; under 1 the drafter is skipped except
    for a probe every `probe` rounds (backing off to 128), so text that never drafts well pays almost nothing.
    PRIOR: spec_eval.py tau's greedy acceptance per bin (phase 2: edited target, 10 prompts, 1,383 anchors; bin 0
    had 9 samples: 0.05 kept). 85% of drafts fall in the top bin (conf >= 0.95) and are kept 99% of the time."""
    EDGES = (0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95)
    PRIOR = (0.05, 0.26, 0.38, 0.46, 0.67, 0.72, 0.75, 0.84, 0.99)

    def __init__(self, ema=0.05, probe=16, cost=cost):
        self.ema, self.probe, self.a, self.cost = ema, probe, list(self.PRIOR), cost
        self.gain, self.idle, self.here = 1.5, 0, 1.0

    def bin(self, c):
        return sum(c >= e for e in self.EDGES)

    def pick(self, conf, cap):
        n = min(cap, len(conf))
        lam = max(self.gain, 1.0)
        c = [self.cost("draft", w) for w in range(n + 1)]
        a = [self.a[self.bin(x)] for x in conf[:n]]
        m, here, tok0, r0, tm = 0, 1.0 - lam * c[0], 1.0, 1.0, 1.0
        while m < n:
            tok, reach, am = tok0, r0, a[m]
            for w in range(m + 1, n + 1):  # rows m.. use conf[m]'s bin
                reach *= am
                tok += reach
                if w == m + 1:
                    tok0, r0 = tok, reach
                if tok - lam * c[w] > here:
                    break
            else:
                break
            m += 1
            here, tm = tok0 - lam * c[m], tok0
        self.here = tm / c[m]
        return m

    def want(self):
        self.idle += 1
        if self.gain > 1.0 or self.idle >= self.probe:
            self.idle = 0
            return True
        return False

    def update(self, conf, m, kept, w=None):
        """w: drafts verified when not m (tree spec: the tree's nodes; the bins learn from the walk's first m)."""
        for i in range(min(m, kept + 1)):
            b = self.bin(conf[i])
            self.a[b] += self.ema * ((i < kept) - self.a[b])
        self.gain += 0.1 * ((1.0 + kept) / self.cost("draft", m if w is None else w) - self.gain)
        self.probe = 16 if self.gain > 1.0 else min(2 * self.probe, 128)


def accept_greedy(logits, draft):
    """logits [k+1, V], draft [k] -> the longest draft prefix equal to the row argmaxes, then the next row's argmax."""
    top = logits[:len(draft) + 1].argmax(-1).tolist()
    n = 0
    while n < len(draft) and top[n] == draft[n]:
        n += 1
    return list(draft[:n]) + [top[n]]


def probs(logits, temperature=1.0, top_p=1.0, top_k=0):
    """Target distribution per row [R, V]: temperature, top-k, then top-p (drop tokens whose exclusive cumulative
    probability exceeds p), renormalized. temperature > 0."""
    x = logits.float() / temperature
    if top_k and 0 < top_k < x.shape[-1]:
        kth = x.topk(top_k, -1)
        x = torch.full_like(x, float("-inf")).scatter_(-1, kth.indices, kth.values)
    p = torch.softmax(x, -1)
    if top_p and top_p < 1.0:
        s, i = p.sort(-1, descending=True)
        p = p.scatter(-1, i, s.masked_fill(s.cumsum(-1) - s > top_p, 0))
        p = p / p.sum(-1, keepdim=True)
    return p


def accept(p, draft, q=None, gen=None):
    """Exact speculative sampling. p [k+1, V] target probs; draft [k]; q [k, V] the drafts' laws (None: point masses,
    i.e. copies). Draft i is kept with prob min(1, p(d)/q(d)); at the first rejection the token is drawn from
    norm(max(p - q, 0)) and the round ends; all kept: a bonus from row k. -> emitted ids (1..k+1)."""
    out = []
    for i, d in enumerate(draft):
        pi = p[i]
        qd = 1.0 if q is None else float(q[i, d])
        if qd > 0 and float(torch.rand((), generator=gen)) * qd < float(pi[d]):
            out.append(int(d))
            continue
        if q is None:
            r = pi.clone()
            r[d] = 0
        else:
            r = (pi - q[i]).clamp_(min=0)
        if float(r.sum()) <= 0:  # p == q: the residual is empty, reachable only by rounding
            r = pi
        return out + [int(torch.multinomial(r, 1, generator=gen))]
    return out + [int(torch.multinomial(p[len(draft)], 1, generator=gen))]


class Spec:
    """One request's speculation. dr: a dflash2.Drafter shared by all requests (None: copies only).
    enabled=False (the request's `spec: false`) makes propose() return []. fixed=k: always k drafter drafts (no gate,
    no copy; offline measurements)."""

    def __init__(self, dr, prompt_ids, temperature=0.0, top_p=1.0, top_k=0, enabled=True, stop=(), fixed=None,
                 cost=cost):  # cost(kind, n, ctx)
        self.ctx = 0  # the request's context (the engine sets it each round): costs grow with it
        self.dr, self.enabled, self.stop, self.fixed = dr, enabled, tuple(stop), fixed
        self.cost = lambda kind, n: cost(kind, n, self.ctx)  # noqa: E731
        self.temperature, self.top_p, self.top_k = temperature, top_p, top_k
        self.look, self.copy, self.gate = Lookup(prompt_ids), Copy(cost=self.cost), Gate(cost=self.cost)
        self.st = dr.state() if dr is not None and enabled else None
        self.last = None  # (source, detail) of the last proposal, for commit()
        self.tree_n = 0   # tree spec: the engine sets the tree's node count when this request may verify a tree
        self.tree = None  # (parents, depths) of the last proposal when it is a tree (drafts in topological order)
        self.gram = None  # grammar.Drafts of this round's grammar state (the engine sets it; None: unconstrained)
        self.tcap = 63      # spec r8: tree nodes this round may take (rows = nodes + 1 must fit the reserved pages)
        self.adapt = False  # spec r5: calibrated tree values (+ the per-round 15 / 31 cut when tree_n > 15); greedy
        self.cal = True  # spec r7: adapt with calibrated values (greedy); False: the cut alone (T > 0, MG_SPEC_ADAPT_T)

    def prefill(self, taps=None, c=None):
        if self.st is not None:
            self.dr.extend(self.st, taps, c)

    def prep(self, x0, left=None):
        """A round's start: the anchor joins the copy source; the copy match and its best width; the drafter go /
        no-go. -> (wants a drafter round, plan)."""
        self.last = self.tree = None
        self.look.extend([x0])
        cap = COPY_K if left is None else min(COPY_K, left - 1)
        self.tcap = TREE_MAX if left is None else min(TREE_MAX, left - 1)
        if not self.enabled or cap <= 0:
            return False, None
        j, n = self.look.match()
        copy = (0, 1.0)
        if j is not None:
            copy = self.copy.best(self.copy.bucket(n), min(cap, len(self.look.span(j, cap))))
        plan = (cap, j, n, copy)
        # a copy expected to beat what drafter rounds have been yielding skips the drafter
        strong = copy[0] and copy[1] / self.cost("copy", copy[0]) >= max(self.gate.gain, 1.0)
        return self.st is not None and (bool(self.fixed) or (not strong and self.gate.want())), plan

    def propose(self, x0, left=None, gen=None):
        """Drafts after the anchor x0 -> (ids, q): q [k, V] when sampling (point-mass rows for copied ids), else None."""
        go, plan = self.prep(x0, left)
        d = self.dr.draft(self.st, x0, min(self.fixed or DRAFT_K, plan[0]), self.temperature, gen) if go else None
        return self.take(d, plan)

    def take(self, d, plan):
        if plan is None:
            return [], None
        cap, j, n, copy = plan
        if d is not None:
            m = len(d.ids) if self.fixed else self.gate.pick(d.conf, min(DRAFT_K, cap))
            self.last = ("draft", d, m)
            drf = self.cost("draft", 0) - self.cost("copy", 0)  # the drafter round is paid either way
            if m and (self.fixed or self.gate.here >= copy[1] / (self.cost("copy", copy[0]) + drf)):
                if self.tree_n and d.z is not None and not self.fixed:  # tree spec: the lattice's best nodes
                    cut = (lambda v: adapt_cut(v, self.ctx)) if self.adapt and self.tree_n > 15 else None
                    ids, par, dep = tree(d.cand, d.z, min(self.tree_n, self.tcap), gram=self.gram,
                                         cal=CAL_W if self.adapt and self.cal else None, cut=cut)
                    self.tree = (par, dep)
                    return ids, None
                ids = d.ids[:m]
                if not self.fixed and copy[0] > m and self.look.span(j, m) == ids:
                    # the drafts are the copy's start: verify its continuation after them (point masses)
                    ids = (ids + self.look.span(j + m, copy[0] - m, self.stop))[:cap]
                return ids, self._q(d, m, ids)
            self.last = ("draft", d, 0)
        if copy[0]:
            ids = self.look.span(j, copy[0], self.stop)
            self.last = ("copy", self.copy.bucket(n), len(ids))
            return ids, self._q(None, 0, ids)
        if self.gram is not None:  # jump-forward: the tokens the grammar forces next, verified as point masses
            ids = self.gram.jump(self.gram.root, min(cap, DRAFT_K))
            if ids:
                self.last = ("jump", len(ids))
                return ids, self._q(None, 0, ids)
        return [], None

    def _q(self, d, m, ids):
        if self.temperature <= 0:
            return None
        q = torch.zeros(len(ids), self.dr.head_w.shape[0] if self.dr is not None else 202048)
        if m:
            q[:m] = d.dense(q.shape[1])[:m]
        q[torch.arange(m, len(ids)), torch.tensor(ids[m:], dtype=torch.long)] = 1.0
        return q

    def accept(self, logits, draft, q=None, gen=None):
        if self.temperature <= 0:
            return accept_greedy(logits, draft)
        return accept(probs(logits, self.temperature, self.top_p, self.top_k), draft, q, gen)

    def commit(self, taps, draft, out, c=None):
        """After a verify: taps [k+1, 5 x 6656] of its rows (anchor first; or c, their projected rows). taps = c =
        None: the caller keeps the drafter context itself (engine.py: the sequence's drafter ring)."""
        kept = len(out) - 1
        if self.st is not None and (taps is not None or c is not None):
            self.dr.extend(self.st, None if taps is None else taps[:kept + 1], None if c is None else c[:kept + 1])
        self.look.extend(out[:-1])  # the bonus is the next anchor: propose() adds it
        if self.last is None:
            return
        if self.last[0] == "jump":
            return
        if self.last[0] == "copy":
            self.copy.update(self.last[1], self.last[2], kept)
        elif self.tree is not None:
            d, m = self.last[1], self.last[2]
            self.gate.update(d.conf, min(m, len(d.conf)), kept, w=len(draft))
        else:
            d, m = self.last[1], self.last[2]
            self.gate.update(d.conf, m, kept)


# ------------------------------------------------------------------------------------------------------- tree drafts
# Tree speculation (ARCHITECTURE §8 "tree spec"): the drafter's lattice already scores every row's 16 candidates
# after each candidate of the row before, so several paths cost no extra drafter work; on the dense target a verify
# row is nearly free (16 rows 1.06x a plain step, 32 rows 1.23x), so the verify takes the best n nodes of the lattice
# instead of one path. MG_TREE = the tree's largest node count (31, default: 32 rows, sized per step by tree_size;
# 15: always the 16-row bucket); 0 = linear drafts.
TREE = int(os.environ.get("MG_TREE", "15"))  # window decode: 31 at B=1 lost prose 183->171, reasoning 488->441
# Tree rows stay on the per-row coop kernels at every context (the 8-warp verify kernel shares K / V tiles across
# rows, so it can't take per-row ancestor masks): window spec #2's 1.50x (128k) / 3.57x (1M) W=16 verify instead of
# the verify kernel's 1.30x / 2.60x. Past MG_TREE_CTX linear drafts on the verify kernel are worth more.
TREE_CTX = int(os.environ.get("MG_TREE_CTX", 1 << 19))
# decode r4: tree size by batch and context. 31 nodes keep ~15% more tokens per round than 15 (offline, tilted to
# live acceptance, ARCHITECTURE §8 "tree spec": code 4.14 / 3.57, prose 3.09 / 2.72, tools 6.29 / 5.27, reasoning
# 6.50 / 5.65), so the 32-row verify pays while its round costs <= TREE31_GAIN x the 16-row one. Round = drafter +
# verify + sampler / extend / host (ROUND_REST, window spec #3's ~1.45 ms of a 10.9 ms step). B = 1 short
# (verify_cost.json 1.227 vs 1.059): 1.12x, 31 (window PF+tree: code 250 vs 225 tok/s); the ratio passes 1.15 near 9k
# keys. B >= 2: 15 (32-row buckets of several requests run the batched GEMMs at T = 64+: window PF+tree, 31 nodes
# lost batched).
TREE31_GAIN = float(os.environ.get("MG_TREE31_GAIN", "1.15"))
ROUND_REST = 0.134
# spec r8: MG_TREE=63 lets a lone adaptive request build 63 nodes (the 64-row bucket, B = 1 only: model.Cuda.wide),
# which adapt_cut cuts to 15 / 31 / 63 per round by expected tokens per round cost. Offline (spec r7's live-round
# replay): 63 calibrated nodes keep code 5.64 tokens per round vs 5.17 for r5's 31 + cut.
TREE_MAX = 63


def tree_size(B, ctx, cap=None, adapt=False, wide=False):
    """Draft-tree nodes for a request decoding with B - 1 others at context ctx (cap: the largest, TREE). adapt (spec r5,
    a lone greedy request): 31, which Spec.take cuts back to 15 per round unless adapt_cut says the 32-row verify pays;
    spec r8: 63 when cap >= 63 and the 64-row bucket exists (wide), cut to 15 / 31 / 63."""
    cap = TREE if cap is None else cap
    if adapt and cap and B == 1:
        return 63 if cap >= 63 and wide else 31
    if cap < 31 or B > 1:
        return min(cap, 15)
    r = (verify_cost(31, ctx) + DRAFT + ROUND_REST) / (verify_cost(15, ctx) + DRAFT + ROUND_REST)
    return 31 if r <= TREE31_GAIN else 15


# spec r5 (ARCHITECTURE §8 "spec r5"): calibrated node values and a per-round tree size. The best-first tree is the
# n-node subtree with the largest expected tokens when node values are the true acceptance log-probabilities, so its
# only levers are calibration and n. CAL_W: logistic P(candidate == the target's token | its parent was), on per-edge
# features (cal_logp), fitted by `spec_eval.py adapt` on every greedy recording's lattice (leave-one-prompt-out gives
# the same tokens per round). The cut then verifies 31 nodes only in rounds whose calibrated expected tokens per
# round-cost beat 15 nodes' (flat lattices, where the extra nodes hold real mass), else 15. Offline (adapt, tilted to
# window host's live tokens per round by the drafter's own predicted length, B = 1 greedy): code 262 -> 267, prose
# 183 -> 192, tools 400 -> 411, reasoning 471 -> 480 tok/s; T > 0 rounds keep the uncalibrated shape (z carries the
# target's noise, which the fit never saw). MG_SPEC_ADAPT=1 turns it on (default off until a window measures it).
ADAPT = os.environ.get("MG_SPEC_ADAPT", "1") == "1"  # window spec5: code 259->266, prose 185->192, tools 397->441, B8 586->603
# spec r7: sampled (T > 0) lone requests get the same 31-node tree + per-round 15 / 31 cut, on the uncalibrated values
# (z carries the target's noise, which CAL_W never saw). Live-round replay of the greedy recordings: cut 31 vs 15 nodes
# +4-14% tokens per round at ~equal tok/s greedy; T = 1 can't be replayed offline (no coupled noise), so the window decides.
ADAPT_T = os.environ.get("MG_SPEC_ADAPT_T", "0") == "1"
CAL_W = (0.7733, 0.0595, 0.0022, 0.4045, -0.9404, 0.5733, 0.2973, -0.2861, 1.0389)  # spec_eval.py adapt (8 + bias)
if os.environ.get('MG_CAL_W'):  # (a retrained drafter's own fit, comma-separated: train/eval_accept.py --out + adapt)
    CAL_W = tuple(float(x) for x in os.environ['MG_CAL_W'].split(','))
# extra per-round host + extend of a 32-row tree vs a 16-row one, in plain steps (window decode: extend 0.456 vs
# 0.34 ms, host 0.779 vs 0.711, of a 10.6 ms step)
TREE31_REST = 0.017
# spec r8 [e]: extra per-round host / extend / sampler of a 64-row tree vs a 32-row one, in plain steps (tree build ~0.27
# -> ~0.55 ms, the extend's 64 rows ~+0.1, the sampler's ~+0.05, of a 10.6 ms step); the window's MG_SPEC_STATS measure it
TREE63_REST = float(os.environ.get("MG_TREE63_REST", "0.04"))


def cal_feats(z):
    """z [k, 16, 16] lattice scores -> per-edge features [k, 16, 16, 8] (row j after parent a, candidate c): lp = log
    softmax(z[j, a])[c], lp x depth, depth (j / 15), c is the head's top candidate (cand rows are sorted,
    kref.selector_top), the row's entropy, p, c is the row's argmax, log(1 + c)."""
    L = torch.log_softmax(z.float(), -1)
    p = L.exp()
    k = L.shape[0]
    d = (torch.arange(k, dtype=torch.float32) / 15.0).view(k, 1, 1).expand_as(L)
    rank = torch.arange(16, dtype=torch.float32).expand_as(L)
    ent = (-(p * L).sum(-1, keepdim=True)).expand_as(L)
    return torch.stack([L, L * d, d, (rank == 0).float(), ent, p, (L == L.amax(-1, keepdim=True)).float(),
                        torch.log1p(rank)], -1)


def cal_logp(z, w=CAL_W):
    """-> calibrated log P(edge kept | parent kept) [k, 16, 16]: logistic over cal_feats with weights w (8 + bias),
    summed term by term (the host builds a tree every round; == cal_feats(z) @ w[:-1] + w[-1] up to rounding)."""
    w = [float(x) for x in w]
    L = torch.log_softmax(z.float(), -1)
    p = L.exp()
    k = L.shape[0]
    d = torch.arange(k, dtype=torch.float32).view(k, 1, 1) / 15.0
    ent = -(p * L).sum(-1, keepdim=True)
    col = torch.log1p(torch.arange(16, dtype=torch.float32)) * w[7]
    col[0] += w[3]
    x = L * (w[0] + w[1] * d) + (w[2] * d + w[4] * ent + w[8]) + w[5] * p + col + w[6] * (L == L.amax(-1, keepdim=True))
    return torch.nn.functional.logsigmoid(x)


def round_cost(n, ctx=0):
    """A B = 1 tree round of n nodes in plain steps: drafter + verify + sampler / extend / host."""
    return verify_cost(n, ctx) + DRAFT + ROUND_REST + (TREE31_REST if n > 15 else 0.0) + (TREE63_REST if n > 31 else 0.0)


def adapt_cut(val, ctx=0):
    """val: -(calibrated path log-probability) of the nodes in pop order (best first) -> how many to verify: the first
    15, 31 or 63 (spec r8; a shorter list: all of it in that bucket), whichever has the most expected tokens (1 + the
    expected kept count) per round cost."""
    if len(val) <= 15:
        return len(val)
    pr = [math.exp(-v) for v in val]
    best, br = 15, (1.0 + sum(pr[:15])) / round_cost(15, ctx)
    for s in (31, 63):
        m = min(s, len(val))
        if m <= best:
            break
        r = (1.0 + sum(pr[:m])) / round_cost(s, ctx)
        if r > br:
            best, br = m, r
    return best


def tree(cand, S, n, chain=(), z=None, gram=None, cal=None, cut=None):
    """Best-first draft tree. cand [k, 16] row j's candidate ids, S [k, 16, 16] (S[j, a, c]: row j's score of candidate
    c after row j - 1's candidate a; row 0 reads S[0, 0]); z: the same scores perturbed (T > 0: S / T + the target's
    Gumbel noise of each step, dflash2.coupled_u), else S. A node's value = the sum of log softmax(z) along its path,
    so a node never outranks its parent: popping the n best puts parents first. chain: ids verified first as a path
    from the anchor (a prompt-lookup copy); lattice nodes equal to one of its nodes merge into it.
    gram: a grammar.Drafts (host + tools spec): candidates the grammar refuses after their path are skipped, nothing
    grows past the turn's end, and every node is followed at once by its one-token-mask run (tokens the sampler must
    pick, at the node's value; xgrammar's forced-string tokenization is not inserted: it splits text unlike the model
    and took the rows of the model's own path, ARCHITECTURE §8); the root's run comes first. Sets gram.states (anchor
    first, then the returned nodes in order): each row's grammar state, whose mask the sampler applies.
    cal: CAL_W-shaped weights: node values from cal_logp instead of log softmax (spec r5). cut: f(values of the popped
    nodes, best first, as -log-probabilities) -> m: keep the first m (a subtree: parents pop before children).
    -> (ids [m], parent [m] (-1 = the anchor), depth [m]) with m <= n, topologically ordered."""
    import heapq
    ids, par, dep, at, val, st = [], [], [], {}, [], []

    def add(t, p, v, s):
        at[(p, t)] = node = len(ids)
        ids.append(t); par.append(p); dep.append(0 if p < 0 else dep[p] + 1); val.append(v); st.append(s)
        if gram is not None:  # the tokens the grammar forces after it, right below it
            for f in gram.jump(s, n - len(ids), exact=True):
                if (len(ids) - 1, f) in at:
                    break
                s = gram.child(s, f)
                at[(len(ids) - 1, f)] = len(ids)
                ids.append(f); par.append(len(ids) - 2); dep.append(dep[-1] + 1); val.append(v); st.append(s)
        return node

    def state(p, t):  # (gram: the state after token t below node p, None if refused)
        return gram.child(gram.root if p < 0 else st[p], t)
    prev = -1
    for t in list(chain)[:n]:  # (chain nodes rank first)
        t = int(t)
        if (prev, t) not in at:
            s = state(prev, t) if gram is not None else None
            if gram is not None and s is None or len(ids) >= n:
                break
            add(t, prev, 0.0, s)
        prev = at[(prev, t)]
    if gram is not None and not ids and (f := gram.jump(gram.root, 1, exact=True)):  # the root's forced run
        add(f[0], -1, 0.0, state(-1, f[0]))
    if cand is not None and len(cand) and len(ids) < n:
        zz = S if z is None else z
        L = (cal_logp(zz, cal) if cal is not None else torch.log_softmax(zz.float(), -1)).tolist()
        cand = cand.tolist()
        k = len(cand)
        heap = [(-v, 0, c, -1) for c, v in enumerate(L[0][0])]  # (-value, row, candidate, parent tree node)
        heapq.heapify(heap)
        while heap and len(ids) < n:
            nv, j, c, p = heapq.heappop(heap)
            node = at.get((p, cand[j][c]))
            if node is None:
                s = None
                if gram is not None and (s := state(p, cand[j][c])) is None:
                    continue  # the grammar refuses it: never sampled, nor anything below it
                node = add(cand[j][c], p, nv, s)
            if j + 1 < k and not (gram is not None and st[node].done):  # (nothing follows the turn's end)
                for c2, v in enumerate(L[j + 1][c]):
                    heapq.heappush(heap, (nv - v, j + 1, c2, node))
    if cut is not None:
        m = cut(val)
        del ids[m:], par[m:], dep[m:], val[m:], st[m:]
    # depth-first order, best child first: the likeliest path takes rows 1, 2, ... (row == depth), so a kept path
    # along it needs no K / V move (model.tree_move)
    kids = {}
    for i in sorted(range(len(ids)), key=lambda i: val[i]):
        kids.setdefault(par[i], []).append(i)
    order, stack = [], list(reversed(kids.get(-1, [])))
    while stack:
        i = stack.pop()
        order.append(i)
        stack += reversed(kids.get(i, []))
    new = {o: r for r, o in enumerate(order)}
    if gram is not None:
        gram.states = [gram.root] + [st[o] for o in order]
    return [ids[o] for o in order], [new[par[o]] if par[o] >= 0 else -1 for o in order], [dep[o] for o in order]


def tree_accept(par, ids, target):
    """The nodes kept when target(i) gives the target's own token after node i (i = -1: the anchor): from the anchor,
    follow the child equal to the target's token while there is one. -> kept node indices (a path, in order)."""
    kids = {}
    for i, p in enumerate(par):
        kids.setdefault(p, {})[ids[i]] = i
    path, node = [], -1
    while True:
        nxt = kids.get(node, {}).get(target(node))
        if nxt is None:
            return path
        path.append(nxt)
        node = nxt
