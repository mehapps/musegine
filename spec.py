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
import numpy as np
import torch

# Relative cost of a verify round with n drafts (n + 1 rows) vs a plain step [e, §8]: a dense step is memory-bound, so
# 16 rows cost ~1.2 plain steps; copies verify up to COPY_K drafts (32 rows) on the same line. A drafter round adds
# DRAFT (~2.4 GB of reads vs ~15 GB a step). shortcut: estimates; window B measures them (qwengine's learned VER/FIT).
COPY_K, DRAFT_K = 31, 15
STEP = tuple(1.0 + 0.2 * n / 15 for n in range(COPY_K + 1))
DRAFT = 0.16


def cost(kind, n):
    return (STEP[n] if n else 1.0) + (DRAFT if kind == "draft" else 0.0)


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

    def update(self, conf, m, kept):
        for i in range(min(m, kept + 1)):
            b = self.bin(conf[i])
            self.a[b] += self.ema * ((i < kept) - self.a[b])
        self.gain += 0.1 * ((1.0 + kept) / self.cost("draft", m) - self.gain)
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
                 cost=cost):
        self.dr, self.enabled, self.stop, self.fixed, self.cost = dr, enabled, tuple(stop), fixed, cost
        self.temperature, self.top_p, self.top_k = temperature, top_p, top_k
        self.look, self.copy, self.gate = Lookup(prompt_ids), Copy(cost=cost), Gate(cost=cost)
        self.st = dr.state() if dr is not None and enabled else None
        self.last = None  # (source, detail) of the last proposal, for commit()

    def prefill(self, taps=None, c=None):
        if self.st is not None:
            self.dr.extend(self.st, taps, c)

    def prep(self, x0, left=None):
        """A round's start: the anchor joins the copy source; the copy match and its best width; the drafter go /
        no-go. -> (wants a drafter round, plan)."""
        self.last = None
        self.look.extend([x0])
        cap = COPY_K if left is None else min(COPY_K, left - 1)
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
        if self.last[0] == "copy":
            self.copy.update(self.last[1], self.last[2], kept)
        else:
            d, m = self.last[1], self.last[2]
            self.gate.update(d.conf, m, kept)
