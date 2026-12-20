"""Speculative decoding on the torch path: spec.py's acceptance and policies, spec_eval's cached ref.py target.

- the cached target (spec_eval.Target: ref.run_layer's math with a KV cache, verify + truncate) == ref.forward, and
  its taps are the residual after each tap layer (dflash2's TAP SPEC), incl. a global (NoPE, NVFP4-KV) layer and the
  2,048-token window;
- greedy speculative decoding (real drafter + copies + the gate) emits plain greedy's tokens, token for token, with a
  4-layer ref.py target (real weights);
- accept() preserves the target distribution (chi-square on a toy Markov vocab, drafter and copy drafts);
- Gate.pick is a stopping rule; Lookup finds the most recent longest match.
The weight-backed tests are skipped without the checkpoints."""
import math
import os

import pytest
import torch

import dflash2
import ref
import spec
import spec_eval

weights = pytest.mark.skipif(not (os.path.isdir(dflash2.TARGET) and os.path.exists(os.path.join(dflash2.PATH,
                                                                                                "model.safetensors"))),
                             reason="target / drafter weights not present")
EDIT = os.path.expanduser("~/llm/models/Muse-Glimmer-1.5-30B-Uncensored-edit/abliteration_edit.safetensors")


@pytest.fixture(scope="module")
def ck():
    torch.set_num_threads(4)
    return ref.Checkpoint.from_dir(dflash2.TARGET)


def opts():
    return ref.Opts(**ref.TRAINED, edit=ref.load_edit(EDIT) if os.path.exists(EDIT) else {})


def opts_exact():
    """The edit, no activation / KV quantization. With the trained W4A4 dynamic act quant the CPU reference is not
    row-count invariant: BLAS sums in an order that depends on the rows per call, ~1e-7 differences flip e2m1
    roundings, and logits move by up to ~1 (random ids, 4 layers). The GPU kernels are row-invariant by rule (§6);
    here the strict checks run the unquantized math, and the trained path is checked at equal grouping."""
    return ref.Opts(edit=opts().edit)


def _ref_rows(ck, seq, o, layers, taps, rows):
    """ref.forward's body (ref.embed, ref.run_layer, ref.final_hidden) keeping the last rows' hidden + the taps."""
    x = ref.embed(ck, seq)
    cs = ref.text_rope(len(seq))
    snap = {}
    for i in range(layers):
        ref.run_layer(ref.load_layer(ck, i), i, x, o, cs)
        if i in taps:
            snap[i] = x[-rows:].clone()
    return ref.final_hidden(ck, x[-rows:]), torch.cat([snap[i] for i in taps], -1)


@weights
def test_cached_target_is_ref_forward(ck):
    """Chunked prefill past the window, a verify of 16 rows, truncate to 3 kept, another verify: logits == ref's over
    the kept sequence, taps == the residual after layers 1 and 3. Then the trained recipe (act quant, NVFP4 global
    KV) at equal grouping: bit for bit."""
    g = torch.Generator().manual_seed(0)
    ids = torch.randint(0, 200000, (2100,), generator=g).tolist()
    o = opts_exact()
    tg = spec_eval.Target(ck, o, layers=4, taps=(1, 3))
    kv = tg.new()
    tg.run([(kv, ids[:2000])], rows=1)
    tg.run([(kv, ids[2000:2084])], rows=1)
    tg.run([(kv, ids[2084:2100])])
    spec_eval.Target.truncate(kv, 2084 + 3)
    v2 = torch.randint(0, 200000, (16,), generator=g).tolist()
    lg, taps = tg.run([(kv, v2)])[0]
    h, want_taps = _ref_rows(ck, torch.tensor(ids[:2087] + v2), o, 4, (1, 3), 16)
    want = tg.head(h)
    err, terr = float((lg - want).abs().max()), float((taps - want_taps).abs().max() / want_taps.abs().max())
    print("max |logit diff|", err, "max |tap diff| / max", terr)
    assert err < 1e-3 and torch.equal(lg.argmax(-1), want.argmax(-1)) and terr < 1e-5
    o = opts()
    tg = spec_eval.Target(ck, o, layers=4, taps=(1, 3))
    lg, taps = tg.run([(tg.new(), ids[:300])])[0]
    h, want_taps = _ref_rows(ck, torch.tensor(ids[:300]), o, 4, (1, 3), 300)
    assert torch.equal(lg, tg.head(h)) and torch.equal(taps, want_taps)


def _plain_greedy(tg, ids, n):
    kv, out = tg.new(), []
    lg, _ = tg.run([(kv, ids)], rows=1)[0]
    out.append(int(lg[-1].argmax()))
    while len(out) < n:
        lg, _ = tg.run([(kv, out[-1:])])[0]
        out.append(int(lg[-1].argmax()))
    return out


@weights
def test_greedy_spec_equals_plain_greedy(ck):
    """A 4-layer ref.py target (taps from its layers), the real drafter, copies (a repetitive prompt) and the gate:
    the speculative output is plain greedy's, token for token, and some rounds keep drafts."""
    tg = spec_eval.Target(ck, opts_exact(), layers=4, taps=(0, 1, 2, 3, 3))
    dr = dflash2.Drafter(target=ck, head=(tg.head.w, tg.head.s))
    ids = ([200000] + list(range(1000, 1040)) * 3)
    n = 24
    want = _plain_greedy(tg, ids, n)
    sp = spec.Spec(dr, ids)
    kv = tg.new()
    lg, taps = tg.run([(kv, ids)], rows=1)[0]
    sp.prefill(taps)
    out, kept = [int(lg[-1].argmax())], []
    while len(out) < n:
        d, q = sp.propose(out[-1], left=n - len(out))
        lg, taps = tg.run([(kv, out[-1:] + d)])[0]
        got = sp.accept(lg, d, q)
        spec_eval.Target.truncate(kv, len(ids) + len(out) + len(got) - 1)
        sp.commit(taps, d, got)
        kept.append(len(got) - 1)
        out += got
    print("rounds", len(kept), "kept", kept)
    assert out[:n] == want and len(kept) < n - 1


def _toy(V, seed):
    g = torch.Generator().manual_seed(seed)
    P = torch.softmax(torch.randn(V + 1, V, generator=g) * 1.5, -1)  # target: P[prev] (row V: the start)
    Q = torch.softmax(torch.randn(V + 1, V, generator=g) * 1.5, -1)  # drafter: Q[prev]
    return P, Q


@pytest.mark.parametrize("mode", ["drafter", "copy"])
def test_accept_preserves_the_target_distribution(mode):
    """Speculative decoding of 3 tokens from a toy Markov target (V = 4) with drafts from a different Markov drafter
    (or fixed 'copied' point masses): the empirical law of the 3-token outputs matches the target's (chi-square)."""
    V, N, k = 4, 30000, 3
    P, Q = _toy(V, 1)
    gen = torch.Generator().manual_seed(2)
    counts = torch.zeros(V, V, V)
    for _ in range(N):
        out = []
        while len(out) < 3:
            prev = out[-1] if out else V
            d, q, x = [], [], prev
            for _ in range(k):
                if mode == "drafter":
                    row = Q[x]
                    x = int(torch.multinomial(row, 1, generator=gen))
                    q.append(row)
                else:
                    x = (x + 1) % V  # a deterministic copy span
                d.append(x)
            rows = torch.stack([P[prev]] + [P[t] for t in d])  # target row i conditions on the ids before it
            out += spec.accept(rows, d, torch.stack(q) if q else None, gen)
        counts[out[0], out[1], out[2]] += 1
    want = P[V][:, None, None] * P[:V][:, :, None] * P[:V][None]  # P(a) P(b|a) P(c|b)
    want = want * N
    chi2 = float(((counts - want) ** 2 / want).sum())
    dof = V ** 3 - 1
    z = (chi2 - dof) / math.sqrt(2 * dof)
    print(mode, "chi2", chi2, "dof", dof, "z", z)
    assert z < 4.0


def test_accept_greedy_is_the_argmax_chain():
    lg = torch.tensor([[0, 5, 1.0], [3, 0, 1], [0, 0, 9], [1, 2, 0]])
    assert spec.accept_greedy(lg, [1, 0, 2]) == [1, 0, 2, 1]
    assert spec.accept_greedy(lg, [1, 2, 2]) == [1, 0]
    assert spec.accept_greedy(lg, []) == [1]


def test_gate_pick_is_a_stopping_rule():
    """The width picked from conf depends on conf[0..m] only: changing the rows after the cut never changes it."""
    g = torch.Generator().manual_seed(3)
    gate = spec.Gate()
    for _ in range(300):
        conf = torch.rand(15, generator=g).tolist()
        m = gate.pick(conf, 15)
        for _ in range(3):
            alt = conf[:m + 1] + torch.rand(14 - m, generator=g).tolist() if m < 14 else conf
            assert gate.pick(alt, 15) == m


def test_lookup_most_recent_longest_match():
    lk = spec.Lookup([5, 1, 2, 3, 9, 1, 2, 3, 7, 4, 1, 2])
    j, n = lk.match()
    assert (j, n) == (7, 2) and lk.span(j, 3) == [3, 7, 4]  # ..1 2 -> the most recent earlier "1 2" (then 3 7 4)
    lk.extend([3])
    assert lk.match() == (8, 3) and lk.span(8, 5, stop=(4,)) == [7, 4]
