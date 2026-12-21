"""The phase 2 KL gate on CPU (ARCHITECTURE §10.4): the engine's torch path (model.py, built from tests/kref.py) vs
ref.py with the same NVFP4 weights run as trained (dynamic W4A4 MLP, NVFP4 global KV) and the same runtime edit, on
the oracle prompts (data/prompts.pt, all <= 1.6k tokens). Teacher-forced logits at every text position (a position
whose next token is a media pad / stamp / delimiter is never sampled and is not scored, as data/level2.json).
Rule (phase 2, §10.4): a self-noise band from ref.py run with its embeddings nudged by ±1 bf16 ulp under 8 seeds,
each vs plain ref; per prompt the engine passes if mean KL <= 1.05 x the largest seed mean, max KL <= the largest seed
max, and top-1 >= the smallest seed top-1 - 2 points. (W4A4 activations make the absolute qwengine thresholds
unreachable for any arithmetic that differs from ref in one rounding.)
Informational: both chains against the BF16 + edit oracle (data/oracle_bf16_edit.pt, top-256: KL over the oracle's
top 256), and the engine's ViT features vs ref.vision.
The engine runs every prompt in one step (weights read once per pass), 'license' in two chunks (1024 + rest).
Intermediate results are cached in data/kl_*.pt (git-ignored), so a rerun only redoes what is missing.
Long prompts (TAIL: 'long16k', 16.5k tokens) are scored on their last TAIL positions only ([T, V] fp32 logits of the
whole prompt would be 13 GB): the ref pass keeps logits of those rows. `--ref-only` stops after the ref pass (the
GPU window's fp8 gate scores the engine there: tests/gpu_window_a_engine.py step kl8).

    nice -n 19 .venv/bin/python tests/kl_gate.py [prompt names] [--stock] [--ref-only]   (MG_MODEL, MG_EDIT)
    nice -n 19 .venv/bin/python tests/kl_gate.py long16k --ref-only     # fp8 gate prep: ~8 h on 4 threads, < 11 GB
    MG_ATTN_FP8=1 nice -n 19 .venv/bin/python tests/kl_gate.py           # fp8 prefill attention emulated (kref)
"""
import json
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import kvpool  # noqa: E402
import model  # noqa: E402
import ref  # noqa: E402
from chat.tok import IMAGE_END, IMAGE_START, VID_END, VID_START  # noqa: E402
from engine import MODEL_DIR  # noqa: E402

MEAN_X, TOP1_PTS, SEEDS = 1.05, 0.02, tuple(range(1, 9))  # the phase 2 noise-band rule (ARCHITECTURE §10.4)
EDIT = os.environ.get('MG_EDIT', os.path.expanduser(
    '~/llm/models/Muse-Glimmer-1.5-30B-Uncensored-edit/abliteration_edit.safetensors'))
CHUNK1 = 1024
TAIL = {'long16k': 2048}  # scored positions of a long prompt: its last TAIL (the answer needs the long context)


def tail_from(p):
    """First scored position of prompt p (0: every position)."""
    return max(0, len(p['ids']) - TAIL[p['name']]) if p['name'] in TAIL else 0


def text_positions(ids):
    inside, depth = torch.zeros(len(ids), dtype=torch.bool), 0
    for i, x in enumerate(ids.tolist()):
        depth += x in (IMAGE_START, VID_START)
        inside[i] = depth > 0
        depth -= x in (IMAGE_END, VID_END)
    return torch.cat([~inside[1:], torch.tensor([True])])


def kl_top1(a, b, rows=256):
    """Per-row KL(a || b) and top-1 agreement, in row chunks (bounds the [n, V] temporaries)."""
    ks, ts = [], []
    for i in range(0, len(a), rows):
        x, y = a[i:i + rows], b[i:i + rows]
        la, lb = x.log_softmax(-1), y.log_softmax(-1)
        ks.append((la.exp() * (la - lb)).sum(-1))
        ts.append((x.argmax(-1) == y.argmax(-1)).float())
    return torch.cat(ks), torch.cat(ts)


def kl_oracle(o, b, i):
    """KL(oracle || b) over the oracle's top 256 at position rows i (the mass outside them is left out)."""
    lo = o['top_logits'][i] - o['logsumexp'][i, None]
    lb = b.log_softmax(-1).gather(1, o['top_ids'][i].long())
    return (lo.exp() * (lo - lb)).sum(-1)


def nudge(x, seed):
    """±1 bf16 ulp on every element, signs from seed (inkgine / qwengine's self-noise)."""
    ulp = (x.abs().clamp_min(1e-30).log2().floor() - 7).exp2()
    return x + ulp * (torch.randint(0, 2, x.shape, generator=torch.Generator().manual_seed(seed)) * 2 - 1)


def ref_pass(ck, prompts, opts, tag):
    """ref.py logits per prompt (fp32 [T, V]), cached in data/kl_ref_<name>_<tag>.pt, and the self-noise band: ref with
    its embeddings (media rows included) nudged by each of SEEDS vs plain ref, at text positions, cached in
    data/kl_noise_<tag>.json. One layer load serves every prompt and chain.
    -> (path(p), noise {name: {seed: stats}})."""
    path = lambda p: os.path.join(ROOT, 'data', f'kl_ref_{p["name"]}_{tag}.pt')  # noqa: E731
    npath = os.path.join(ROOT, 'data', f'kl_noise_{tag}.json')
    noise = json.load(open(npath)) if os.path.exists(npath) else {}
    chains = [(p, None) for p in prompts if not os.path.exists(path(p))]
    chains += [(p, s) for p in prompts for s in SEEDS if str(s) not in noise.get(p['name'], {})]
    if chains:
        t0 = time.time()
        feats = {p['name']: ref.media_features(ck, p, opts) for p, _ in chains}
        xs = {}
        for p, s in chains:
            x = ref.embed(ck, p['ids'], feats[p['name']])
            xs[p['name'], s] = x if s is None else nudge(x, s)
        cs = ref.text_rope(max(len(p['ids']) for p, _ in chains))
        for i in range(ref.LAYERS):
            W = ref.load_layer(ck, i)
            for x in xs.values():
                ref.run_layer(W, i, x, opts, cs)
            del W
            ck._maps = {}  # (drop the mmap: its touched pages would count toward RSS)
            print(f'ref layer {i} {time.time() - t0:.0f}s ({len(xs)} chains)', flush=True)
        head = ref.LMHead(ck)
        for p, s in sorted(chains, key=lambda c: c[1] is not None):  # bases first: the seeds compare against them
            t0 = tail_from(p)  # (long prompts: logits of the scored tail only)
            lg = head(ref.final_hidden(ck, xs.pop((p['name'], s))[t0:]))
            if s is None:
                torch.save({'logits': lg, 'feats': feats[p['name']], 'tail': t0}, path(p))
                continue
            keep = text_positions(p['ids'])[t0:]
            k, t1 = kl_top1(torch.load(path(p))['logits'], lg)
            noise.setdefault(p['name'], {})[str(s)] = dict(mean_kl=k[keep].mean().item(), max_kl=k[keep].max().item(),
                                                          top1=t1[keep].mean().item())
            del lg, k
            with open(npath, 'w') as f:
                json.dump(noise, f, indent=1)
        del head
    return path, noise


def engine_pass(m, prompts, tag):
    """Final residual rows per prompt from model.forward (all prompts in one step, 'license' in two chunks), cached in
    data/kl_eng_<tag>.pt; plus the engine's media features."""
    path = os.path.join(ROOT, 'data', f'kl_eng_{tag}.pt')
    have = torch.load(path) if os.path.exists(path) else {}
    todo = [p for p in prompts if p['name'] not in have]
    if todo:
        t0 = time.time()
        pool = kvpool.KVPool(sum(len(p['ids']) for p in todo) + 256 * len(todo), 'cpu', wid='gate', cache_dir=None)
        seqs, feats = {}, {}
        for p in todo:
            s = seqs[p['name']] = m.seq(pool)
            assert pool.reserve(s.tbl, len(p['ids']))
            if p.get('media'):
                feats[p['name']] = torch.cat([m.vision(px, g, vid) for px, g, vid in p['media']])
        print(f'engine vision {time.time() - t0:.0f}s', flush=True)
        out = {p['name']: [] for p in todo}
        for a, b in ((0, CHUNK1), (CHUNK1, None)):
            groups = []
            for p in todo:
                ids = p['ids'][a:b]
                if not len(ids):
                    continue
                pads = (p['ids'] == ref.IMAGE_PAD) | (p['ids'] == ref.VIDEO_PAD)
                media = None
                if pads[a:b].any():
                    off = int(pads[:a].sum())
                    media = (pads[a:b], feats[p['name']][off:off + int(pads[a:b].sum())])
                groups.append(model.Rows(seqs[p['name']], a, ids.tolist(), logits='hidden', media=media))
            for g in (m.forward(groups) if groups else ()):
                out[next(n for n, s in seqs.items() if s is g.seq)].append(g.out)
            print(f'engine chunk {a} {time.time() - t0:.0f}s', flush=True)
        for p in todo:
            have[p['name']] = {'x': torch.cat(out[p['name']]), 'feats': feats.get(p['name'])}
        torch.save(have, path)
    return have


def main():
    names = [a for a in sys.argv[1:] if not a.startswith('--')]
    stock = '--stock' in sys.argv
    torch.set_num_threads(int(os.environ.get('MG_THREADS', 4)))
    prompts = [p for p in torch.load(os.path.join(ROOT, 'data/prompts.pt'), weights_only=False)
               if p['name'] in names or not names and len(p['ids']) <= 2048]  # (not 'long16k': CPU budget)
    edit = {} if stock else ref.load_edit(EDIT)
    tag = 'stock' if stock else 'edit'
    with torch.no_grad():
        ck = ref.Checkpoint.from_dir(MODEL_DIR)
        rpath, noise = ref_pass(ck, prompts, ref.Opts(**ref.TRAINED, edit=edit), tag)
        del ck
        if '--ref-only' in sys.argv:
            for p in prompts:
                print(p['name'], json.dumps(noise[p['name']]))
            return True
        assert not any(p['name'] in TAIL for p in prompts), 'long prompts: GPU engine only (gpu_window_a_engine kl8)'
        m = model.Model(MODEL_DIR, edit)
        f8 = model.kref.attn_fp8_mode()  # MG_ATTN_FP8: the torch path's fp8 prefill attention (kref.attn_prefill_fp8)
        etag = tag + (f'_fp8m{f8}' if f8 else '')
        eng = engine_pass(m, prompts, etag)
        oracle = {o['name']: o for o in torch.load(os.path.join(ROOT, 'data/oracle_bf16_edit.pt'))['prompts']} \
            if not stock else {}
        report, ok = {}, True
        for p in prompts:
            n = p['name']
            keep = text_positions(p['ids'])
            rd = torch.load(rpath(p))
            lr, le = rd['logits'], m.logits(eng[n]['x'])
            k, t1 = kl_top1(lr, le)
            k, t1 = k[keep], t1[keep]
            band = list(noise[n].values())
            r = dict(tokens=len(p['ids']), scored=int(keep.sum()), mean_kl=k.mean().item(), max_kl=k.max().item(),
                     top1=t1.mean().item(), noise_mean_kl=max(b['mean_kl'] for b in band),
                     noise_max_kl=max(b['max_kl'] for b in band), noise_top1=min(b['top1'] for b in band),
                     seeds=len(band), mean_pct=100 * sum(b['mean_kl'] < k.mean().item() for b in band) / len(band))
            r['pass'] = (r['mean_kl'] <= MEAN_X * r['noise_mean_kl']  # max KL: informational (one position, too noisy)
                         and r['top1'] >= r['noise_top1'] - TOP1_PTS)
            if rd['feats'] is not None:
                fe, fr = eng[n]['feats'], rd['feats']
                r['vit_rel'] = ((fe - fr).norm() / fr.norm()).item()
            if n in oracle:
                i = keep.nonzero()[:, 0]
                r['oracle_bf16_edit_kl_ref'] = kl_oracle(oracle[n], lr[i], i).mean().item()
                r['oracle_bf16_edit_kl_engine'] = kl_oracle(oracle[n], le[i], i).mean().item()
            ok &= r['pass']
            report[n] = r
            print(n, json.dumps({a: round(b, 5) if isinstance(b, float) else b for a, b in r.items()}), flush=True)
            del lr, le, rd
    with open(os.path.join(ROOT, f'data/kl_gate_{etag}.json'), 'w') as f:
        json.dump(dict(gate=dict(mean_x=MEAN_X, top1_pts=TOP1_PTS, seeds=SEEDS), passed=ok, prompts=report), f,
                  indent=1)
    print('PASS' if ok else 'FAIL')
    return ok


if __name__ == '__main__':
    sys.exit(0 if main() else 1)
