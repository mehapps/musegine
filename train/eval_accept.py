"""Offline acceptance replay of a drafter (DRAFTER_PLAN.md gate 1): the lattice (cand, S) at every anchor of held-out
tap records, teacher-forced, then spec r8's live-round replay (spec_eval.live_sim: Spec.prep / take round by round,
the next anchor at p + 1 + kept) under the r5 / r8 policies, per category; plus teacher-forced per-row recall.

    python train/eval_accept.py --drafter DIR [--base DIR] [--data DIR/heldout] [--impl train|ref] [--max-seqs N]

--impl train: train_drafter.TrainDrafter (the GPU when there is one; bf16 there, fp32 on the CPU), fast, both drafters
through the same code: a fair new-vs-base comparison. --impl ref: dflash2.Drafter (the exact fp32 reference, CPU,
real dims only), slow; use it on a small --max-seqs to confirm the train-impl numbers. Writes spec_eval-format
gen.pt + lattice.pt per drafter under --out (MG_SPEC_DIR for `spec_eval.py adapt / live` there: CAL_W refits for the
new drafter). Greedy records feed the live replay (equality acceptance against the target's argmax chain = the text);
every record feeds the recall rows (truth = the target's argmax at each position, from its top-k).
"""
import argparse
import collections
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
import spec  # noqa: E402
import spec_eval  # noqa: E402
from train import train_drafter as td  # noqa: E402

POLICIES = (("tree 15 raw", 15, False, 0), ("tree 31 raw", 31, False, 0), ("calibrated 31 + 15/31 cut (r5)", 31, True, 0))


def records(data, max_seqs):
    out = []
    for name in td.shard_names(data):
        for i, r in enumerate(torch.load(os.path.join(data, name), mmap=True, weights_only=True)):
            out.append((f'{name}:{i}', r))
            if max_seqs and len(out) >= max_seqs:
                return out
    return out


class RefImpl:
    def __init__(self, path, target):
        import dflash2
        import ref
        self.dr = dflash2.Drafter(path, target=ref.Checkpoint(td.ckpt_files(target)))

    def lattice(self, c, c0, pos, x0):
        h = self.dr.hidden([(c.float(), c0, pos, x0)])[0]
        return self.dr.lattice(h[:, 1:], x0)


class TrainImpl:
    def __init__(self, path, target, dev):
        self.m = td.TrainDrafter(path, target, dev, torch.bfloat16 if dev == 'cuda' else torch.float32)

    def lattice(self, c, c0, pos, x0):
        cand, S = self.m.lattice(self.m.hidden(c, c0, pos, x0), x0)
        return cand.cpu(), S.float().cpu()


@torch.no_grad()
def lattices(impl, recs, chunk):
    """-> spec_eval-format jobs [dict(name, cat, T, ids, P)] and lattice {(name, T): dict(anchors, cand, S)}, plus
    per-row recall counts (top-1 / top-16 hold the target's argmax, rows whose true prefix holds)."""
    jobs, lat = [], {}
    rc = collections.defaultdict(lambda: torch.zeros(3, 15))  # cat -> [top-1 hits, top-16 hits, rows]
    for k, (name, r) in enumerate(recs):
        ids, P = r['ids'].long(), int(r['P'])
        L = len(ids)
        anchors = list(range(P, L - 1))
        if not anchors:
            continue
        cs, Ss = [], []
        for a0 in range(0, len(anchors), chunk):
            pos = torch.tensor(anchors[a0:a0 + chunk])
            cand, S = impl.lattice(r['c'], int(r['c0']), pos, ids[pos])
            cs.append(cand.int())
            Ss.append(S.float())
            qpos = pos[:, None] + torch.arange(1, 16)
            ok = qpos < L
            am = r['tk_ids'][(qpos.clamp(max=L - 1) - P)][..., 0].long()
            a = rc[r['cat']]
            a[0] += ((cand[..., 0] == am) & ok).sum(0)  # (cand is ordered by the head's logit: [..., 0] = its argmax)
            a[1] += ((cand == am[..., None]).any(-1) & ok).sum(0)
            a[2] += ok.sum(0)
        key = (name, float(r.get('T', 0.0)))
        jobs.append(dict(name=name, cat=r['cat'], T=key[1], ids=ids.tolist(), P=P))
        lat[key] = dict(anchors=anchors, cand=torch.cat(cs), S=torch.cat(Ss))
        print(time.strftime('%H:%M:%S'), f'{k + 1}/{len(recs)} {name} {len(anchors)} anchors', flush=True)
    return jobs, lat, dict(rc)


def replay(jobs, lat):
    """-> {policy: {cat: (tokens per round, B=1 tok/s)}} over the greedy jobs."""
    res, cut0 = {}, spec.adapt_cut
    by = {(j['name'], j['T']): j for j in jobs}
    try:
        for name, tn, ad, fixed in POLICIES:
            spec.adapt_cut = (lambda v, ctx=0, f=fixed: min(f, len(v))) if fixed else cut0
            agg = collections.defaultdict(lambda: [0, 0, 0.0])
            for key, L in lat.items():
                if key[1] != 0.0:
                    continue
                t, r, m = spec_eval.live_sim(by[key], L, tn, ad)
                a = agg[by[key]['cat']]
                a[0] += t
                a[1] += r
                a[2] += m
            res[name] = {c: (a[0] / max(a[1], 1), 1000 * a[0] / max(a[2], 1e-9)) for c, a in agg.items()}
    finally:
        spec.adapt_cut = cut0
    return res


def evaluate(path, a, recs, tag):
    dev = 'cuda' if torch.cuda.is_available() and not a.cpu else 'cpu'
    impl = RefImpl(path, a.target) if a.impl == 'ref' else TrainImpl(path, a.target, dev)
    jobs, lat, rc = lattices(impl, recs, a.chunk)
    del impl
    if a.out:
        d = os.path.join(a.out, tag)
        os.makedirs(d, exist_ok=True)
        torch.save(jobs, os.path.join(d, 'gen.pt'))
        torch.save(lat, os.path.join(d, 'lattice.pt'))
    return replay(jobs, lat), rc


def report(tag, res, rc):
    print(f'== {tag}')
    for pol, cats in res.items():
        print(f'  {pol:34s} ' + '  '.join(f'{c} {t:.2f} / {s:4.0f}' for c, (t, s) in sorted(cats.items())))
    for c, x in sorted(rc.items()):
        r = x[2].clamp(min=1)
        print(f'  recall {c:10s} @1 ' + ' '.join(f'{v:.2f}' for v in (x[0] / r)[:8].tolist())
              + ' | @16 ' + ' '.join(f'{v:.2f}' for v in (x[1] / r)[:8].tolist()))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--drafter', required=True)
    ap.add_argument('--base', default=os.environ.get('MG_DRAFTER', os.path.expanduser(
        '~/llm/models/Muse-Glimmer-1.5-30B-NVFP4-assistant')), help="'' to skip the base drafter")
    ap.add_argument('--target', default=os.environ.get('MG_MODEL', os.path.expanduser(
        '~/llm/models/Muse-Glimmer-1.5-30B-NVFP4')))
    ap.add_argument('--data', default=os.path.join(os.environ.get('MG_TRAIN_DIR', os.path.expanduser(
        '~/llm/drafter_train')), 'heldout'))
    ap.add_argument('--impl', choices=('train', 'ref'), default='train')
    ap.add_argument('--max-seqs', type=int, default=0)
    ap.add_argument('--chunk', type=int, default=32)
    ap.add_argument('--out', default=None)
    ap.add_argument('--cpu', action='store_true')
    a = ap.parse_args(argv)
    recs = records(a.data, a.max_seqs)
    print(f'{len(recs)} held-out records from {a.data}', flush=True)
    out = {}
    for tag, path in (('base', a.base), ('new', a.drafter)):
        if path:
            out[tag] = evaluate(path, a, recs, tag)
            report(tag, *out[tag])
    if 'base' in out:
        print('== new / base, tokens per round and tok/s')
        for pol in out['new'][0]:
            print(f'  {pol:34s} ' + '  '.join(
                f'{c} x{t / out["base"][0][pol][c][0]:.3f} / x{s / out["base"][0][pol][c][1]:.3f}'
                for c, (t, s) in sorted(out['new'][0][pol].items())))
    return out


if __name__ == '__main__':
    main()
