"""Training data for the drafter r3 retrain (DRAFTER_PLAN.md): public prompts -> Glimmer's own answers (musegine,
the edit on, spec on) -> the drafter's context rows c and the target's top-k distribution at every answer position.

    python train/gen_data.py fetch --dataset ID [--config C] [--split S] [--limit N] --out FILE.jsonl   (CPU, network)
    python train/gen_data.py prompts --src CAT:FILE[:N[:CUTS]] ... [--max-prompt 16384]  -> DIR/prompts.jsonl (CPU)
    python train/gen_data.py gen [--hours H] [--slots 8]          answers -> DIR/gen/gen-*.pt          (GPU, resumable)
    python train/gen_data.py tap [--hours H] [--budget-gb 75]     -> DIR/tap/tap-*.pt (GPU; the ring the trainer eats)
    python train/gen_data.py heldout [--max-seqs 400]             the held-out prompts' records -> DIR/heldout/ (GPU)
    python train/gen_data.py estimate                             rows, anchors and bytes of the gen set (CPU)

DIR = --dir or $MG_TRAIN_DIR (default ~/llm/drafter_train; outside the repo: nothing here is ever committed). Only public
datasets go in (DRAFTER_PLAN.md §2 lists them with licenses); no prod traffic, no user data.

gen: Engine + a worker-less Scheduler (as tests/gpu_window_b.py drives it), waves of 4 x slots requests, raw mode
(answer until EOS / EOT, so the reasoning message, tool calls and the answer all stay in), half greedy / half T = 1
top-p 0.95 top-k 64 (Meta's defaults) by a hash of the prompt id, its seed from the same hash. A shard per 256 answers
(atomic); a restart skips ids already in a shard. 4 B per token.

tap: per sequence (prompt + answer), the engine's own prefill (Model.forward, chunked, no drafter: fp32 taps, rounded
to bf16 as the tap buffer stores them) gives
    c      bf16 [L - c0, H]  = prenorm(fc(taps)) x hidden_norm, positions c0 = max(0, P - 2047) .. L - 1: the drafter's
                             context rows (dflash2 TAP SPEC; the trainer keeps fc frozen, so c is all it needs)
    tk_ids int32 [L - P, k], tk_lp fp16: the top-k (default 32) log-probs (full-vocab softmax of the softcapped logits)
                             at positions P - 1 .. L - 2, i.e. the target's distribution over tokens P .. L - 1
~13.3 KB per stored row (H = 6656); a sequence stores min(P, 2047) + answer rows. Shards of ~2 GB, written until the
tap dir holds --budget-gb (after deleting the shards the trainer's consumed.json lists), in a seeded permutation of
the training sequences per epoch (--epochs); DIR/tap/cursor.json is the resume point.
"""
import argparse
import json
import os
import random
import sys
import time
import urllib.parse
import urllib.request
import zlib

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from tests import kref  # noqa: E402
from train import train_drafter as td  # noqa: E402

DEF_DIR = os.environ.get('MG_TRAIN_DIR', os.path.expanduser('~/llm/drafter_train'))
MAX_TOKENS = {'code': 1024, 'agent': 768, 'tools': 512, 'prose': 1024, 'reasoning': 1536}
TOOLISH = ('tool', 'function', 'observation', 'ipython', 'function_response', 'env')


def h32(s):
    return zlib.crc32(s.encode())


def is_heldout(pid):
    return h32('heldout:' + pid) % 20 == 0  # 5% of prompts (not positions)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ------------------------------------------------------------------------------------------------------------ fetch
def fetch(a):
    """Rows of a public dataset through the Hugging Face datasets-server JSON API (any storage format), appended to a
    jsonl file; resumes at its line count."""
    base = 'https://datasets-server.huggingface.co'

    def get(path, **q):
        url = f'{base}/{path}?' + urllib.parse.urlencode(q)
        for i in range(8):
            try:
                with urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent': 'drafter-data'}),
                                            timeout=60) as f:
                    return json.load(f)
            except Exception as e:  # (429 / 5xx: back off)
                log(f'{path}: {e}; retry {i + 1}')
                time.sleep(5 * (i + 1))
        raise RuntimeError(f'giving up on {url}')
    cfg, split = a.config, a.split
    if not (cfg and split):
        sp = get('splits', dataset=a.dataset)['splits']
        pick = next((s for s in sp if s['split'] == (split or 'train') and (not cfg or s['config'] == cfg)), sp[0])
        cfg, split = pick['config'], pick['split']
    have = sum(1 for _ in open(a.out)) if os.path.exists(a.out) else 0
    with open(a.out, 'a') as f:
        off = have
        while not a.limit or off < a.limit:
            n = 100 if not a.limit else min(100, a.limit - off)
            j = get('rows', dataset=a.dataset, config=cfg, split=split, offset=off, length=n)
            rows = j.get('rows', [])
            for r in rows:
                f.write(json.dumps(r['row']) + '\n')
            off += len(rows)
            if len(rows) < n or off >= j.get('num_rows_total', off + 1):
                break
    log(f'{a.dataset} [{cfg}/{split}]: {off} rows in {a.out}')


# ---------------------------------------------------------------------------------------------------------- prompts
def _content(m):
    c = m.get('content', m.get('value', m.get('text')))
    if isinstance(c, list):  # (content parts)
        c = '\n'.join(x.get('text', '') if isinstance(x, dict) else str(x) for x in c)
    return c if isinstance(c, str) else None


def _role(m):
    r = str(m.get('role', m.get('from', ''))).lower()
    return {'human': 'user', 'gpt': 'assistant', 'ai': 'assistant', 'bot': 'assistant', 'model': 'assistant'}.get(r, r)


def _glaive(chat):
    """glaive-function-calling's 'chat' string ('USER: ... ASSISTANT: ... FUNCTION RESPONSE: ...') -> messages."""
    import re
    out = []
    for tag, text in re.findall(r'(USER|ASSISTANT|FUNCTION RESPONSE):\s*(.*?)(?=(?:USER|ASSISTANT|FUNCTION RESPONSE):|$)',
                                chat, re.S):
        text = text.replace('<|endoftext|>', '').strip()
        out.append({'role': {'USER': 'user', 'ASSISTANT': 'assistant'}.get(tag, 'tool'), 'content': text})
    return out


def normalize(row, rnd):
    """A dataset row -> chat messages ending in a user turn (the prompt), or None. Multi-turn rows are cut before a
    random assistant turn; tool / function outputs become user text (the target writes its own continuation)."""
    msgs = None
    if isinstance(row.get('messages'), str):  # (SWE-smith stores the list as JSON text)
        try:
            row = dict(row, messages=json.loads(row['messages']))
        except ValueError:
            return None
    for k in ('messages', 'conversations', 'conversation', 'trajectory'):
        if isinstance(row.get(k), list):
            msgs = [{'role': _role(m), 'content': _content(m)} for m in row[k] if isinstance(m, dict)]
            break
    if msgs is None and isinstance(row.get('chat'), str):
        msgs = ([{'role': 'system', 'content': row['system']}] if isinstance(row.get('system'), str) else []) \
            + _glaive(row['chat'])
    if msgs is None:
        for k, extra in (('instruction', 'input'), ('problem', None), ('question', None), ('prompt', None),
                         ('query', None)):
            if isinstance(row.get(k), str) and row[k].strip():
                u = row[k] + (('\n\n' + row[extra]) if extra and isinstance(row.get(extra), str) and row[extra].strip()
                              else '')
                return [{'role': 'user', 'content': u}]
        return None
    fixed = []
    for m in msgs:
        if m['content'] is None:
            return None
        if m['role'] in TOOLISH:
            m = {'role': 'user', 'content': '[tool output]\n' + m['content']}
        if m['role'] not in ('system', 'user', 'assistant'):
            return None
        fixed.append(m)
    turns = [i for i, m in enumerate(fixed) if m['role'] == 'assistant' and i > 0 and fixed[i - 1]['role'] == 'user']
    if turns:
        return fixed[:rnd.choice(turns)]
    return fixed if fixed and fixed[-1]['role'] == 'user' else None


def prompts(a):
    from chat.render import render
    from chat.tok import Tok
    tok = Tok(a.model)
    out = os.path.join(a.dir, 'prompts.jsonl')
    os.makedirs(a.dir, exist_ok=True)
    seen, n_ok, n_skip = set(), 0, 0
    with open(out, 'w') as f:
        for src in a.src:
            cat, path, *rest = src.split(':')
            lim = int(rest[0]) if rest and rest[0] else 0
            cuts = int(rest[1]) if len(rest) > 1 else 1  # prompts per row (multi-turn rows: other assistant turns)
            tag = os.path.basename(path).split('.')[0]
            k = 0
            for i, line in enumerate(open(path)):
                if lim and k >= lim:
                    break
                row = json.loads(line)
                for cut in range(cuts):
                    pid = f'{tag}:{i}' + (f':{cut}' if cut else '')
                    rnd = random.Random(h32(pid))
                    msgs = normalize(row, rnd)
                    if not msgs:
                        n_skip += 1
                        continue
                    eff = 'high' if cat == 'reasoning' else rnd.choice(['xhigh', 'xhigh', 'low', 'high'])
                    try:
                        ids = tok.encode(render(msgs, None, add_generation_prompt=True, reasoning_effort=eff))
                    except Exception:
                        n_skip += 1
                        continue
                    key = tuple(ids[-64:])
                    if len(ids) > a.max_prompt or key in seen:
                        n_skip += 1
                        continue
                    seen.add(key)
                    f.write(json.dumps(dict(id=pid, cat=cat, ids=ids, max_tokens=MAX_TOKENS.get(cat, 1024),
                                            heldout=is_heldout(pid.rsplit(':', 1)[0] if cut else pid))) + '\n')
                    k += 1
                    n_ok += 1
            log(f'{src}: {k} prompts')
    log(f'{n_ok} prompts ({n_skip} skipped) -> {out}')


def load_prompts(d):
    with open(os.path.join(d, 'prompts.jsonl')) as f:
        return [json.loads(x) for x in f]


# -------------------------------------------------------------------------------------------------------------- gen
def sampling(pid):
    """Half greedy, half Meta's defaults (T = 1, top-p 0.95, top-k 64), seeded by the id."""
    h = h32('T:' + pid)
    return dict(temperature=0.0 if h % 2 == 0 else 1.0, seed=h >> 1)


def gen_shards(d):
    g = os.path.join(d, 'gen')
    return sorted(os.path.join(g, f) for f in os.listdir(g) if f.startswith('gen-') and f.endswith('.pt')) \
        if os.path.isdir(g) else []


def atomic_save(obj, path):
    torch.save(obj, path + '.tmp')
    os.replace(path + '.tmp', path)


def drive(eng, reqs):
    """Run reqs to the end through a worker-less Scheduler (tests/gpu_window_b.py drive)."""
    import sched
    s = sched.Scheduler(eng, start=False)
    for r in reqs:
        r.emit = lambda kind, ev, r=r: setattr(r, 'kind', kind) if kind != 'event' else None
        s.submit(r)
    while s.running() or s.depth():
        s.iterate(wait=False)


def gen(a, eng=None):
    from engine import Engine
    from engine_api import Prompt, Request, Sampling
    deadline = time.time() + a.hours * 3600 if a.hours else float('inf')
    os.makedirs(os.path.join(a.dir, 'gen'), exist_ok=True)
    done = {x['id'] for p in gen_shards(a.dir) for x in torch.load(p, weights_only=True)}
    todo = [p for p in load_prompts(a.dir) if p['id'] not in done]
    if a.limit:
        todo = todo[:a.limit]
    log(f'{len(done)} answered, {len(todo)} to go')
    if not todo:
        return 0
    eng = eng or Engine(cache_dir=None, slots=a.slots)
    k = len(gen_shards(a.dir))
    buf, ntok, t0 = [], 0, time.time()
    wave = 4 * eng.slots
    for w0 in range(0, len(todo), wave):
        if time.time() > deadline:
            break
        ps = todo[w0:w0 + wave]
        rs = [Request(Prompt(list(p['ids'])), eng.tok, max_tokens=p['max_tokens'], sp=Sampling(**sampling(p['id'])),
                      raw=True, spec=True) for p in ps]
        drive(eng, rs)
        for p, r in zip(ps, rs):
            if getattr(r, 'kind', None) != 'done' or not r.out:
                log(f'{p["id"]}: ended {getattr(r, "kind", None)} {r.err}')
                continue
            buf.append(dict(id=p['id'], cat=p['cat'], heldout=p['heldout'], T=r.sp.temperature, ids=list(p['ids']),
                            out=list(r.out)))
            ntok += len(r.out)
        if len(buf) >= a.shard_seqs or w0 + wave >= len(todo) or time.time() > deadline:
            atomic_save(buf, os.path.join(a.dir, 'gen', f'gen-{k:05d}.pt'))
            k, buf = k + 1, []
        log(f'{w0 + len(ps)}/{len(todo)} prompts, {ntok} tokens, {ntok / (time.time() - t0):.0f} tok/s')
    if buf:
        atomic_save(buf, os.path.join(a.dir, 'gen', f'gen-{k:05d}.pt'))
    return 0


# -------------------------------------------------------------------------------------------------------------- tap
class Tapper:
    """c rows + target top-k of whole sequences through an engine's prefill (module doc)."""

    def __init__(self, eng, drafter, topk=32):
        self.eng, self.k = eng, topk
        dev = eng.pool.dev
        ck = td.ref.Checkpoint(td.ckpt_files(drafter))
        with open(os.path.join(drafter, 'config.json')) as f:
            c = json.load(f)
        self.eps, self.win = c['rms_norm_eps'], c['sliding_window']
        self.fcT = kref.nvfp4_dequant(ck.raw('fc.weight'), ck.raw('fc.weight_scale')).T.contiguous().to(dev)
        self.ws2 = kref.f32(float(ck.f32('fc.weight_scale_2').reshape(-1)[0])).to(dev)
        self.hn = ck.f32('hidden_norm.weight').to(dev)
        self.H = self.fcT.shape[1]

    def project(self, taps):
        """taps [n, 5, H] -> c bf16 [n, H]: RingDrafter.extend's fc + drafter_residual_norm (bf16 tap inputs)."""
        x = taps.reshape(len(taps), -1).to(torch.bfloat16).float()
        return kref.prenorm((x @ self.fcT) * self.ws2, self.hn, self.eps)

    @torch.no_grad()
    def __call__(self, ids, P):
        from model import Rows, Seq
        eng = self.eng
        n = len(ids)
        c0 = max(0, P - (self.win - 1))
        s = Seq(eng.pool, eng.rings[0], None)
        if not eng.pool.reserve(s.tbl, n):
            eng.pool.release(s.tbl)
            raise RuntimeError(f'no room for {n} tokens')
        cs, ti, tl = [], [], []
        try:
            for p0 in range(0, n, eng.chunk):
                ch = ids[p0:p0 + eng.chunk]
                e = p0 + len(ch)
                g = Rows(s, p0, list(ch), logits='all' if e > P - 1 else None)
                eng.m.forward([g], taps=e > c0)
                if e > c0:
                    cs.append(self.project(g.taps[max(0, c0 - p0):]).cpu())
                if e > P - 1:
                    lg = g.out[max(0, P - 1 - p0):]
                    lg = lg[:len(lg) - (1 if e == n else 0)]  # (the last position predicts past the sequence)
                    lp, ix = lg.float().log_softmax(-1).topk(self.k, -1)
                    ti.append(ix.int().cpu())
                    tl.append(lp.half().cpu())
        finally:
            eng.pool.release(s.tbl)
        return dict(c0=c0, c=torch.cat(cs), tk_ids=torch.cat(ti), tk_lp=torch.cat(tl))


def row_bytes(H, k=32):
    return H * 2, k * 6 + 4


def seq_bytes(P, L, H, k=32, win=2048):
    return (L - max(0, P - (win - 1))) * H * 2 + (L - P) * (k * 6) + L * 4


def sequences(d, heldout):
    out = []
    for p in gen_shards(d):
        for x in torch.load(p, weights_only=True):
            if bool(x['heldout']) == heldout:
                out.append(x)
    return out


def dir_bytes(p):
    return sum(os.path.getsize(os.path.join(p, f)) for f in os.listdir(p)) if os.path.isdir(p) else 0


def tap(a, eng=None, heldout=False):
    """Fill DIR/tap (or DIR/heldout) with records; module doc."""
    from engine import Engine
    deadline = time.time() + a.hours * 3600 if a.hours else float('inf')
    out = os.path.join(a.dir, 'heldout' if heldout else 'tap')
    os.makedirs(out, exist_ok=True)
    seqs = sequences(a.dir, heldout)
    if heldout:
        seqs = seqs[:a.max_seqs] if a.max_seqs else seqs
    cur_p = os.path.join(out, 'cursor.json')
    cur = json.load(open(cur_p)) if os.path.exists(cur_p) else dict(epoch=0, index=0, next_shard=0)
    cons_p = os.path.join(a.run or os.path.join(a.dir, 'run'), 'consumed.json')
    if not heldout and os.path.exists(cons_p):
        for f in json.load(open(cons_p)):
            if os.path.exists(os.path.join(out, f)):
                os.remove(os.path.join(out, f))
                log(f'deleted consumed {f}')
    if not seqs:
        log('no sequences (gen first)')
        return 0
    eng = eng or Engine(cache_dir=None, slots=1, drafter='', spec=False, pool_tokens=a.pool_tokens)
    tp = Tapper(eng, a.drafter, a.topk)
    budget = a.budget_gb * 2 ** 30
    buf, nbytes, wrote, t0 = [], 0, 0, time.time()

    def flush():
        nonlocal buf, nbytes
        if buf:
            atomic_save(buf, os.path.join(out, f'tap-{cur["next_shard"]:06d}.pt'))
            cur['next_shard'] += 1
        buf, nbytes = [], 0
        json.dump(cur, open(cur_p + '.tmp', 'w'))
        os.replace(cur_p + '.tmp', cur_p)
    orders = {}
    while True:
        if heldout and cur['epoch'] > 0 or not heldout and cur['epoch'] >= a.epochs:
            log('all epochs tapped')
            break
        if cur['epoch'] not in orders:
            orders[cur['epoch']] = order = list(range(len(seqs)))
            if not heldout:
                random.Random(a.seed * 1000 + cur['epoch']).shuffle(order)
        order = orders[cur['epoch']]
        if cur['index'] >= len(order):
            flush()
            cur['epoch'], cur['index'] = cur['epoch'] + 1, 0
            continue
        x = seqs[order[cur['index']]]
        ids = list(x['ids']) + list(x['out'])
        P = len(x['ids'])
        need = seq_bytes(P, len(ids), tp.H, a.topk, tp.win)
        if not heldout and dir_bytes(out) + nbytes + need > budget:
            log(f'tap dir at budget ({(dir_bytes(out) + nbytes) / 2 ** 30:.1f} GB)')
            break
        if time.time() > deadline:
            break
        rec = tp(ids, P)
        rec.update(id=x['id'], cat=x['cat'], T=float(x['T']), ids=torch.tensor(ids, dtype=torch.int32), P=P)
        buf.append(rec)
        nbytes += need
        wrote += len(ids)
        cur['index'] += 1
        if nbytes >= a.shard_gb * 2 ** 30:
            flush()
    flush()
    log(f'tapped {wrote} tokens in {time.time() - t0:.0f} s; {out}: {dir_bytes(out) / 2 ** 30:.1f} GB')
    return 0


def estimate(a):
    H = a.hidden
    for held in (False, True):
        seqs = sequences(a.dir, held)
        rows = sum(len(x['ids']) + len(x['out']) - max(0, len(x['ids']) - 2047) for x in seqs)
        anc = sum(max(0, len(x['out']) - 1) for x in seqs)
        b = sum(seq_bytes(len(x['ids']), len(x['ids']) + len(x['out']), H) for x in seqs)
        log(f'{"held-out" if held else "train"}: {len(seqs)} sequences, {anc} anchors, {rows} stored rows, '
            f'{b / 2 ** 30:.1f} GB of tap records (~{b / max(anc, 1) / 1024:.1f} KB per anchor)')


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=('fetch', 'prompts', 'gen', 'tap', 'heldout', 'estimate'))
    ap.add_argument('--dir', default=DEF_DIR)
    ap.add_argument('--run', default=None, help="the trainer's out dir (its consumed.json; default DIR/run)")
    ap.add_argument('--model', default=os.environ.get('MG_MODEL', os.path.expanduser(
        '~/llm/models/Muse-Glimmer-1.5-30B-NVFP4')))
    ap.add_argument('--drafter', default=os.environ.get('MG_DRAFTER', os.path.expanduser(
        '~/llm/models/Muse-Glimmer-1.5-30B-NVFP4-assistant')))
    ap.add_argument('--dataset')
    ap.add_argument('--config')
    ap.add_argument('--split')
    ap.add_argument('--out')
    ap.add_argument('--src', nargs='*', default=[])
    ap.add_argument('--max-prompt', type=int, default=16384)
    ap.add_argument('--limit', type=int, default=0)
    ap.add_argument('--hours', type=float, default=0.0)
    ap.add_argument('--slots', type=int, default=8)
    ap.add_argument('--shard-seqs', type=int, default=256)
    ap.add_argument('--budget-gb', type=float, default=75.0)
    ap.add_argument('--shard-gb', type=float, default=2.0)
    ap.add_argument('--pool-tokens', type=int, default=1 << 18)
    ap.add_argument('--topk', type=int, default=32)
    ap.add_argument('--epochs', type=int, default=2)
    ap.add_argument('--max-seqs', type=int, default=400)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--hidden', type=int, default=6656)
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    if a.cmd == 'fetch':
        return fetch(a)
    if a.cmd == 'prompts':
        return prompts(a)
    if a.cmd == 'gen':
        return gen(a)
    if a.cmd == 'tap':
        return tap(a)
    if a.cmd == 'heldout':
        return tap(a, heldout=True)
    return estimate(a)


if __name__ == '__main__':
    sys.exit(main())
