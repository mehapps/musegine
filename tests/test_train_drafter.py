"""Drafter r3 retrain code (train/, DRAFTER_PLAN.md) on tests/tiny.py's checkpoints, CPU only:
- the fake quantizer's rounding == kref's e2m1 codes; an export at init == the base checkpoint bit for bit (+ ctx copies)
- TrainDrafter's forward / lattice == dflash2.Drafter (the fp32 reference) at init, and == dflash2.Drafter on the
  exported checkpoint after training moved every trained tensor (the ctx_kv path included): train == inference ref
- the engine's drafters on a ctx_kv export: emulated CudaDrafter == RingDrafter (drafts, tokens, logits rows), and the
  ctx weights are really used (drafts differ from the base drafter's)
- training: loss falls on a synthetic shard; a checkpoint + resume gives the uninterrupted run's parameters exactly
- gen_data: prompts -> gen -> tap -> heldout on the tiny engine (CPU path): records match Model.forward's taps / logits;
  reruns resume; eval_accept runs end to end (base vs base: identical)
"""
import json
import os

import pytest
import torch
from safetensors.torch import load_file

import dflash2
import ref
from tests import tiny
from train import eval_accept, gen_data
from train import train_drafter as td

need_ck = pytest.mark.skipif(not (os.path.isdir(tiny.REAL) and os.path.isdir(tiny.DRAFTER)),
                             reason='checkpoints (tokenizer/config) not downloaded')
torch.set_num_threads(int(os.environ.get('OMP_NUM_THREADS', 2)))


@pytest.fixture(scope='module')
def tdirs(tmp_path_factory):
    if not (os.path.isdir(tiny.REAL) and os.path.isdir(tiny.DRAFTER)):
        pytest.skip('checkpoints not downloaded')
    d, edit = tiny.make(str(tmp_path_factory.mktemp('tr')))
    tiny.make_drafter(d + '-assistant')
    return d, d + '-assistant', edit


@pytest.fixture
def small_dflash2(monkeypatch):
    """dflash2.Drafter's module dims -> the tiny drafter's (it hard-codes the real ones)."""
    monkeypatch.setattr(dflash2, 'H', tiny.H)
    monkeypatch.setattr(dflash2, 'NQ', tiny.DNQ)
    monkeypatch.setattr(dflash2, 'NG', tiny.H // dflash2.GROUP)


def ref_drafter(d, dd):
    tk = ref.Checkpoint(td.ckpt_files(d))  # (ref.Checkpoint.nvfp4_scaled_bf16 hard-codes the real hidden size)
    head = td.nv_values(tk.raw('lm_head.weight'), tk.raw('lm_head.weight_scale')).bfloat16()
    return dflash2.Drafter(dd, target=tk, head=(head, float(tk.f32('lm_head.weight_scale_2').reshape(-1)[0])))


def ctx_inputs(n=300, seed=0):
    g = torch.Generator().manual_seed(seed)
    c = torch.randn(n, tiny.H, generator=g).bfloat16().float()
    pos = torch.tensor([3, 100, 150, 299])
    x0 = torch.randint(0, 200000, (len(pos),), generator=g)
    return c, pos, x0


def test_e2m1_value_matches_kref():
    q = torch.cat([torch.randn(20000) * 3, torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, -0.25, -0.75, -2.5,
                                                         -5.0, 0.0, -0.0, 7.0, -9.0, 0.2499, 0.2501])])
    want = td.E2M1[td.kref.e2m1_codes(q).long()]
    got = td.e2m1_value(q)
    assert torch.equal(got, want) and torch.equal(torch.signbit(got), torch.signbit(want))


@need_ck
def test_export_at_init_is_the_base(tdirs, tmp_path):
    d, dd, _ = tdirs
    out = td.TrainDrafter(dd, d).export(str(tmp_path / 'x'))
    base, new = load_file(os.path.join(dd, 'model.safetensors')), load_file(os.path.join(out, 'model.safetensors'))
    for k, v in base.items():
        assert v.dtype == new[k].dtype and torch.equal(v.view(torch.uint8), new[k].view(torch.uint8)), k
    for i in range(5):
        a = f'layers.{i}.self_attn.'
        for n in ('k_proj', 'v_proj'):
            for s in ('.weight', '.weight_scale', '.weight_scale_2'):
                assert torch.equal(new[a + 'ctx_' + n + s].view(torch.uint8), base[a + n + s].view(torch.uint8))
        assert torch.equal(new[a + 'ctx_k_norm.weight'], base[a + 'k_norm.weight'])
    assert json.load(open(os.path.join(out, 'config.json')))['dflash_config']['ctx_kv'] is True


@need_ck
def test_init_forward_equals_dflash2(tdirs, small_dflash2):
    d, dd, _ = tdirs
    c, pos, x0 = ctx_inputs()
    dr, m = ref_drafter(d, dd), td.TrainDrafter(dd, d)
    want = dr.hidden([(c, 0, pos, x0)])[0][:, 1:]
    got = m.hidden(c, 0, pos, x0)
    assert torch.allclose(got, want, atol=2e-4, rtol=1e-4), (got - want).abs().max()
    cw, Sw = dr.lattice(want, x0)
    cg, Sg = m.lattice(got.detach(), x0)
    assert (cw == cg).float().mean() > 0.99
    same = (cw == cg).all(-1)
    assert torch.allclose(Sg[same], Sw[same], atol=2e-3, rtol=1e-4)


def perturb(m, seed=1):
    """Move every trained tensor (as training would): weights off their grid points, bf16 tensors, codebooks."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for k, p in m.named():
            p.add_(torch.randn(p.shape, generator=g) * p.abs().mean().clamp(min=1e-3) * 0.3)
    m.invalidate()


@need_ck
def test_trained_export_equals_dflash2(tdirs, small_dflash2, tmp_path):
    """The trainer's forward (fake-quantized weights) == dflash2.Drafter on the exported checkpoint (ctx_kv read)."""
    d, dd, _ = tdirs
    m = td.TrainDrafter(dd, d)
    perturb(m)
    out = m.export(str(tmp_path / 'x'))
    c, pos, x0 = ctx_inputs(seed=2)
    want = ref_drafter(d, out).hidden([(c, 0, pos, x0)])[0][:, 1:]
    with torch.no_grad():
        got = m.hidden(c, 0, pos, x0)
    assert torch.allclose(got, want, atol=2e-4, rtol=1e-4), (got - want).abs().max()
    # the ctx path is live: the base drafter's K / V for the context give other rows
    m2 = td.TrainDrafter(dd, d)
    perturb(m2)
    with torch.no_grad():
        for i in range(5):
            a = f'layers.{i}.self_attn.'
            m2.lin[a + 'ctx_k_proj'].w.copy_(m2.lin[a + 'k_proj'].w)
        m2.invalidate()
        assert not torch.allclose(m2.hidden(c, 0, pos, x0), got, atol=1e-3)


@need_ck
def test_engine_drafters_on_ctx_export(tdirs, tmp_path):
    """RingDrafter (CPU path) == CudaDrafter (emulated CUDA path) on a ctx_kv export, through the engine; drafts
    differ from the base drafter's."""
    from engine import Engine
    from tests.test_cuda_wiring import dboth, drun, rq
    from tests.test_phase2_engine import ids
    d, dd, edit = tdirs
    m = td.TrainDrafter(dd, d)
    g = torch.Generator().manual_seed(3)
    with torch.no_grad():
        for k, q in m.lin.items():
            if '.ctx_' in k:
                q.w.add_(torch.randn(q.w.shape, generator=g) * q.w.abs().mean() * 0.5)
        for k, p in m.par.items():
            if 'ctx_k_norm' in k:
                p.mul_(1.3)
    out = m.export(str(tmp_path / 'ctx'))

    def mk(dev, drafter=out, **kw):
        kw.pop('cache', None)
        return Engine(d, edit=edit, pool_tokens=1 << 14, slots=kw.pop('slots', 4), cache_dir=None, snap_min=64,
                      threads=2, device=dev, chunk=4096, drafter=drafter, **kw)
    specs = [(ids(150, 1), dict(temperature=0.0, max_tokens=12)),
             (ids(90, 2), dict(temperature=1.0, top_k=50, top_p=0.9, seed=11, max_tokens=12))]
    e, drafts, _ = dboth(mk, specs, chunk=96)
    assert e.dr.ctx and not [k for k in e.m.cuda.failed if k[0] in ('draft', 'extend')], e.m.cuda.failed
    eb = mk('cpu', drafter=dd)
    _, db, _ = drun(eb, [rq(eb, p, **sp) for p, sp in specs], chunk=96)
    assert db != drafts


def synth_shard(path, n_seq=3, L=90, P=40, k=8, seed=0):
    g = torch.Generator().manual_seed(seed)
    recs = []
    for s in range(n_seq):
        ids = torch.randint(0, 5000, (L,), generator=g, dtype=torch.int32)
        tki = torch.randint(0, 5000, (L - P, k), generator=g, dtype=torch.int32)
        tki[:, 0] = ids[P:]  # (the text is the argmax: greedy data)
        tkl = torch.sort(torch.randn(L - P, k, generator=g), descending=True).values.log_softmax(-1).half()
        recs.append(dict(id=f's{s}', cat='code', T=0.0, ids=ids, P=P, c0=0,
                         c=torch.randn(L, tiny.H, generator=g).bfloat16(), tk_ids=tki, tk_lp=tkl))
    torch.save(recs, path)


def run_args(dd, d, data, out, *extra):
    return ['--cpu', '--base', dd, '--target', d, '--data', data, '--out', out, '--batch', '8', '--micro', '4',
            '--anchor-frac', '0.3', '--log-every', '1', '--warmup', '2', '--total-steps', '20', *extra]


@need_ck
def test_training_lowers_loss(tdirs, tmp_path):
    d, dd, _ = tdirs
    data = tmp_path / 'data'
    (data / 'tap').mkdir(parents=True)
    synth_shard(str(data / 'tap' / 'tap-000000.pt'), n_seq=8)
    rec = torch.load(str(data / 'tap' / 'tap-000000.pt'), weights_only=True)[0]
    pos = torch.arange(40, 88, 6)

    def L(m):
        with torch.no_grad():
            l, w, _ = m.loss(rec, pos)
        return float(l / w)
    l0 = L(td.TrainDrafter(dd, d))
    code = td.main(run_args(dd, d, str(data), str(tmp_path / 'run'), '--lr', '1e-3', '--max-steps', '6'))
    assert code == 0
    m = td.TrainDrafter(dd, d)
    td.load_state(str(tmp_path / 'run' / 'ckpt.pt'), m)
    assert L(m) < l0 * 0.97, (L(m), l0)


@need_ck
def test_resume_is_exact(tdirs, tmp_path):
    """4 steps straight == 2 steps, checkpoint, process exit, resume for 2 more; a dry stream exits 3 with the
    consumed shards listed."""
    d, dd, _ = tdirs
    data = tmp_path / 'data'
    (data / 'tap').mkdir(parents=True)
    synth_shard(str(data / 'tap' / 'tap-000000.pt'), n_seq=2, seed=1)
    synth_shard(str(data / 'tap' / 'tap-000001.pt'), n_seq=2, seed=2)
    assert td.main(run_args(dd, d, str(data), str(tmp_path / 'a'), '--max-steps', '4')) == 0
    assert td.main(run_args(dd, d, str(data), str(tmp_path / 'b'), '--max-steps', '2')) == 0
    assert td.main(run_args(dd, d, str(data), str(tmp_path / 'b'), '--max-steps', '4')) == 0
    a = torch.load(str(tmp_path / 'a' / 'ckpt.pt'), weights_only=False)
    b = torch.load(str(tmp_path / 'b' / 'ckpt.pt'), weights_only=False)
    assert a['step'] == b['step'] == 4 and a['cursor'] == b['cursor']
    for k in a['params']:
        assert torch.equal(a['params'][k], b['params'][k]), k
    assert td.main(run_args(dd, d, str(data), str(tmp_path / 'b'))) == td.NEED_DATA
    cons = json.load(open(str(tmp_path / 'b' / 'consumed.json')))
    c = torch.load(str(tmp_path / 'b' / 'ckpt.pt'), weights_only=False)
    assert cons[0] == 'tap-000000.pt' and c['step'] > 4
    if len(cons) == 1:  # a partial last batch: dropped, its shard stays until the next run finishes it from there
        assert c['cursor'][0] == 'tap-000001.pt'


ROWS = [
    {'messages': [{'role': 'user', 'content': 'Write a Python function that reverses a list.'}]},
    {'conversations': [{'from': 'system', 'value': 'You can call tools.'}, {'from': 'human', 'value': 'Weather in Oslo?'},
                       {'from': 'gpt', 'value': 'Calling get_weather.'}, {'from': 'tool', 'value': '{"temp": 3}'},
                       {'from': 'gpt', 'value': 'It is 3 C.'}]},
    {'instruction': 'Sort the numbers', 'input': '3 1 2', 'output': '1 2 3'},
    {'problem': 'What is 17 * 23?'},
    {'question': 'Name three prime numbers.'},
    {'system': 'SYSTEM: tools', 'chat': 'USER: hi ASSISTANT: hello <|endoftext|> USER: bye ASSISTANT: ok'},
    {'messages': json.dumps([{'role': 'user', 'content': 'Fix the failing test in utils.py.'},
                             {'role': 'assistant', 'content': 'Let me look.'}])},  # (SWE-smith: JSON text)
]


def test_normalize_formats():
    import random
    got = [gen_data.normalize(r, random.Random(0)) for r in ROWS]
    assert all(g and g[-1]['role'] == 'user' for g in got), got
    assert got[1][-1]['content'].startswith('[tool output]') or got[1][-1]['content'] == 'Weather in Oslo?'
    assert got[2][0]['content'] == 'Sort the numbers\n\n3 1 2'
    assert gen_data.normalize({'foo': 1}, random.Random(0)) is None


@need_ck
def test_gen_tap_pipeline(tdirs, tmp_path, small_dflash2):
    from engine import Engine
    from model import Rows, Seq
    d, dd, edit = tdirs
    src = tmp_path / 'rows.jsonl'
    src.write_text(''.join(json.dumps(r) + '\n' for r in ROWS))
    D = str(tmp_path / 'D')
    base = ['--dir', D, '--model', d, '--drafter', dd]
    gen_data.main(['prompts', *base, '--src', f'code:{src}'])
    ps = gen_data.load_prompts(D)
    assert len(ps) == len(ROWS) and all(p['ids'][0] == 200000 for p in ps)
    for p in ps:  # (tiny answers: the tiny model rarely ends on its own)
        p['max_tokens'] = 6
    for i, p in enumerate(ps):
        p['heldout'] = i == 0
    with open(os.path.join(D, 'prompts.jsonl'), 'w') as f:
        f.write(''.join(json.dumps(p) + '\n' for p in ps))
    eng = Engine(d, edit=edit, pool_tokens=1 << 14, slots=2, cache_dir=None, snap_min=64, threads=2, device='cpu',
                 chunk=128, drafter=dd)
    args = lambda *x: gen_data.parser().parse_args(['gen', *base, *x])  # noqa: E731
    gen_data.gen(args('--shard-seqs', '2'), eng=eng)
    seqs = gen_data.sequences(D, False) + gen_data.sequences(D, True)
    assert len(seqs) == len(ROWS) and all(1 <= len(x['out']) <= 6 for x in seqs)
    assert gen_data.gen(args(), eng=eng) == 0  # (rerun: nothing left)
    assert len(gen_data.gen_shards(D)) == 1  # (one wave of 4 x slots)
    teng = Engine(d, edit=edit, pool_tokens=1 << 14, slots=1, cache_dir=None, snap_min=64, threads=2, device='cpu',
                  chunk=64, drafter='', spec=False)
    gen_data.tap(args('--topk', '8', '--shard-gb', '0.000001'), eng=teng)
    gen_data.tap(args('--topk', '8'), eng=teng, heldout=True)
    recs = [r for f in td.shard_names(os.path.join(D, 'tap'))
            for r in torch.load(os.path.join(D, 'tap', f), weights_only=True)]
    assert len(recs) == 2 * (len(ROWS) - 1)  # (2 epochs)
    r = recs[0]
    ids, P = r['ids'].tolist(), r['P']
    s = Seq(teng.pool, teng.rings[0], None)
    teng.pool.reserve(s.tbl, len(ids))
    g = Rows(s, 0, ids, logits='all')
    teng.m.forward([g], taps=True)
    teng.pool.release(s.tbl)
    tp = gen_data.Tapper(teng, dd, 8)
    assert torch.equal(r['c'], tp.project(g.taps[r['c0']:]))
    lp, ix = g.out[P - 1:len(ids) - 1].log_softmax(-1).topk(8, -1)
    assert torch.equal(r['tk_ids'], ix.int()) and torch.equal(r['tk_lp'], lp.half())  # (chunked == one prefill)
    # the trainer eats these records; eval_accept on the held-out one (base vs base)
    m = td.TrainDrafter(dd, d)
    l, w, _ = m.loss(r, torch.arange(P, len(ids) - 1))
    assert torch.isfinite(l)
    out = eval_accept.main(['--drafter', dd, '--base', dd, '--target', d, '--data', os.path.join(D, 'heldout'), '--cpu'])
    assert out['base'][0] == out['new'][0]

