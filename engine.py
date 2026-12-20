"""The engine: engine_api.Engine over model.py, the kvpool prefix cache and the device sampler (ARCHITECTURE §5, §6).

Phase 2 runs it on the torch path (CPU; model.py is built from tests/kref.py), end to end behind server.py: text,
image and video prompts, chunked prefill that ends on snapshot positions, batched decode rows riding along in the
same step, GPU parks at prompt end (with logits) and at the end of a kept generation, SSD window snapshots inside
long kept prompts, restores from either (a disk state at the prompt end has no logits: position S - 1 is re-run),
preemption by park, and the kref sampler (seeded Gumbel noise: reproducible per request, independent of batching).
Not yet here (phase 3/4): CUDA graphs, OOM recovery (CPU has none to recover), speculative decoding (model.forward
already returns the DFlash-2 taps), the drafter window in snapshots.

    eng = Engine()                         # env: MG_MODEL, MG_EDIT, MG_CACHE_DIR, MG_POOL_TOKENS, MG_SLOTS, MG_THREADS
"""
import os
import tempfile

import torch

import engine_api as ea
import kvpool
import media
import ref
from chat.tok import Tok
from model import Model, Rows
from tests import kref

MODEL_DIR = os.environ.get('MG_MODEL', os.path.expanduser('~/llm/models/Muse-Glimmer-1.5-30B-NVFP4'))


class Engine(ea.Engine):
    def __init__(self, model_dir=MODEL_DIR, edit=None, pool_tokens=None, slots=None, cache_dir=kvpool.CACHE_DIR,
                 chunk=2048, mix_chunk=512, snap_min=kvpool.SNAP_MIN, snap_every=kvpool.SNAP_EVERY, threads=None):
        torch.set_num_threads(threads or int(os.environ.get('MG_THREADS', 4)))
        edit = os.environ.get('MG_EDIT') if edit is None else edit
        self.tok = Tok(model_dir)
        self.m = Model(model_dir, ref.load_edit(edit) if edit else {})
        n = pool_tokens or int(os.environ.get('MG_POOL_TOKENS', 65536))
        wid = kvpool.weights_id([model_dir], cache_dir) if cache_dir else 'no-cache'
        self.pool = kvpool.KVPool(n, 'cpu', wid=wid, edit=kvpool.edit_id(edit), cache_dir=cache_dir)
        self.slots = slots or int(os.environ.get('MG_SLOTS', 4))
        self.max_ctx = min(1 << 20, n)
        self.chunk, self.mix_chunk = chunk, mix_chunk
        self.snap_min, self.snap_every = snap_min, snap_every
        self.on_launch = None  # (the scheduler sets Outbox.flush)
        self._snap_at = None

    @property
    def parked(self):
        return self.pool.parks

    # ------------------------------------------------------------------------------------------------ admission
    def can_start(self, r):
        return self.pool.can_admit(r.need())

    def uncached(self, r):
        if getattr(r, '_s', None) is not None:
            return len(r.ids) - r.a
        S, src = self.pool.restore_point(ea.cache_keys(r.prompt))
        return len(r.ids) - (S if isinstance(src, kvpool.Park) else 0)

    def start(self, r):
        keys = ea.cache_keys(r.prompt)
        tbl, S, st = self.pool.restore(keys)
        if tbl is None:
            tbl, S = self.pool.new_table(), 0
        if not self.pool.reserve(tbl, r.need()):
            self.pool.release(tbl)
            raise ea.NoRoom(f'{-(-r.need() // kvpool.PAGE)} pages')
        s = self.m.seq(self.pool)
        s.tbl = tbl
        if S:
            s.load(st, S)
        r._s, r._keys, r._feats, r._hist, r._logits = s, keys, {}, [], None
        r._last = self.pool.deepest(keys, len(keys)) if self.pool.dir else 0
        if S == len(r.ids) and st.get('logits') is not None:
            r._logits = st['logits'].clone()
        elif S == len(r.ids):
            S -= 1  # a disk state has no logits: re-run position S - 1 (its window is all in the snapshot; rewriting
            #        its K/V gives the same bits)
        r.a = r.cached = r._n = S

    # ------------------------------------------------------------------------------------------------ steps
    def step(self, prefill, n, decode):
        if decode and self.on_launch is not None:
            self.on_launch()
        groups, pf = [], None
        if prefill is not None:
            r = prefill
            if r._logits is not None and r.a >= len(r.ids):
                lg, r._logits = r._logits, None
                self._take(r, lg)
            else:
                end = self._chunk_end(r, n)
                pf = Rows(r._s, r.a, r.ids[r.a:end], logits='last' if end == len(r.ids) else None,
                          media=self._media_rows(r, r.a, end))
                groups.append(pf)
        dec = [(r, Rows(r._s, r._n, list(r.pending), logits='last')) for r in decode if not r.done]
        groups += [g for _, g in dec]
        if groups:
            self.m.forward(groups)
        if pf is not None:
            r, end = prefill, prefill.a + len(pf.ids)
            r.a = r._n = end
            if self._snap_at == end:
                self._save(r, end)
            if end == len(r.ids):
                r._feats = {}
                if end >= self.snap_min:
                    self.pool.park(r._s.tbl, r._keys, dict(r._s.state(end), logits=pf.out[-1].clone()),
                                   keep=r.prompt.keep)
                self._take(r, pf.out[-1])
        for r, g in dec:
            r._hist += g.ids
            r._n += len(g.ids)
            self._take(r, g.out[-1])
        self.pool.poll()

    def _chunk_end(self, r, n):
        """The chunk's end: n rows, the prompt end, or the next snapshot position (kept chats only, §5)."""
        L, end = len(r.ids), min(len(r.ids), r.a + n)
        self._snap_at = None
        if r.prompt.keep and self.pool.dir:
            while True:
                p = kvpool.snap_next(L, r.cached, r.a, r._last, r.prompt.newest, self.snap_every, r.prompt.hints,
                                     self.snap_min)
                if p is None or p > r.a:
                    break
                self._save(r, p)  # (p == r.a: the state is the current one)
            if p is not None and p <= end:
                end = self._snap_at = p
        return end

    def _save(self, r, p):
        self.pool.save_state(r._s.tbl, r._keys[:p], r._s.state(p))
        r._last = p  # even when the write was skipped (lesson 2)

    def _media_rows(self, r, a, b):
        """(mask [b - a], feats) for the media pads in [a, b): each media item's ViT runs once, when first needed."""
        mask = torch.zeros(b - a, dtype=torch.bool)
        feats = []
        for mi, m in enumerate(r.prompt.media):
            o = 0
            for s, k in m.spans:
                lo, hi = max(a, s), min(b, s + k)
                if lo < hi:
                    if mi not in r._feats:
                        r._feats[mi] = self._vision(m)
                    mask[lo - a:hi - a] = True
                    feats.append(r._feats[mi][o + lo - s:o + hi - s])
                o += k
        return (mask, torch.cat(feats)) if feats else None

    def _vision(self, m):
        if m.kind == 'image':
            px, grid = media.preprocess_image(media.decode_image(m.data))
            return self.m.vision(px, grid, False)
        lay = m.layout
        with tempfile.NamedTemporaryFile(suffix='.vid') as f:
            f.write(m.data)
            f.flush()
            pr = media.probe(f.name)
            frames = media.decode_frames(f.name, lay['indices'], pr['width'], pr['height'])
        px, grid = media.preprocess_video(frames, lay['size'])
        assert tuple(grid) == tuple(lay['grid']), (grid, lay['grid'])
        return self.m.vision(px, grid, True)

    # ------------------------------------------------------------------------------------------------ sampling
    def _take(self, r, x):
        try:
            t, info = self.sample(r, x)
            r.feed(t, info)
        except Exception as e:  # (only this request fails)
            r.err, r.done = e, True

    @staticmethod
    def sample(r, x):
        """kref sampler on one logits row for request r: -> (token, logprob info or None)."""
        sp, V = r.sp, x.shape[0]
        counts = seen = bias = None
        if sp.repetition != 1.0 or sp.frequency or sp.presence:
            counts = torch.bincount(torch.tensor(r.out, dtype=torch.long), minlength=V)[:V] if r.out else \
                torch.zeros(V, dtype=torch.long)
            seen = torch.zeros(V, dtype=torch.bool)
            seen[torch.tensor(r.prompt.ids, dtype=torch.long)] = True
        if sp.bias:
            bias = torch.zeros(V)
            for k, v in sp.bias.items():
                bias[int(k)] = float(v)
        xp = kref.process_logits(x, bias, counts, seen, sp.repetition, sp.frequency, sp.presence, r.ban(), r.mask())
        thr = kref.sample_threshold(xp, sp.temperature, sp.top_p, sp.top_k, sp.min_p) if sp.temperature > 0 else None
        t = kref.sample_pick(xp, sp.temperature, thr, sp.seed, len(r.out))
        return t, (kref.logprobs(xp, t, sp.logprobs) if sp.logprobs is not None else None)

    # ------------------------------------------------------------------------------------------------ ends
    def preempt(self, r):
        if r.a > 0:
            self.pool.park(r._s.tbl, r._keys[:r.a], r._s.state(r.a), keep=False)
        self._release(r)

    def finish(self, r):
        s = getattr(r, '_s', None)
        if s is None:
            return
        if r.err is None and r.stats.get('finish_reason') == 'stop' and r.prompt.keep and r._hist:
            P = r._n  # the last sampled token has no K/V yet: the next turn's prompt re-renders it
            self.pool.park(s.tbl, r._keys + r._hist[:P - len(r.ids)], s.state(P), keep=True)
        self._release(r)

    def _release(self, r):
        self.pool.release(r._s.tbl)
        r._s = r._feats = None

    def drop_parked(self, r):
        keys = torch.tensor(ea.cache_keys(r.prompt)[:r.a], dtype=torch.long)
        for pk in list(self.pool.parks):
            if not pk.keep and pk.P == r.a and torch.equal(pk.keys, keys):
                self.pool._drop_park(pk)
