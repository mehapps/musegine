"""FakeEngine: engine_api.Engine on the CPU without a model, for the API / grammar / scheduler suites.

Output comes from a script: script(r) -> token ids (default: ` to=user<|message|>ok<|eot|>`). A scripted token the
request's mask or ban refuses (a grammar forcing something else) and every token past the script are sampled from
logits(r) (default zeros) under the mask, seeded by the request: so forced tool calls / JSON can be exercised. Pages
(256 tokens each) are counted; a prefix cache keeps the cache_keys of finished `keep` prompts: a restore from a parked
state resumes at S with its logits, one "from disk" (disk=True) has none and re-runs position S - 1, as the real
engine does with a kvpool SSD state. Timing: a step sleeps chunk_s (prefill rows in it) or step_s (decodes only).
Names for the scheduler suites: r.name; r.fake_noroom (always NoRoom), r.fake_oom (OutOfMemory in prefill).
spec_k > 1: every decode row accepts up to spec_k tokens per step (speculation's multi-feed path)."""
import threading
import time

import torch

import grammar
from engine_api import Engine, NoRoom, OutOfMemory, cache_keys

PAGE = 256


class FakeEngine(Engine):
    def __init__(self, tok, slots=4, pages=4096, chunk=64, mix_chunk=16, chunk_s=0.0, step_s=0.0, max_ctx=1 << 20,
                 script=None, logits=None, spec_k=1, disk=False):
        self.tok, self.slots, self.total, self.free = tok, slots, pages, pages
        self.chunk, self.mix_chunk, self.chunk_s, self.step_s, self.max_ctx = chunk, mix_chunk, chunk_s, step_s, max_ctx
        self.script = script or (lambda r: tok.encode(' to=user<|message|>ok<|eot|>'))
        self.logits, self.spec_k, self.disk = logits, spec_k, disk
        self.parked, self.saved, self.log, self.lock = [], [], [], threading.Lock()
        self.on_launch = None  # (the scheduler sets Outbox.flush)

    def L(self, *e):
        with self.lock:
            self.log.append(e + (time.time(),))

    def has(self, *e):
        return any(x[:len(e)] == e for x in self.log)

    @staticmethod
    def name(r):
        return getattr(r, 'name', id(r))

    def _hit(self, r):
        k = cache_keys(r.prompt)
        return max((len(s) for s in self.saved if len(s) <= len(k) and k[:len(s)] == s), default=0)

    def can_start(self, r):
        return True

    def uncached(self, r):
        return len(r.ids) - (r.a if r.slot is not None else max(r.a, self._hit(r)))

    def start(self, r):
        self.L('start', self.name(r))
        need = -(-r.need() // PAGE)
        if getattr(r, 'fake_noroom', False) or need > self.free:
            self.L('noroom', self.name(r))
            raise NoRoom(f'{need} pages')
        self.free -= need
        r.held = need
        if r.a == 0:  # (a preempted prefill keeps its progress, as the engine's park does)
            P = self._hit(r)
            if P:
                r.a = r.cached = P - 1 if self.disk else P  # a disk state has no logits: re-run position S - 1

    def step(self, prefill, n, decode):
        t0 = time.time()
        if prefill is not None:
            if getattr(prefill, 'fake_oom', False):  # (confined to the prefill: the decodes in the step go on)
                prefill.err, prefill.done = OutOfMemory('out of GPU memory (test)'), True
                prefill = None
        if prefill is not None:
            rows = min(n, len(prefill.ids) - prefill.a)
            prefill.a += rows
            self.L('chunk', self.name(prefill), rows, n, t0)
        if decode and self.on_launch is not None:
            self.on_launch()
        time.sleep(self.chunk_s if prefill is not None else self.step_s if decode else 0)
        if decode:
            self.L('step', len(decode), tuple(self.name(r) for r in decode), t0)
        for r in decode:
            for _ in range(self.spec_k):
                if not self._feed(r):
                    break
        if prefill is not None and prefill.a >= len(prefill.ids):
            self._feed(prefill)

    def _feed(self, r):
        try:
            return r.feed(*self._sample(r))
        except Exception as e:  # (as the engine: only this request fails)
            r.err, r.done = e, True
            return False

    def _sample(self, r):
        if not hasattr(r, '_script'):
            r._script = list(self.script(r))
        i = len(r.out)
        bits, ban = r.mask(), r.ban()
        t = r._script[i] if i < len(r._script) else None
        if t is None or not grammar.allowed(bits, t) or t in ban:
            lg = (self.logits(r) if self.logits else torch.zeros(grammar.VOCAB)).float().clone()
            grammar.apply(lg, bits)
            if ban:
                lg[list(ban)] = float('-inf')
            g = torch.Generator().manual_seed((r.sp.seed + i) % (1 << 63))
            t = int(torch.softmax(lg, -1).multinomial(1, generator=g))
        info = None
        if r.sp.logprobs is not None:
            info = (-0.5, [(t, -0.5)] + [((t + j) % 1000, -1.0 - j) for j in range(1, 21)])
        return t, info

    def preempt(self, r):
        self.L('preempt', self.name(r))
        self.parked.append(r)
        self._release(r)

    def finish(self, r):
        self.L('finish', self.name(r))
        if r in self.parked:
            self.parked.remove(r)
        if r.done and r.err is None and r.prompt.keep:
            self.saved.append(cache_keys(r.prompt))
        self._release(r)

    def _release(self, r):
        self.free += getattr(r, 'held', 0)
        r.held = 0

    def drop_parked(self, r):
        if r in self.parked:
            self.parked.remove(r)
