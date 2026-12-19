"""The contract between the serving side (api/, sched.py) and an engine (engine.py in phase 2/3, FakeEngine now).

The serving side turns an HTTP request into a Prompt (token ids with media placeholders expanded, snapshot hints) and
one Request per choice. sched.Scheduler drives the engine through the methods of `Engine` below, one mixed step at a
time. The engine never parses output: after it samples a token it calls `Request.feed(token, logprob_info)`, which
runs the chat parser, the grammar, stop strings, max_tokens, logprob entries and engine-run tool search, and emits
the request's events. So every engine (real or fake) produces identical API behaviour for the same tokens.

Events a Request emits, emit('event', ev) (the scheduler adds the terminal 'done' / 'bad' / 'error' / 'oom'):
  ('open', k)                  a message body begins; k: reasoning | commentary | answer
  ('text', k, s, lps)          text of the open message; lps: logprob entries of its tokens (commentary / answer with
                               logprobs on, else None). A token's entry can ride on a later delta (held-back text).
  ('close', k)                 the message ended
  ('call_start', name)         a tool call began (its invoke name is known and declared)
  ('call_args', piece)         JSON text of the arguments, one piece per completed parameter (pieces add up)
  ('call_end', call)           {'name', 'arguments' (JSON text), 'args' (dict)}; ends a started call, or carries a
                               whole call that wasn't streamed
  ('search', call, result)     engine-run tool search (ARCHITECTURE §14.5): the model's call and {'names', 'text'}; its
                               output was injected and generation goes on in the same request
"""
import codecs
import hashlib
import html
import json
import os
import threading
import time
from dataclasses import dataclass, field

from chat.parse import _INVOKE, _PARAM, Parser
from chat.render import render_message
from chat.tok import EOM, EOS, EOT, FIRST_SPECIAL

MAX_SEARCHES = 8  # engine-run tool searches per request (a model looping on search gets an error text instead)


class BadRequest(ValueError):
    """The request can't be served as sent (-> HTTP 400)."""


class OutOfMemory(Exception):
    """CUDA out of memory after the engine's recovery path (-> HTTP 503; the client may retry)."""


class NoRoom(Exception):
    """Not enough free KV pages now: the scheduler requeues the request (head of line)."""


# ---------------------------------------------------------------------------------------------------- prompt

@dataclass
class Media:
    """One image or video of a prompt. The engine decodes `data` only when the prefix cache doesn't cover its
    placeholders (ARCHITECTURE §5 'Media and the cache')."""
    kind: str        # 'image' | 'video'
    data: bytes      # the file as sent
    hash: int        # blake2b-64 of data: the cache key of its placeholder positions
    spans: list      # [(start, n)]: runs of placeholder tokens (<|patch|> / <|video|>) in Prompt.ids, the LM rows the
    #                  ViT fills: one run per image, one per frame pair of a video (stamps / separators sit between)
    grid: tuple      # image (1, gh, gw) ViT patches; video (pairs, gh, gw)
    layout: dict = None  # video: media.video_layout() (frame indices, timestamps, resize); None for images


@dataclass
class Prompt:
    ids: list               # token ids, BOS first, media placeholders expanded
    media: list = field(default_factory=list)  # [Media] in prompt order
    hints: list = field(default_factory=list)  # extra snapshot positions, sorted: the newest message's start, Anthropic
    #                                            cache_control breakpoints (ARCHITECTURE §5 'Where snapshots go' 3-4)
    keep: bool = False      # a continued chat (assistant/tool turn or tools): worth an SSD copy (§5)
    newest: int = None      # where the newest message starts (also in hints)


def media_hash(data):
    return int.from_bytes(hashlib.blake2b(data, digest_size=8).digest(), 'little')


def cache_keys(prompt):
    """Prefix-cache key per position: the token id; a media placeholder -(1 + (media hash + index) % 2^62), so two
    prompts share a cached prefix only where the same media bytes sit at the same place (lesson: never serve a cached
    image for another image). kvpool hashes these, chained per page, with the weights / edit / FORMAT ids."""
    k = list(prompt.ids)
    for m in prompt.media:
        i = 0
        for a, n in m.spans:  # (a video's stamps and separators between the pair runs keep their token ids)
            for j in range(n):
                k[a + j] = -1 - (m.hash + i) % (1 << 62)
                i += 1
    return k


# ---------------------------------------------------------------------------------------------------- sampling

@dataclass
class Sampling:
    """Per-request sampler settings (device sampler, ARCHITECTURE §6 #9). Defaults: Meta's generation_config."""
    temperature: float = 1.0
    top_p: float = 0.95
    top_k: int = 64
    min_p: float = 0.0
    seed: int = None          # None: the Request draws a random one (spec / exact accept always runs seeded)
    presence: float = 0.0
    frequency: float = 0.0
    repetition: float = 1.0
    bias: dict = None         # {token id: bias}
    min_tokens: int = 0
    logprobs: int = None      # None: off; else top_logprobs count 0..20


# ---------------------------------------------------------------------------------------------------- request

class Request:
    """One generation. Built by the API layer, queued by the scheduler, stepped by the engine.

    Engine-facing fields:
      prompt, ids        the Prompt and its ids (ids grows when an engine-run tool search injects its output)
      sp                 Sampling; mask() the grammar's next-token bitmask (int32 [VOCAB/32] or None: unconstrained);
                         ban() token ids banned now (min_tokens holds off EOS/EOT/stop ids)
      pending            tokens to run through the model before the next sample: the last sampled token, plus the
                         injected tool-search output (several tokens: the engine prefills them inside the decode row)
      max_tokens         output budget (the engine reserved prompt + max_tokens pages at start)
      out                sampled tokens so far; feed(t, info) appends (returns False once done)
      done / err         set by feed / the engine; the scheduler ends the request
      a, cached, slot    engine bookkeeping: next prefill position, restored prefix length, decode slot
      prio, order, cancel  scheduler bookkeeping (cancel: a threading.Event, set when the client is gone)
      spec, prediction   speculative decoding on/off; copy-draft source ids (phase 4)
    """

    def __init__(self, prompt, tok, *, max_tokens, sp=None, stop=(), stop_ids=(), cons=None, schemas=None,
                 names=None, search=None, prio=0, cancel=None, emit=None, stats=None, spec=True, prediction=None,
                 raw=False):
        """schemas: {tool name: parameters} (string-typed arguments stay raw); names: callable tool names (a call to
        any other name is text, never an empty call); search: an engine-run tool search (api/toolsearch.ToolSearch)
        or None; raw: /v1/completions (no chat format: every token is answer text until EOS/EOT)."""
        self.prompt, self.ids, self.tok = prompt, list(prompt.ids), tok
        self.max_tokens, self.sp = max_tokens, sp or Sampling()
        if self.sp.seed is None:
            self.sp.seed = int.from_bytes(os.urandom(8), 'little') >> 1
        self.stopper = Stop(stop) if stop else None
        self.stop_ids = frozenset(stop_ids or ())
        self.cons, self.schemas, self.names, self.search = cons, schemas or {}, names, search
        self.prio, self.cancel = prio, cancel or threading.Event()
        self.emit, self.stats = emit or (lambda *a: None), {} if stats is None else stats
        self.spec, self.prediction, self.raw = spec, prediction, raw
        self.parser = None if raw else Parser(tok, self.schemas)
        self._utf8 = codecs.getincrementaldecoder('utf-8')('replace')  # (raw mode: a character split across tokens)
        self.out, self.pending, self.injected, self.injected_ids = [], [], 0, []  # (injected: tool-search output)
        self.done, self.err, self.order = False, None, None
        self.a = self.cached = 0
        self.slot = None
        self.n_reason = self.searches = 0
        self.calls, self._call, self._lp, self._open = [], None, [], None
        self.t_arrive = self.t_start = time.time()
        self.t_first = None

    # -------------------------------------------------- sampling hooks
    def mask(self):
        """Next-token bitmask (int32 [VOCAB / 32], bit j of word w = token 32w + j allowed) or None."""
        return None if self.cons is None else self.cons.mask()

    def ban(self):
        if len(self.out) >= self.sp.min_tokens:
            return ()
        return (EOS, EOT) + tuple(sorted(self.stop_ids))

    def need(self):
        """Pages to reserve: prompt + output budget (+ injected search output, grown as it comes)."""
        return len(self.ids) + self.max_tokens + self.injected

    # -------------------------------------------------- output
    def feed(self, t, info=None):
        """Token t was sampled (info: (logprob, [(id, logprob)]) when logprobs are on). -> False once done (the engine
        stops feeding this request). A failure here is the engine's to contain: it sets err and done."""
        if self.done:
            return False
        if self.t_first is None:
            self.t_first = time.time()
        self.out.append(t)
        self.pending = [t]
        if self.cons is not None:
            self.cons.accept(t)
        natural = False
        if self.raw:
            natural = t in (EOS, EOT) or t in self.stop_ids
            if not natural:
                self._lp_entry(t, info)
                self._text('answer', self._utf8.decode(self.tok.token_bytes(t)) if t < FIRST_SPECIAL else '')
        else:
            if self.parser.state == 'body' and self.parser.kind == 'reasoning' and t not in (EOM, EOT, EOS):
                self.n_reason += 1
            elif self.parser.state == 'body' and self.parser.kind in ('commentary', 'answer'):
                self._lp_entry(t, info)
            for ev in self.parser.feed([EOT if t in self.stop_ids else t]):
                natural = self._event(ev) or natural
            if not natural and self.parser.state == 'body' and self.parser.kind == 'tool' and self._call is not None:
                self._call.update(''.join(self.parser.body), self)
        if self.done:  # a stop string hit inside _text
            return False
        if natural or len(self.out) >= self.max_tokens:
            self._finish('stop' if natural else 'length')
            return False
        return True

    def _lp_entry(self, t, info):
        if info is not None and self.sp.logprobs is not None and t < FIRST_SPECIAL:
            self._lp.append(dict(tok_entry(self.tok, t, info[0]),
                                 top_logprobs=[tok_entry(self.tok, i, v) for i, v in info[1][:self.sp.logprobs]]))

    def _send(self, *ev):
        self.emit('event', ev)

    def _text(self, k, s):
        if k == 'answer' and self.stopper is not None:
            s, hit = self.stopper.feed(s)
            if hit is not None:
                self.stats['stop_sequence'] = hit
                if s or self._lp:
                    self._send('text', k, s, self._take_lp())
                self._finish('stop')
                return
        if s or (self._lp and k != 'reasoning'):
            self._send('text', k, s, self._take_lp() if k != 'reasoning' else None)

    def _take_lp(self):
        if self.sp.logprobs is None:
            return None
        lp, self._lp = self._lp, []
        return lp

    def _close(self):
        k, self._open = self._open, None
        if k is None:
            return
        if k == 'answer' and self.stopper is not None and (held := self.stopper.flush()):
            self._send('text', k, held, self._take_lp())
        elif self._lp:
            self._send('text', k, '', self._take_lp())
        self._send('close', k)

    def _event(self, ev):
        """One parser event -> request events. -> True when the turn ended naturally (EOT / EOS / stop id)."""
        kind = ev[0]
        if kind == 'start':
            if ev[1] == 'tool':
                self._call = _Call(self)
            else:
                self._open = ev[1]
                self._send('open', ev[1])
        elif kind == 'delta':
            self._text(ev[1], ev[2])
        elif kind == 'tool_call':
            self._end_call(ev[1], ev[2], ev[3])
        elif kind == 'stop':
            self._close()
        elif kind == 'end':
            if ev[1] == 'eot' and self._search_pending is not None:
                return self._inject()
            return True
        return False

    _search_pending = None

    def _end_call(self, name, args, raw):
        c, self._call = self._call, None
        if c is None:
            c = _Call(self)
        if args is not None and self.search is not None and name == self.search.name:
            self._search_pending = (name, args)
            return
        if args is not None and name in (self.names or ()):
            if not c.started:
                c.start(name, self)
            final = json.dumps(args, ensure_ascii=False)
            if final.startswith(c.sent):  # (else a repeated key: the pieces sent stand, call_end has the truth)
                self._send('call_args', final[len(c.sent):])
            call = {'name': name, 'arguments': final, 'args': args}
        elif c.started:  # cut short (max_tokens): the call with what streamed (never an empty call)
            if c.sent:
                self._send('call_args', '}')
            text = c.sent + '}' if c.sent else '{}'
            call = {'name': c.name, 'arguments': text, 'args': json.loads(text)}
        else:  # not a call of a declared tool: the text as the model wrote it
            self._open = 'answer'
            self._send('open', 'answer')
            self._text('answer', raw)
            self._close()
            return
        self.calls.append(call)
        self._send('call_end', call)

    def _inject(self):
        """Run the engine-side tool search, queue its output + a new assistant header as prompt tokens (pending), and
        restart the parser / grammar for the next turn. -> False (not the end)."""
        name, args = self._search_pending
        self._search_pending = None
        self.searches += 1
        if self.searches > MAX_SEARCHES:
            names, text = [], f'Tool search limit ({MAX_SEARCHES}) reached for this turn: use a loaded tool or answer.'
        else:
            names, text = self.search.run(args)
        call = {'name': name, 'arguments': json.dumps(args, ensure_ascii=False), 'args': args}
        self._send('search', call, {'names': names, 'text': text})
        ids = self.tok.encode(render_message({'role': 'tool', 'name': name, 'content': text}, None, []) +
                              '<|start|>assistant')
        self.pending = self.pending + ids
        self.injected += len(ids)
        self.injected_ids += ids
        self.parser = Parser(self.tok, self.schemas)
        if self.cons is not None:
            self.cons.new_turn()
        return False

    def _finish(self, reason):
        if self.done:
            return
        self.done = True
        if self._call is not None:  # a tool message cut short
            if self.parser is not None and self.parser.state == 'body':
                raw = ''.join(self.parser.body)
                self._call.update(raw, self)
                if self._call.started:
                    self._end_call(self._call.name, None, raw)
                else:
                    self._call = None
                    if raw:
                        self._open = 'answer'
                        self._send('open', 'answer')
                        self._text('answer', raw)
                        self._close()
            self._call = None
        self._close()
        n = len(self.out)
        self.stats.update(completion_tokens=n, reasoning_tokens=self.n_reason, tool_calls=self.calls,
                          finish_reason=reason, injected_tokens=self.injected, searches=self.searches,
                          decode_s=time.time() - (self.t_first or time.time()))


class _Call:
    """A tool message being streamed: call_start once `<atem:invoke name="N">` names a declared tool, then one JSON
    piece per completed `<atem:parameter>` (values typed as chat.parse.parse_tool_body types them), so the pieces add
    up to json.dumps(args)."""

    def __init__(self, r):
        self.name, self.started, self.sent, self.pos = None, False, '', None

    def start(self, name, r):
        self.name, self.started = name, True
        r._send('call_start', name)

    def update(self, raw, r):
        if self.pos is None:
            m = _INVOKE.search(raw)
            if m is None:
                return
            self.name, self.pos = html.unescape(m['name']), m.end()
            if r.search is not None and self.name == r.search.name or self.name not in (r.names or ()):
                self.pos = len(raw) + (1 << 40)  # (buffered: the end decides)
                return
            self.start(self.name, r)
        if not self.started:
            return
        props = (r.schemas.get(self.name) or {}).get('properties') or {}
        for p in _PARAM.finditer(raw, self.pos):
            key, v = html.unescape(p['key']), p['value']
            if (props.get(key) or {}).get('type') != 'string':
                try:
                    v = json.loads(v)
                except ValueError:
                    pass
            piece = ('{' if not self.sent else ', ') + json.dumps(key, ensure_ascii=False) + ': ' + \
                json.dumps(v, ensure_ascii=False)
            self.sent += piece
            self.pos = p.end()
            r._send('call_args', piece)


def tok_entry(tok, t, lp):
    """OpenAI logprob entry of token t: text, logprob (-inf -> -9999.0, OpenAI's floor), utf-8 bytes."""
    b = tok.token_bytes(t)
    return {'token': b.decode('utf-8', 'replace'), 'logprob': max(float(lp), -9999.0), 'bytes': list(b)}


class Stop:
    """Stop strings on answer text. feed(delta) -> (text safe to emit, the stop string hit or None): on a hit the text
    ends just before the earliest stop string; otherwise a tail that could still start a stop string is held back
    (flush() at the end of the message)."""

    def __init__(self, stops):
        self.stops, self.held = [s for s in stops if s], ''

    def feed(self, d):
        s = self.held + d
        hits = [(i, x) for x in self.stops if (i := s.find(x)) >= 0]
        if hits:
            i, x = min(hits)
            self.held = ''
            return s[:i], x
        k = max((j for x in self.stops for j in range(1, min(len(x), len(s) + 1)) if s.endswith(x[:j])), default=0)
        self.held = s[len(s) - k:]
        return s[:len(s) - k], None

    def flush(self):
        out, self.held = self.held, ''
        return out


# ---------------------------------------------------------------------------------------------------- engine

class Engine:
    """What sched.Scheduler needs from an engine. Attributes:
      tok        chat.tok.Tok (or a stand-in with encode / decode / token_bytes)
      slots      requests running at once (one prefill + decodes); each holds a decode slot from start to finish
      max_ctx    context limit (prompt + max_tokens)
      chunk      prefill rows per step when nothing decodes; mix_chunk: when decodes ride along (the mixed-step
                 budget, ARCHITECTURE §9: ~60 ms, so a long prefill doesn't stall streams below ~15 tok/s)
      parked     GPU-parked states (len() for metrics)

    Thread model: every method below runs on the scheduler thread, except prepare(), which the API layer calls from an
    executor before the request is queued.
    """
    tok = None
    slots = 1
    max_ctx = 1 << 20
    chunk = 8192
    mix_chunk = 2048
    parked = ()

    def can_start(self, r):
        """Cheap admission pre-check (no restore, no disk reads): pages for r.need() could be found now."""
        raise NotImplementedError

    def uncached(self, r):
        """Prefill tokens r still has: exact once started; for a waiting request, its prompt minus the longest
        GPU-parked prefix (an upper bound: disk states aren't looked up). Short-first uses it."""
        raise NotImplementedError

    def start(self, r):
        """Restore the longest cached prefix of r (GPU park or disk: global pages [0, S) + the window snapshot at S,
        §5), set r.cached = r.a = S, reserve pages for r.need() and take decode slot r.slot (the scheduler picks it).
        NoRoom if the pool is short even after pushing parked states out (nothing held then). OutOfMemory /
        BadRequest fail the request."""
        raise NotImplementedError

    def step(self, prefill, n, decode):
        """One mixed forward (§3.7): up to n prompt rows of `prefill` (None: none) from r.a, plus one decode (or
        verify) row group for every request in `decode`. The engine may end the chunk early on a snapshot position
        (prompt.hints and its own MG_SNAP_EVERY schedule). For each decode request it runs r.pending through the model
        (usually 1 token; more after an injected tool-search output), then samples with r.sp, r.mask(), r.ban() and
        calls r.feed(t, info) per accepted token until feed returns False (speculation: several per step). When the
        prefill's prompt is done in this step, its first token is sampled and fed the same way and r.a == len(r.ids).
        A failure confined to one request sets r.err (and r.done): a prefill chunk's OutOfMemory (after the engine
        pushed parked states out and retried once) is the prefill's alone. OutOfMemory raised from step() (decode rows
        half-updated) fails every request in the step."""
        raise NotImplementedError

    def preempt(self, r):
        """Stop r's prefill between chunks (short-first): progress parked (the next start resumes at r.a), pages and
        slot released."""
        raise NotImplementedError

    def finish(self, r):
        """r leaves (done, error, cancel): pages and slot released. If r finished naturally and is worth keeping
        (prompt.keep), the end-of-generation snapshot is parked and its pages published (§5 snapshot 2)."""
        raise NotImplementedError

    def drop_parked(self, r):
        """A waiting request was cancelled: its parked progress (from a preemption) is useless now."""


class PrefixCache:
    """The cache interface engine.py uses: kvpool.KVPool implements it (phase 1, kvpool half). Keys are
    cache_keys(prompt) lists, accepted as they are; the weights id, edit id and FORMAT join every page hash (lesson 1).
      KVPool(n_tokens, dev, wid, edit, cache_dir, cap_gb=512, min_free_gb=30, io=HostIO())
      new_table() / reserve(tbl, n) -> bool / release(tbl) / can_admit(n, tbl=None) / fork(tbl, P)
      publish(tbl, keys, n, keep)        full pages of keys[:n] become shareable (prompt end, reply end)
      match(keys)                        longest page-chain match
      park(tbl, keys, state, keep)       GPU-park a state at len(keys) (prompt end, preemption, end of generation)
      release_parked(nbytes)             VRAM pressure: push parks out (lesson 4)
      save_state(tbl, keys, state)       window snapshot at len(keys) (= `snapshot at pos`: keys[:pos]); the table is
                                         needed for the partial last page
      restore_point(keys, upto) -> (S, src)   index only: the scheduler's cost estimate (Engine.uncached)
      restore(keys, upto) -> (tbl, S, state)  tbl covers [0, S); (None, 0, None) when nothing matches
      deepest(keys, P)                   deepest SSD state prefixing keys (snap_next's `last`)
      kvpool.snap_next(L, P, a, last, B, every, hints)  next snapshot position; prefill chunks end there; hints =
                                         Prompt.hints (cache_control breakpoints)
      poll() / flush() / close()         writer-thread housekeeping
      free_pages() / parked_bytes()      metrics
    state: {'win': bf16 [min(P, 2048), 39, 2, 2, 128] (sliding K/V), 'dwin' (drafter window, optional), 'logits'
    (parks only)}. A prompt-end state restored from disk has no logits: the engine re-runs position S-1 (restore at
    S-1 + a 1-token prefill) before sampling, so the scheduler sees an ordinary prefill with r.cached = S - 1 or S.
    """
