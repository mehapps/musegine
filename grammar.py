"""Token masks for Muse Glimmer's assistant turns: xgrammar over the full 202,048-token vocabulary.

A turn is a sequence of messages ` to=R<|message|>BODY<|eom|>` / `<|start|>assistant to=R<|message|>...`, the last
one ending in `<|eot|>` (chat/parse.py). `Turn` is a host state machine over the special tokens; xgrammar matchers
cover the text segments that are constrained:
  header      the recipient R: only the recipients allowed now (self, commentary, user, the callable tools). With tools
              it is always constrained (a call can only name a declared tool, inkgine 11-24); reasoning (`self`) is
              never banned while the thinking budget lasts (lesson 6).
  tool body   `<atem:function_calls>\\n<atem:invoke name="N">\\n` + parameters + `</atem:invoke>\\n</atem:function_calls>`;
              a parameter is `<atem:parameter name="K">V</atem:parameter>\\n`, V raw text for string-typed ones (never
              containing `</atem:parameter>`), else JSON checked against the property schema. Up to 4 parameters: any
              order, each at most once, required ones present; more: any order, any count (as xgrammar's any_order).
  answer      response_format JSON (`to=user` body).
Free segments (reasoning, commentary, the answer without JSON, everything under tool_choice auto until a tool is
addressed) get no mask at all: tool_choice auto is lazy, a malformed call can't be written, and Request.feed turns a
call it can't parse into text (never an empty call).

Every text region excludes the substring `<|`: the template escapes it out of caller text, and the special tokens
(given their `<|...|>` text in the vocabulary so token formats can name them) then only appear where the state machine
allows them.

Masks are int32 [VOCAB / 32] bitmasks (bit j of word w: token 32w + j allowed), xgrammar's layout, which the device
sampler applies directly.
"""
import copy
import functools
import itertools
import json
import re

import numpy as np
import torch
import xgrammar as xgr

from chat.render import esc, esc_attr, esc_header
from chat.tok import EOM, EOS, EOT, MESSAGE, START, VOCAB

WORDS = VOCAB // 32  # 6,314 (202,048 is a multiple of 32)
NO_TEXT = '<|'
CLOSE = '</atem:parameter>'
ANY_ORDER_MAX = 4  # up to this many parameters: exact any-order (ordered subsets, 65 sequences at 4)
JSON_WS = 32       # response_format: longest whitespace run (pretty-printing allowed, no whitespace loops)
ARG_WS = 2         # JSON tool-argument values (the template writes json.dumps: one space)
_HEADER = re.compile(r'\bto=(.*)\Z', re.S)
_compilers = {}


def compiler(tok):
    """One xgrammar compiler per tokenizer: every token's bytes, special tokens as their `<|...|>` text, no global
    stop token (each matcher names its own)."""
    c = _compilers.get(id(tok))
    if c is None:
        info = xgr.TokenizerInfo([tok.token_bytes(i) for i in range(VOCAB)], xgr.VocabType.RAW, vocab_size=VOCAB,
                                 stop_token_ids=[])
        c = _compilers[id(tok)] = xgr.GrammarCompiler(info, max_threads=4)
    return c


def _compile(tok, fmt):
    return compiler(tok).compile_structural_tag(json.dumps({'type': 'structural_tag', 'format': fmt}))


@functools.lru_cache(maxsize=64)
def const_bits(only=(), ban=()):
    """Bitmask allowing exactly `only` (when given), else everything but `ban`."""
    a = torch.zeros(VOCAB, dtype=torch.bool) if only else torch.ones(VOCAB, dtype=torch.bool)
    a[list(only)] = True
    a[list(ban)] = False
    return pack(a)


def pack(allowed):
    """bool [VOCAB] -> int32 [WORDS] (xgrammar's bit order)."""
    return torch.from_numpy(np.packbits(allowed.numpy(), bitorder='little').view(np.int32).copy())


def unpack(bits):
    """int32 [..., WORDS] -> bool [..., VOCAB]."""
    sh = torch.arange(32, dtype=torch.int32)
    return ((bits[..., :, None] >> sh) & 1).bool().flatten(-2)[..., :VOCAB]


def apply(row, bits):
    """Mask logits row [VOCAB] (float, in place) with bitmask bits (None: unchanged). -> row."""
    if bits is not None:
        row.masked_fill_(~unpack(bits), float('-inf'))
    return row


def allowed(bits, t):
    return bits is None or bool((int(bits[t >> 5]) >> (t & 31)) & 1)


# ------------------------------------------------------------------------------------------------ formats

def _json_fmt(schema, ws, excludes):
    return {'type': 'json_schema', 'json_schema': schema, 'excludes': excludes, 'max_whitespace_cnt': ws}


def compile_format(tok, rf):
    """response_format / text.format / output_config.format -> CompiledGrammar for the answer body, or None (text).
    ValueError on a bad format."""
    t = (rf or {}).get('type', 'text')
    if t == 'text':
        return None
    if t == 'json_object':
        schema = {'type': 'object'}
    elif t == 'json_schema':
        js = rf.get('json_schema', rf)  # (Responses / Anthropic carry the schema at the top level)
        schema = js.get('schema') if isinstance(js, dict) else None
        if schema is None:
            schema = {'type': 'object'}
        if not isinstance(schema, dict):
            raise ValueError('json_schema.schema must be an object')
    else:
        raise ValueError(f'unknown response format type {t!r}')
    return _format_grammar(tok, json.dumps(schema, sort_keys=True))


@functools.lru_cache(maxsize=128)
def _format_grammar(tok, schema):
    try:
        return _compile(tok, _json_fmt(json.loads(schema), JSON_WS, [NO_TEXT]))
    except Exception as e:
        raise ValueError(f'bad json schema: {e}')


def _value_fmt(prop, defs):
    """One parameter value, as the template renders it (chat.render.render_atem): strings raw, other values JSON."""
    if not isinstance(prop, dict):
        prop = {}
    t = prop.get('type')
    if t == 'string':
        enum = prop.get('enum')
        if isinstance(enum, list) and enum and all(isinstance(v, str) for v in enum):
            return {'type': 'or', 'elements': [{'type': 'const_string', 'value': esc(v)} for v in enum]}
        # shortcut: a string's pattern / format / length isn't enforced on raw values; compile `pattern` as a regex
        # format when a client depends on it
        return {'type': 'any_text', 'excludes': [CLOSE, NO_TEXT]}
    if t is None and not any(k in prop for k in ('enum', 'const', 'properties', 'items', 'anyOf', 'oneOf', '$ref')):
        return {'type': 'any_text', 'excludes': [CLOSE, NO_TEXT]}  # untyped: raw or JSON, as the parser reads it
    return _json_fmt(dict(prop, **defs), ARG_WS, [CLOSE, NO_TEXT])


def _param_fmt(key, value):
    return {'type': 'sequence', 'elements': [{'type': 'const_string', 'value': f'<atem:parameter name="{esc_attr(key)}">'},
                                             value, {'type': 'const_string', 'value': CLOSE + '\n'}]}


def tool_format(name, params):
    """The atem body of a call to `name` with JSON-schema `params` (structural-tag format)."""
    p = params if isinstance(params, dict) else {}
    props = p.get('properties') if isinstance(p.get('properties'), dict) else {}
    req = [k for k in p.get('required') or [] if k in props]
    extra = p.get('additionalProperties') not in (None, False)  # (the template writes false when it is absent)
    defs = {k: p[k] for k in ('$defs', 'definitions') if k in p}
    each = {k: _param_fmt(k, _value_fmt(v, defs)) for k, v in props.items()}
    if extra:
        each[None] = {'type': 'sequence', 'elements': [
            {'type': 'const_string', 'value': '<atem:parameter name="'},
            {'type': 'any_text', 'excludes': ['"', '\n', '>', NO_TEXT]},
            {'type': 'const_string', 'value': '">'}, {'type': 'any_text', 'excludes': [CLOSE, NO_TEXT]},
            {'type': 'const_string', 'value': CLOSE + '\n'}]}
    head = {'type': 'const_string', 'value': f'<atem:function_calls>\n<atem:invoke name="{esc_attr(name)}">\n'}
    tail = {'type': 'const_string', 'value': '</atem:invoke>\n</atem:function_calls>'}
    if not each:
        return {'type': 'sequence', 'elements': [head, tail]}
    if extra or len(each) > ANY_ORDER_MAX:
        body = {'type': 'star', 'content': {'type': 'or', 'elements': list(each.values())}}
    else:
        opts = [perm for k in range(len(each) + 1) for perm in itertools.permutations(each, k) if set(req) <= set(perm)]
        seqs = [{'type': 'sequence', 'elements': [each[k] for k in perm]} if perm else
                {'type': 'const_string', 'value': ''} for perm in opts]
        body = seqs[0] if len(seqs) == 1 else {'type': 'or', 'elements': seqs}
    return {'type': 'sequence', 'elements': [head, body, tail]}


@functools.lru_cache(maxsize=512)
def _tool_grammar(tok, name, params):
    try:
        return _compile(tok, tool_format(name, json.loads(params)))
    except Exception as e:
        raise ValueError(f'bad parameters schema for tool {name!r}: {e}')


@functools.lru_cache(maxsize=256)
def _header_grammar(tok, recipients, first):
    pre = ' to=' if first else 'assistant to='
    opts = [{'type': 'const_string', 'value': pre + esc_header(r)} for r in recipients]
    return _compile(tok, opts[0] if len(opts) == 1 else {'type': 'or', 'elements': opts})


# ------------------------------------------------------------------------------------------------ the turn

class TurnSpec:
    """What a request's turn may contain, compiled once (in the API layer's executor, never on the scheduler thread).
      tools       {callable name: parameters} (namespaced members as 'ns.fn'; the engine-run search tool included)
      force       None | 'required' | a tool name: a call must come (tool_choice required / any / named)
      none        tools are rendered but none may be called (tool_choice none)
      json        CompiledGrammar of the answer, or None
      calls_max   tool messages allowed (parallel off / disable_parallel_tool_use: 1; Responses max_tool_calls)
      think_max   reasoning tokens before `self` closes (Anthropic budget_tokens; forced calls: half of max_tokens)
      search      the engine-run search tool's name (its call ends the turn: `<|eot|>` forced, output injected)
    """

    def __init__(self, tok, tools=None, force=None, none=False, json_grammar=None, calls_max=None, think_max=None,
                 search=None):
        self.tok, self.force, self.none, self.json, self.search = tok, force, none, json_grammar, search
        self.calls_max = calls_max if calls_max is not None else 1 << 30
        self.think_max = think_max
        self.tools = {} if none else dict(tools or {})
        self.grammars = {n: _tool_grammar(tok, n, json.dumps(p if isinstance(p, dict) else {}, sort_keys=True))
                         for n, p in self.tools.items()}
        self.strict = force is not None or json_grammar is not None  # reasoning/commentary can't end the turn
        self.headed = bool(tools) or none or self.strict  # the header is always constrained


def compile_turn(tok, tools=None, choice='auto', response_format=None, parallel=True, max_calls=None,
                 think_budget=None, max_tokens=None, search=None):
    """-> TurnSpec, or None when nothing is constrained. tools: {name: parameters} of the callable tools; choice:
    'auto' | 'none' | 'required' | a tool name. ValueError on a bad request."""
    tools = dict(tools or {})
    if search is not None:
        tools[search[0]] = search[1]
    jg = compile_format(tok, response_format) if response_format else None
    force = None
    if choice == 'required':
        if not tools:
            raise ValueError("tool_choice 'required' needs tools")
        force = 'required'
    elif choice not in ('auto', 'none', None):
        if choice not in tools:
            raise ValueError(f'tool_choice names {choice!r}, which is not among the tools')
        force, tools, max_calls = choice, {choice: tools[choice]}, 1  # one call of that tool (named = one call)
    if force is not None and jg is not None:
        raise ValueError('a JSON response format together with a forced tool call is not supported')
    calls_max = max_calls if max_calls is not None else (None if parallel else 1)
    think = think_budget
    if force is not None and max_tokens:  # a forced call always fits: reasoning gets at most half the budget
        think = max_tokens // 2 if think is None else min(think, max_tokens // 2)
    none = choice == 'none' and bool(tools)
    if not tools and jg is None and think is None and not none:
        return None
    return TurnSpec(tok, tools, force, none, jg, calls_max, think, search[0] if search else None)


class Turn:
    """The constraint of one request: mask() before sampling, accept(t) after. States:
      head   the recipient header (matcher m, or free); MESSAGE ends it
      body   (kind, matcher or None): reasoning / commentary / answer / tool NAME / other
      gap    after <|eom|>: <|start|> next (strict modes force it)
      done   after <|eot|> / EOS
    new_turn() restarts after an injected tool-search output (calls and reasoning counts carry over)."""

    def __init__(self, spec):
        self.s, self.calls, self.reasoned, self.done = spec, 0, 0, False
        self._bits = xgr.allocate_token_bitmask(1, VOCAB)
        self.new_turn()

    def new_turn(self):
        self.state, self.first, self.head, self.kind, self.m, self.done = 'head', True, bytearray(b'assistant'), \
            None, None, False
        self._head_matcher()

    def _recipients(self):
        s = self.s
        budget = s.think_max is None or self.reasoned < s.think_max
        if not s.headed and budget:
            return None
        r = ['self'] if budget else []
        if s.json is None:
            r.append('commentary')
        if s.force is None:
            r.append('user')
        if self.calls < s.calls_max:
            r += list(s.tools)
        return tuple(sorted(set(r)))

    def _head_matcher(self):
        rec = self._recipients()
        self.m = None if rec is None else xgr.GrammarMatcher(_header_grammar(self.s.tok, rec, self.first),
                                                             override_stop_tokens=[MESSAGE])

    def _body(self):
        m = _HEADER.search(self.head.decode('utf-8', 'replace'))
        r = m[1].strip() if m else 'user'
        s, self.m = self.s, None
        self.kind = {'self': 'reasoning', 'commentary': 'commentary', 'user': 'answer'}.get(r, ('tool', r))
        if self.kind == 'answer' and s.json is not None:
            self.m = xgr.GrammarMatcher(s.json, override_stop_tokens=[EOT])
        elif isinstance(self.kind, tuple) and r in s.grammars:
            last = self.calls + 1 >= s.calls_max or r == s.search
            self.m = xgr.GrammarMatcher(s.grammars[r], override_stop_tokens=[EOT] if last else [EOM, EOT])
            self.calls += 1
        self.state = 'body'

    def mask(self):
        """-> int32 [WORDS] bitmask, or None (unconstrained)."""
        if self.done:
            return None
        if self.m is not None:
            self.m.fill_next_token_bitmask(self._bits)
            return self._bits[0]
        if self.state == 'gap':  # (the template always opens the next message; with tools the header that follows
            return const_bits(only=(START,)) if self.s.headed else None  # must be a constrained one)
        if self.state == 'body' and self.kind in ('reasoning', 'commentary'):
            if self.kind == 'reasoning' and self.s.think_max is not None and self.reasoned >= self.s.think_max:
                return const_bits(only=(EOM,))  # the thinking budget is spent: the reasoning message closes
            if self.s.strict:
                return const_bits(ban=(EOT, EOS))  # a call / the JSON answer must still come
        return None

    def accept(self, t):
        """Advance by token t (RuntimeError if the grammar refuses it: the engine fails the request)."""
        if self.done:
            return
        if self.m is not None and not self.m.accept_token(t):
            raise RuntimeError(f'grammar rejected token {t} in {self.state} {self.kind}')
        if self.state == 'head':
            if t == MESSAGE:
                self._body()
            elif t == START:
                self.head = bytearray()
            elif t in (EOT, EOS):
                self.done = True
            else:
                self.head += self.s.tok.token_bytes(t)
        elif self.state == 'body':
            if t == EOM:
                self.state, self.m = 'gap', None
            elif t in (EOT, EOS):
                self.done, self.m = True, None
            elif self.kind == 'reasoning':
                self.reasoned += 1
        elif self.state == 'gap':
            if t in (EOT, EOS):
                self.done = True
                return
            self.state, self.first = 'head', False
            self.head = bytearray() if t == START else bytearray(self.s.tok.token_bytes(t))
            if t == START:
                self._head_matcher()
            elif t == MESSAGE:
                self._body()

    def allows(self, t):
        return allowed(self.mask(), t)

    def fork(self):
        """An independent copy (its own matcher fork and mask buffer): draft rows' grammar states (spec)."""
        c = copy.copy(self)
        c.head = bytearray(self.head)
        c.m = self.m.fork() if self.m is not None else None
        c._bits = xgr.allocate_token_bitmask(1, VOCAB)
        return c


def single(bits):
    """The one token a bitmask allows, else None (bits None: unconstrained)."""
    if bits is None:
        return None
    a = bits.numpy()
    nz = np.flatnonzero(a)
    if len(nz) != 1:
        return None
    w = int(a[nz[0]]) & 0xffffffff
    return int(nz[0]) * 32 + w.bit_length() - 1 if w & (w - 1) == 0 else None


class Drafts:
    """Grammar states along a request's draft rows (host + tools spec, ARCHITECTURE §8): forks of its Turn, the
    request's own state untouched. A state's mask is computed once (states never advance: child() forks).
      mask(st)       row mask of state st (None: unconstrained)
      child(st, t)   the state after t, or None when the grammar refuses t
      jump(st, k)    up to k tokens the grammar forces from st (jump-forward drafts: a one-token mask, else xgrammar's
                     forced-string tokenization, which the model may tokenize differently: drafts are verified)."""

    def __init__(self, turn):
        self.root = turn.fork()
        self.masks, self.kids = {}, {}

    def mask(self, st):
        k = id(st)
        if k not in self.masks:
            m = st.mask()
            self.masks[k] = (st, m)  # (st's own buffer or a shared constant: neither changes while st lives)
        return self.masks[k][1]

    def child(self, st, t):
        k = (id(st), t)
        if k not in self.kids:
            c = None
            if allowed(self.mask(st), t):  # (mask() keeps st alive: its id stays unique)
                c = st.fork()
                try:
                    c.accept(t)
                except RuntimeError:
                    c = None
            self.kids[k] = c
        return self.kids[k]

    def jump(self, st, k, exact=False):
        """exact: one-token masks only (tokens the sampler must pick)."""
        out = []
        while len(out) < k and not st.done:
            t = single(self.mask(st))
            ts = [t] if t is not None else [] if exact or st.m is None else \
                st.m.find_jump_forward_tokens()[:k - len(out)]
            for t in ts:
                nx = self.child(st, t)
                if nx is None:
                    return out
                out.append(t)
                st = nx
            if not ts:
                break
        return out
