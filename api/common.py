"""What both API families share: the normalized generation request (Gen), prompt building (render, tokenize, media
expansion, snapshot hints), sampling / effort / tool normalization, and submitting requests to the scheduler.

Internal messages are the template's (OpenAI-like) shape that chat.render takes: roles system / developer / user /
assistant / tool; assistant messages carry `reasoning`, `content` and `tool_calls` (arguments as dicts), or a
`recipient` (commentary); consecutive assistant messages render as one turn of several messages, so an Anthropic /
Responses history of interleaved thinking, text and calls re-renders the way the model wrote it."""
import asyncio
import base64
import bisect
import io
import json
import os
import tempfile
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from types import SimpleNamespace

import grammar
import media
from api import toolsearch
from chat import render as R
from chat.tok import IMAGE_END, IMAGE_START, PATCH, VID_END, VID_SEP, VID_START, VIDEO
from engine_api import BadRequest, Media, Prompt, Request, Sampling, media_hash
from sched import Outbox

S = SimpleNamespace(eng=None, sched=None, served=os.environ.get('MG_SERVED', 'muse-glimmer-1.5-30b'))
DEFAULT_MAX_TOKENS = int(os.environ.get('MG_DEFAULT_MAX_TOKENS', 131072))
DISK_MIN = int(os.environ.get('MG_DISK_MIN', 2048))
MAX_N = 8
MAX_IMAGE_BYTES, MAX_VIDEO_BYTES = 64 << 20, 1 << 30
PDF_MAX_PAGES, PDF_PAGE_TOKENS = 100, 1024
ENC = 'mg1:'  # our reasoning's encrypted_content / signature: opaque, not secret (base64 of the client's own text)
EFFORTS = {'none': 'low', 'minimal': 'low', 'low': 'low', 'medium': 'medium', 'high': 'high', 'xhigh': 'xhigh',
           'max': 'xhigh'}
KWARGS = ('reasoning_effort', 'current_date', 'enable_thinking', 'deferred_render_mode')


# ------------------------------------------------------------------------------------------------ small helpers

def enc_reasoning(text):
    return ENC + base64.b64encode(text.encode('utf-8')).decode('ascii')


def dec_reasoning(s):
    """Ours -> the reasoning text; another model's -> None (dropped); a damaged one of ours -> BadRequest."""
    if not isinstance(s, str) or not s.startswith(ENC):
        return None
    try:
        return base64.b64decode(s[len(ENC):], validate=True).decode('utf-8')
    except ValueError:
        raise BadRequest('reasoning: bad encrypted content / signature')


def effort_of(v, kwargs=None):
    """Effort value(s) -> low / medium / high / xhigh, or None (the template's default, xhigh: decision 14.4).
    none / minimal and `enable_thinking: false` -> low: the model has no "off" (decision 14.8)."""
    kw = kwargs or {}
    if v is None:
        v = kw.get('reasoning_effort')
    if kw.get('enable_thinking') is False and v is None:
        v = 'none'
    if v is None:
        return None
    if not isinstance(v, str) or v not in EFFORTS:
        raise BadRequest(f'unknown reasoning effort {v!r}')
    return EFFORTS[v]


def fetch(url, limit=MAX_IMAGE_BYTES):
    """data: / http(s) URL -> bytes."""
    if not isinstance(url, str):
        raise BadRequest('media url must be a string')
    if url.startswith('data:'):
        head, _, data = url.partition(',')
        try:
            out = base64.b64decode(data, validate=False) if ';base64' in head else data.encode()
        except ValueError:
            raise BadRequest('bad base64 in data: url')
    elif url.startswith(('http://', 'https://')):
        try:
            with urllib.request.urlopen(url, timeout=30) as r:
                out = r.read(limit + 1)
        except Exception as e:
            raise BadRequest(f'could not fetch {url[:100]}: {e}')
    else:
        raise BadRequest('media url must be data: or http(s)')
    if len(out) > limit:
        raise BadRequest(f'media larger than {limit >> 20} MB')
    return out


def doc_parts(data, media_type, title=None):
    """A document -> content parts the model can read: text/plain as text; a PDF as per-page text plus a page image
    (<= 1,024 tokens each, <= 100 pages)."""
    head = [{'type': 'text', 'text': f'[document: {title}]\n'}] if title else []
    if media_type and media_type.startswith('text/'):
        return head + [{'type': 'text', 'text': data.decode('utf-8', 'replace')}]
    if media_type not in (None, 'application/pdf') and not data.startswith(b'%PDF'):
        raise BadRequest(f'unsupported document type {media_type!r}')
    import pypdfium2 as pdfium
    try:
        pdf = pdfium.PdfDocument(data)
    except Exception as e:
        raise BadRequest(f'bad PDF: {e}')
    if len(pdf) > PDF_MAX_PAGES:
        raise BadRequest(f'PDF has {len(pdf)} pages, more than {PDF_MAX_PAGES}')
    out = list(head)
    for i in range(len(pdf)):
        page = pdf[i]
        w, h = page.get_size()
        scale = min(4.0, (PDF_PAGE_TOKENS * 28 * 28 / max(w * h, 1)) ** 0.5)
        buf = io.BytesIO()
        page.render(scale=scale).to_pil().save(buf, format='PNG')
        text = page.get_textpage().get_text_range()
        out += [{'type': 'text', 'text': f'[page {i + 1}]\n{text}\n'}, {'type': 'image', '_bytes': buf.getvalue()}]
    return out


def tool_args(a):
    """History tool-call arguments (JSON text or an object) -> dict."""
    if isinstance(a, dict):
        return a
    if a in (None, ''):
        return {}
    try:
        v = json.loads(a)
    except (TypeError, ValueError):
        raise BadRequest('tool call arguments must be a JSON object')
    if not isinstance(v, dict):
        raise BadRequest('tool call arguments must be a JSON object')
    return v


# ------------------------------------------------------------------------------------------------ the request

@dataclass
class Gen:
    """One generation request, API-neutral (each API maps its body here)."""
    messages: list
    tools: list = field(default_factory=list)  # template tools (functions / namespaces), as rendered
    choice: object = 'auto'                     # 'auto' | 'none' | 'required' | a callable tool name
    parallel: bool = True
    max_calls: int = None
    response_format: dict = None                # OpenAI shape ({'type', 'json_schema': {'schema'}})
    effort: str = None
    current_date: str = None
    deferred_mode: str = 'tool_name_and_description'
    sp: Sampling = field(default_factory=Sampling)
    max_tokens: int = None
    stop: list = field(default_factory=list)
    stop_ids: list = field(default_factory=list)
    n: int = 1
    think_budget: int = None
    search: object = None                       # (kind, [(name, fn)]) for an engine-run tool search
    priority: int = 0
    spec: bool = True
    prediction: str = None
    breakpoints: list = field(default_factory=list)  # message indices whose end is a cache_control breakpoint (-1: the
    #                                                  system message, which holds the tools)
    raw_prompt: list = None                     # /v1/completions: token ids, no template
    extra: dict = field(default_factory=dict)   # API-specific (custom tool names, built-in tool kinds, ...)


def callables(tools):
    """Template tools -> ({callable name: parameters}, {name: function}, [(name, function)] deferred)."""
    params, fns, deferred = {}, {}, []
    for t in tools:
        if t.get('type') == 'namespace':
            nsd = bool(t.get('defer_loading'))
            for m in t.get('tools') or []:
                f = m.get('function', m)
                n = f"{t['name']}.{f['name']}"
                params[n], fns[n] = f.get('parameters') or {}, f
                if f.get('defer_loading', nsd) is not False and (nsd or f.get('defer_loading')):
                    deferred.append((n, f))
        else:
            f = t.get('function', t)
            params[f['name']], fns[f['name']] = f.get('parameters') or {}, f
            if f.get('defer_loading'):
                deferred.append((f['name'], f))
    return params, fns, deferred


def sampling(body, keys=None):
    """Sampling settings from a body (OpenAI / Anthropic names; null == absent). Defaults: Meta's T 1.0 / 0.95 / 64."""
    k = keys or {}
    g = lambda name, d=None: d if body.get(k.get(name, name)) is None else body[k.get(name, name)]
    try:
        sp = Sampling(temperature=float(g('temperature', 1.0)), top_p=float(g('top_p', 0.95)),
                      top_k=int(g('top_k', 64)), min_p=float(g('min_p', 0)), seed=None if g('seed') is None else int(g('seed')),
                      presence=float(g('presence_penalty', 0)), frequency=float(g('frequency_penalty', 0)),
                      repetition=float(g('repetition_penalty', 1)), min_tokens=int(g('min_tokens', 0)))
        bias = g('logit_bias', {})
        if not isinstance(bias, dict):
            raise BadRequest('logit_bias must be an object {token id: bias}')
        sp.bias = {int(a): float(b) for a, b in bias.items()} or None
    except (TypeError, ValueError) as e:
        raise BadRequest(f'bad sampling parameter: {e}')
    if not (sp.temperature >= 0 and 0 < sp.top_p <= 1 and 0 <= sp.min_p <= 1 and -2 <= sp.presence <= 2 and
            -2 <= sp.frequency <= 2 and 0 < sp.repetition <= 2 and sp.min_tokens >= 0):
        raise BadRequest('temperature >= 0, top_p (0, 1], min_p [0, 1], presence/frequency_penalty [-2, 2], '
                         'repetition_penalty (0, 2], min_tokens >= 0')
    sp.top_k = max(sp.top_k, 0)
    if sp.seed is not None and not -2 ** 63 <= sp.seed < 2 ** 64:
        raise BadRequest('seed must be a 64-bit integer')
    if sp.bias and not all(0 <= a < grammar.VOCAB and -100 <= b <= 100 for a, b in sp.bias.items()):
        raise BadRequest('logit_bias: token ids 0..vocab, biases -100..100')
    sids = g('stop_token_ids', [])
    if not isinstance(sids, list) or not all(isinstance(x, int) and 0 <= x < grammar.VOCAB for x in sids):
        raise BadRequest('stop_token_ids must be a list of token ids')
    return sp, sids


# ------------------------------------------------------------------------------------------------ prompt

def _media_parts(messages):
    out = []
    for m in messages:
        c = m.get('content')
        if isinstance(c, list):
            out += [p for p in c if p.get('type') in ('image', 'input_image', 'image_url', 'video', 'input_video',
                                                     'video_url')]
    return out


def _bytes(part, limit):
    if '_bytes' in part:
        return part['_bytes']
    u = part.get('image_url', part.get('video_url', part.get('image', part.get('video', part.get('url')))))
    u = u.get('url') if isinstance(u, dict) else u
    return fetch(u, limit)


def _video(data, tok):
    with tempfile.NamedTemporaryFile(suffix='.vid') as f:
        f.write(data)
        f.flush()
        try:
            pr = media.probe(f.name)
        except Exception as e:
            raise BadRequest(f'bad video: {e}')
    if not pr['frames'] or not pr['fps']:
        raise BadRequest('bad video: no frames')
    return media.video_layout(pr['width'], pr['height'], pr['frames'], pr['fps'])


def _expand(tok, ids, parts):
    """Placeholders (one <|patch|> / <|video|> per media part, in order) -> the processor's token layout, Media, and
    where each original index (and the end) lands."""
    out, items, k, where = [], [], 0, []
    for t in ids:
        where.append(len(out))
        if t not in (PATCH, VIDEO):
            out.append(t)
            continue
        if k >= len(parts):
            raise BadRequest('media placeholder without a media part')
        p = parts[k]
        k += 1
        video = p['type'] in ('video', 'input_video', 'video_url')
        data = _bytes(p, MAX_VIDEO_BYTES if video else MAX_IMAGE_BYTES)
        if video:
            lay = _video(data, tok)
            out.append(VID_START)
            spans = []
            for g, ts in enumerate(lay['timestamps']):
                out += tok.encode(media.STAMP.format(ts))
                spans.append((len(out), lay['tokens_per_pair']))
                out += [VIDEO] * lay['tokens_per_pair']
                out.append(VID_SEP if g < len(lay['timestamps']) - 1 else VID_END)
            items.append(Media('video', data, media_hash(data), spans, lay['grid'], lay))
        else:
            try:
                h, w = media.image_size(data)
            except Exception as e:
                raise BadRequest(f'bad image: {e}')
            grid = media.image_grid(h, w)
            n = grid[1] * grid[2] // 4
            out.append(IMAGE_START)
            items.append(Media('image', data, media_hash(data), [(len(out), n)], grid))
            out += [PATCH] * n + [IMAGE_END]
    if k != len(parts):
        raise BadRequest('media part count does not match the rendered prompt')
    return out, items, where + [len(out)]


def render_args(g, messages):
    return dict(add_generation_prompt=False, reasoning_effort=g.effort, current_date=g.current_date,
                response_format=g.response_format, deferred_render_mode=g.deferred_mode)


def build_prompt(tok, g):
    """Gen -> Prompt: rendered by chat.render (byte-exact to Meta's template), tokenized, media expanded, snapshot
    hints (where the newest message starts; cache_control breakpoints) as token positions."""
    if g.raw_prompt is not None:
        return Prompt(list(g.raw_prompt))
    msgs, tools = g.messages, g.tools or None
    kw = render_args(g, msgs)
    try:
        text = R.render(msgs, tools, **dict(kw, add_generation_prompt=True))
        enc = tok.tk.encode(text, add_special_tokens=False)
        cuts = {}  # char boundary -> kind
        if len(msgs) > 1:
            cuts[len(R.render(msgs[:-1], tools, **kw))] = 'newest'
        for b in g.breakpoints:
            cuts.setdefault(len(R.render(msgs[:b + 1] if b >= 0 else msgs[:1 if msgs and msgs[0]['role'] in
                                                                      ('system', 'developer') else 0], tools, **kw)), 'bp')
    except (ValueError, KeyError, TypeError) as e:
        raise BadRequest(f'cannot render the conversation: {e}')
    ids, starts = enc.ids, [o[0] for o in enc.offsets]
    exp, items, where = _expand(tok, ids, _media_parts(msgs))
    pos_of = lambda c: where[bisect.bisect_left(starts, c)]
    hints, newest = [], None
    for c, kind in cuts.items():
        p = pos_of(c)
        if kind == 'newest':
            newest = p
        if 0 < p < len(exp):
            hints.append(p)
    keep = len(exp) >= DISK_MIN and bool(tools or any(m['role'] in ('assistant', 'tool') for m in msgs))
    return Prompt(exp, items, sorted(set(hints)), keep, newest)


def check_media_roles(messages):
    for m in messages:
        c = m.get('content')
        if m['role'] in ('system', 'developer') and isinstance(c, list) and _media_parts([m]):
            raise BadRequest('images and video are not supported in system / developer messages')


# ------------------------------------------------------------------------------------------------ submit

def make_requests(g, emit_for, cancel):
    """Gen -> [Request] (n of them, seeds seed + i), compiled grammar, prompt. Runs in an executor."""
    eng = S.eng
    tok = eng.tok
    if not 1 <= g.n <= MAX_N:
        raise BadRequest(f'n must be 1..{MAX_N}')
    check_media_roles(g.messages)
    params, fns, deferred = callables(g.tools)
    params.update(g.extra.get('extra_callables') or {})  # (tools a client-run search loaded)
    allow = g.extra.get('allowed')
    if allow is not None:  # allowed_tools: every tool rendered (same prompt prefix), only these callable
        params = {n: p for n, p in params.items() if n in allow}
    search = None
    if g.search is not None:
        kind, pool = g.search
        search = toolsearch.ToolSearch(kind, pool if pool is not None else deferred)
    prompt = build_prompt(tok, g)
    room = eng.max_ctx - len(prompt.ids)
    mt = g.max_tokens if g.max_tokens is not None else min(DEFAULT_MAX_TOKENS, room)
    if mt < 1 or len(prompt.ids) + mt > eng.max_ctx:
        raise BadRequest(f'prompt {len(prompt.ids)} + max_tokens {mt} > context {eng.max_ctx}')
    try:
        spec = None if g.raw_prompt is not None else grammar.compile_turn(
            tok, params, g.choice, g.response_format, g.parallel, g.max_calls, g.think_budget, mt,
            (search.name, toolsearch.params(search.kind)) if search else None)
    except ValueError as e:
        raise BadRequest(str(e))
    names = set(params) | ({search.name} if search else set())
    pred = tok.encode(g.prediction) if g.prediction else None
    reqs = []
    for i in range(g.n):
        sp = Sampling(**vars(g.sp))
        if sp.seed is not None:
            sp.seed += i
        reqs.append(Request(prompt, tok, max_tokens=mt, sp=sp, stop=g.stop, stop_ids=g.stop_ids,
                            cons=grammar.Turn(spec) if spec else None, schemas=params, names=names, search=search,
                            prio=g.priority, cancel=cancel, emit=emit_for(i), stats={}, spec=g.spec,
                            prediction=pred, raw=g.raw_prompt is not None))
    return reqs


class Run:
    def __init__(self, reqs, q, cancel):
        self.reqs, self.q, self.cancel = reqs, q, cancel
        self.stats = [r.stats for r in reqs]

    async def events(self):
        """Submits the requests; yields (choice, kind, value): ('event', ev) or a terminal done / bad / error / oom.
        Leaving early (client gone, an error) cancels them all."""
        for r in self.reqs:
            S.sched.submit(r)
        left = len(self.reqs)
        try:
            while left:
                i, kind, val = await self.q.get()
                yield i, kind, val
                if kind != 'event':
                    left -= 1
                    if kind != 'done':
                        break
        finally:
            self.cancel.set()

    def usage(self):
        st = self.stats
        return dict(prompt=st[0].get('prompt_tokens', len(self.reqs[0].ids)), cached=st[0].get('cached_tokens', 0),
                    completion=sum(s.get('completion_tokens', 0) for s in st),
                    reasoning=sum(s.get('reasoning_tokens', 0) for s in st))


async def submit(g):
    """Gen -> Run (BadRequest if it can't be served). Prompt building, media fetching and grammar compiles run off the
    event loop and off the scheduler thread."""
    loop = asyncio.get_running_loop()
    q, cancel, box = asyncio.Queue(), threading.Event(), Outbox.of(loop)

    def emit_for(i):
        return lambda kind, val: box.put(q, (i, kind, val))
    try:
        reqs = await loop.run_in_executor(None, make_requests, g, emit_for, cancel)
    except (TypeError, ValueError, KeyError, AttributeError) as e:
        if isinstance(e, BadRequest):
            raise
        raise BadRequest(f'bad request: {e}')
    return Run(reqs, q, cancel)


async def watch(request, cancel):
    """Non-stream requests: a client that hangs up frees its slot."""
    while not cancel.is_set():
        if await request.is_disconnected():
            cancel.set()
            return
        await asyncio.sleep(1.0)


def count_tokens(g):
    """Prompt tokens as the engine would see them (images sized from their headers, videos from a probe)."""
    return len(build_prompt(S.eng.tok, g).ids)


def now():
    return int(time.time())


def fingerprint():
    """fp_ + the weights id (changes with the weights), as qwengine's system_fingerprint."""
    wid = getattr(getattr(S.eng, 'pool', None), 'wid', None)
    return 'fp_' + (wid[:12] if isinstance(wid, str) else 'musegine')


def timings(r):
    """`timings: true` (non-standard, qwengine's benchmark field): one request's latency breakdown in seconds; src =
    where its prefix came from (cold | gpu | disk)."""
    st, t = r.stats, {}
    if getattr(r, 'queue_s', None) is not None:
        t['queue_s'] = r.queue_s
    if r.t_first is not None:
        t['ttft_s'] = r.t_first - r.t_arrive
    if 'decode_s' in st:
        t['decode_s'] = st['decode_s']
    t.update(cached_tokens=r.cached, src=st.get('src', 'cold' if not r.cached else 'gpu'))
    return {k: round(v, 4) if isinstance(v, float) else v for k, v in t.items()}
