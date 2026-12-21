"""OpenAI API surface (ARCHITECTURE §11): /v1/chat/completions, /v1/completions, /v1/responses (+ /input_tokens),
/v1/models. Stateless: every request carries the whole conversation. Unknown fields are ignored; a known field we
can't honor is a 400 naming it; "no effect" fields are accepted (clients send them by default)."""
import asyncio
import itertools
import json
import uuid

from starlette.responses import JSONResponse, StreamingResponse

from api import common as C
from api import toolsearch
from engine_api import BadRequest

NO_EFFECT = ('metadata', 'store', 'user', 'safety_identifier', 'prompt_cache_key', 'prompt_cache_retention',
             'prompt_cache_options', 'verbosity', 'service_tier')
CHAT_400 = {'audio': 'the model has no audio', 'moderation': 'there is no moderation model',
            'web_search_options': 'hosted web search needs a hosted service'}
HOSTED = ('file_search', 'web_search', 'web_search_preview', 'web_search_preview_2025_03_11', 'code_interpreter',
          'image_generation', 'mcp', 'clock', 'programmatic_tool_calling', 'video_read')
RESP_400 = {'previous_response_id': 'stateless engine: send the whole conversation as input',
            'conversation': 'stateless engine: send the whole conversation as input',
            'prompt': 'stored prompt templates need server-side state',
            'background': 'background responses need server-side state',
            'context_management': 'server-side compaction is not supported',
            'compaction_trigger': 'server-side compaction is not supported',
            'storage_routing': 'stateless engine', 'access_programs': 'stateless engine'}
FIT_RESERVE = 4096
# client-executed built-in tools (decision 14.9): the functions the model sees, and their native output items
BUILTIN = {
    'apply_patch': {'name': 'apply_patch', 'description': 'Create, update or delete a file. diff is a V4A diff (the '
                    'full contents for create_file); delete_file takes no diff.', 'parameters': {
        'type': 'object', 'properties': {'type': {'type': 'string', 'enum': ['create_file', 'update_file', 'delete_file']},
                                         'path': {'type': 'string'}, 'diff': {'type': 'string'}},
        'required': ['type', 'path']}},
    'shell': {'name': 'shell', 'description': 'Run shell commands in the local environment.', 'parameters': {
        'type': 'object', 'properties': {'commands': {'type': 'array', 'items': {'type': 'string'}},
                                         'timeout_ms': {'type': 'integer'}, 'max_output_length': {'type': 'integer'}},
        'required': ['commands']}},
    'local_shell': {'name': 'local_shell', 'description': 'Run a command locally.', 'parameters': {
        'type': 'object', 'properties': {'command': {'type': 'array', 'items': {'type': 'string'}},
                                         'timeout_ms': {'type': 'integer'}, 'working_directory': {'type': 'string'},
                                         'env': {'type': 'object'}, 'user': {'type': 'string'}},
        'required': ['command']}},
    'computer': {'name': 'computer', 'description': 'Operate the computer: actions run in order, then a screenshot '
                 'comes back.', 'parameters': {'type': 'object', 'properties': {'actions': {'type': 'array', 'items': {
                     'type': 'object', 'properties': {
                         'type': {'type': 'string', 'enum': ['click', 'double_click', 'drag', 'move', 'scroll', 'keypress',
                                                             'type', 'wait', 'screenshot']},
                         'x': {'type': 'integer'}, 'y': {'type': 'integer'}, 'button': {'type': 'string'},
                         'text': {'type': 'string'}, 'keys': {'type': 'array', 'items': {'type': 'string'}},
                         'scroll_x': {'type': 'integer'}, 'scroll_y': {'type': 'integer'},
                         'path': {'type': 'array', 'items': {'type': 'object'}}}, 'required': ['type']}}},
                     'required': ['actions']}},
}
BUILTIN_TYPES = {'apply_patch': 'apply_patch', 'shell': 'shell', 'local_shell': 'local_shell', 'computer': 'computer',
                 'computer_use_preview': 'computer', 'computer_use': 'computer'}


def err(code, msg, kind='invalid_request_error'):
    return JSONResponse({'error': {'message': msg, 'type': kind, 'param': None, 'code': code}}, code)


ERR = {'bad': 400, 'oom': 503, 'error': 500}


async def body_of(request):
    try:
        b = await request.json()
    except ValueError:
        raise BadRequest('body is not JSON')
    if not isinstance(b, dict):
        raise BadRequest('body must be a JSON object')
    return b


def priority_of(b):
    p = b.get('priority', (b.get('extra_body') or {}).get('priority', 0))
    try:
        return int(p or 0)
    except (TypeError, ValueError):
        raise BadRequest('priority must be an integer')


def extra(b, k):
    return b.get(k, (b.get('extra_body') or {}).get(k))


# ------------------------------------------------------------------------------------------------ content

def parts(c, role='user'):
    """OpenAI chat / Responses content -> template content (string or parts). Images, video, files (PDF / text);
    audio and anything unknown -> 400."""
    if c is None or isinstance(c, str):
        return c or ''
    if not isinstance(c, list):
        raise BadRequest('content must be a string or a list of parts')
    out = []
    for p in c:
        t = p.get('type') if isinstance(p, dict) else None
        if t in ('text', 'input_text', 'output_text', 'summary_text', 'reasoning_text'):
            out.append({'type': 'text', 'text': p.get('text') or ''})
        elif t == 'refusal':
            out.append({'type': 'text', 'text': p.get('refusal') or ''})
        elif t in ('image_url', 'input_image'):
            u = p.get('image_url')
            if not u:
                raise BadRequest('image parts need image_url (file_id: no Files API)')
            out.append({'type': 'image_url', 'image_url': u if isinstance(u, dict) else {'url': u}})
        elif t in ('video_url', 'input_video', 'video'):
            u = p.get('video_url', p.get('video'))
            if not u:
                raise BadRequest('video parts need video_url')
            out.append({'type': 'video_url', 'video_url': u if isinstance(u, dict) else {'url': u}})
        elif t in ('file', 'input_file'):
            f = p.get('file', p) if t == 'file' else p
            if f.get('file_id'):
                raise BadRequest('file_id is not supported (no Files API): send file_data')
            data = f.get('file_data') or f.get('file_url')
            if not data:
                raise BadRequest('file parts need file_data or file_url')
            mt = data[5:].split(';')[0].split(',')[0] if data.startswith('data:') else None
            raw = C.fetch(data if data.startswith(('data:', 'http')) else 'data:application/pdf;base64,' + data,
                          C.MAX_VIDEO_BYTES)
            out += C.doc_parts(raw, mt, f.get('filename'))
        elif t in ('input_audio', 'audio'):
            raise BadRequest('audio input is not supported: the model has no audio')
        else:
            raise BadRequest(f'unsupported content part type {t!r}')
    return out


def text_of(c):
    c = parts(c)
    return c if isinstance(c, str) else ''.join(p.get('text', '') for p in c if p['type'] == 'text')


# ------------------------------------------------------------------------------------------------ tools

def custom_fn(c):
    """A custom (free-form) tool -> a function taking one raw string `input` (regex formats enforced as a pattern
    would be; Lark grammars go into the description)."""
    name = c.get('name')
    if not isinstance(name, str) or not name:
        raise BadRequest('custom tool needs a name')
    fmt, desc = c.get('format') or {'type': 'text'}, c.get('description') or ''
    s = {'type': 'string'}
    if fmt.get('type') == 'grammar' and fmt.get('syntax') in ('regex', 'lark') and isinstance(fmt.get('definition'), str):
        desc += f'\n\nThe input must match this {fmt["syntax"]} grammar:\n{fmt["definition"]}'
        if fmt['syntax'] == 'regex':
            s['pattern'] = fmt['definition']
    elif fmt.get('type') != 'text':
        raise BadRequest("custom tool format must be text or a grammar with syntax 'regex' or 'lark'")
    return {'name': name, 'description': desc, 'parameters': {'type': 'object', 'properties': {'input': s},
                                                              'required': ['input']}}


def fn_def(t):
    """A function tool (chat shape {'function': {...}} or Responses' flat shape) -> template function."""
    f = t.get('function', t)
    if not isinstance(f.get('name'), str) or not f['name']:
        raise BadRequest('function tool needs a name')
    out = {k: f[k] for k in ('name', 'description', 'parameters', 'defer_loading') if k in f}
    return out


def tools_of(tools, responses=False):
    """-> (template tools, extra: custom names, builtin {name: kind}, namespaces, search spec)."""
    if tools is None:
        tools = []
    if not isinstance(tools, list):
        raise BadRequest('tools must be a list')
    out, custom, builtin, ns, search = [], set(), {}, set(), None
    for t in tools:
        if not isinstance(t, dict):
            raise BadRequest('tools must be objects')
        ty = t.get('type', 'function')
        if ty == 'function':
            out.append({'type': 'function', 'function': fn_def(t)})
        elif ty == 'custom':
            c = custom_fn(t.get('custom', t))
            custom.add(c['name'])
            out.append({'type': 'function', 'function': c})
        elif ty == 'namespace' and responses:
            if not t.get('name'):
                raise BadRequest('namespace needs a name')
            ns.add(t['name'])
            out.append({'type': 'namespace', 'name': t['name'], 'description': t.get('description') or '',
                        'tools': [{'type': 'function', 'function': fn_def(m)} for m in t.get('tools') or []]})
        elif ty == 'tool_search' and responses:
            if t.get('execution') == 'client':
                f = {'name': toolsearch.NAME, 'description': t.get('description') or toolsearch.DESC['bm25'],
                     'parameters': t.get('parameters') or toolsearch.params('bm25')}
                out.append({'type': 'function', 'function': f})
                builtin[toolsearch.NAME] = 'tool_search'
            else:
                search = ('bm25', None)
        elif ty in BUILTIN_TYPES and responses:
            k = BUILTIN_TYPES[ty]
            if ty == 'shell' and (t.get('environment') or {}).get('type', 'local') != 'local':
                raise BadRequest('shell: only the local (client-executed) environment is supported')
            out.append({'type': 'function', 'function': BUILTIN[k]})
            builtin[k] = k
        elif (ty in HOSTED or ty.startswith(('web_search', 'computer_'))) and responses:
            continue  # dropped, the model never sees it (qwengine prod): a 400 would fail every turn of a client that
            #           always declares one, e.g. web_search_preview from LiteLLM's /v1/messages bridge
        elif ty in HOSTED or ty.startswith(('web_search', 'computer_')):
            raise BadRequest(f'tool type {ty!r} needs a hosted service the engine does not have')
        else:
            raise BadRequest(f'unsupported tool type {ty!r}')
    if search is not None:
        out.append(toolsearch.function('bm25'))
    return out, dict(custom=custom, builtin=builtin, ns=ns), search


def choice_of(tc, tools, responses=False):
    """tool_choice -> ('auto' | 'none' | 'required' | name, allowed names or None)."""
    if tc is None or tc == 'auto':
        return 'auto', None
    if tc in ('none', 'required'):
        return tc, None
    if isinstance(tc, dict):
        ty = tc.get('type')
        if ty == 'allowed_tools':
            a = tc.get('allowed_tools', tc)
            mode = a.get('mode', 'auto')
            if mode not in ('auto', 'required'):
                raise BadRequest("allowed_tools mode must be 'auto' or 'required'")
            allow = set()
            for t in a.get('tools') or []:
                n = (t.get('function') or t.get('custom') or t).get('name') if isinstance(t, dict) else None
                n = n or BUILTIN_TYPES.get((t or {}).get('type'))
                if n:
                    allow.add(n)
            return mode, allow
        if ty in ('function', 'custom'):
            n = (tc.get(ty) or tc).get('name')
            if not n:
                raise BadRequest('tool_choice needs a name')
            return n, None
        if ty in BUILTIN_TYPES and responses:
            return BUILTIN_TYPES[ty], None
    raise BadRequest('tool_choice must be auto, none, required, allowed_tools or a named tool')


def common_gen(b, g):
    """Fields chat and Responses share."""
    kw = b.get('chat_template_kwargs') or {}
    if not isinstance(kw, dict):
        raise BadRequest('chat_template_kwargs must be an object')
    g.current_date = kw.get('current_date')
    if kw.get('deferred_render_mode') in ('tool_name_only', 'tool_name_and_description'):
        g.deferred_mode = kw['deferred_render_mode']
    g.priority = priority_of(b)
    spec = extra(b, 'spec')
    if spec is not None and not isinstance(spec, bool):
        raise BadRequest('spec must be true or false')
    g.spec = spec is not False
    stop = b.get('stop') or []
    stop = [stop] if isinstance(stop, str) else stop
    if not isinstance(stop, list) or len(stop) > 4 or not all(isinstance(x, str) for x in stop):
        raise BadRequest('stop must be a string or a list of up to 4 strings')
    g.stop = [x for x in stop if x]
    g.sp, g.stop_ids = C.sampling(b)
    return kw


# ------------------------------------------------------------------------------------------------ chat

def chat_messages(msgs, custom):
    """Chat messages -> template messages (legacy function / function_call mapped; tool-call arguments as dicts)."""
    out, n = [], 0
    for m in msgs:
        if not isinstance(m, dict) or m.get('role') not in ('system', 'developer', 'user', 'assistant', 'tool', 'function'):
            raise BadRequest(f'bad message role {m.get("role") if isinstance(m, dict) else m!r}')
        role = m['role']
        if role == 'function':
            out.append({'role': 'tool', 'tool_call_id': f'fn{n}', 'name': m.get('name'), 'content': parts(m.get('content'))})
            continue
        x = {'role': role, 'content': parts(m.get('content'), role)}
        if role == 'tool':
            x.update(tool_call_id=m.get('tool_call_id'), name=m.get('name'))
        if role == 'assistant':
            r = m.get('reasoning_content') or m.get('reasoning')
            if isinstance(r, str) and r:
                x['reasoning'] = r
            calls = list(m.get('tool_calls') or [])
            if m.get('function_call'):
                n += 1
                calls.append({'id': f'fn{n}', 'type': 'function', 'function': m['function_call']})
            if calls:
                x['tool_calls'] = []
                for c in calls:
                    if c.get('type') == 'custom':
                        cc = c.get('custom') or {}
                        fn = {'name': cc.get('name'), 'arguments': {'input': cc.get('input', '')}}
                    else:
                        f = c.get('function') or {}
                        fn = {'name': f.get('name'), 'arguments': C.tool_args(f.get('arguments'))}
                    if not fn['name']:
                        raise BadRequest('tool call needs a name')
                    x['tool_calls'].append({'id': c.get('id'), 'type': 'function', 'function': fn})
        out.append(x)
    return out


def chat_gen(b):
    for k, why in CHAT_400.items():
        if b.get(k) not in (None, False):
            raise BadRequest(f'unsupported parameter {k}: {why}')
    if (b.get('modalities') or ['text']) != ['text']:
        raise BadRequest('unsupported parameter modalities: the model has no audio output')
    msgs = b.get('messages')
    if not isinstance(msgs, list) or not msgs:
        raise BadRequest('messages must be a non-empty list')
    legacy = bool(b.get('functions')) or b.get('function_call') is not None
    if legacy and b.get('tools'):
        raise BadRequest('use tools or functions, not both')
    tools = b.get('tools') if not legacy else [{'type': 'function', 'function': f} for f in b.get('functions') or []]
    ttools, ext, _ = tools_of(tools)
    tc = b.get('tool_choice')
    if legacy:
        fc = b.get('function_call')
        tc = None if fc is None else fc if isinstance(fc, str) else {'type': 'function', 'function': fc}
    g = C.Gen(chat_messages(msgs, ext['custom']), ttools)
    g.choice, ext['allowed'] = choice_of(tc, ttools)
    g.extra = dict(ext, legacy=legacy)
    if g.choice not in ('auto', 'none') and not ttools:
        raise BadRequest('tool_choice needs tools')
    par = b.get('parallel_tool_calls', True)
    if not isinstance(par, bool):
        raise BadRequest('parallel_tool_calls must be true or false')
    g.parallel = par and not legacy
    kw = common_gen(b, g)
    g.effort = C.effort_of(b.get('reasoning_effort'), kw)
    rf = b.get('response_format')
    if rf and rf.get('type', 'text') != 'text':
        g.response_format = rf
    g.n = 1 if b.get('n') is None else int(b['n'])
    lp, top = b.get('logprobs') or False, b.get('top_logprobs')
    if not isinstance(lp, bool) or (top is not None and not lp):
        raise BadRequest('logprobs must be true or false; top_logprobs needs logprobs: true')
    if lp:
        top = int(top or 0)
        if not 0 <= top <= 20:
            raise BadRequest('top_logprobs must be 0..20')
        g.sp.logprobs = top
    mt = b.get('max_completion_tokens', b.get('max_tokens'))
    if mt is not None:
        if int(mt) < 1:
            raise BadRequest('max_tokens must be >= 1')
        g.max_tokens = int(mt)
    pred = b.get('prediction')
    if pred is not None:
        pc = pred.get('content') if isinstance(pred, dict) and pred.get('type') == 'content' else None
        if isinstance(pc, list):
            pc = ''.join(p.get('text', '') for p in pc if isinstance(p, dict))
        if not isinstance(pc, str):
            raise BadRequest('prediction must be {"type": "content", "content": a string or text parts}')
        g.prediction = pc or None
    return g


def allowed_filter(g):
    """allowed_tools renders every tool (the prompt prefix stays the same) and lets only the allowed ones be called."""
    allow = g.extra.get('allowed')
    if allow is not None:
        g.extra['allowed_set'] = allow


def finish_of(st, legacy=False):
    if st.get('tool_calls') and st.get('finish_reason') == 'stop':
        return 'function_call' if legacy else 'tool_calls'
    return st.get('finish_reason', 'stop')


def call_entry(call, ext, cid=None):
    cid = cid or 'call_' + uuid.uuid4().hex[:24]
    if call['name'] in ext['custom']:
        v = call['args'].get('input', '')
        return {'id': cid, 'type': 'custom', 'custom': {'name': call['name'],
                                                        'input': v if isinstance(v, str) else json.dumps(v)}}
    return {'id': cid, 'type': 'function', 'function': {'name': call['name'], 'arguments': call['arguments']}}


def head_of(b, rid):
    return {'id': rid, 'created': C.now(), 'model': b.get('model') or C.S.served,
            'system_fingerprint': C.fingerprint(), 'service_tier': b.get('service_tier') or 'default'}


async def chat_completions(request):
    try:
        b = await body_of(request)
        g = chat_gen(b)
        run = await C.submit(g)
    except BadRequest as e:
        return err(400, str(e))
    ext, legacy, lp_on = g.extra, g.extra['legacy'], g.sp.logprobs is not None
    want_tm = b.get('timings') is True  # non-standard: per-request latency breakdown (benchmarks), as qwengine
    head = head_of(b, 'chatcmpl-' + uuid.uuid4().hex[:24])

    def usage():
        u = run.usage()
        return {'prompt_tokens': u['prompt'], 'completion_tokens': u['completion'],
                'total_tokens': u['prompt'] + u['completion'],
                'prompt_tokens_details': {'cached_tokens': u['cached']},
                'completion_tokens_details': {'reasoning_tokens': u['reasoning'], 'accepted_prediction_tokens': 0,
                                              'rejected_prediction_tokens': 0}}

    if not b.get('stream'):
        w = asyncio.create_task(C.watch(request, run.cancel))
        n = len(run.reqs)
        text, reason, lps = [[] for _ in range(n)], [[] for _ in range(n)], [[] for _ in range(n)]
        try:
            async for i, kind, v in run.events():
                if kind == 'event' and v[0] == 'text':
                    (reason if v[1] == 'reasoning' else text)[i].append(v[2])
                    lps[i] += v[3] or []
                elif kind != 'event' and kind != 'done':
                    return err(ERR.get(kind, 500), v)
        finally:
            w.cancel()
        choices = []
        for i, st in enumerate(run.stats):
            msg = {'role': 'assistant', 'content': ''.join(text[i]), 'reasoning_content': ''.join(reason[i]) or None,
                   'refusal': None}
            calls = st.get('tool_calls') or []
            if calls and legacy:
                msg['function_call'] = {'name': calls[0]['name'], 'arguments': calls[0]['arguments']}
            elif calls:
                msg['tool_calls'] = [call_entry(c, ext) for c in calls]
            choices.append({'index': i, 'message': msg, 'logprobs': {'content': lps[i]} if lp_on else None,
                            'finish_reason': finish_of(st, legacy)})
        out = dict(head, object='chat.completion', choices=choices, usage=usage())
        if want_tm:
            out['timings'] = [C.timings(r) for r in run.reqs]
        return JSONResponse(out)

    inc = (b.get('stream_options') or {}).get('include_usage')

    def chunk(i, delta, fin=None, lp=None):
        c = {'index': i, 'delta': delta, 'finish_reason': fin}
        if lp_on:
            c['logprobs'] = {'content': lp} if lp else None
        return 'data: ' + json.dumps(dict(head, object='chat.completion.chunk', choices=[c]), ensure_ascii=False) + '\n\n'

    calls = [None] * len(run.reqs)  # per choice: the open call
    ncalls = [0] * len(run.reqs)

    def call_chunk(i, v):
        kind = v[0]
        if kind == 'call_start':
            cust = v[1] in ext['custom']
            calls[i] = {'id': 'call_' + uuid.uuid4().hex[:24], 'custom': cust, 'name': v[1]}
            if cust:
                return None  # (a custom call's input goes out whole at its end)
            if legacy:
                return {'function_call': {'name': v[1], 'arguments': ''}}
            return {'tool_calls': [{'index': ncalls[i], 'id': calls[i]['id'], 'type': 'function',
                                    'function': {'name': v[1], 'arguments': ''}}]}
        c = calls[i]
        if kind == 'call_args':
            if c is None or c['custom']:
                return None
            if legacy:
                return {'function_call': {'arguments': v[1]}}
            return {'tool_calls': [{'index': ncalls[i], 'function': {'arguments': v[1]}}]}
        # call_end
        calls[i], ncalls[i] = None, ncalls[i] + 1
        if c is not None and not c['custom']:
            return None
        e = call_entry(v[1], ext, c and c['id'])
        if legacy:
            return {'function_call': e['function']}
        return {'tool_calls': [dict(e, index=ncalls[i] - 1)]}

    async def sse():
        for i in range(len(run.reqs)):
            yield chunk(i, {'role': 'assistant', 'content': '', 'refusal': None})
        async for i, kind, v in run.events():
            if kind == 'event':
                if v[0] == 'text':
                    if v[2] or v[3]:
                        yield chunk(i, {'reasoning_content' if v[1] == 'reasoning' else 'content': v[2]}, lp=v[3])
                elif v[0].startswith('call_'):
                    d = call_chunk(i, v)
                    if d is not None:
                        yield chunk(i, d)
            elif kind == 'done':
                yield chunk(i, {}, finish_of(run.stats[i], legacy))
            else:
                yield 'data: ' + json.dumps({'error': {'message': v, 'code': ERR.get(kind, 500)}}) + '\n\n'
                break
        else:
            if inc:
                tm = {'timings': [C.timings(r) for r in run.reqs]} if want_tm else {}
                yield 'data: ' + json.dumps(dict(head, object='chat.completion.chunk', choices=[], usage=usage(),
                                                 **tm)) + '\n\n'
        yield 'data: [DONE]\n\n'
    return StreamingResponse(sse(), media_type='text/event-stream')


# ------------------------------------------------------------------------------------------------ completions

MAX_PROMPTS = 16


def compl_prompts(p, tok):
    ok = lambda x: isinstance(x, list) and x and all(isinstance(t, int) and not isinstance(t, bool) and
                                                     0 <= t < C.grammar.VOCAB for t in x)
    if isinstance(p, str) or ok(p):
        p = [p]
    if not isinstance(p, list) or not p or len(p) > MAX_PROMPTS:
        raise BadRequest(f'prompt must be a string, a list of up to {MAX_PROMPTS} strings, or token id list(s)')
    out = []
    for x in p:
        if isinstance(x, str) and x:
            out.append((tok.encode(x), x))
        elif ok(x):
            out.append((list(x), tok.decode(x)))
        else:
            raise BadRequest('each prompt must be a non-empty string or a list of valid token ids')
    return out


def compl_logprobs(ents, offset):
    offs = []
    for e in ents:
        offs.append(offset)
        offset += len(e['token'])
    return {'tokens': [e['token'] for e in ents], 'token_logprobs': [e['logprob'] for e in ents],
            'top_logprobs': [{t['token']: t['logprob'] for t in e.get('top_logprobs') or []} for e in ents],
            'text_offset': offs}


async def completions(request):
    try:
        b = await body_of(request)
        if b.get('suffix'):
            raise BadRequest('unsupported parameter suffix: the model has no fill-in-the-middle training')
        prompts = compl_prompts(b.get('prompt'), C.S.eng.tok)
        n = int(b.get('n') or 1)
        best = int(b.get('best_of') or n)
        lpn, echo, stream = b.get('logprobs'), bool(b.get('echo')), bool(b.get('stream'))
        if not 1 <= n <= best <= C.MAX_N:
            raise BadRequest(f'need 1 <= n <= best_of <= {C.MAX_N}')
        if stream and best > n:
            raise BadRequest('best_of > n cannot stream')
        if lpn is not None and (isinstance(lpn, bool) or not isinstance(lpn, int) or not 0 <= lpn <= 20):
            raise BadRequest('logprobs must be an integer 0..20')
        if echo and lpn is not None:
            raise BadRequest('echo with logprobs (prompt logprobs) is not supported: prefill keeps no logits')
        runs = []
        for ids, _ in prompts:
            g = C.Gen([], raw_prompt=ids, n=best, max_tokens=int(b.get('max_tokens') or 16))
            common_gen(b, g)
            if lpn is not None or best > n:
                g.sp.logprobs = lpn or 0
            runs.append(await C.submit(g))
    except BadRequest as e:
        return err(400, str(e))
    head = {'id': 'cmpl-' + uuid.uuid4().hex[:24], 'object': 'text_completion', 'created': C.now(),
            'model': b.get('model') or C.S.served, 'system_fingerprint': C.fingerprint()}
    flat = [(k, i) for k in range(len(runs)) for i in range(best)]
    pre = lambda k: prompts[k][1] if echo else ''

    def usage():
        p = sum(r.usage()['prompt'] for r in runs)
        c = sum(r.usage()['completion'] for r in runs)
        return {'prompt_tokens': p, 'completion_tokens': c, 'total_tokens': p + c}

    async def merged():
        q = asyncio.Queue()

        async def pump(k, r):
            async for i, kind, v in r.events():
                await q.put((k * best + i, kind, v))
            await q.put(None)
        tasks = [asyncio.create_task(pump(k, r)) for k, r in enumerate(runs)]
        left = len(tasks)
        try:
            while left:
                x = await q.get()
                if x is None:
                    left -= 1
                    continue
                yield x
        finally:
            for t in tasks:
                t.cancel()
            for r in runs:
                r.cancel.set()

    stat = lambda j: runs[j // best].stats[j % best]
    if not stream:
        text, lps = [[] for _ in flat], [[] for _ in flat]
        async for j, kind, v in merged():
            if kind == 'event' and v[0] == 'text':
                text[j].append(v[2])
                lps[j] += v[3] or []
            elif kind not in ('event', 'done'):
                return err(ERR.get(kind, 500), v)
        choices = []
        for k in range(len(runs)):
            cand = list(range(k * best, (k + 1) * best))
            if best > n:
                cand = sorted(cand, key=lambda j: -sum(e['logprob'] for e in lps[j]) / max(len(lps[j]), 1))[:n]
            for j in cand:
                choices.append({'text': pre(k) + ''.join(text[j]), 'index': len(choices),
                                'logprobs': compl_logprobs(lps[j], len(pre(k))) if lpn is not None else None,
                                'finish_reason': stat(j).get('finish_reason', 'stop')})
        return JSONResponse(dict(head, choices=choices, usage=usage()))

    offs = [len(pre(j // best)) for j in range(len(flat))]

    def chunk(j, t, lp=None, fin=None):
        c = {'text': t, 'index': j, 'logprobs': None, 'finish_reason': fin}
        if lpn is not None and lp:
            c['logprobs'] = compl_logprobs(lp, offs[j])
            offs[j] += sum(len(e['token']) for e in lp)
        return 'data: ' + json.dumps(dict(head, choices=[c]), ensure_ascii=False) + '\n\n'

    async def sse():
        if echo:
            for j in range(len(flat)):
                yield chunk(j, pre(j // best))
        async for j, kind, v in merged():
            if kind == 'event' and v[0] == 'text':
                yield chunk(j, v[2], v[3])
            elif kind == 'done':
                yield chunk(j, '', fin=stat(j).get('finish_reason', 'stop'))
            elif kind != 'event':
                yield 'data: ' + json.dumps({'error': {'message': v, 'code': ERR.get(kind, 500)}}) + '\n\n'
                break
        else:
            if (b.get('stream_options') or {}).get('include_usage'):
                yield 'data: ' + json.dumps(dict(head, choices=[], usage=usage())) + '\n\n'
        yield 'data: [DONE]\n\n'
    return StreamingResponse(sse(), media_type='text/event-stream')


# ------------------------------------------------------------------------------------------------ responses

def resp_gen(b):
    for k, why in RESP_400.items():
        if b.get(k) not in (None, False):
            raise BadRequest(f'unsupported parameter {k}: {why}')
    if b.get('store') is True:
        raise BadRequest('unsupported parameter store: true: stateless engine (send store: false)')
    if b.get('truncation') not in (None, 'disabled', 'auto'):
        raise BadRequest("truncation must be 'auto' or 'disabled'")
    ttools, ext, search = tools_of(b.get('tools'), responses=True)
    msgs = [{'role': 'system', 'content': b['instructions']}] if b.get('instructions') else []
    inp = b.get('input')
    inp = [{'type': 'message', 'role': 'user', 'content': inp}] if isinstance(inp, str) else inp
    if not isinstance(inp, list) or not inp:
        raise BadRequest('input must be a string or a non-empty list of items')
    params, fns, deferred = C.callables(ttools)
    cur = None

    def turn(stage):  # reasoning (0), text (1), calls (2): an item of an earlier stage starts the next message
        nonlocal cur
        if cur is None or cur['stage'] > stage or (stage == 1 and cur.get('content')):
            cur = {'role': 'assistant', 'content': '', 'stage': stage}
            msgs.append(cur)
        cur['stage'] = stage
        return cur

    def call(name, args, cid):
        turn(2).setdefault('tool_calls', []).append({'id': cid, 'type': 'function',
                                                     'function': {'name': name, 'arguments': args}})

    def out(cid, name, content):
        nonlocal cur
        cur = None
        msgs.append({'role': 'tool', 'tool_call_id': cid, 'name': name, 'content': content})

    for it in inp:
        if not isinstance(it, dict):
            raise BadRequest('input items must be objects')
        t = it.get('type', 'message')
        if t == 'reasoning':
            text = C.dec_reasoning(it.get('encrypted_content'))
            if text is None:
                text = ''.join(p.get('text', '') for p in (it.get('content') or it.get('summary') or [])
                               if isinstance(p, dict))
            if text:
                m = turn(0)
                m['reasoning'] = m.get('reasoning', '') + text
        elif t == 'message' and it.get('role') == 'assistant':
            m = turn(1)
            m['content'] += text_of(it.get('content'))
            if it.get('phase') == 'commentary':
                m['recipient'] = 'commentary'
        elif t == 'message':
            if it.get('role') not in ('user', 'system', 'developer'):
                raise BadRequest(f'unknown message role {it.get("role")!r}')
            cur = None
            msgs.append({'role': it['role'], 'content': parts(it.get('content'))})
        elif t == 'function_call':
            if not it.get('name'):
                raise BadRequest('function_call needs a name')
            n = f"{it['namespace']}.{it['name']}" if it.get('namespace') and it['namespace'] != it['name'] else it['name']
            call(n, C.tool_args(it.get('arguments')), it.get('call_id'))
        elif t == 'custom_tool_call':
            call(it.get('name'), {'input': it.get('input', '')}, it.get('call_id'))
        elif t in ('function_call_output', 'custom_tool_call_output'):
            out(it.get('call_id'), None, parts(it.get('output', '')))
        elif t == 'tool_search_call':
            call(toolsearch.NAME, it.get('arguments') if isinstance(it.get('arguments'), dict) else
                 C.tool_args(it.get('arguments')), it.get('call_id') or it.get('id'))
        elif t == 'tool_search_output':
            pairs = []
            for tt in it.get('tools') or []:
                if tt.get('type') == 'namespace':
                    pairs += [(f"{tt['name']}.{fn_def(m)['name']}", fn_def(m)) for m in tt.get('tools') or []]
                else:
                    pairs.append((fn_def(tt)['name'], fn_def(tt)))
            for n, f in pairs:  # (client-loaded tools may not be in `tools`: callable from here on)
                if n not in params:
                    ext.setdefault('loaded', {})[n] = f
            out(it.get('call_id') or (cur or {}).get('_sid'), toolsearch.NAME, toolsearch.loaded_text(pairs))
        elif t == 'apply_patch_call':
            call('apply_patch', dict(it.get('operation') or {}), it.get('call_id'))
        elif t == 'shell_call':
            call('shell', dict(it.get('action') or {}), it.get('call_id'))
        elif t == 'local_shell_call':
            a = dict(it.get('action') or {})
            a.pop('type', None)
            call('local_shell', a, it.get('call_id'))
        elif t == 'computer_call':
            acts = it.get('actions') or ([it['action']] if it.get('action') else [])
            call('computer', {'actions': acts}, it.get('call_id'))
        elif t in ('apply_patch_call_output', 'local_shell_call_output'):
            o = it.get('output') or ''
            if it.get('status') == 'failed':
                o = f'[failed] {o}'
            out(it.get('call_id'), 'apply_patch' if t.startswith('apply') else 'local_shell', o)
        elif t == 'shell_call_output':
            out(it.get('call_id'), 'shell', json.dumps(it.get('output') or [], ensure_ascii=False))
        elif t == 'computer_call_output':
            o = it.get('output') or {}
            out(it.get('call_id'), 'computer', [{'type': 'image_url', 'image_url': {'url': o.get('image_url')}}]
                if o.get('image_url') else '')
        elif t == 'item_reference':
            raise BadRequest('item_reference needs stored items: stateless engine')
        elif t == 'additional_tools':
            raise BadRequest('additional_tools: mid-conversation tool injection has no slot in the chat template')
        elif t in ('compaction', 'compaction_summary'):
            raise BadRequest('compaction items need server-side compaction')
        else:
            raise BadRequest(f'unsupported input item type {t!r} (hosted tools need a hosted service)')
    for m in msgs:
        m.pop('stage', None)
    if ext.get('loaded'):
        for n, f in ext['loaded'].items():  # loaded by a client search: callable, schema from its output
            ext.setdefault('extra_callables', {})[n] = f.get('parameters') or {}
    g = C.Gen(msgs, ttools)
    g.choice, ext['allowed'] = choice_of(b.get('tool_choice'), ttools, responses=True)
    g.extra, g.search = dict(ext, legacy=False), search
    par = b.get('parallel_tool_calls', True)
    if not isinstance(par, bool):
        raise BadRequest('parallel_tool_calls must be true or false')
    g.parallel = par
    mtc = b.get('max_tool_calls')
    if mtc is not None:
        if not isinstance(mtc, int) or mtc < 1:
            raise BadRequest('max_tool_calls must be a positive integer')
        g.max_calls = mtc
    kw = common_gen(b, g)
    reason = b.get('reasoning') or {}
    g.effort = C.effort_of(reason.get('effort'), kw)
    fmt = (b.get('text') or {}).get('format') or {}
    if fmt.get('type') == 'json_schema':
        g.response_format = {'type': 'json_schema', 'json_schema': {'name': fmt.get('name', 'output'),
                                                                    'schema': fmt.get('schema'), 'strict': fmt.get('strict')}}
    elif fmt.get('type') not in (None, 'text'):
        g.response_format = {'type': fmt['type']}
    inc = b.get('include') or []
    if 'message.output_text.logprobs' in inc or b.get('top_logprobs'):
        top = int(b.get('top_logprobs') or 0)
        if not 0 <= top <= 20:
            raise BadRequest('top_logprobs must be 0..20')
        g.sp.logprobs = top
    if b.get('max_output_tokens') is not None:
        if int(b['max_output_tokens']) < 1:
            raise BadRequest('max_output_tokens must be >= 1')
        g.max_tokens = int(b['max_output_tokens'])
    return g


def fit(g):
    """truncation 'auto': drop the fewest oldest turns (a user / assistant message and the tool results after it;
    system / developer stay) so prompt + max_output_tokens fits the context. The last turn always stays."""
    msgs, mt, ctx = g.messages, g.max_tokens or FIT_RESERVE, C.S.eng.max_ctx
    starts = [i for i, m in enumerate(msgs) if m['role'] in ('user', 'assistant')]
    without = lambda k: msgs if k == 0 else [m for i, m in enumerate(msgs) if i >= starts[k] or m['role'] in
                                             ('system', 'developer')]
    ok = lambda k: C.count_tokens(_with(g, without(k))) + mt <= ctx
    if len(starts) < 2 or ok(0):
        return msgs
    lo, hi = 1, len(starts) - 1
    if not ok(hi):
        return without(hi)
    while lo < hi:
        mid = (lo + hi) // 2
        lo, hi = (lo, mid) if ok(mid) else (mid + 1, hi)
    return without(lo)


def _with(g, msgs):
    import copy
    h = copy.copy(g)
    h.messages = msgs
    return h


async def resp_prepare(b):
    g = resp_gen(b)
    if b.get('truncation') == 'auto':
        g.messages = await asyncio.get_running_loop().run_in_executor(None, fit, g)
    return g


async def input_tokens(request):
    try:
        b = await body_of(request)
        g = await resp_prepare(b)
        n = await asyncio.get_running_loop().run_in_executor(None, C.count_tokens, g)
    except BadRequest as e:
        return err(400, str(e))
    except (TypeError, ValueError) as e:
        return err(400, f'bad request: {e}')
    return JSONResponse({'object': 'response.input_tokens', 'input_tokens': n})


class RespOut:
    """Request events -> Responses output items + the stream events that build them."""

    def __init__(self, ext, summary=False, enc=False):
        self.items, self.cur, self.acc, self.lps, self.ext = [], None, '', [], ext
        self.summary, self.enc = summary, enc

    def _ev(self, type, **kw):
        return dict(type=type, output_index=len(self.items) - 1, **kw)

    def _add(self, item):
        self.items.append(item)
        return self._ev('response.output_item.added', item=dict(item))

    def open(self, k):
        ev = self.close()
        if k == 'reasoning':
            self.cur = {'id': 'rs_' + uuid.uuid4().hex[:24], 'type': 'reasoning', 'summary': [], 'content': []}
            ev += [self._add(self.cur), self._ev('response.content_part.added', item_id=self.cur['id'], content_index=0,
                                                 part={'type': 'reasoning_text', 'text': ''})]
            if self.summary:
                ev.append(self._ev('response.reasoning_summary_part.added', item_id=self.cur['id'], summary_index=0,
                                   part={'type': 'summary_text', 'text': ''}))
        else:
            self.cur = {'id': 'msg_' + uuid.uuid4().hex[:24], 'type': 'message', 'status': 'in_progress',
                        'role': 'assistant', 'phase': 'commentary' if k == 'commentary' else 'final_answer',
                        'content': []}
            ev += [self._add(self.cur), self._ev('response.content_part.added', item_id=self.cur['id'], content_index=0,
                                                 part={'type': 'output_text', 'text': '', 'annotations': []})]
        return ev

    def text(self, k, s, lp):
        if self.cur is None:
            return []
        self.acc += s
        if self.cur['type'] == 'reasoning':
            ev = [self._ev('response.reasoning_text.delta', item_id=self.cur['id'], content_index=0, delta=s)]
            if self.summary:
                ev.append(self._ev('response.reasoning_summary_text.delta', item_id=self.cur['id'], summary_index=0,
                                   delta=s))
            return ev
        self.lps += lp or []
        return [self._ev('response.output_text.delta', item_id=self.cur['id'], content_index=0, delta=s,
                         logprobs=lp or [])]

    def close(self):
        c, text, lps, self.cur, self.acc, self.lps = self.cur, self.acc, self.lps, None, '', []
        if c is None:
            return []
        i = dict(item_id=c['id'], output_index=self.items.index(c))
        if c['type'] == 'reasoning':
            raw = {'type': 'reasoning_text', 'text': text}
            c['content'] = [raw]
            ev = [dict(type='response.reasoning_text.done', content_index=0, text=text, **i),
                  dict(type='response.content_part.done', content_index=0, part=raw, **i)]
            if self.summary:
                part = {'type': 'summary_text', 'text': text}
                c['summary'] = [part]
                ev += [dict(type='response.reasoning_summary_text.done', summary_index=0, text=text, **i),
                       dict(type='response.reasoning_summary_part.done', summary_index=0, part=part, **i)]
            if self.enc:
                c['encrypted_content'] = C.enc_reasoning(text)
        else:
            part = {'type': 'output_text', 'text': text, 'annotations': [], 'logprobs': lps}
            c.update(status='completed', content=[part])
            ev = [dict(type='response.output_text.done', content_index=0, text=text, logprobs=lps, **i),
                  dict(type='response.content_part.done', content_index=0, part=part, **i)]
        return ev + [dict(type='response.output_item.done', output_index=i['output_index'], item=c)]

    def _call_item(self, name):
        b = self.ext['builtin'].get(name)
        cid = 'call_' + uuid.uuid4().hex[:24]
        if b is not None:
            return {'id': 'bi_' + uuid.uuid4().hex[:24], 'type': f'{b}_call', 'status': 'in_progress', 'call_id': cid}
        if name in self.ext['custom']:
            return {'id': 'ctc_' + uuid.uuid4().hex[:24], 'type': 'custom_tool_call', 'status': 'in_progress',
                    'call_id': cid, 'name': name, 'input': ''}
        it = {'id': 'fc_' + uuid.uuid4().hex[:24], 'type': 'function_call', 'status': 'in_progress', 'call_id': cid,
              'name': name, 'arguments': ''}
        ns, _, fn = name.partition('.')
        if fn and ns in self.ext['ns']:
            it.update(name=fn, namespace=ns)
        return it

    def call(self, v):
        kind = v[0]
        if kind == 'call_start':
            ev = self.close()
            self.cur = self._call_item(v[1])
            self.cur['_args'] = ''
            return ev + [self._add(self.cur)] if self.cur['type'] == 'function_call' else ev
        if kind == 'call_args':
            c = self.cur
            if c is None or c.get('_args') is None:
                return []
            c['_args'] += v[1]
            if c['type'] == 'function_call':
                c['arguments'] += v[1]
                return [self._ev('response.function_call_arguments.delta', item_id=c['id'], delta=v[1])]
            return []
        call = v[1]  # call_end
        c = self.cur if self.cur is not None and self.cur.get('_args') is not None else None
        ev = []
        if c is None:
            ev += self.close()
            c = self._call_item(call['name'])
        self.cur = None
        c.pop('_args', None)
        c['status'] = 'completed'
        t = c['type']
        a = call['args']
        if t == 'function_call':
            added = c in self.items
            if not added:
                ev.append(self._add(c))
            rest = call['arguments'][len(c['arguments']):] if call['arguments'].startswith(c['arguments']) else ''
            if rest:
                ev.append(self._ev('response.function_call_arguments.delta', item_id=c['id'], delta=rest))
            c['arguments'] = call['arguments']
            ev.append(self._ev('response.function_call_arguments.done', item_id=c['id'], arguments=c['arguments'],
                               name=c['name']))
        else:
            if t == 'custom_tool_call':
                v_ = a.get('input', '')
                c['input'] = v_ if isinstance(v_, str) else json.dumps(v_)
            elif t == 'apply_patch_call':
                c['operation'] = {k: a[k] for k in ('type', 'path', 'diff') if k in a}
            elif t == 'shell_call':
                c['action'] = {k: a[k] for k in ('commands', 'timeout_ms', 'max_output_length') if k in a}
            elif t == 'local_shell_call':
                c['action'] = dict({'type': 'exec'}, **a)
            elif t == 'computer_call':
                c['actions'] = a.get('actions') or []
            elif t == 'tool_search_call':
                c.update(execution='client', arguments=a)
            ev.append(self._add(c))
            if t == 'custom_tool_call':
                ev += [self._ev('response.custom_tool_call_input.delta', item_id=c['id'], delta=c['input']),
                       self._ev('response.custom_tool_call_input.done', item_id=c['id'], input=c['input'])]
        return ev + [self._ev('response.output_item.done', item=dict(c))]

    def search(self, call, result, pool):
        ev = self.close()
        sc = {'id': 'tsc_' + uuid.uuid4().hex[:24], 'type': 'tool_search_call', 'execution': 'server', 'call_id': None,
              'status': 'completed', 'arguments': call['args']}
        tools = []
        for n in result['names']:
            f = dict(pool[n], type='function')
            ns, _, fn = n.partition('.')
            if fn and ns in self.ext['ns']:
                tools.append({'type': 'namespace', 'name': ns, 'tools': [dict(f, name=fn)]})
            else:
                tools.append(f)
        so = {'id': 'tso_' + uuid.uuid4().hex[:24], 'type': 'tool_search_output', 'execution': 'server',
              'call_id': None, 'status': 'completed', 'tools': tools}
        for it in (sc, so):
            ev += [self._add(it), self._ev('response.output_item.done', item=dict(it))]
        return ev


async def responses(request):
    try:
        b = await body_of(request)
        g = await resp_prepare(b)
        run = await C.submit(g)
    except BadRequest as e:
        return err(400, str(e))
    st = run.stats[0]
    reason = b.get('reasoning') or {}
    out = RespOut(g.extra, summary=reason.get('summary') is not None,
                  enc='reasoning.encrypted_content' in (b.get('include') or []))
    _, fns, _ = C.callables(g.tools)
    rid = 'resp_' + uuid.uuid4().hex[:24]
    created = C.now()

    def response(status, error=None):
        u = run.usage()
        length = status == 'completed' and st.get('finish_reason') == 'length'
        return {'id': rid, 'object': 'response', 'created_at': created, 'model': b.get('model') or C.S.served,
                'status': 'incomplete' if length else status, 'error': error,
                'incomplete_details': {'reason': 'max_output_tokens'} if length else None,
                'output': [{k: v for k, v in it.items() if not k.startswith('_')} for it in out.items]
                if status != 'in_progress' else [],
                'usage': None if status == 'in_progress' else {
                    'input_tokens': u['prompt'], 'input_tokens_details': {'cached_tokens': u['cached']},
                    'output_tokens': u['completion'], 'output_tokens_details': {'reasoning_tokens': u['reasoning']},
                    'total_tokens': u['prompt'] + u['completion']},
                'instructions': b.get('instructions'), 'max_output_tokens': b.get('max_output_tokens'),
                'parallel_tool_calls': b.get('parallel_tool_calls', True), 'previous_response_id': None,
                'reasoning': {'effort': reason.get('effort'), 'summary': reason.get('summary')}, 'store': False,
                'temperature': b.get('temperature', 1.0), 'top_p': b.get('top_p', 0.95),
                'text': b.get('text') or {'format': {'type': 'text'}}, 'tool_choice': b.get('tool_choice', 'auto'),
                'tools': b.get('tools') or [], 'truncation': b.get('truncation') or 'disabled',
                'top_logprobs': b.get('top_logprobs') or 0, 'max_tool_calls': b.get('max_tool_calls'),
                'service_tier': b.get('service_tier') or 'default', 'metadata': b.get('metadata') or {},
                'user': b.get('user')}

    async def events():
        async for _, kind, v in run.events():
            if kind == 'event':
                k = v[0]
                evs = out.open(v[1]) if k == 'open' else out.text(v[1], v[2], v[3]) if k == 'text' else \
                    out.close() if k == 'close' else out.search(v[1], v[2], fns) if k == 'search' else out.call(v)
                for e in evs:
                    yield e
            elif kind == 'done':
                for e in out.close():
                    yield e
            else:
                out.close()
                yield ('fail', ERR.get(kind, 500), v)

    if not b.get('stream'):
        w = asyncio.create_task(C.watch(request, run.cancel))
        try:
            async for e in events():
                if isinstance(e, tuple):
                    return err(e[1], e[2])
        finally:
            w.cancel()
        return JSONResponse(response('completed'))

    async def sse():
        seq = itertools.count()

        def put(e):
            e['sequence_number'] = next(seq)
            if 'item' in e:
                e['item'] = {k: v for k, v in e['item'].items() if not k.startswith('_')}
            return f'event: {e["type"]}\ndata: {json.dumps(e, ensure_ascii=False)}\n\n'
        yield put({'type': 'response.created', 'response': response('in_progress')})
        yield put({'type': 'response.in_progress', 'response': response('in_progress')})
        async for e in events():
            if isinstance(e, tuple):
                code = {400: 'invalid_request_error', 503: 'server_is_overloaded'}.get(e[1], 'server_error')
                yield put({'type': 'response.failed', 'response': response('failed', {'code': code, 'message': e[2]})})
                return
            yield put(e)
        r = response('completed')
        yield put({'type': 'response.' + r['status'], 'response': r})
    return StreamingResponse(sse(), media_type='text/event-stream')


# ------------------------------------------------------------------------------------------------ models

def card():
    return {'id': C.S.served, 'object': 'model', 'created': 0, 'owned_by': 'musegine',
            'max_model_len': getattr(C.S.eng, 'max_ctx', None)}


async def models(request):
    return JSONResponse({'object': 'list', 'data': [card()]})


async def model(request):
    mid = request.path_params['model_id']
    if mid != C.S.served:
        return JSONResponse({'error': {'message': f'model {mid!r} not found', 'type': 'invalid_request_error',
                                       'code': 'model_not_found'}}, 404)
    return JSONResponse(card())
