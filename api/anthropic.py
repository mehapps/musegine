"""Anthropic Messages API, served natively (decision 14.6): POST /v1/messages and /v1/messages/count_tokens
(ARCHITECTURE §11). Each assistant message the model writes (`to=self` / `commentary` / a tool / `user`) is one
content block, in order. Thinking is always returned (decision 14.8): `thinking: disabled` only lowers the effort.
Our thinking signatures carry the exact reasoning, so the next turn re-renders it byte for byte; foreign ones are
dropped. cache_control marks snapshot positions (§5 rule 4) and has no other effect."""
import asyncio
import json
import uuid

from starlette.responses import JSONResponse, StreamingResponse

from api import common as C
from api import toolsearch
from engine_api import BadRequest

ERRT = {400: 'invalid_request_error', 500: 'api_error', 529: 'overloaded_error'}
CODE = {'bad': 400, 'oom': 529, 'error': 500}
# Anthropic-schema client tools (rendered as functions with their published input schemas)
CLIENT = {
    'bash': {'description': 'Run commands in a bash shell. State persists between calls; restart: true restarts it.',
             'parameters': {'type': 'object', 'properties': {'command': {'type': 'string'},
                                                             'restart': {'type': 'boolean'}}}},
    'text_editor': {'description': 'View, create and edit files: view (path, view_range), create (path, file_text), '
                    'str_replace (path, old_str, new_str), insert (path, insert_line, insert_text).',
                    'parameters': {'type': 'object', 'properties': {
                        'command': {'type': 'string', 'enum': ['view', 'create', 'str_replace', 'insert', 'undo_edit']},
                        'path': {'type': 'string'}, 'file_text': {'type': 'string'}, 'old_str': {'type': 'string'},
                        'new_str': {'type': 'string'}, 'insert_line': {'type': 'integer'},
                        'insert_text': {'type': 'string'}, 'view_range': {'type': 'array', 'items': {'type': 'integer'}}},
                        'required': ['command', 'path']}},
    'memory': {'description': 'A persistent /memories directory: view, create, str_replace, insert, delete, rename.',
               'parameters': {'type': 'object', 'properties': {
                   'command': {'type': 'string', 'enum': ['view', 'create', 'str_replace', 'insert', 'delete', 'rename']},
                   'path': {'type': 'string'}, 'file_text': {'type': 'string'}, 'old_str': {'type': 'string'},
                   'new_str': {'type': 'string'}, 'insert_line': {'type': 'integer'}, 'insert_text': {'type': 'string'},
                   'old_path': {'type': 'string'}, 'new_path': {'type': 'string'},
                   'view_range': {'type': 'array', 'items': {'type': 'integer'}}}, 'required': ['command']}},
}


def err(code, msg):
    return JSONResponse({'type': 'error', 'error': {'type': ERRT.get(code, 'api_error'), 'message': msg}}, code)


def budget_effort(n):
    return 'low' if n < 2048 else 'medium' if n < 8192 else 'high' if n < 32768 else 'xhigh'


# ------------------------------------------------------------------------------------------------ request

def source_bytes(src, limit):
    t = (src or {}).get('type')
    if t == 'base64':
        return C.fetch(f"data:{src.get('media_type', '')};base64,{src.get('data', '')}", limit), src.get('media_type')
    if t == 'url':
        return C.fetch(src.get('url'), limit), None
    if t == 'file':
        raise BadRequest('file sources need the Files API, which the engine does not have')
    raise BadRequest(f'unsupported source type {t!r}')


def blocks_of(content, tools_by_name):
    """User-side content blocks -> template parts (text / images / documents / search results / tool references)."""
    if isinstance(content, str):
        return content
    out = []
    for b in content or []:
        t = b.get('type') if isinstance(b, dict) else None
        if t == 'text':
            out.append({'type': 'text', 'text': b.get('text') or ''})
        elif t == 'image':
            data, _ = source_bytes(b.get('source'), C.MAX_IMAGE_BYTES)
            out.append({'type': 'image', '_bytes': data})
        elif t == 'document':
            src = b.get('source') or {}
            if src.get('type') == 'text':
                out += C.doc_parts(str(src.get('data', '')).encode(), 'text/plain', b.get('title'))
            elif src.get('type') == 'content':
                c = src.get('content')
                out += [{'type': 'text', 'text': f"[document: {b.get('title')}]\n"}] if b.get('title') else []
                out += blocks_of(c, tools_by_name) if isinstance(c, list) else [{'type': 'text', 'text': c or ''}]
            else:
                data, mt = source_bytes(src, C.MAX_VIDEO_BYTES)
                out += C.doc_parts(data, mt or 'application/pdf', b.get('title'))
        elif t == 'search_result':
            body = ''.join(x.get('text', '') for x in b.get('content') or [] if isinstance(x, dict))
            out.append({'type': 'text', 'text': f"[search result] {b.get('title', '')} ({b.get('source', '')})\n{body}"})
        elif t == 'tool_reference':
            n = b.get('tool_name')
            if n not in tools_by_name:
                raise BadRequest(f'Tool reference {n!r} not found in available tools')
            out.append({'type': 'text', 'text': toolsearch.loaded_text([(n, tools_by_name[n])])})
        elif t == 'container_upload':
            raise BadRequest('container_upload needs a code-execution container')
        else:
            raise BadRequest(f'unsupported content block type {t!r}')
    return out


def is_ours_search(name):
    return isinstance(name, str) and name.startswith('tool_search_tool_')


def tools_of(tools):
    """-> (template tools, search spec or None, Anthropic name of the search tool, kind of each client tool)."""
    out, search, sname = [], None, None
    for t in tools or []:
        if not isinstance(t, dict):
            raise BadRequest('tools must be objects')
        ty = t.get('type') or 'custom'
        callers = t.get('allowed_callers')
        if callers is not None and callers != ['direct']:
            raise BadRequest('allowed_callers other than "direct" needs hosted code execution')
        if ty == 'custom':
            if not t.get('name'):
                raise BadRequest('tool needs a name')
            desc = t.get('description') or ''
            if t.get('input_examples'):
                desc += '\n\nExamples:\n' + '\n'.join(json.dumps(x, ensure_ascii=False) for x in t['input_examples'])
            f = {'name': t['name'], 'description': desc, 'parameters': t.get('input_schema') or {'type': 'object'}}
            if t.get('defer_loading'):
                f['defer_loading'] = True
            out.append({'type': 'function', 'function': f})
        elif ty.startswith('tool_search_tool_'):
            kind = 'regex' if 'regex' in ty else 'bm25'
            search, sname = (kind, None), t.get('name') or f'tool_search_tool_{kind}'
        elif ty.startswith(('bash_', 'text_editor_', 'memory_')):
            k = ty.split('_20')[0]
            f = dict(CLIENT[k], name=t.get('name') or k)
            if t.get('defer_loading'):
                f['defer_loading'] = True
            out.append({'type': 'function', 'function': f})
        else:
            raise BadRequest(f'tool type {ty!r} needs a hosted service the engine does not have')
    if search is not None:
        out.append(toolsearch.function(search[0]))
    return out, search, sname


def convert(b):
    """Messages body -> Gen."""
    if not isinstance(b.get('messages'), list) or not b['messages']:
        raise BadRequest('messages must be a non-empty list')
    for k, why in (('container', 'needs a code-execution container'), ('mcp_servers', 'remote MCP needs a hosted '
                                                                                          'connector')):
        if b.get(k):
            raise BadRequest(f'unsupported parameter {k}: {why}')
    tools, search, sname = tools_of(b.get('tools'))
    params, fns, _ = C.callables(tools)
    bp = []
    msgs = []
    sysb = b.get('system')
    if isinstance(sysb, list):
        if any(isinstance(x, dict) and x.get('cache_control') for x in sysb):
            bp.append(-1)
        sysb = ''.join(x.get('text', '') for x in sysb if isinstance(x, dict))
    if any(isinstance(t, dict) and t.get('cache_control') for t in b.get('tools') or []):
        bp.append(-1)
    if sysb:
        msgs.append({'role': 'system', 'content': sysb})
    for m in b['messages']:
        if not isinstance(m, dict) or m.get('role') not in ('user', 'assistant'):
            raise BadRequest('messages need role user or assistant')
        c = m.get('content')
        blocks = [{'type': 'text', 'text': c}] if isinstance(c, str) else c if isinstance(c, list) else None
        if blocks is None:
            raise BadRequest('content must be a string or a list of blocks')
        if m['role'] == 'user':
            rest = []
            for x in blocks:
                if isinstance(x, dict) and x.get('type') == 'tool_result':
                    rc = x.get('content')
                    rc = blocks_of(rc, fns) if isinstance(rc, list) else rc or ''
                    if x.get('is_error'):
                        rc = ('[error] ' + rc) if isinstance(rc, str) else [{'type': 'text', 'text': '[error] '}] + rc
                    msgs.append({'role': 'tool', 'tool_call_id': x.get('tool_use_id'), 'content': rc})
                elif isinstance(x, dict) and x.get('type', '').endswith('_tool_result'):
                    raise BadRequest(f"{x['type']} blocks belong to a server tool the engine does not have")
                else:
                    rest.append(x)
            if rest:
                msgs.append({'role': 'user', 'content': blocks_of(rest, fns)})
        else:
            cur = None
            for x in blocks:
                t = x.get('type') if isinstance(x, dict) else None
                stage = {'thinking': 0, 'redacted_thinking': 0, 'text': 1, 'tool_use': 2, 'server_tool_use': 2}.get(t)
                if t == 'tool_search_tool_result':
                    refs = (x.get('content') or {}).get('tool_references') or []
                    names = [r.get('tool_name') for r in refs]
                    for n in names:
                        if n not in fns:
                            raise BadRequest(f'Tool reference {n!r} not found in available tools')
                    msgs.append({'role': 'tool', 'tool_call_id': x.get('tool_use_id'), 'name': toolsearch.NAME,
                                 'content': toolsearch.loaded_text([(n, fns[n]) for n in names])})
                    cur = None
                    continue
                if stage is None:
                    raise BadRequest(f'unsupported assistant content block {t!r}')
                if cur is None or cur['_stage'] > stage or (stage == 1 and cur.get('content')):
                    cur = {'role': 'assistant', 'content': '', '_stage': stage}
                    msgs.append(cur)
                cur['_stage'] = stage
                if t == 'thinking':
                    text = C.dec_reasoning(x.get('signature'))
                    if text is not None:  # (a foreign signature: dropped)
                        cur['reasoning'] = cur.get('reasoning', '') + text
                elif t == 'redacted_thinking':
                    text = C.dec_reasoning(x.get('data'))
                    if text is not None:
                        cur['reasoning'] = cur.get('reasoning', '') + text
                elif t == 'text':
                    cur['content'] += x.get('text') or ''
                elif t == 'tool_use':
                    cur.setdefault('tool_calls', []).append({'id': x.get('id'), 'type': 'function', 'function': {
                        'name': x.get('name'), 'arguments': C.tool_args(x.get('input'))}})
                else:  # server_tool_use
                    if not is_ours_search(x.get('name')) or search is None:
                        raise BadRequest(f"server_tool_use {x.get('name')!r}: server tools other than tool search "
                                         f'are not supported')
                    cur.setdefault('tool_calls', []).append({'id': x.get('id'), 'type': 'function', 'function': {
                        'name': toolsearch.NAME, 'arguments': C.tool_args(x.get('input'))}})
        if any(isinstance(x, dict) and x.get('cache_control') for x in blocks) or m.get('cache_control'):
            bp.append(len(msgs) - 1)
    for i, m in enumerate(msgs):  # a text message followed by more of the same turn was commentary
        if m.pop('_stage', None) is not None and m.get('content') and not m.get('tool_calls') and \
                i + 1 < len(msgs) and msgs[i + 1]['role'] == 'assistant':
            m['recipient'] = 'commentary'
    g = C.Gen(msgs, tools)
    g.breakpoints, g.search = bp, search
    g.extra = dict(sname=sname, fns=fns)
    tc = b.get('tool_choice') or {'type': 'auto'}
    ty = tc.get('type') if isinstance(tc, dict) else None
    if ty not in ('auto', 'any', 'tool', 'none'):
        raise BadRequest('tool_choice type must be auto, any, tool or none')
    g.choice = {'auto': 'auto', 'any': 'required', 'none': 'none'}.get(ty) or tc.get('name')
    if ty == 'tool' and tc.get('name') not in params:
        raise BadRequest(f"tool_choice names {tc.get('name')!r}, which is not among the tools")
    g.parallel = not tc.get('disable_parallel_tool_use', False)
    mt = b.get('max_tokens')
    if not isinstance(mt, int) or isinstance(mt, bool) or mt < 1:
        raise BadRequest('max_tokens is required (a positive integer)')
    g.max_tokens = mt
    stop = b.get('stop_sequences') or []
    if not isinstance(stop, list) or not all(isinstance(x, str) for x in stop):
        raise BadRequest('stop_sequences must be a list of strings')
    g.stop = [x for x in stop if x]
    g.sp, g.stop_ids = C.sampling(b)
    g.priority = int(b.get('priority') or (b.get('extra_body') or {}).get('priority') or 0)
    g.spec = b.get('spec') is not False
    oc = b.get('output_config') or {}
    th = b.get('thinking') or {'type': 'adaptive'}
    effort = oc.get('effort')
    tt = th.get('type')
    if tt == 'enabled':
        n = th.get('budget_tokens')
        if not isinstance(n, int) or n < 1:
            raise BadRequest('thinking.budget_tokens must be a positive integer')
        g.think_budget = n
        effort = effort or budget_effort(n)
    elif tt == 'disabled':
        effort = effort or 'low'
    elif tt not in ('adaptive', 'between_tools', None):
        raise BadRequest(f'unknown thinking type {tt!r}')
    g.effort = C.effort_of(effort, b.get('chat_template_kwargs'))
    g.extra['omit'] = th.get('display') == 'omitted'
    fmt = oc.get('format')
    if fmt:
        if fmt.get('type') != 'json_schema':
            raise BadRequest('output_config.format type must be json_schema')
        g.response_format = {'type': 'json_schema', 'json_schema': {'schema': fmt.get('schema')}}
    kw = b.get('chat_template_kwargs') or {}
    g.current_date = kw.get('current_date')
    return g


async def body_of(request):
    try:
        b = await request.json()
    except ValueError:
        raise BadRequest('body is not JSON')
    if not isinstance(b, dict):
        raise BadRequest('body must be a JSON object')
    return b


async def count_tokens(request):
    try:
        b = await body_of(request)
        b.setdefault('max_tokens', 1)
        g = convert(b)
        n = await asyncio.get_running_loop().run_in_executor(None, C.count_tokens, g)
    except BadRequest as e:
        return err(400, str(e))
    except (TypeError, ValueError) as e:
        return err(400, f'bad request: {e}')
    return JSONResponse({'input_tokens': n})


# ------------------------------------------------------------------------------------------------ response

class Blocks:
    """Request events -> content blocks + stream events (index = block position)."""

    def __init__(self, g):
        self.blocks, self.g, self.cur, self.buf = [], g, None, ''

    def _start(self, block, stream_block=None):
        self.blocks.append(block)
        return [('content_block_start', {'type': 'content_block_start', 'index': len(self.blocks) - 1,
                                         'content_block': stream_block or block})]

    def _delta(self, d):
        return [('content_block_delta', {'type': 'content_block_delta', 'index': len(self.blocks) - 1, 'delta': d})]

    def _stop(self):
        return [('content_block_stop', {'type': 'content_block_stop', 'index': len(self.blocks) - 1})]

    def on(self, v):
        k = v[0]
        if k == 'open':
            self.cur, self.buf = v[1], ''
            if v[1] == 'reasoning':
                if self.g.extra['omit']:
                    return []
                return self._start({'type': 'thinking', 'thinking': '', 'signature': ''})
            return self._start({'type': 'text', 'text': ''})
        if k == 'text':
            if self.cur is None:
                return []
            self.buf += v[2]
            if self.cur == 'reasoning':
                if self.g.extra['omit']:
                    return []
                self.blocks[-1]['thinking'] += v[2]
                return self._delta({'type': 'thinking_delta', 'thinking': v[2]}) if v[2] else []
            self.blocks[-1]['text'] += v[2]
            return self._delta({'type': 'text_delta', 'text': v[2]}) if v[2] else []
        if k == 'close':
            kind, self.cur = self.cur, None
            if kind == 'reasoning':
                sig = C.enc_reasoning(self.buf)
                if self.g.extra['omit']:
                    blk = {'type': 'redacted_thinking', 'data': sig}
                    return self._start(blk) + self._stop()
                self.blocks[-1]['signature'] = sig
                return self._delta({'type': 'signature_delta', 'signature': sig}) + self._stop()
            return self._stop()
        if k == 'call_start':
            self.cur = None
            blk = {'type': 'tool_use', 'id': 'toolu_' + uuid.uuid4().hex[:24], 'name': v[1], 'input': {}, '_json': ''}
            return self._start(blk, {'type': 'tool_use', 'id': blk['id'], 'name': v[1], 'input': {}})
        if k == 'call_args':
            blk = self.blocks[-1] if self.blocks else None
            if blk is None or blk.get('_json') is None:
                return []
            blk['_json'] += v[1]
            return self._delta({'type': 'input_json_delta', 'partial_json': v[1]})
        if k == 'call_end':
            call = v[1]
            blk = self.blocks[-1] if self.blocks and self.blocks[-1].get('_json') is not None else None
            ev = []
            if blk is None:
                blk = {'type': 'tool_use', 'id': 'toolu_' + uuid.uuid4().hex[:24], 'name': call['name'], 'input': {},
                       '_json': ''}
                ev += self._start(blk, {'type': 'tool_use', 'id': blk['id'], 'name': call['name'], 'input': {}})
            rest = call['arguments'][len(blk['_json']):] if call['arguments'].startswith(blk['_json']) else ''
            if rest:
                ev += self._delta({'type': 'input_json_delta', 'partial_json': rest})
            blk.pop('_json')
            blk['input'] = call['args']
            return ev + self._stop()
        if k == 'search':
            call, res = v[1], v[2]
            sid = 'srvtoolu_' + uuid.uuid4().hex[:24]
            use = {'type': 'server_tool_use', 'id': sid, 'name': self.g.extra['sname'], 'input': call['args']}
            ev = self._start(use, dict(use, input={})) + \
                self._delta({'type': 'input_json_delta', 'partial_json': call['arguments']}) + self._stop()
            out = {'type': 'tool_search_tool_result', 'tool_use_id': sid, 'content': {
                'type': 'tool_search_tool_search_result',
                'tool_references': [{'type': 'tool_reference', 'tool_name': n} for n in res['names']]}}
            return ev + self._start(out) + self._stop()
        return []


def stop_reason(st):
    if st.get('finish_reason') == 'length':
        return 'max_tokens', None
    if st.get('stop_sequence') is not None:
        return 'stop_sequence', st['stop_sequence']
    if st.get('tool_calls'):
        return 'tool_use', None
    return 'end_turn', None


async def messages(request):
    try:
        b = await body_of(request)
        g = convert(b)
        run = await C.submit(g)
    except BadRequest as e:
        return err(400, str(e))
    mid = 'msg_' + uuid.uuid4().hex[:24]
    out = Blocks(g)
    st = run.stats[0]

    def usage():
        u = run.usage()
        return {'input_tokens': u['prompt'] - u['cached'], 'output_tokens': u['completion'],
                'cache_read_input_tokens': u['cached'], 'cache_creation_input_tokens': 0}

    def message(final):
        sr, ss = stop_reason(st) if final else (None, None)
        return {'id': mid, 'type': 'message', 'role': 'assistant', 'model': b.get('model') or C.S.served,
                'content': [{k: v for k, v in x.items() if not k.startswith('_')} for x in out.blocks] if final else [],
                'stop_reason': sr, 'stop_sequence': ss, 'usage': usage()}

    if not b.get('stream'):
        w = asyncio.create_task(C.watch(request, run.cancel))
        try:
            async for _, kind, v in run.events():
                if kind == 'event':
                    out.on(v)
                elif kind != 'done':
                    return err(CODE.get(kind, 500), v)
        finally:
            w.cancel()
        return JSONResponse(message(True))

    def sse(name, data):
        return f'event: {name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n'

    async def stream():
        yield sse('message_start', {'type': 'message_start', 'message': message(False)})
        yield sse('ping', {'type': 'ping'})
        async for _, kind, v in run.events():
            if kind == 'event':
                for name, data in out.on(v):
                    yield sse(name, data)
            elif kind == 'done':
                sr, ss = stop_reason(st)
                yield sse('message_delta', {'type': 'message_delta', 'delta': {'stop_reason': sr, 'stop_sequence': ss},
                                            'usage': usage()})
                yield sse('message_stop', {'type': 'message_stop'})
            else:
                code = CODE.get(kind, 500)
                yield sse('error', {'type': 'error', 'error': {'type': ERRT.get(code, 'api_error'), 'message': v}})
                return
    return StreamingResponse(stream(), media_type='text/event-stream')
