"""Muse Glimmer 1.5's chat template (the checkpoint's chat_template.jinja), restated in Python.

render() returns the exact string HF's jinja2 environment renders from the official template (tests/test_level0_chat.py
checks it byte for byte on the corpus), with `strftime_now` undefined: the engine adds no date (ARCHITECTURE §14.3), so
"Current date" appears only when the caller passes `current_date`. Where the template raises, render() raises
ValueError. Inputs are plain JSON-like values (OpenAI-style messages/tools; API adapters convert to this shape).

Jinja semantics kept on purpose: `x is defined` = key present (even when None); `a and b` / `a or b` truthiness;
`~` and the `string` filter are str(); `tojson` is HF's json.dumps(ensure_ascii=False); `trim` is str.strip().
"""
import json
from collections.abc import Mapping

BOS = '<|begin_of_text|>'
EFFORT = {'low': 8, 'medium': 32, 'high': 256, 'xhigh': 512}
DEFAULT_EFFORT = 'xhigh'
CUTOFF = '2026-02-28'
IDENTITY = 'You are an open source large language model trained by Meta Superintelligence Labs'
_UNSET = object()

TOOL_INTRO = (
    "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
    'You can invoke a function by writing a "<atem:function_calls>" block like the following:\n'
    '<atem:function_calls>\n<atem:invoke name="$FUNCTION_NAME">\n<atem:parameter name="$PARAMETER_NAME">'
    '$PARAMETER_VALUE</atem:parameter>\n...\n</atem:invoke>\n</atem:function_calls>\n\n'
    'String and scalar parameters should be specified as is, while lists and objects should use JSON format. Note that '
    'spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular '
    'expressions.\n'
    'Here are the functions available in JSONSchema format:\n')
TOOL_OUTRO = (
    '\n\n'
    'Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its own '
    'message (one tool call per message) in consecutive messages, as shown below:\n'
    '(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than '
    '`example_tool_name_1.example_function_name_1`)\n\n'
    'to=example_tool_name_1.example_function_name_1\n\n'
    '<atem:function_calls>\n<atem:invoke name="example_tool_name_1.example_function_name_1">\n'
    '<atem:parameter name="example_parameter_1">value_1</atem:parameter>\n'
    '</atem:invoke>\n</atem:function_calls>\n\n'
    'to=example_tool_name_2.example_function_name_2\n\n'
    '<atem:function_calls>\n<atem:invoke name="example_tool_name_2.example_function_name_2">\n'
    '<atem:parameter name="example_parameter_2">This is the value for the second parameter\nthat can span\n'
    '"multiple" lines\n</atem:parameter>\n'
    '<atem:parameter name="example_parameter_3">value_3</atem:parameter>\n'
    '</atem:invoke>\n</atem:function_calls>\n\n'
    'Tool Use Constraints:\n'
    'You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across '
    'separate messages in the same assistant turn, one per message.')
EMPTY_PARAMS = '{"type": "object", "properties": {}, "additionalProperties": false}'
DEFERRED_FN = '[deferred: use tool_search to load full schema]'
DEFERRED_NS = '[deferred: use tool_search to discover functions]'
DEFERRED_NS_NAME_ONLY = '[deferred: use tool_search to load descriptions and schemas]'


def tojson(x):
    return json.dumps(x, ensure_ascii=False)


def esc(v):
    """Caller text can't form special tokens (every one is `<|...|>`) or bare media placeholders."""
    return str(v).replace('<|', '< |').replace('<image>', '< image>').replace('<video>', '< video>')


def esc_header(v):
    return esc(v).replace('\r', ' ').replace('\n', ' ')


def esc_attr(v):
    return (esc_header(v).replace('&', '&amp;').replace('"', '&quot;').replace("'", '&#39;')
            .replace('<', '&lt;').replace('>', '&gt;'))


def _fn(tool):
    return tool['function'] if 'function' in tool else tool


def _truthy_key(d, k):
    """jinja `d.k is defined and d.k` (the value itself, or False)."""
    return d[k] if k in d else False


def render_content(content):
    if isinstance(content, str):
        return esc(content)
    if content is None:
        return ''
    out = []
    for part in content:
        t = part.get('type', '')
        if t in ('image', 'input_image', 'image_url'):
            out.append('<|patch|>')
        elif t in ('video', 'input_video', 'video_url'):
            out.append('<|video|>')
        elif t in ('text', 'input_text', 'output_text'):
            out.append(esc(part.get('text', '')))
    return ''.join(out)


def render_atem(tc):
    args = tc['function']['arguments']
    if not isinstance(args, Mapping):
        raise ValueError('tool_call.function.arguments must be a dict (mapping)')
    out = ['<atem:function_calls>\n<atem:invoke name="', esc_attr(tc['function']['name']), '">\n']
    for k, v in args.items():
        out += ['<atem:parameter name="', esc_attr(k), '">']
        if isinstance(v, bool):
            out.append('true' if v else 'false')
        elif v is None:
            out.append('null')
        elif isinstance(v, Mapping) or (not isinstance(v, str) and _iterable(v)):
            out.append(esc(tojson(v)))
        else:
            out.append(esc(v))
        out.append('</atem:parameter>\n')
    out.append('</atem:invoke>\n</atem:function_calls>')
    return ''.join(out)


def _iterable(v):
    try:
        iter(v)
        return True
    except TypeError:
        return False


def fn_line(name, fn, deferred, mode):
    desc = fn['description'] if fn.get('description') else ''
    p = fn['parameters'] if fn.get('parameters') else {}
    if deferred:
        desc = ('' if mode == 'tool_name_only' else f'{desc} ') + DEFERRED_FN
        return '\n{"name": ' + esc(tojson(name)) + ', "description": ' + esc(tojson(desc)) + ', "defer_loading": true}'
    if isinstance(p, Mapping) and len(p) == 0:
        p = EMPTY_PARAMS
    elif isinstance(p, Mapping) and 'additionalProperties' not in p:
        p = tojson(p)[:-1] + ', "additionalProperties": false}'
    else:
        p = tojson(p)
    return '\n{"name": ' + esc(tojson(name)) + ', "description": ' + esc(tojson(desc)) + ', "parameters": ' + esc(p) + '}'


def render_tool_defs(tools, mode):
    meta, fns, loose = [], [], False
    for tool in tools:
        if tool.get('type') == 'namespace':
            ns_deferred = bool(_truthy_key(tool, 'defer_loading'))
            ns_desc = tool['description'] if tool.get('description') else ''
            members = tool['tools'] if tool.get('tools') else []
            any_t = any_f = False
            for m in members:
                d = _fn(m).get('defer_loading', _UNSET)
                any_t = any_t or d is not False
                any_f = any_f or d is False
            if ns_deferred:
                ns_desc = DEFERRED_NS_NAME_ONLY if mode == 'tool_name_only' else \
                    (f'{ns_desc} ' if ns_desc else '') + DEFERRED_NS
            meta.append('\n{"name": ' + esc(tojson(tool['name'])) + ', "description": ' + esc(tojson(ns_desc)) +
                        (', "has_deferred_functions": true}' if ns_deferred else '}'))
            for m in members:
                mfn = _fn(m)
                eager = any_t and any_f and 'defer_loading' in mfn and mfn['defer_loading'] is False
                if not ns_deferred or eager or mode == 'tool_name_only':
                    deferred = (not eager) if ns_deferred else _truthy_key(mfn, 'defer_loading')
                    fns.append(fn_line(f"{tool['name']}.{mfn['name']}", mfn, deferred, mode))
        else:
            fn = _fn(tool)
            if not loose:
                meta.append('\n{"name": "", "description": ""}')
            loose = True
            fns.append(fn_line(fn['name'], fn, _truthy_key(fn, 'defer_loading'), mode))
    return (TOOL_INTRO + '// Tool metadata' + ''.join(meta) + '\n// Function schemas' + ''.join(fns) +
            TOOL_OUTRO).strip()


def render_valid_recipients(tools):
    recipients = ['"self"', '"commentary"']
    out = ['Use the appropriate recipient for each message:\n\n',
           '- "self": private reasoning and tool planning.\n',
           '- "commentary": user-visible intermediate updates while the assistant will continue working, including '
           'messages sent to the user before or between tool calls.\n']
    if tools:
        first, names = None, []
        for tool in tools:
            if tool.get('type') == 'namespace':
                names.append(f"{tool['name']}.*")
            elif first is None:
                first = _fn(tool)['name']
                names.append(f'[func_name] (e.g., {first})')
        recipients += ['"' + esc_header(n) + '"' for n in sorted(set(names))]  # code-point order, as the template
        out.append('- "tool" or "[tool name]": the name of the tool to call.\n')
    recipients.append('"user"')
    out.append('- "user": messages that end the assistant turn, such as a completed response or clarification question '
               "that waits for the user's reply; do not use for pre-tool updates or partial responses.\n")
    out.append('\n# Valid recipients: ' + ', '.join(recipients) + '.')
    return ''.join(out).strip()


def _json_schema(response_format):
    if not isinstance(response_format, Mapping) or response_format.get('type') != 'json_schema':
        return None
    js = response_format.get('json_schema')
    if not isinstance(js, Mapping) or not isinstance(js.get('schema'), Mapping):
        return None
    return js['schema']


def system_text(messages, tools, effort, cutoff_date, current_date, response_format, mode):
    """The template's system message body, and how many leading messages it consumed (0 or 1)."""
    instructions, used = None, 0
    if messages and messages[0]['role'] in ('system', 'developer'):
        instructions = (render_content(messages[0].get('content'))
                        .replace('Reasoning effort', 'Reasoning strength').replace('Reasoning Effort', 'Reasoning Strength')
                        .replace('reasoning effort', 'reasoning strength').replace('REASONING EFFORT', 'REASONING STRENGTH'))
        used = 1
    parts = [IDENTITY, f'Knowledge cutoff: {cutoff_date}.']
    if current_date:
        parts.append(f'Current date: {current_date}.')
    if instructions:
        parts.append(instructions)
    if tools:
        parts.append(render_tool_defs(tools, mode))
    schema = _json_schema(response_format)
    if schema is not None:
        parts.append("In your final response to the user's latest message the output must adhere to the following json "
                     'schema: ' + esc(tojson(schema)))
    if 'reasoning strength:' not in (instructions or '').lower():
        parts.append(f'Reasoning strength: {EFFORT[effort]}.')
    parts.append(render_valid_recipients(tools))
    return '\n\n'.join(parts), used


def _tool_name(message, messages):
    name = message.get('name')
    if name:
        return name
    tcid = message.get('tool_call_id')
    name = tcid if tcid else ''
    for m in messages:
        for tc in m.get('tool_calls') or ():
            if tcid is not None and 'id' in tc and tc['id'] == tcid:
                name = tc['function']['name']
    if not name:
        raise ValueError('tool message has no name and no matching tool_call_id')
    return name


def render_message(message, nxt_role, messages):
    """One non-leading message. nxt_role: the next message's role (None for the last)."""
    role = message['role']
    end_token = '<|eom|>' if nxt_role == role else '<|eot|>'
    if role in ('system', 'developer'):
        return '<|start|>' + role + '<|message|>' + render_content(message.get('content')) + '<|eot|>'
    if role == 'user':
        stamp = ''
        if message.get('render_timestamp') and message.get('timestamp'):
            ts = message['timestamp']
            if isinstance(ts, str):
                stamp = '[' + esc_header(ts) + '] '
            elif hasattr(ts, 'strftime'):
                stamp = '[' + ts.strftime('%a %Y-%m-%d %H:%M %Z').strip() + '] '
        return '<|start|>user<|message|>' + stamp + render_content(message.get('content')) + '<|eot|>'
    if role == 'tool':
        name = _tool_name(message, messages)
        return ('<|start|>tool ' + esc_header(name) + '<|message|><tool_output name="' + esc_attr(name) + '">\n' +
                render_content(message.get('content')) + '\n</tool_output><|eot|>')
    if role != 'assistant':
        return ''
    out = []
    reasoning = message.get('reasoning_content') or message.get('reasoning')
    if reasoning:
        out.append('<|start|>assistant to=self<|message|>' + esc(reasoning) + '<|eom|>')
    body = render_content(message.get('content'))
    calls = message.get('tool_calls')
    if calls:
        if body:
            out.append('<|start|>assistant to=commentary<|message|>' + body + '<|eom|>')
        for i, tc in enumerate(calls):
            out.append('<|start|>assistant to=' + esc_header(tc['function']['name']) + '<|message|>' + render_atem(tc) +
                       (end_token if i == len(calls) - 1 else '<|eom|>'))
    elif body or not reasoning:
        recipient = message.get('recipient') or 'user'
        if recipient == 'user':
            end_turn = True
        elif recipient in ('self', 'commentary'):
            end_turn = False
        elif message.get('end_turn') is not None:
            end_turn = message.get('end_turn')
        else:
            end_turn = False
        out.append('<|start|>assistant to=' + esc_header(recipient) + '<|message|>' + body +
                   ('<|eot|>' if end_turn else '<|eom|>'))
    return ''.join(out)


def render(messages, tools=None, *, add_generation_prompt=False, reasoning_effort=None, cutoff_date=CUTOFF,
           current_date=None, response_format=None, deferred_render_mode='tool_name_and_description', bos_token=BOS):
    """messages + tools -> the prompt string (special tokens as text; tokenize with chat.tok.Tok.encode)."""
    effort = reasoning_effort or DEFAULT_EFFORT
    if not (isinstance(effort, str) and effort in EFFORT):
        raise ValueError(f'Unsupported reasoning_effort: {effort}. Expected one of: low, medium, high, xhigh.')
    sys_body, used = system_text(messages, tools, effort, cutoff_date, current_date, response_format,
                                 deferred_render_mode)
    out = [bos_token, '<|start|>system<|message|>', sys_body, '<|eot|>']
    rest = messages[used:]
    for i, m in enumerate(rest):
        out.append(render_message(m, rest[i + 1]['role'] if i + 1 < len(rest) else None, messages))
    if add_generation_prompt:
        out.append('<|start|>assistant')
    return ''.join(out)
