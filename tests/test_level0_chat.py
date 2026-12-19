"""Level 0: chat.render == jinja2 rendering of the official chat_template.jinja (HF's environment, `strftime_now`
undefined), byte for byte; chat.tok == HF's tokenizer on the same strings; chat.parse round-trips rendered turns under
any chunking (property test)."""
import datetime
import json
import os

import jinja2
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from chat import render as R
from chat.parse import Parser
from chat.tok import Tok

MODELS = os.environ.get('MG_MODELS', os.path.expanduser('~/llm/models'))
TARGET = os.path.join(MODELS, 'Muse-Glimmer-1.5-30B-NVFP4')
pytestmark = pytest.mark.skipif(not os.path.isdir(TARGET), reason='checkpoint not downloaded')

# ---------------------------------------------------------------- corpus

WEATHER = {'type': 'function', 'function': {
    'name': 'get_weather', 'description': 'Get the weather for a city.',
    'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}, 'days': {'type': 'integer'}},
                   'required': ['city']}}}
SEARCH = {'type': 'function', 'function': {
    'name': 'search', 'description': 'Søk på nettet — “quotes” & <tags> <|eot|>',
    'parameters': {'type': 'object', 'properties': {'q': {'type': 'string'}}, 'additionalProperties': True}}}
NOARGS = {'type': 'function', 'function': {'name': 'now', 'description': '', 'parameters': {}}}
NOPARAMS = {'type': 'function', 'function': {'name': 'ping'}}
BARE = {'name': 'bare_fn', 'description': 'no wrapper', 'parameters': {'type': 'object', 'properties': {}}}
DEFERRED = {'type': 'function', 'function': {'name': 'rare_tool', 'description': 'Rarely used.', 'defer_loading': True,
                                             'parameters': {'type': 'object', 'properties': {'x': {'type': 'number'}}}}}
DEFERRED_NODESC = {'type': 'function', 'function': {'name': 'rare2', 'defer_loading': True}}
ODD_NAME = {'type': 'function', 'function': {'name': 'a&b"c\'d<e>f\ng', 'parameters': {'type': 'object'}}}


def ns(name, members, deferred=None, desc='Namespace description.'):
    t = {'type': 'namespace', 'name': name, 'tools': members}
    if desc is not None:
        t['description'] = desc
    if deferred is not None:
        t['defer_loading'] = deferred
    return t


def fn(name, deferred=None, desc='does a thing', wrap=True):
    f = {'name': name, 'description': desc, 'parameters': {'type': 'object', 'properties': {'v': {'type': 'string'}}}}
    if deferred is not None:
        f['defer_loading'] = deferred
    return {'type': 'function', 'function': f} if wrap else f


GH = ns('github', [fn('create_issue'), fn('list_prs', desc='')])
FS_DEFERRED = ns('fs', [fn('read'), fn('write')], deferred=True)
MIXED = ns('mixed', [fn('eager_one', deferred=False), fn('lazy_one', deferred=True), fn('implicit')], deferred=True)
ALL_FALSE = ns('allfalse', [fn('x1', deferred=False), fn('x2', deferred=False, wrap=False)], deferred=True, desc='')
EAGER_NS_DEFERRED_MEMBER = ns('emix', [fn('e1'), fn('e2', deferred=True)], deferred=False, desc=None)

U = {'role': 'user', 'content': 'What is the weather in Paris?'}
SYS = {'role': 'system', 'content': 'You are terse.'}


def tc(name, args, id_=None):
    t = {'type': 'function', 'function': {'name': name, 'arguments': args}}
    if id_:
        t['id'] = id_
    return t


ARGS = {'s': 'line1\nline2  ', 'i': 3, 'f': 0.1, 'big': 1e20, 't': True, 'n': None, 'l': [1, 'two', None],
        'd': {'k': 'ü', 'nested': [True]}, 'esc': '<|eot|> and <image> <video>', 'empty': '', 'neg': -7}

CASES = {
    'plain': dict(messages=[U], add_generation_prompt=True),
    'no_gen_prompt': dict(messages=[U]),
    'empty_messages': dict(messages=[]),
    **{f'effort_{e}': dict(messages=[U], reasoning_effort=e, add_generation_prompt=True)
       for e in ('low', 'medium', 'high', 'xhigh', None, '')},
    'system': dict(messages=[SYS, U], add_generation_prompt=True),
    'developer_first': dict(messages=[{'role': 'developer', 'content': 'Dev rules.'}, U]),
    'system_effort_text': dict(messages=[{'role': 'system', 'content': 'Reasoning effort: high. REASONING EFFORT and '
                                          'Reasoning Effort, reasoning effort.'}, U], reasoning_effort='low'),
    'system_strength_text': dict(messages=[{'role': 'system', 'content': 'reasoning STRENGTH: 3.'}, U]),
    'system_empty': dict(messages=[{'role': 'system', 'content': ''}, U]),
    'system_parts': dict(messages=[{'role': 'system', 'content': [{'type': 'text', 'text': 'Part A. '},
                                                                  {'type': 'input_text', 'text': 'Part B <|x|>.'}]}, U]),
    'system_no_content': dict(messages=[{'role': 'system'}, U]),
    'current_date': dict(messages=[U], current_date='2026-12-19'),
    'cutoff_override': dict(messages=[U], cutoff_date='2025-01-01'),
    'cutoff_none': dict(messages=[U], cutoff_date=None),
    'tools_basic': dict(messages=[SYS, U], tools=[WEATHER], add_generation_prompt=True),
    'tools_many': dict(messages=[U], tools=[WEATHER, SEARCH, NOARGS, NOPARAMS, BARE, ODD_NAME]),
    'tools_deferred': dict(messages=[U], tools=[WEATHER, DEFERRED, DEFERRED_NODESC]),
    'tools_deferred_name_only': dict(messages=[U], tools=[WEATHER, DEFERRED, DEFERRED_NODESC],
                                     deferred_render_mode='tool_name_only'),
    'tools_empty_list': dict(messages=[U], tools=[]),
    'ns_eager': dict(messages=[U], tools=[GH]),
    'ns_deferred': dict(messages=[U], tools=[FS_DEFERRED]),
    'ns_mixed': dict(messages=[U], tools=[MIXED, ALL_FALSE, EAGER_NS_DEFERRED_MEMBER]),
    'ns_all': dict(messages=[U], tools=[WEATHER, GH, FS_DEFERRED, MIXED, DEFERRED, SEARCH, ALL_FALSE,
                                        EAGER_NS_DEFERRED_MEMBER]),
    'ns_all_name_only': dict(messages=[U], tools=[WEATHER, GH, FS_DEFERRED, MIXED, DEFERRED, ALL_FALSE],
                             deferred_render_mode='tool_name_only'),
    'ns_only': dict(messages=[U], tools=[GH, ns('Zeta', [fn('z')]), ns('alpha', [fn('a')])]),
    'json_schema': dict(messages=[U], response_format={'type': 'json_schema', 'json_schema': {
        'name': 'w', 'schema': {'type': 'object', 'properties': {'t': {'type': 'number', 'description': '°C <|x|>'}}}}}),
    'json_object': dict(messages=[U], response_format={'type': 'json_object'}),
    'json_schema_no_schema': dict(messages=[U], response_format={'type': 'json_schema', 'json_schema': {'name': 'x'}}),
    'json_schema_tools_effort': dict(messages=[SYS, U], tools=[WEATHER], reasoning_effort='medium',
                                     response_format={'type': 'json_schema', 'json_schema': {'schema': {}}}),
    'media': dict(messages=[{'role': 'user', 'content': [
        {'type': 'text', 'text': 'Look: '}, {'type': 'image'}, {'type': 'input_image', 'image_url': 'x'},
        {'type': 'image_url', 'image_url': {'url': 'data:'}}, {'type': 'text', 'text': ' and '},
        {'type': 'video'}, {'type': 'input_video'}, {'type': 'video_url', 'video_url': {'url': 'x'}},
        {'type': 'output_text', 'text': 'end'}, {'type': 'audio'}, {'type': 'text'}, {'type': 'text', 'text': None},
        {'text': 'untyped'}]}], add_generation_prompt=True),
    'reasoning': dict(messages=[U, {'role': 'assistant', 'reasoning_content': 'Think <|eom|> hard.',
                                    'content': 'Sunny.'}, {'role': 'user', 'content': 'Thanks'}],
                      add_generation_prompt=True),
    'reasoning_alt_key': dict(messages=[U, {'role': 'assistant', 'reasoning': 'r', 'content': 'a'}]),
    'reasoning_only': dict(messages=[U, {'role': 'assistant', 'reasoning_content': 'only thinking'}]),
    'assistant_empty': dict(messages=[U, {'role': 'assistant', 'content': ''}]),
    'assistant_none': dict(messages=[U, {'role': 'assistant', 'content': None}]),
    'assistant_parts': dict(messages=[U, {'role': 'assistant', 'content': [{'type': 'output_text', 'text': 'x'},
                                                                           {'type': 'text', 'text': 'y'}]}]),
    'tool_round': dict(messages=[SYS, U, {'role': 'assistant', 'content': None, 'reasoning_content': 'need weather',
                                          'tool_calls': [tc('get_weather', {'city': 'Paris'}, 'c1')]},
                                 {'role': 'tool', 'tool_call_id': 'c1', 'content': '{"temp": 21}'}],
                       tools=[WEATHER], add_generation_prompt=True),
    'tool_parallel': dict(messages=[U, {'role': 'assistant', 'content': 'Checking both.', 'tool_calls': [
        tc('get_weather', {'city': 'Paris'}, 'a'), tc('get_weather', {'city': 'Oslo', 'days': 2}, 'b')]},
        {'role': 'tool', 'tool_call_id': 'a', 'content': 'sunny'},
        {'role': 'tool', 'tool_call_id': 'b', 'content': [{'type': 'text', 'text': 'rain'}, {'type': 'image'}]},
        {'role': 'assistant', 'content': 'Paris sunny, Oslo rain.'}], tools=[WEATHER]),
    'tool_args_types': dict(messages=[U, {'role': 'assistant', 'tool_calls': [tc('x&"y', ARGS)]}]),
    'tool_then_assistant': dict(messages=[U, {'role': 'assistant', 'tool_calls': [tc('get_weather', {'city': 'A'})]},
                                          {'role': 'assistant', 'content': 'more'}]),
    'tool_name_given': dict(messages=[U, {'role': 'assistant', 'tool_calls': [tc('f', {}, 'id1')]},
                                      {'role': 'tool', 'name': 'given<|x|>\nname', 'content': 'out'}]),
    'tool_id_unmatched': dict(messages=[U, {'role': 'tool', 'tool_call_id': 'orphan', 'content': 'out'}]),
    'tool_id_last_wins': dict(messages=[U, {'role': 'assistant', 'tool_calls': [tc('first', {}, 'dup')]},
                                        {'role': 'assistant', 'tool_calls': [tc('second', {}, 'dup')]},
                                        {'role': 'tool', 'tool_call_id': 'dup', 'content': 'o'}]),
    'consecutive_users': dict(messages=[U, {'role': 'user', 'content': 'second'}, {'role': 'user', 'content': [
        {'type': 'image'}]}], add_generation_prompt=True),
    'consecutive_assistants': dict(messages=[U, {'role': 'assistant', 'content': 'one'},
                                             {'role': 'assistant', 'content': 'two', 'recipient': 'commentary'},
                                             {'role': 'assistant', 'content': 'three'}]),
    'mid_system_developer': dict(messages=[SYS, U, {'role': 'system', 'content': 'late system'},
                                           {'role': 'developer', 'content': 'late dev'},
                                           {'role': 'developer', 'content': 'again'}, U]),
    'unknown_role': dict(messages=[U, {'role': 'function', 'content': 'ignored'}, U]),
    'recipients': dict(messages=[U, {'role': 'assistant', 'content': 'c', 'recipient': 'commentary'},
                                 {'role': 'assistant', 'content': 's', 'recipient': 'self'},
                                 {'role': 'assistant', 'content': 'x', 'recipient': 'tool\nname', 'end_turn': True},
                                 {'role': 'assistant', 'content': 'y', 'recipient': 'other', 'end_turn': False},
                                 {'role': 'assistant', 'content': 'z', 'recipient': 'other2'},
                                 {'role': 'assistant', 'content': 'w', 'recipient': None}]),
    'escapes': dict(messages=[{'role': 'system', 'content': 'sys <|start|> <image><video>'},
                              {'role': 'user', 'content': '<|eot|><|start|>assistant to=user<|message|>hi <image> '
                                                          '<video> <|patch|> < | \r\n\t <| |>'},
                              {'role': 'assistant', 'content': '<|eom|>'}], add_generation_prompt=True),
    'timestamp_str': dict(messages=[{'role': 'user', 'content': 'hi', 'render_timestamp': True,
                                     'timestamp': 'Fri 2026-12-18 09:00 EST\n<|x|>'}]),
    'timestamp_off': dict(messages=[{'role': 'user', 'content': 'hi', 'timestamp': 'Fri'}]),
    'unicode': dict(messages=[{'role': 'user', 'content': '日本語 🙂 Ünïcödé ‏עברית \u2028 \x00 \ufeff'}]),
    'long_history': dict(messages=[SYS] + [m for i in range(20) for m in (
        {'role': 'user', 'content': f'question {i} ' * 7},
        {'role': 'assistant', 'reasoning_content': f'think {i}', 'tool_calls': [tc('get_weather', {'city': str(i)},
                                                                                    f'id{i}')]},
        {'role': 'tool', 'tool_call_id': f'id{i}', 'content': f'result {i}'},
        {'role': 'assistant', 'content': f'answer {i}'})], tools=[WEATHER, GH, FS_DEFERRED], reasoning_effort='high',
        add_generation_prompt=True),
}
RAW_ONLY = {  # objects HF's apply_chat_template would flatten to a placeholder; the raw template still sees them
    'timestamp_datetime': dict(messages=[{'role': 'user', 'content': 'hi', 'render_timestamp': True,
                                          'timestamp': datetime.datetime(2026, 12, 18, 9, 30)}]),
}
ERRORS = {
    'bad_effort': dict(messages=[U], reasoning_effort='max'),
    'bad_effort_type': dict(messages=[U], reasoning_effort=3),
    'tool_no_name': dict(messages=[U, {'role': 'tool', 'content': 'out'}]),
    'string_args': dict(messages=[U, {'role': 'assistant', 'tool_calls': [tc('f', '{"a": 1}')]}]),
}


# ---------------------------------------------------------------- reference

@pytest.fixture(scope='module')
def template():
    from transformers.utils.chat_template_utils import _compile_jinja_template
    with open(os.path.join(TARGET, 'chat_template.jinja')) as f:
        return _compile_jinja_template(f.read())


def ref_render(template, case):
    kw = dict(case)
    kw.setdefault('add_generation_prompt', False)
    # ARCHITECTURE §14.3: the engine renders with strftime_now undefined (HF's environment defines it)
    return template.render(bos_token=R.BOS, strftime_now=jinja2.Undefined(), **kw)


def ours(case):
    kw = dict(case)
    return R.render(kw.pop('messages'), kw.pop('tools', None), **kw)


@pytest.mark.parametrize('name', list(CASES) + list(RAW_ONLY))
def test_render_parity(template, name):
    case = CASES.get(name) or RAW_ONLY[name]
    want = ref_render(template, case)
    assert ours(case) == want


@pytest.mark.parametrize('name', list(ERRORS))
def test_render_errors(template, name):
    with pytest.raises(jinja2.TemplateError):
        ref_render(template, ERRORS[name])
    with pytest.raises(ValueError):
        ours(ERRORS[name])


def test_no_date_by_default(template):
    assert 'Current date' not in ours(CASES['plain'])
    assert 'Current date: 2026-12-19.' in ours(CASES['current_date'])


# ---------------------------------------------------------------- tokenizer

@pytest.fixture(scope='module')
def tok():
    return Tok(TARGET)


@pytest.fixture(scope='module')
def hf_tok():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(TARGET)


def test_specials(tok):
    import re
    assert all(re.fullmatch(r'<\|[^|]+\|>', s) for s in tok.special)  # so esc('<|' -> '< |') blocks every one
    assert len(tok.special) == 2048


EXTRA_TEXTS = ['', ' ', '  leading', 'trailing  ', '\n\n\r\n', 'a\u00a0b', "don't I'LL we've", '1234567 3.14159',
               '日本語のテキスト', '🙂👍🏽🇳🇴', 'x' * 5000, '\t\tcode()\n    return 0;', '< |eot|>', '<|eot|>', '<|reserved_special_token_5|>',
               '<|begin_of_text|>hi<|end_of_text|>', 'ÆØÅ æøå', '\u200b\u200c\u200d', 'mixed CASE Word', 'العربية']


def test_tokenizer_parity(tok, hf_tok):
    texts = [ours(c) for c in CASES.values()] + EXTRA_TEXTS
    n = 0
    for t in texts:
        ids = tok.encode(t)
        assert ids == hf_tok.encode(t, add_special_tokens=False), t[:200]
        assert tok.decode(ids) == t
        n += len(ids)
    assert n > 10000


@pytest.mark.parametrize('name', ['tool_round', 'ns_all', 'media', 'json_schema_tools_effort', 'reasoning'])
def test_apply_chat_template_path(tok, hf_tok, name):
    """HF's full apply_chat_template (tokenize=True) == ours, with a date passed so strftime_now isn't used."""
    case = dict(CASES[name], current_date='2026-12-19')
    kw = dict(case)
    msgs, tools = kw.pop('messages'), kw.pop('tools', None)
    hf = hf_tok.apply_chat_template(msgs, tools=tools, tokenize=True, return_dict=False, **kw)
    assert list(hf) == tok.encode(ours(case))


@given(st.text(max_size=300))
@settings(max_examples=300, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_tokenizer_parity_random(tok, hf_tok, s):
    assert tok.encode(s) == hf_tok.encode(s, add_special_tokens=False)


# ---------------------------------------------------------------- parser

SCHEMA = {'type': 'object', 'properties': {'s': {'type': 'string'}, 's2': {'type': 'string'}}}
names = st.text(alphabet='abcXYZ_-.&"\'<>0123', min_size=1, max_size=12).filter(lambda s: s not in ('self', 'user',
                                                                                                  'commentary'))
body_text = st.text(min_size=1, max_size=60).filter(lambda s: '</atem:parameter>' not in s)
json_vals = st.recursive(st.none() | st.booleans() | st.integers(-10**6, 10**6) | st.text(max_size=10),
                         lambda c: st.lists(c, max_size=3) | st.dictionaries(st.text(max_size=5), c, max_size=3),
                         max_leaves=6)
call = st.fixed_dictionaries({'name': names, 'args': st.fixed_dictionaries(
    {}, optional={'s': body_text, 's2': st.just('123'), 'n': st.integers(), 'b': st.booleans(), 'z': st.none(),
                  'j': st.lists(json_vals, max_size=3) | st.dictionaries(st.text(max_size=5), json_vals, max_size=3)})})
turn = st.fixed_dictionaries({}, optional={'reasoning': body_text, 'content': body_text,
                                           'calls': st.lists(call, min_size=1, max_size=3)})


def expected(t):
    """What the parser must report for one rendered assistant message dict (texts as the template escaped them)."""
    out = []
    if t.get('reasoning'):
        out.append(('reasoning', R.esc(t['reasoning'])))
    if t.get('calls'):
        if t.get('content'):
            out.append(('commentary', R.esc(t['content'])))
        for c in t['calls']:
            args = {k: (R.esc(v) if k in ('s', 's2') else json.loads(R.esc(json.dumps(v, ensure_ascii=False)))
                        if isinstance(v, (list, dict)) else v) for k, v in c['args'].items()}
            out.append(('tool', R.esc_header(c['name']), args))
    elif t.get('content') or not t.get('reasoning'):
        out.append(('answer', R.esc(t.get('content') or '')))
    return out


def collect(events):
    out, cur = [], None
    for e in events:
        if e[0] == 'start':
            cur = [e[1], '']
        elif e[0] == 'delta':
            cur[1] += e[2]
        elif e[0] == 'tool_call':
            out.append(('tool', e[1], e[2]))
            cur = None
        elif e[0] == 'stop' and cur is not None:
            out.append(tuple(cur))
            cur = None
    return out


@given(turn, st.lists(st.integers(1, 7), min_size=1, max_size=50))
@settings(max_examples=400, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
def test_parser_roundtrip(tok, t, cuts):
    msg = {'role': 'assistant', 'reasoning_content': t.get('reasoning'), 'content': t.get('content')}
    if t.get('calls'):
        msg['tool_calls'] = [tc(c['name'], c['args']) for c in t['calls']]
    prompt = R.render([U], add_generation_prompt=True)
    full = R.render([U, msg])
    assert full.startswith(prompt)
    ids = tok.encode(full[len(prompt):])
    schemas = {R.esc_header(c['name']): SCHEMA for c in t.get('calls', ())}
    p, ev, i, k = Parser(tok, schemas), [], 0, 0
    while i < len(ids):
        n = cuts[k % len(cuts)]
        ev += p.feed(ids[i:i + n])
        i, k = i + n, k + 1
    got = collect(ev)
    want = expected(t)
    # the invoke name is attribute-escaped and unescaped; the header (used for schemas) is esc_header'd
    want = [(w[0], w[1].replace('\r', ' ').replace('\n', ' '), w[2]) if w[0] == 'tool' else w for w in want]
    assert got == want
    assert (ev[-1] == ('end', 'eot')) == bool(t.get('calls') or t.get('content') or not t.get('reasoning'))
    whole = Parser(tok, schemas).feed(ids)  # chunking-invariant
    assert collect(whole) == got


def test_parser_live_stream(tok):
    """The model's own continuation after `<|start|>assistant`, with a malformed tool body and a stop."""
    text = (' to=self<|message|>plan<|eom|><|start|>assistant to=commentary<|message|>Looking…<|eom|>'
            '<|start|>assistant to=get_weather<|message|><atem:function_calls>\n<atem:invoke name="get_weather">\n'
            '<atem:parameter name="city">Paris</atem:parameter>\n<atem:parameter name="days">3</atem:parameter>\n'
            '</atem:invoke>\n</atem:function_calls><|eom|><|start|>assistant to=broken<|message|>not xml<|eom|>'
            '<|start|>assistant to=user<|message|>Done ✓<|eot|>ignored')
    ev = Parser(tok, {'get_weather': WEATHER['function']['parameters']}).feed(tok.encode(text))
    assert collect(ev) == [('reasoning', 'plan'), ('commentary', 'Looking…'),
                           ('tool', 'get_weather', {'city': 'Paris', 'days': 3}), ('tool', 'broken', None),
                           ('answer', 'Done ✓')]
    assert ev[-1] == ('end', 'eot')
