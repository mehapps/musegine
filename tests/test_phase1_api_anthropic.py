"""Phase 1, CPU: the native Anthropic Messages API (ARCHITECTURE §11 Anthropic rows, decision 14.6) over HTTP against
the FakeEngine: content blocks in and out, streaming events, thinking (budget cap, adaptive, disabled = effort low with
thinking shown, display omitted), tools and tool_choice, client tools, engine-run tool search, cache_control hints,
count_tokens, the 400s."""
import base64
import io
import json
import os

import pytest
from starlette.testclient import TestClient

import server
from api import common as C
from chat.tok import Tok
from fake_engine import FakeEngine

MODEL = os.path.join(os.environ.get('MG_MODELS', os.path.expanduser('~/llm/models')), 'Muse-Glimmer-1.5-30B-NVFP4')
pytestmark = pytest.mark.skipif(not os.path.isdir(MODEL), reason='checkpoint not downloaded')
W = {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}
TOOL = {'name': 'get_weather', 'description': 'Weather for a city.', 'input_schema': W}
ANSWER = ' to=self<|message|>hmm<|eom|><|start|>assistant to=user<|message|>Hello there<|eot|>'
HDR = {'anthropic-version': '2023-06-01', 'anthropic-beta': 'interleaved-thinking-2025-05-14'}


def call(name, args):
    from chat.render import render_atem
    return f' to={name}<|message|>' + render_atem({'function': {'name': name, 'arguments': args}})


@pytest.fixture(scope='module')
def env():
    tok = Tok(MODEL)
    eng = FakeEngine(tok)
    server.serve(eng)
    seen, orig = [], C.make_requests

    def spy(g, emit_for, cancel):
        reqs = orig(g, emit_for, cancel)
        seen.append(reqs)
        return reqs
    C.make_requests = spy
    yield tok, eng, TestClient(server.app), seen
    C.make_requests = orig


@pytest.fixture
def cl(env):
    env[1].script = lambda r: env[0].encode(ANSWER)
    return env


def say(env, text):
    env[1].script = lambda r: env[0].encode(text)


def msg(env, **kw):
    b = dict(dict(model='claude-x', max_tokens=500, messages=[{'role': 'user', 'content': 'hi'}]), **kw)
    return env[2].post('/v1/messages', json=b, headers=HDR)


def prompt(env):
    return env[0].decode(env[3][-1][0].prompt.ids)


def stream_events(text):
    out = []
    for chunk in text.split('\n\n'):
        if chunk.startswith('event: '):
            name, data = chunk.split('\n', 1)
            out.append((name[7:], json.loads(data[6:])))
    return out


def png():
    from PIL import Image
    b = io.BytesIO()
    Image.new('RGB', (32, 32), (0, 0, 255)).save(b, format='PNG')
    return base64.b64encode(b.getvalue()).decode()


def test_basic(cl):
    r = msg(cl, system='Be terse.', metadata={'user_id': 'u'}, service_tier='auto', speed='fast', inference_geo='us',
            temperature=0.5, top_p=0.9, top_k=10)
    j = r.json()
    assert r.status_code == 200 and j['type'] == 'message' and j['role'] == 'assistant' and j['model'] == 'claude-x'
    assert j['content'][0]['type'] == 'thinking' and j['content'][0]['thinking'] == 'hmm'
    assert C.dec_reasoning(j['content'][0]['signature']) == 'hmm'
    assert j['content'][1] == {'type': 'text', 'text': 'Hello there'} and j['stop_reason'] == 'end_turn'
    assert j['usage']['output_tokens'] == len(cl[0].encode(ANSWER)) and j['usage']['cache_read_input_tokens'] == 0
    sp = cl[3][-1][0].sp
    assert (sp.temperature, sp.top_p, sp.top_k) == (0.5, 0.9, 10) and 'Be terse.' in prompt(cl)
    msg(cl, system=[{'type': 'text', 'text': 'Block system.'}])
    assert 'Block system.' in prompt(cl)
    say(cl, ' to=user<|message|>one STOP two<|eot|>')
    j = msg(cl, stop_sequences=['STOP']).json()
    assert j['content'][0]['text'] == 'one ' and j['stop_reason'] == 'stop_sequence' and j['stop_sequence'] == 'STOP'
    say(cl, ' to=user<|message|>a b c d e f g<|eot|>')
    assert msg(cl, max_tokens=4).json()['stop_reason'] == 'max_tokens'
    for bad in (dict(max_tokens=None), dict(max_tokens=0), dict(messages=[]), dict(container='c'),
                dict(mcp_servers=[{'url': 'x'}]), dict(stop_sequences='x')):
        assert msg(cl, **bad).status_code == 400, bad
    r = msg(cl, max_tokens=None)
    assert r.json()['type'] == 'error' and r.json()['error']['type'] == 'invalid_request_error'


def test_stream_events(cl):
    say(cl, ' to=self<|message|>think<|eom|><|start|>assistant to=commentary<|message|>One sec.<|eom|>'
            '<|start|>assistant' + call('get_weather', {'city': 'Paris'}) + '<|eot|>')
    ev = stream_events(msg(cl, tools=[TOOL], stream=True).text)
    names = [e[0] for e in ev]
    assert names[:2] == ['message_start', 'ping'] and names[-2:] == ['message_delta', 'message_stop']
    starts = [e[1]['content_block']['type'] for e in ev if e[0] == 'content_block_start']
    assert starts == ['thinking', 'text', 'tool_use']
    deltas = [e[1]['delta']['type'] for e in ev if e[0] == 'content_block_delta']
    assert {'thinking_delta', 'signature_delta', 'text_delta', 'input_json_delta'} <= set(deltas)
    pj = ''.join(e[1]['delta']['partial_json'] for e in ev if e[0] == 'content_block_delta' and
                 e[1]['delta']['type'] == 'input_json_delta')
    assert json.loads(pj) == {'city': 'Paris'}
    md = [e[1] for e in ev if e[0] == 'message_delta'][0]
    assert md['delta']['stop_reason'] == 'tool_use' and 'cache_read_input_tokens' in md['usage']
    assert all(e[1]['index'] == i for i, e in enumerate(x for x in ev if x[0] == 'content_block_stop'))
    j = msg(cl, tools=[TOOL]).json()
    assert [b['type'] for b in j['content']] == ['thinking', 'text', 'tool_use'] and j['stop_reason'] == 'tool_use'
    assert j['content'][2]['input'] == {'city': 'Paris'} and j['content'][2]['id'].startswith('toolu_')


def test_thinking(cl):
    msg(cl, thinking={'type': 'enabled', 'budget_tokens': 1024})
    q = cl[3][-1][0]
    assert q.cons.s.think_max == 1024 and 'Reasoning strength: 8.' in prompt(cl)
    msg(cl, thinking={'type': 'enabled', 'budget_tokens': 40000})
    assert 'Reasoning strength: 512.' in prompt(cl)
    msg(cl, thinking={'type': 'adaptive'}, output_config={'effort': 'medium'})
    assert 'Reasoning strength: 32.' in prompt(cl) and cl[3][-1][0].cons is None
    msg(cl, thinking={'type': 'between_tools'})
    assert 'Reasoning strength: 512.' in prompt(cl)
    j = msg(cl, thinking={'type': 'disabled'}).json()
    assert 'Reasoning strength: 8.' in prompt(cl) and j['content'][0]['type'] == 'thinking'  # decision 14.8
    j = msg(cl, thinking={'type': 'enabled', 'budget_tokens': 2000, 'display': 'omitted'}).json()
    assert j['content'][0]['type'] == 'redacted_thinking' and C.dec_reasoning(j['content'][0]['data']) == 'hmm'
    say(cl, ' to=self<|message|>' + 'word ' * 50 + '<|eom|><|start|>assistant to=user<|message|>ok<|eot|>')
    j = msg(cl, thinking={'type': 'enabled', 'budget_tokens': 5}).json()
    assert len(cl[0].encode(j['content'][0]['thinking'])) == 5 and j['content'][1]['type'] == 'text'
    assert msg(cl, thinking={'type': 'enabled'}).status_code == 400
    assert msg(cl, thinking={'type': 'weird'}).status_code == 400


def test_history_round_trip(cl):
    """thinking (ours: exact text from the signature; foreign: dropped), redacted thinking, text before a call =
    commentary, tool_use, tool_result (text / image / is_error), a later answer."""
    sig = C.enc_reasoning('exact thought')
    hist = [{'role': 'user', 'content': [{'type': 'text', 'text': 'q', 'cache_control': {'type': 'ephemeral'}}]},
            {'role': 'assistant', 'content': [
                {'type': 'thinking', 'thinking': 'exact thought', 'signature': sig},
                {'type': 'text', 'text': 'Checking.'},
                {'type': 'tool_use', 'id': 't1', 'name': 'get_weather', 'input': {'city': 'X'}}]},
            {'role': 'user', 'content': [
                {'type': 'tool_result', 'tool_use_id': 't1', 'content': [{'type': 'text', 'text': 'sunny'},
                 {'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': png()}}]},
                {'type': 'text', 'text': 'and?'}]},
            {'role': 'assistant', 'content': [{'type': 'thinking', 'thinking': 'x', 'signature': 'EqQBforeign'},
                                              {'type': 'redacted_thinking', 'data': C.enc_reasoning('hidden')},
                                              {'type': 'text', 'text': 'It is sunny.'}]},
            {'role': 'user', 'content': 'thanks'}]
    r = msg(cl, messages=hist, tools=[TOOL])
    assert r.status_code == 200, r.text
    p = prompt(cl)
    assert ('to=self<|message|>exact thought<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|>'
            '<|start|>assistant to=get_weather<|message|>') in p
    assert '<tool_output name="get_weather">\nsunny' in p and len(cl[3][-1][0].prompt.media) == 1
    assert 'foreign' not in p and 'x<|eom|>' not in p and 'to=self<|message|>hidden<|eom|>' in p
    assert 'to=user<|message|>It is sunny.<|eot|>' in p
    q = cl[3][-1][0]
    assert q.prompt.hints, 'cache_control breakpoint -> a snapshot hint'
    hist2 = [{'role': 'user', 'content': 'q'},
             {'role': 'assistant', 'content': [{'type': 'tool_use', 'id': 't1', 'name': 'get_weather', 'input': {}}]},
             {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 't1', 'is_error': True, 'content': 'boom'}]}]
    assert msg(cl, messages=hist2, tools=[TOOL]).status_code == 200 and '[error] boom' in prompt(cl)


def test_cache_control_hints(cl):
    hist = [{'role': 'user', 'content': 'one ' * 50},
            {'role': 'assistant', 'content': 'two'},
            {'role': 'user', 'content': [{'type': 'text', 'text': 'three ' * 50, 'cache_control': {'type': 'ephemeral',
                                                                                                 'ttl': '1h'}}]},
            {'role': 'assistant', 'content': 'four'}, {'role': 'user', 'content': 'five'}]
    msg(cl, messages=hist, system=[{'type': 'text', 'text': 'S', 'cache_control': {'type': 'ephemeral'}}])
    q = cl[3][-1][0]
    ids, tok = q.prompt.ids, cl[0]
    text = tok.decode(ids)
    for h in q.prompt.hints:  # every hint sits right after a message's end token
        assert tok.decode(ids[:h]).endswith(('<|eot|>', '<|eom|>')), tok.decode(ids[h - 3:h])
    ends = [tok.decode(ids[:h]) for h in q.prompt.hints]
    assert any(e.endswith('three ' * 49 + 'three <|eot|>') for e in ends)  # the breakpoint
    assert any(e.endswith('Reasoning strength: 512.' + text.split('Reasoning strength: 512.')[1].split('<|eot|>')[0]
                          + '<|eot|>') for e in ends)  # system (+tools) breakpoint
    assert q.prompt.newest == q.prompt.hints[-1] and tok.decode(ids[q.prompt.newest:]).startswith('<|start|>user<|message|>five')


def test_tool_choice_and_tools(cl):
    msg(cl, tools=[TOOL], tool_choice={'type': 'any'})
    assert cl[3][-1][0].cons.s.force == 'required'
    msg(cl, tools=[TOOL], tool_choice={'type': 'tool', 'name': 'get_weather'})
    assert cl[3][-1][0].cons.s.force == 'get_weather'
    msg(cl, tools=[TOOL], tool_choice={'type': 'none'})
    assert cl[3][-1][0].cons.s.none
    msg(cl, tools=[TOOL], tool_choice={'type': 'auto', 'disable_parallel_tool_use': True})
    assert cl[3][-1][0].cons.s.calls_max == 1
    ex = dict(TOOL, strict=True, eager_input_streaming=True, input_examples=[{'city': 'Lima'}],
              cache_control={'type': 'ephemeral'})
    msg(cl, tools=[ex, dict(TOOL, name='rare', defer_loading=True)])
    p = prompt(cl)
    assert 'Examples:' in p and 'Lima' in p and '"rare"' in p and 'deferred' in p
    say(cl, call('bash', {'command': 'ls'}) + '<|eot|>')
    j = msg(cl, tools=[{'type': 'bash_20250124', 'name': 'bash'}, {'type': 'text_editor_20250728',
                                                                  'name': 'str_replace_based_edit_tool'},
                       {'type': 'memory_20250818', 'name': 'memory'}]).json()
    assert j['content'][-1]['type'] == 'tool_use' and j['content'][-1]['name'] == 'bash'
    assert '"str_replace_based_edit_tool"' in prompt(cl) and '"memory"' in prompt(cl)
    for bad in (dict(tools=[TOOL], tool_choice={'type': 'tool', 'name': 'nope'}), dict(tool_choice={'type': 'x'}),
                dict(tools=[dict(TOOL, allowed_callers=['code_execution_20250825'])]),
                dict(tools=[{'type': 'web_search_20250305', 'name': 'web_search'}]),
                dict(tools=[{'type': 'code_execution_20250825', 'name': 'code_execution'}]),
                dict(tools=[{'type': 'computer_20250124', 'name': 'computer'}])):
        assert msg(cl, **bad).status_code == 400, bad


def test_content_blocks(cl):
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument.new()
    pdf.new_page(200, 200)
    b = io.BytesIO()
    pdf.save(b)
    blocks = [{'type': 'image', 'source': {'type': 'base64', 'media_type': 'image/png', 'data': png()}},
              {'type': 'image', 'source': {'type': 'url', 'url': 'data:image/png;base64,' + png()},
               'transformations': {'oversized_image': 'downsize'}},
              {'type': 'document', 'source': {'type': 'base64', 'media_type': 'application/pdf',
                                              'data': base64.b64encode(b.getvalue()).decode()},
               'citations': {'enabled': True}, 'title': 'Doc'},
              {'type': 'document', 'source': {'type': 'text', 'media_type': 'text/plain', 'data': 'plain doc'}},
              {'type': 'document', 'source': {'type': 'content', 'content': [{'type': 'text', 'text': 'chunked'}]}},
              {'type': 'search_result', 'source': 'https://x', 'title': 'T', 'content': [{'type': 'text', 'text': 'found'}]},
              {'type': 'text', 'text': 'what?'}]
    r = msg(cl, messages=[{'role': 'user', 'content': blocks}])
    assert r.status_code == 200, r.text
    p = prompt(cl)
    assert len(cl[3][-1][0].prompt.media) == 3 and '[page 1]' in p and 'plain doc' in p and 'chunked' in p
    assert '[search result] T (https://x)\nfound' in p
    for bad in ([{'type': 'image', 'source': {'type': 'file', 'file_id': 'f'}}], [{'type': 'container_upload'}],
                [{'type': 'web_search_tool_result', 'tool_use_id': 'x', 'content': []}], [{'type': 'weird'}]):
        assert msg(cl, messages=[{'role': 'user', 'content': bad}]).status_code == 400, bad
    assert msg(cl, messages=[{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': [
        {'type': 'server_tool_use', 'id': 's', 'name': 'web_search', 'input': {}}]}]).status_code == 400


def test_tool_search(cl):
    """tool_search_tool_bm25 / _regex run in the engine: server_tool_use + tool_search_tool_result blocks, then the
    loaded tool's call, in one request; the blocks sent back re-render to the tokens the model saw; tool_reference in a
    client tool_result loads a tool too."""
    tools = [{'type': 'tool_search_tool_bm25_20251119', 'name': 'tool_search_tool_bm25'},
             dict(TOOL, defer_loading=True),
             {'name': 'send_mail', 'description': 'Send an email.', 'input_schema': {'type': 'object'}, 'defer_loading': True}]
    first = call('tool_search', {'query': 'weather city'}) + '<|eot|>'
    say(cl, first + call('get_weather', {'city': 'Oslo'}) + '<|eot|>')
    j = msg(cl, tools=tools).json()
    assert [b['type'] for b in j['content']] == ['server_tool_use', 'tool_search_tool_result', 'tool_use'], j
    use, res, tu = j['content']
    assert use['name'] == 'tool_search_tool_bm25' and use['input'] == {'query': 'weather city'}
    assert res['tool_use_id'] == use['id'] and res['content']['tool_references'][0]['tool_name'] == 'get_weather'
    assert tu['name'] == 'get_weather' and j['stop_reason'] == 'tool_use'
    q = cl[3][-1][0]
    n1 = len(cl[0].encode(first))
    hist = [{'role': 'user', 'content': 'hi'}, {'role': 'assistant', 'content': [use, res, tu]},
            {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': tu['id'], 'content': 'cold'}]}]
    assert msg(cl, tools=tools, messages=hist).status_code == 200
    nxt = cl[3][-1][0].prompt.ids
    assert nxt[:len(q.prompt.ids) + n1] == q.prompt.ids + q.out[:n1]  # the call re-renders exactly
    injected = cl[0].decode(nxt[len(q.prompt.ids) + n1 - 1:len(q.prompt.ids) + n1 + q.injected])
    assert injected.startswith('<|eot|><|start|>tool tool_search<|message|><tool_output name="tool_search">\nLoaded tools:')
    assert nxt[len(q.prompt.ids) + n1:len(q.prompt.ids) + n1 + q.injected] == q.injected_ids  # same tokens injected
    ev = stream_events(msg(cl, tools=tools, stream=True).text)
    st = [e[1]['content_block']['type'] for e in ev if e[0] == 'content_block_start']
    assert st == ['server_tool_use', 'tool_search_tool_result', 'tool_use']
    say(cl, call('tool_search', {'pattern': 'mail'}) + '<|eot|>' + ' to=user<|message|>ok<|eot|>')
    j = msg(cl, tools=[{'type': 'tool_search_tool_regex_20251119', 'name': 'tool_search_tool_regex'}] + tools[1:]).json()
    assert j['content'][1]['content']['tool_references'] == [{'type': 'tool_reference', 'tool_name': 'send_mail'}]
    hist = [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': [
        {'type': 'tool_use', 'id': 'c', 'name': 'find', 'input': {}}]},
        {'role': 'user', 'content': [{'type': 'tool_result', 'tool_use_id': 'c', 'content': [
            {'type': 'tool_reference', 'tool_name': 'send_mail'}]}]}]
    find = {'name': 'find', 'description': 'client search', 'input_schema': {'type': 'object'}}
    assert msg(cl, tools=[find] + tools[1:], messages=hist).status_code == 200 and 'Loaded tools:' in prompt(cl)
    hist[2]['content'][0]['content'][0]['tool_name'] = 'nope'
    assert msg(cl, tools=[find] + tools[1:], messages=hist).status_code == 400


def test_count_tokens(cl):
    c = cl[2]
    r = c.post('/v1/messages/count_tokens', json={'model': 'x', 'messages': [{'role': 'user', 'content': 'hi'}],
                                                   'tools': [TOOL]}, headers=HDR)
    n = r.json()['input_tokens']
    msg(cl, tools=[TOOL])
    assert r.status_code == 200 and n == len(cl[3][-1][0].prompt.ids)
    assert c.post('/v1/messages/count_tokens', json={'messages': []}).status_code == 400
