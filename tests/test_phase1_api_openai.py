"""Phase 1, CPU: the OpenAI API surface (ARCHITECTURE §11, shared + chat + completions + Responses rows) over HTTP
against the FakeEngine. The engine's tokens are scripted (FakeEngine.script); what the API built is read from the
Requests it submitted (prompt text, sampling, grammar)."""
import base64
import io
import json
import os
import subprocess

import pytest
from starlette.testclient import TestClient

import server
from api import common as C
from chat.tok import IMAGE_START, PATCH, VID_START, VIDEO, Tok
from engine_api import cache_keys
from fake_engine import FakeEngine

MODEL = os.path.join(os.environ.get('MG_MODELS', os.path.expanduser('~/llm/models')), 'Muse-Glimmer-1.5-30B-NVFP4')
pytestmark = pytest.mark.skipif(not os.path.isdir(MODEL), reason='checkpoint not downloaded')
W = {'type': 'object', 'properties': {'city': {'type': 'string'}, 'days': {'type': 'integer'}}, 'required': ['city']}
FN = {'type': 'function', 'function': {'name': 'get_weather', 'description': 'Weather.', 'parameters': W}}
U = [{'role': 'user', 'content': 'hi'}]
ANSWER = ' to=self<|message|>hmm<|eom|><|start|>assistant to=user<|message|>Hello there<|eot|>'


def call(name, args):
    from chat.render import render_atem
    return f' to={name}<|message|>' + render_atem({'function': {'name': name, 'arguments': args}})


@pytest.fixture(scope='module')
def env():
    tok = Tok(MODEL)
    eng = FakeEngine(tok, max_ctx=1 << 20)
    server.serve(eng)
    seen = []
    orig = C.make_requests

    def spy(g, emit_for, cancel):
        reqs = orig(g, emit_for, cancel)
        seen.append(reqs)
        return reqs
    C.make_requests = spy
    yield tok, eng, TestClient(server.app), seen
    C.make_requests = orig


@pytest.fixture
def cl(env):
    tok, eng, c, seen = env
    eng.script = lambda r: tok.encode(ANSWER)
    return env


def say(env, text):
    tok, eng = env[0], env[1]
    eng.script = lambda r: tok.encode(text)


def chat(env, **kw):
    return env[2].post('/v1/chat/completions', json=dict(dict(messages=U), **kw))


def prompt(env, i=-1):
    return env[0].decode(env[3][-1][i].prompt.ids)


def sse(text):
    return [json.loads(x[6:]) for x in text.split('\n\n') if x.startswith('data: {')]


def png(w=64, h=48):
    from PIL import Image
    b = io.BytesIO()
    Image.new('RGB', (w, h), (200, 30, 30)).save(b, format='PNG')
    return 'data:image/png;base64,' + base64.b64encode(b.getvalue()).decode()


# ------------------------------------------------------------------------------------------------ shared rows

def test_sampling_and_defaults(cl):
    r = chat(cl)
    assert r.status_code == 200
    sp = cl[3][-1][0].sp
    assert (sp.temperature, sp.top_p, sp.top_k) == (1.0, 0.95, 64)  # Meta's generation_config
    r = chat(cl, temperature=0.3, top_p=0.5, top_k=7, min_p=0.1, seed=5, presence_penalty=0.5, frequency_penalty=-0.5,
             repetition_penalty=1.1, logit_bias={'42': 3}, min_tokens=2, stop_token_ids=[13])
    assert r.status_code == 200, r.text
    q = cl[3][-1][0]
    assert (q.sp.temperature, q.sp.top_p, q.sp.top_k, q.sp.min_p, q.sp.seed) == (0.3, 0.5, 7, 0.1, 5)
    assert (q.sp.presence, q.sp.frequency, q.sp.repetition, q.sp.bias, q.sp.min_tokens) == (0.5, -0.5, 1.1, {42: 3.0}, 2)
    assert q.stop_ids == {13}
    for bad in (dict(top_p=0), dict(presence_penalty=3), dict(logit_bias={'999999': 1}), dict(temperature=-1),
                dict(stop_token_ids=[-1]), dict(seed='x')):
        assert chat(cl, **bad).status_code == 400, bad


def test_stop(cl):
    say(cl, ' to=user<|message|>one two STOP three<|eot|>')
    r = chat(cl, stop='STOP').json()['choices'][0]
    assert r['message']['content'] == 'one two ' and r['finish_reason'] == 'stop'
    assert chat(cl, stop=['a'] * 5).status_code == 400


def test_effort(cl):
    for v, n in ((None, 512), ('none', 8), ('minimal', 8), ('low', 8), ('medium', 32), ('high', 256), ('xhigh', 512),
                 ('max', 512)):
        assert chat(cl, **({'reasoning_effort': v} if v else {})).status_code == 200
        assert f'Reasoning strength: {n}.' in prompt(cl), v
    chat(cl, chat_template_kwargs={'enable_thinking': False, 'current_date': '2026-12-19'})
    assert 'Reasoning strength: 8.' in prompt(cl) and 'Current date: 2026-12-19.' in prompt(cl)
    chat(cl)
    assert 'Current date' not in prompt(cl)  # (decision 14.3: no injected date)
    assert chat(cl, reasoning_effort='huge').status_code == 400


def test_json_schema(cl):
    say(cl, ' to=self<|message|>x<|eom|><|start|>assistant to=user<|message|>{"a": 1}<|eot|>')
    rf = {'type': 'json_schema', 'json_schema': {'name': 'o', 'schema': {'type': 'object', 'properties': {
        'a': {'type': 'integer'}}, 'required': ['a']}}}
    r = chat(cl, response_format=rf).json()['choices'][0]
    assert json.loads(r['message']['content']) == {'a': 1} and r['message']['reasoning_content'] == 'x'
    assert 'must adhere to the following json schema' in prompt(cl) and cl[3][-1][0].cons.s.json is not None
    say(cl, ' to=user<|message|>not json<|eot|>')  # the grammar overrides the script: still valid JSON
    r = chat(cl, response_format={'type': 'json_object'}, max_tokens=200).json()['choices'][0]
    assert r['finish_reason'] == 'length' or isinstance(json.loads(r['message']['content']), dict)


def test_tools_and_choice(cl):
    say(cl, call('get_weather', {'city': 'Paris'}) + '<|eot|>')
    r = chat(cl, tools=[FN]).json()['choices'][0]
    tc = r['message']['tool_calls'][0]
    assert r['finish_reason'] == 'tool_calls' and tc['type'] == 'function' and tc['id'].startswith('call_')
    assert json.loads(tc['function']['arguments']) == {'city': 'Paris'}
    q = cl[3][-1][0]
    assert q.cons.s.force is None and 'get_weather' in q.cons.s.tools  # auto: lazy
    chat(cl, tools=[FN], tool_choice='required')
    assert cl[3][-1][0].cons.s.force == 'required'
    chat(cl, tools=[FN], tool_choice={'type': 'function', 'function': {'name': 'get_weather'}})
    assert cl[3][-1][0].cons.s.force == 'get_weather' and cl[3][-1][0].cons.s.calls_max == 1
    chat(cl, tools=[FN], tool_choice='none')
    assert cl[3][-1][0].cons.s.none and '"get_weather"' in prompt(cl)  # rendered (same prefix), not callable
    chat(cl, tools=[FN], parallel_tool_calls=False)
    assert cl[3][-1][0].cons.s.calls_max == 1
    t2 = {'type': 'function', 'function': {'name': 'get_time', 'parameters': {}}}
    chat(cl, tools=[FN, t2], tool_choice={'type': 'allowed_tools', 'allowed_tools': {'mode': 'required', 'tools': [
        {'type': 'function', 'function': {'name': 'get_time'}}]}})
    s = cl[3][-1][0].cons.s
    assert list(s.tools) == ['get_time'] and s.force == 'required' and '"get_weather"' in prompt(cl)
    strict = {'type': 'function', 'function': dict(FN['function'], strict=True)}
    assert chat(cl, tools=[strict]).status_code == 200
    for bad in (dict(tool_choice='required'), dict(tools=[FN], tool_choice={'type': 'function', 'function': {'name': 'x'}}),
                dict(tools=[{'type': 'web_search'}]), dict(tools=[FN], tool_choice='required',
                                                          response_format={'type': 'json_object'})):
        assert chat(cl, **bad).status_code == 400, bad


def test_streamed_tool_call(cl):
    say(cl, call('get_weather', {'city': 'Paris', 'days': 2}) + '<|eot|>')
    ch = sse(chat(cl, tools=[FN], stream=True).text)
    tcs = [c['choices'][0]['delta']['tool_calls'][0] for c in ch if c['choices'] and 'tool_calls' in c['choices'][0]['delta']]
    assert tcs[0]['id'].startswith('call_') and tcs[0]['function']['name'] == 'get_weather' and len(tcs) >= 3
    assert json.loads(''.join(t['function']['arguments'] for t in tcs)) == {'city': 'Paris', 'days': 2}
    assert ch[-1]['choices'][0]['finish_reason'] == 'tool_calls'


def test_custom_tools(cl):
    ct = {'type': 'custom', 'custom': {'name': 'patch', 'format': {'type': 'grammar', 'syntax': 'regex',
                                                                   'definition': '^[a-z]+$'}}}
    say(cl, call('patch', {'input': 'abc'}) + '<|eot|>')
    r = chat(cl, tools=[ct]).json()['choices'][0]
    assert r['message']['tool_calls'][0] == {'id': r['message']['tool_calls'][0]['id'], 'type': 'custom',
                                             'custom': {'name': 'patch', 'input': 'abc'}}
    assert 'regex grammar' in prompt(cl)
    ch = sse(chat(cl, tools=[ct], stream=True).text)
    d = [c['choices'][0]['delta']['tool_calls'][0] for c in ch if c['choices'] and 'tool_calls' in c['choices'][0]['delta']]
    assert d[0]['custom'] == {'name': 'patch', 'input': 'abc'}


def test_media(cl, tmp_path):
    img = png()
    r = chat(cl, messages=[{'role': 'user', 'content': [{'type': 'text', 'text': 'see'},
                                                        {'type': 'image_url', 'image_url': {'url': img}}]}])
    assert r.status_code == 200, r.text
    q = cl[3][-1][0]
    m = q.prompt.media[0]
    assert m.kind == 'image' and q.prompt.ids[m.spans[0][0] - 1] == IMAGE_START
    assert q.prompt.ids.count(PATCH) == m.spans[0][1] == m.grid[1] * m.grid[2] // 4
    vid = tmp_path / 'v.mp4'
    subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=112x112:rate=4', '-t', '2',
                    '-pix_fmt', 'yuv420p', str(vid)], check=True)
    url = 'data:video/mp4;base64,' + base64.b64encode(vid.read_bytes()).decode()
    r = chat(cl, messages=[{'role': 'user', 'content': [{'type': 'video_url', 'video_url': {'url': url}}]}])
    assert r.status_code == 200, r.text
    q = cl[3][-1][0]
    m = q.prompt.media[0]
    assert m.kind == 'video' and len(m.spans) == m.grid[0] > 1 and VID_START in q.prompt.ids
    assert all(q.prompt.ids[a:a + n] == [VIDEO] * n for a, n in m.spans)
    assert 'Time: 0.0s' in prompt(cl) and sum(n for _, n in m.spans) == q.prompt.ids.count(VIDEO)
    k = cache_keys(q.prompt)
    assert all(x < 0 for a, n in m.spans for x in k[a:a + n]) and sum(x < 0 for x in k) == q.prompt.ids.count(VIDEO)
    import pypdfium2 as pdfium
    pdf = pdfium.PdfDocument.new()
    pdf.new_page(300, 200)
    pdf.new_page(300, 200)
    b = io.BytesIO()
    pdf.save(b)
    fd = 'data:application/pdf;base64,' + base64.b64encode(b.getvalue()).decode()
    r = chat(cl, messages=[{'role': 'user', 'content': [{'type': 'file', 'file': {'file_data': fd, 'filename': 'a.pdf'}}]}])
    assert r.status_code == 200, r.text
    q = cl[3][-1][0]
    assert len(q.prompt.media) == 2 and '[page 2]' in prompt(cl) and all(m.spans[0][1] <= 1024 for m in q.prompt.media)
    td = 'data:text/plain;base64,' + base64.b64encode(b'plain words').decode()
    chat(cl, messages=[{'role': 'user', 'content': [{'type': 'file', 'file': {'file_data': td}}]}])
    assert 'plain words' in prompt(cl)
    for part in ({'type': 'input_audio', 'input_audio': {}}, {'type': 'file', 'file': {'file_id': 'f'}},
                 {'type': 'weird'}):
        assert chat(cl, messages=[{'role': 'user', 'content': [part]}]).status_code == 400, part
    assert chat(cl, messages=[{'role': 'system', 'content': [{'type': 'image_url', 'image_url': {'url': img}}]},
                              {'role': 'user', 'content': 'x'}]).status_code == 400


def test_extras(cl):
    r = chat(cl, priority=7, spec=False, prediction={'type': 'content', 'content': 'hello'}, service_tier='flex')
    j = r.json()
    q = cl[3][-1][0]
    assert q.prio == 7 and q.spec is False and q.prediction == cl[0].encode('hello')
    assert j['system_fingerprint'].startswith('fp_') and j['service_tier'] == 'flex'
    assert j['usage']['prompt_tokens_details']['cached_tokens'] == 0
    assert j['usage']['completion_tokens_details']['reasoning_tokens'] == len(cl[0].encode('hmm'))
    chat(cl, extra_body={'priority': 3})
    assert cl[3][-1][0].prio == 3
    assert chat(cl, prediction={'type': 'x'}).status_code == 400


# ------------------------------------------------------------------------------------------------ chat rows

def test_chat_rows(cl):
    msgs = [{'role': 'developer', 'content': 'dev'}, {'role': 'user', 'content': 'q'},
            {'role': 'assistant', 'content': 'Checking.', 'reasoning_content': 'think',
             'tool_calls': [{'id': 'c1', 'type': 'function', 'function': {'name': 'get_weather', 'arguments': '{"city": "X"}'}}]},
            {'role': 'tool', 'tool_call_id': 'c1', 'content': 'sunny'}]
    assert chat(cl, messages=msgs, tools=[FN]).status_code == 200
    p = prompt(cl)
    assert 'to=self<|message|>think<|eom|><|start|>assistant to=commentary<|message|>Checking.<|eom|>' in p
    assert '<|start|>tool get_weather<|message|><tool_output name="get_weather">\nsunny\n</tool_output>' in p
    r = chat(cl, n=3, seed=7, logprobs=True, top_logprobs=2).json()
    assert [c['index'] for c in r['choices']] == [0, 1, 2] and [q.sp.seed for q in cl[3][-1]] == [7, 8, 9]
    lp = r['choices'][0]['logprobs']['content']
    assert [e['token'] for e in lp] == ['Hello', ' there'] and len(lp[0]['top_logprobs']) == 2
    assert r['usage']['completion_tokens'] == 3 * len(cl[0].encode(ANSWER))
    assert chat(cl).json()['choices'][0]['logprobs'] is None
    assert chat(cl, max_completion_tokens=3).json()['choices'][0]['finish_reason'] == 'length'
    assert cl[3][-1][0].max_tokens == 3
    ch = sse(chat(cl, n=2, stream=True, stream_options={'include_usage': True}).text)
    assert {c['choices'][0]['index'] for c in ch if c['choices']} == {0, 1}
    assert sum(1 for c in ch if c['choices'] and c['choices'][0]['finish_reason']) == 2
    assert ch[-1]['usage']['completion_tokens'] == 2 * len(cl[0].encode(ANSWER))
    assert ''.join(c['choices'][0]['delta'].get('content', '') for c in ch if c['choices'] and
                   c['choices'][0]['index'] == 0) == 'Hello there'
    for ok in (dict(metadata={'a': 1}, store=False, user='u', safety_identifier='s', prompt_cache_key='k',
                    prompt_cache_retention='24h', verbosity='low', stream_options={'include_obfuscation': True}),):
        assert chat(cl, **ok).status_code == 200
    for bad in (dict(n=0), dict(n=9), dict(top_logprobs=2), dict(logprobs=True, top_logprobs=21), dict(audio={'v': 1}),
                dict(modalities=['text', 'audio']), dict(moderation=True), dict(web_search_options={}),
                dict(messages=[]), dict(max_tokens=0)):
        assert chat(cl, **bad).status_code == 400, bad


def test_legacy_functions(cl):
    fns = [FN['function']]
    say(cl, call('get_weather', {'city': 'Oslo'}) + '<|eot|>')
    r = chat(cl, functions=fns, function_call={'name': 'get_weather'}).json()['choices'][0]
    assert r['finish_reason'] == 'function_call' and json.loads(r['message']['function_call']['arguments']) == {'city': 'Oslo'}
    msgs = [{'role': 'user', 'content': 'q'}, {'role': 'assistant', 'content': None,
                                               'function_call': {'name': 'get_weather', 'arguments': '{}'}},
            {'role': 'function', 'name': 'get_weather', 'content': '9am'}]
    assert chat(cl, messages=msgs, functions=fns).status_code == 200
    assert '<tool_output name="get_weather">\n9am' in prompt(cl)
    assert chat(cl, functions=fns, tools=[FN]).status_code == 400


# ------------------------------------------------------------------------------------------------ completions

def test_completions(cl):
    tok, eng, c, seen = cl
    say(cl, ' once upon a time<|eot|>')
    post = lambda **kw: c.post('/v1/completions', json=dict(model='m', **kw))
    r = post(prompt='Story:').json()
    assert r['object'] == 'text_completion' and r['choices'][0]['text'] == ' once upon a time'
    assert seen[-1][0].raw and seen[-1][0].max_tokens == 16 and seen[-1][0].prompt.ids == tok.encode('Story:')
    r = post(prompt=['a', [1, 2, 3]], n=2, best_of=3, max_tokens=5, seed=3).json()
    assert len(r['choices']) == 4 and r['usage']['completion_tokens'] == 2 * 3 * 5
    r = post(prompt='a', echo=True, max_tokens=4).json()
    assert r['choices'][0]['text'].startswith('a once')
    r = post(prompt='a', logprobs=2, max_tokens=3).json()
    assert len(r['choices'][0]['logprobs']['tokens']) == 3 and len(r['choices'][0]['logprobs']['top_logprobs'][0]) <= 2
    s = post(prompt='a', stream=True, stream_options={'include_usage': True}, presence_penalty=0.5, logit_bias={'5': 1},
             stop=['time']).text
    ch = sse(s)
    assert ''.join(x['choices'][0]['text'] for x in ch if x['choices']) == ' once upon a '
    assert ch[-1]['usage']['completion_tokens'] > 0 and s.endswith('data: [DONE]\n\n')
    for bad in (dict(prompt='a', suffix='z'), dict(prompt='a', n=3, best_of=2), dict(prompt='a', best_of=2, stream=True),
                dict(prompt='a', echo=True, logprobs=1), dict(prompt=[]), dict(prompt=[999999999]), dict(prompt=''),
                dict(prompt='a', logprobs=21), dict(prompt=['a'] * 17)):
        assert post(**bad).status_code == 400, bad


# ------------------------------------------------------------------------------------------------ responses

def resp(env, **kw):
    return env[2].post('/v1/responses', json=dict(dict(model='m', input='hi'), **kw))


def events(text):
    return [json.loads(x.split('data: ', 1)[1]) for x in text.split('\n\n') if 'data: ' in x]


def test_responses_basic_and_stream(cl):
    r = resp(cl, instructions='be brief', max_output_tokens=50, reasoning={'effort': 'low', 'summary': 'auto'},
             include=['reasoning.encrypted_content'], metadata={'a': 1}, user='u', safety_identifier='s',
             prompt_cache_key='k', text={'verbosity': 'low'}, store=False).json()
    assert r['status'] == 'completed' and [i['type'] for i in r['output']] == ['reasoning', 'message']
    rs, msg = r['output']
    assert rs['content'][0]['text'] == 'hmm' and rs['summary'][0]['text'] == 'hmm'
    assert C.dec_reasoning(rs['encrypted_content']) == 'hmm' and msg['phase'] == 'final_answer'
    assert msg['content'][0]['text'] == 'Hello there' and r['usage']['output_tokens_details']['reasoning_tokens'] == len(cl[0].encode('hmm'))
    assert 'be brief' in prompt(cl) and 'Reasoning strength: 8.' in prompt(cl) and cl[3][-1][0].max_tokens == 50
    evs = events(resp(cl, stream=True).text)
    types = [e['type'] for e in evs]
    assert types[0] == 'response.created' and types[1] == 'response.in_progress' and types[-1] == 'response.completed'
    assert [e['sequence_number'] for e in evs] == list(range(len(evs)))
    for t in ('response.reasoning_text.delta', 'response.output_text.delta', 'response.output_text.done',
              'response.content_part.done', 'response.output_item.done'):
        assert t in types, t
    assert resp(cl, max_output_tokens=2).json()['status'] == 'incomplete'


def test_responses_history_round_trip(cl):
    """A Responses tool loop re-renders the way the model wrote it: reasoning (ours: exact), commentary message,
    the call, its output; another model's encrypted_content is dropped."""
    enc = C.enc_reasoning('exact <reasoning> é')
    inp = [{'type': 'message', 'role': 'user', 'content': 'q'},
           {'type': 'reasoning', 'summary': [{'type': 'summary_text', 'text': 'short'}], 'encrypted_content': enc},
           {'type': 'message', 'role': 'assistant', 'phase': 'commentary', 'content': [{'type': 'output_text', 'text': 'One sec.'}]},
           {'type': 'function_call', 'call_id': 'c1', 'name': 'get_weather', 'arguments': '{"city": "X"}'},
           {'type': 'function_call_output', 'call_id': 'c1', 'output': 'sunny'},
           {'type': 'reasoning', 'summary': [], 'encrypted_content': 'gAAAA-other-model'},
           {'type': 'message', 'role': 'assistant', 'content': 'It is sunny.'},
           {'type': 'message', 'role': 'user', 'content': [{'type': 'input_text', 'text': 'thanks'},
                                                           {'type': 'input_image', 'image_url': png()}]}]
    r = resp(cl, input=inp, tools=[{'type': 'function', 'name': 'get_weather', 'parameters': W}])
    assert r.status_code == 200, r.text
    p = prompt(cl)
    assert ('<|start|>assistant to=self<|message|>exact < |reasoning> é<|eom|>' in p or
            'to=self<|message|>exact <reasoning> é<|eom|>' in p)
    assert 'to=commentary<|message|>One sec.<|eom|><|start|>assistant to=get_weather<|message|>' in p
    assert 'other-model' not in p and 'to=user<|message|>It is sunny.<|eot|>' in p
    assert resp(cl, input=[{'type': 'reasoning', 'encrypted_content': 'mg1:@@@'}]).status_code == 400


def test_responses_tools(cl):
    say(cl, call('crm.lookup', {'id': 'A1'}) + '<|eot|>')
    ns = {'type': 'namespace', 'name': 'crm', 'description': 'CRM tools.', 'tools': [
        {'type': 'function', 'name': 'lookup', 'parameters': {'type': 'object', 'properties': {'id': {'type': 'string'}}}},
        {'type': 'function', 'name': 'rare', 'defer_loading': True, 'parameters': {}}]}
    r = resp(cl, tools=[ns]).json()
    fc = r['output'][-1]
    assert fc['type'] == 'function_call' and fc['name'] == 'lookup' and fc['namespace'] == 'crm'
    assert json.loads(fc['arguments']) == {'id': 'A1'} and '"crm.rare"' in prompt(cl) and 'deferred' in prompt(cl)
    evs = events(resp(cl, tools=[ns], stream=True).text)
    assert 'response.function_call_arguments.delta' in [e['type'] for e in evs]
    say(cl, call('patch', {'input': 'abc'}) + '<|eot|>')
    ct = {'type': 'custom', 'name': 'patch', 'format': {'type': 'text'}}
    evs = events(resp(cl, tools=[ct], stream=True).text)
    it = evs[-1]['response']['output'][-1]
    assert it['type'] == 'custom_tool_call' and it['input'] == 'abc'
    assert 'response.custom_tool_call_input.done' in [e['type'] for e in evs]
    say(cl, call('get_weather', {'city': 'X'}) + '<|eom|><|start|>assistant' + call('get_weather', {'city': 'Y'})[0:] +
        '<|eot|>')
    r = resp(cl, tools=[{'type': 'function', 'name': 'get_weather', 'parameters': W}], max_tool_calls=1)
    assert cl[3][-1][0].cons.s.calls_max == 1
    r = resp(cl, tools=[{'type': 'function', 'name': 'get_weather', 'parameters': W}], parallel_tool_calls=False,
             tool_choice={'type': 'function', 'name': 'get_weather'})
    assert cl[3][-1][0].cons.s.force == 'get_weather'


def test_builtins(cl):
    """apply_patch / shell / local_shell / computer: functions with their schemas; calls come back as native items,
    native history items render as calls + outputs (decision 14.9)."""
    cases = [('apply_patch', {'type': 'update_file', 'path': 'a.py', 'diff': '@@\n-x\n+y'}, 'apply_patch_call', 'operation'),
             ('shell', {'commands': ['ls -l'], 'timeout_ms': 1000}, 'shell_call', 'action'),
             ('local_shell', {'command': ['ls']}, 'local_shell_call', 'action'),
             ('computer', {'actions': [{'type': 'click', 'x': 1, 'y': 2}]}, 'computer_call', 'actions')]
    for name, args, itype, field in cases:
        say(cl, call(name, args) + '<|eot|>')
        r = resp(cl, tools=[{'type': name}])
        assert r.status_code == 200, r.text
        it = r.json()['output'][-1]
        assert it['type'] == itype and it['call_id'].startswith('call_'), it
        if itype == 'apply_patch_call':
            assert it['operation'] == args
        elif itype == 'shell_call':
            assert it['action'] == args
        elif itype == 'local_shell_call':
            assert it['action'] == {'type': 'exec', 'command': ['ls']}
        else:
            assert it['actions'] == args['actions']
    inp = [{'type': 'message', 'role': 'user', 'content': 'go'},
           {'type': 'apply_patch_call', 'call_id': 'a', 'operation': {'type': 'delete_file', 'path': 'x'}},
           {'type': 'apply_patch_call_output', 'call_id': 'a', 'status': 'failed', 'output': 'no file'},
           {'type': 'shell_call', 'call_id': 's', 'action': {'commands': ['pwd']}},
           {'type': 'shell_call_output', 'call_id': 's', 'output': [{'stdout': '/x', 'stderr': '', 'outcome': {'type': 'exit', 'exit_code': 0}}]},
           {'type': 'computer_call', 'call_id': 'c', 'actions': [{'type': 'screenshot'}]},
           {'type': 'computer_call_output', 'call_id': 'c', 'output': {'type': 'computer_screenshot', 'image_url': png()}}]
    r = resp(cl, input=inp, tools=[{'type': 'apply_patch'}, {'type': 'shell', 'environment': {'type': 'local'}},
                                   {'type': 'computer'}])
    assert r.status_code == 200, r.text
    p = prompt(cl)
    assert 'to=apply_patch<|message|>' in p and '[failed] no file' in p and '"exit_code": 0' in p
    assert len(cl[3][-1][0].prompt.media) == 1
    assert resp(cl, tools=[{'type': 'shell', 'environment': {'type': 'container_auto'}}]).status_code == 400


def test_tool_search_hosted(cl):
    """Hosted tool_search runs in the engine: the search call + output items, then the loaded tool's call, in one
    request; the items round-trip into the next turn as the same tokens."""
    ns = {'type': 'namespace', 'name': 'crm', 'description': 'CRM.', 'tools': [
        {'type': 'function', 'name': 'list_open_orders', 'description': 'List open orders for a customer.',
         'defer_loading': True, 'parameters': {'type': 'object', 'properties': {'customer_id': {'type': 'string'}}}},
        {'type': 'function', 'name': 'refund', 'description': 'Refund a payment.', 'defer_loading': True, 'parameters': {}}]}
    tools = [ns, {'type': 'tool_search'}]
    say(cl, call('tool_search', {'query': 'open orders'}) + '<|eot|>' +
        call('crm.list_open_orders', {'customer_id': 'C1'}) + '<|eot|>')
    r = resp(cl, tools=tools)
    assert r.status_code == 200, r.text
    out = r.json()['output']
    assert [i['type'] for i in out] == ['tool_search_call', 'tool_search_output', 'function_call'], out
    assert out[0]['execution'] == 'server' and out[0]['arguments'] == {'query': 'open orders'}
    assert out[1]['tools'][0]['name'] == 'crm' and out[1]['tools'][0]['tools'][0]['name'] == 'list_open_orders'
    assert out[2]['namespace'] == 'crm' and json.loads(out[2]['arguments']) == {'customer_id': 'C1'}
    q = cl[3][-1][0]
    gen_ids = q.prompt.ids + q.out[:len(cl[0].encode(call('tool_search', {'query': 'open orders'}) + '<|eot|>'))]
    injected = q.injected
    hist = [{'type': 'message', 'role': 'user', 'content': 'hi'}] + out[:2] + \
        [{'type': 'message', 'role': 'user', 'content': 'next'}]
    assert resp(cl, tools=tools, input=hist).status_code == 200
    nxt = cl[3][-1][0].prompt.ids
    assert nxt[:len(gen_ids) + injected] == q.prompt.ids + q.out[:len(gen_ids) - len(q.prompt.ids)] + \
        cl[0].encode(cl[0].decode(nxt[len(gen_ids):len(gen_ids) + injected]))
    p = cl[0].decode(nxt)
    assert '<|start|>tool tool_search<|message|><tool_output name="tool_search">\nLoaded tools:' in p
    say(cl, call('tool_search', {'goal': 'eta'}) + '<|eot|>')
    r = resp(cl, tools=[{'type': 'tool_search', 'execution': 'client', 'description': 'Find tools.', 'parameters': {
        'type': 'object', 'properties': {'goal': {'type': 'string'}}, 'required': ['goal']}}]).json()
    assert r['output'][-1]['type'] == 'tool_search_call' and r['output'][-1]['execution'] == 'client'
    assert r['output'][-1]['arguments'] == {'goal': 'eta'}


def test_responses_misc(cl):
    tok, eng, c, seen = cl
    r = resp(cl, max_output_tokens=20, text={'format': {'type': 'json_schema', 'name': 'o', 'schema': {'type': 'object'}}})
    assert seen[-1][0].cons.s.json is not None
    r = resp(cl, top_logprobs=2, include=['message.output_text.logprobs']).json()
    assert len(r['output'][-1]['content'][0]['logprobs']) == 2 and seen[-1][0].sp.logprobs == 2
    for bad in (dict(previous_response_id='resp_x'), dict(conversation='c'), dict(prompt={'id': 'p'}),
                dict(background=True), dict(store=True), dict(context_management=[{'type': 'compaction'}]),
                dict(input=[{'type': 'item_reference', 'id': 'x'}]), dict(input=[{'type': 'compaction'}]),
                dict(input=[{'type': 'additional_tools', 'tools': []}]), dict(input=[{'type': 'web_search_call'}]),
                dict(input=[]), dict(truncation='middle'), dict(reasoning={'effort': 'x'}),
                dict(input=[{'role': 'user', 'content': [{'type': 'input_image', 'file_id': 'f'}]}])):
        assert resp(cl, **bad).status_code == 400, bad


def test_truncation_and_input_tokens(cl):
    tok, eng, c, seen = cl
    hist = [{'type': 'message', 'role': 'user' if i % 2 == 0 else 'assistant', 'content': f'{i} ' + 'lorem ipsum ' * 30}
            for i in range(9)]
    body = dict(instructions='sys', max_output_tokens=100, input=hist)
    full = c.post('/v1/responses/input_tokens', json=body).json()
    assert full['object'] == 'response.input_tokens' and full['input_tokens'] > 500
    eng.max_ctx = full['input_tokens'] - 100
    try:
        n = c.post('/v1/responses/input_tokens', json=dict(body, truncation='auto')).json()['input_tokens']
        assert n + 100 <= eng.max_ctx < full['input_tokens']
        r = resp(cl, **dict(body, truncation='auto'))
        assert r.status_code == 200 and r.json()['truncation'] == 'auto'
        assert prompt(cl).count('lorem') < full['input_tokens'] and '8 lorem' in prompt(cl) and 'sys' in prompt(cl)
        assert resp(cl, **body).status_code == 400  # disabled: too long
    finally:
        eng.max_ctx = 1 << 20


def test_models(cl):
    c = cl[2]
    assert c.get('/v1/models').json()['data'][0]['id'] == C.S.served
    assert c.get(f'/v1/models/{C.S.served}').status_code == 200 and c.get('/v1/models/nope').status_code == 404
    assert c.get('/health').json() == {'ok': True} and 'musegine_requests_total' in c.get('/metrics').text


def test_qwengine_parity(cl):
    """window C prep, parity with prod qwengine: Responses hosted tools are dropped (LiteLLM's /v1/messages bridge sends
    web_search_preview), `timings: true`, the weights fingerprint, the restore counters in /metrics."""
    tok, eng, c, seen = cl
    for t in ('web_search_preview', 'web_search', 'file_search', 'code_interpreter', 'image_generation', 'mcp'):
        r = resp(cl, tools=[{'type': t}, {'type': 'function', 'name': 'get_weather', 'parameters': W}])
        assert r.status_code == 200, (t, r.text)
        assert t not in prompt(cl) and 'get_weather' in prompt(cl)
    assert chat(cl, tools=[{'type': 'web_search'}]).status_code == 400  # (chat: unknown tool type, as qwengine)
    r = chat(cl, timings=True).json()
    tm = r['timings'][0]
    assert tm['src'] == 'cold' and tm['cached_tokens'] == 0 and tm['ttft_s'] >= 0 and r['system_fingerprint'].startswith('fp_')
    ch = sse(chat(cl, timings=True, stream=True, stream_options={'include_usage': True}).text)
    assert ch[-1]['usage'] and ch[-1]['timings'][0]['src'] == 'cold'
    assert 'timings' not in chat(cl).json()
    assert 'musegine_queue_depth ' in c.get('/metrics').text
