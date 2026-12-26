#!/usr/bin/env python3
"""Window C (ARCHITECTURE §13 row C): the release gate against the built image, behind a private gateway.
Run through deploy/window_c.sh (prod qwengine stopped; musegine + a private LiteLLM on their own network, never the
prod gateway; qwengine back after). Stops at the first failure
(exit 1); WARN lines are reported, not fatal. Host-side, CPU only: HTTP, the tokenizer (fillers), PIL, ffmpeg.

  image    a 4096 x 4096 image (downsized to the processor's cap) with a code to read, then a json_schema request,
           both through the gateway; free VRAM (nvidia-smi) never under 300 MiB
  gateway  both API families through the gateway (OpenAI chat + Responses; Anthropic /v1/messages = the gateway's
           Responses bridge as configured): tools (forced call, streamed arguments), streaming, json_schema; the
           Claude-Code-shaped /v1/messages (thinking budget, top_k, stop_sequences, a hosted tool declared); a short
           chat for every gateway model name; native /v1/messages straight to the engine (tools, stream, json_schema)
  video    a 5-minute video (ffmpeg testsrc, 4 fps): 200, TTFT <= 35 s (§9); the same through the gateway (WARN)
  vip      a 60k prefill runs, a 20k request waits, a short priority-10 request arrives: all 200, the short one ends
           before the waiter; MG_PRIORITY=1: by priority, with no preemption (lesson 5); MG_PRIORITY=0 (prod's
           arrival order): by short-first (it may park the waiter's prefill)
  queue    ~178k prompt with 6 x ~20k queued behind it: every code found, 0 restarts / OOMs
  restore  an agent-style ~60k chat; the container restarts (GPU parks gone); the next turn restores from SSD (src disk,
           >= 90% cached, TTFT < half the cold one, answers still right); 3 more agent turns restore from the GPU
  needle   a ~1M-token haystack streamed through the gateway (cold prefill ~15 min: the gateway's pings must keep the
           longest byte gap < 60 s), 2 code words at 2 depths; a second question restores the haystack
Estimates: image 1, gateway 3, video 1, vip 2, queue 2, restore 6, needle 17: ~32 min.

  python deploy/window_c.py [--steps a,b] [--list]
Env (window_c.sh sets them): MG_URL (http://127.0.0.1:30401), GATEWAY (the private one, http://127.0.0.1:4401; key
LITELLM_MASTER_KEY from the environment, window_c.sh's throwaway, never printed), GATEWAY_MODEL (default: the first
non-embedding model the gateway lists), MG_CONTAINER (musegine-wc-musegine-1), MG_PRIORITY (as the container got it; default 0), MG_MODEL (tokenizer dir)."""
import argparse
import base64
import io
import json
import os
import random
import re
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PROJECT = os.path.dirname(ROOT)
sys.path.insert(0, ROOT)
URL = os.environ.get('MG_URL', 'http://127.0.0.1:30401')
GW = os.environ.get('GATEWAY', 'http://127.0.0.1:4401')  # never prod's :4000
CONTAINER = os.environ.get('MG_CONTAINER', 'musegine-wc-musegine-1')
MODEL_DIR = os.environ.get('MG_MODEL', os.path.join(PROJECT, 'models', 'Muse-Glimmer-1.5-30B-NVFP4'))
LOW = dict(temperature=0, reasoning_effort='low')  # (effort low: the model has no "off"; reasoning comes first)
STEPS, WARN = {}, []
W = {'type': 'object', 'properties': {'city': {'type': 'string'}, 'days': {'type': 'integer'}},
     'required': ['city', 'days'], 'additionalProperties': False}
CITY = {'type': 'object', 'properties': {'city': {'type': 'string'}, 'population_millions': {'type': 'number'}},
        'required': ['city', 'population_millions'], 'additionalProperties': False}
ASK_WEATHER = "What's the weather in Paris for the next 2 days? Use the tool."
ASK_CITY = 'Give the capital of France and its rough metro population in millions.'


class Fail(Exception):
    pass


def step(est):
    def deco(f):
        STEPS[f.__name__.lstrip('_')] = (f, est, f.__doc__.strip().split('\n')[0])
        return f
    return deco


def check(ok, msg):
    log(('  PASS ' if ok else '  FAIL ') + msg)
    if not ok:
        raise Fail(msg)


def warn(ok, msg):
    log(('  PASS ' if ok else '  WARN ') + msg)
    if not ok:
        WARN.append(msg)


def log(*a):
    print(time.strftime('%H:%M:%S'), *a, flush=True)


# ------------------------------------------------------------------------------------------------ HTTP
def key():
    if os.environ.get('LITELLM_MASTER_KEY'):
        return os.environ['LITELLM_MASTER_KEY']
    raise Fail('LITELLM_MASTER_KEY not set: run through deploy/window_c.sh (the private gateway\'s key)')


def req(path, body=None, gw=False, anthropic=False):
    h = {'Content-Type': 'application/json'}
    if gw:
        h.update({'x-api-key': key(), 'anthropic-version': '2023-06-01'} if anthropic else
                 {'Authorization': 'Bearer ' + key()})
    elif anthropic:
        h['anthropic-version'] = '2023-06-01'
    return urllib.request.Request((GW if gw else URL) + path, json.dumps(body).encode() if body is not None else None, h)


def post(path, body, gw=False, anthropic=False, timeout=3600):
    """-> (status, json or text, seconds)."""
    t0 = time.time()
    try:
        with urllib.request.urlopen(req(path, body, gw, anthropic), timeout=timeout) as r:
            raw, st = r.read(), r.status
    except urllib.error.HTTPError as e:
        raw, st = e.read(), e.code
    except OSError as e:
        return -1, repr(e), time.time() - t0
    try:
        return st, json.loads(raw), time.time() - t0
    except ValueError:
        return st, raw.decode('utf-8', 'replace')[:500], time.time() - t0


def stream(path, body, gw=False, anthropic=False, timeout=3600):
    """SSE -> (status, [(event name or None, data dict)], max byte gap s, seconds to the first data event)."""
    t0 = last = time.time()
    gap, first, out, ev = 0.0, None, [], None
    try:
        with urllib.request.urlopen(req(path, body, gw, anthropic), timeout=timeout) as r:
            for line in r:
                now = time.time()
                gap, last = max(gap, now - last), now
                line = line.decode('utf-8', 'replace').rstrip('\n')
                if line.startswith('event: '):
                    ev = line[7:].strip()
                elif line.startswith('data: ') and line[6:].strip() != '[DONE]':
                    try:
                        d = json.loads(line[6:])
                    except ValueError:
                        continue
                    first = first if first is not None else now - t0
                    out.append((ev, d))
            return r.status, out, gap, first
    except urllib.error.HTTPError as e:
        return e.code, [(None, {'error': e.read().decode('utf-8', 'replace')[:300]})], gap, first
    except OSError as e:
        return -1, [(None, {'error': repr(e)})], gap, first


def chat(content, mt=2048, gw=False, model='m', **kw):
    msgs = content if isinstance(content, list) and content and 'role' in content[0] else \
        [{'role': 'user', 'content': content}]
    return post('/v1/chat/completions', dict(dict(model=model, messages=msgs, max_tokens=mt, **LOW), **kw), gw)


def text_of(js):
    try:
        return js['choices'][0]['message']['content'] or ''
    except (KeyError, IndexError, TypeError):
        return ''


def metric(name):
    try:
        raw = urllib.request.urlopen(URL + '/metrics', timeout=10).read().decode()
    except OSError:
        return None
    m = re.search(rf'^musegine_{name}(?:_total)? ([-\d.e+]+)$', raw, re.M)
    return float(m.group(1)) if m else None


def restarts():
    return subprocess.run(['docker', 'inspect', '-f', '{{.RestartCount}}', CONTAINER], capture_output=True,
                          text=True).stdout.strip()


class Vram:
    """Free VRAM (nvidia-smi: used vs total, MiB) sampled every 0.5 s for the whole window; .low = the floor."""
    def __init__(self):
        self.low = float('inf')
        threading.Thread(target=self.run, daemon=True).start()

    def run(self):
        while True:
            try:
                o = subprocess.run(['nvidia-smi', '--query-gpu=memory.used,memory.total', '--format=csv,noheader,nounits'],
                                   capture_output=True, text=True, timeout=10).stdout.split(',')
                self.low = min(self.low, int(o[1]) - int(o[0]))
            except (OSError, ValueError, IndexError, subprocess.SubprocessError):
                pass
            time.sleep(0.5)


VRAM = None


def parallel(fns):
    out, th = [None] * len(fns), []
    for i, f in enumerate(fns):
        th.append(threading.Thread(target=lambda i=i, f=f: out.__setitem__(i, f())))
        th[-1].start()
    for t in th:
        t.join()
    return out


# ------------------------------------------------------------------------------------------------ prompts
_tok = None


def tok():
    global _tok
    if _tok is None:
        from chat.tok import Tok
        _tok = Tok(MODEL_DIR)
    return _tok


def codes_doc(tag, n, needles=4):
    """~n tokens of station records with `needles` access codes spread through it; -> (text, {name: code}).
    `tag` makes it unique from its first token (nothing shared between runs)."""
    line = lambda i: f'{tag} record {i:06d}: sensor {i * 37 % 991} read {i * 7919 % 100003} at tick {i * 13 % 86400}, status nominal.'  # noqa: E731
    per = len(tok().encode('\n'.join(line(i) for i in range(200)))) / 200
    lines, codes = [f'Session {tag}. Archive of station records follows.'], {}
    count = int(n / per)
    every = max(1, count // max(1, needles))
    for i in range(count):
        if i % every == every // 2 and len(codes) < needles:
            name = f'vault-{tag}-{len(codes)}'
            codes[name] = str(random.Random(f'{tag}{i}').randrange(100000, 999999))
            lines.append(f'IMPORTANT: the access code for {name} is {codes[name]}.')
        lines.append(line(i))
    return '\n'.join(lines), codes


def ask(codes):
    return ('\n\nList the access code for each of these, one per line as `name = code`, nothing else:\n'
            + '\n'.join(codes))


def score(text, codes):
    got = dict(re.findall(r'(vault-[\w-]+)\s*=\s*`?(\d+)', text or ''))
    return sum(got.get(k) == v for k, v in codes.items())


def jpeg_with_code(code, n=4096):
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new('RGB', (n, n), 'white')
    d = ImageDraw.Draw(im)
    d.text((n // 10, n // 2 - 200), f'LOCKER CODE: {code}', fill='black', font=ImageFont.load_default(size=n // 14))
    b = io.BytesIO()
    im.save(b, 'JPEG', quality=90)
    return 'data:image/jpeg;base64,' + base64.b64encode(b.getvalue()).decode()


def gw_model():
    if os.environ.get('GATEWAY_MODEL'):
        return os.environ['GATEWAY_MODEL']
    return gw_models()[0]


def gw_models():
    with urllib.request.urlopen(req('/v1/models', None, gw=True), timeout=30) as r:
        js = json.load(r)
    names = [m['id'] for m in js.get('data', []) if 'embed' not in m['id']]
    if not names:
        raise Fail('the gateway lists no chat model')
    return names


# ------------------------------------------------------------------------------------------------ steps
@step(1)
def image():
    """Max image (read a code) + json_schema right after, through the gateway; free VRAM >= 300 MiB."""
    m = gw_model()
    code = f'{random.randrange(1000, 9999)}-Q{random.randrange(10, 99)}K'
    st, js, dt = chat([{'type': 'image_url', 'image_url': {'url': jpeg_with_code(code)}},
                       {'type': 'text', 'text': 'What is the locker code written in this image? Answer with the code only.'}],
                      gw=True, model=m)
    check(st == 200, f'4096x4096 image via the gateway: status {st} in {dt:.1f} s {str(js)[:200] if st != 200 else ""}')
    check(code in text_of(js).replace(' ', ''), f'image read: want {code}, got {text_of(js).strip()[:60]!r}')
    st, js, dt = chat(ASK_CITY, gw=True, model=m, response_format={
        'type': 'json_schema', 'json_schema': {'name': 'c', 'schema': CITY, 'strict': True}})
    try:
        d = json.loads(text_of(js))
        ok = d['city'].lower() == 'paris' and isinstance(d['population_millions'], (int, float))
    except (ValueError, KeyError, TypeError, AttributeError):
        ok = False
    check(st == 200 and ok, f'json_schema right after the image: {text_of(js).strip()[:80]!r}')
    check(VRAM.low >= 300, f'free VRAM floor {VRAM.low} MiB (>= 300)')


def oa_tool():
    return {'type': 'function', 'function': {'name': 'get_weather', 'description': 'Weather forecast.', 'parameters': W}}


def args_ok(s):
    try:
        a = json.loads(s) if isinstance(s, str) else s
        return 'paris' in str(a.get('city', '')).lower()
    except (ValueError, AttributeError):
        return False


def anthropic_body(model, stream_, **kw):
    return dict(dict(model=model, max_tokens=4096, stream=stream_, temperature=0,
                     messages=[{'role': 'user', 'content': ASK_WEATHER}]), **kw)


def anthropic_tool():
    return {'name': 'get_weather', 'description': 'Weather forecast.', 'input_schema': W}


def anthropic_sse(evs):
    """Anthropic SSE events -> (event names, {block index: type}, tool inputs json text, text)."""
    names, blocks, tool, text = [], {}, {}, []
    for ev, d in evs:
        names.append(ev or d.get('type'))
        if d.get('type') == 'content_block_start':
            blocks[d['index']] = d['content_block']['type']
        elif d.get('type') == 'content_block_delta':
            dl = d['delta']
            if dl.get('type') == 'input_json_delta':
                tool[d['index']] = tool.get(d['index'], '') + dl.get('partial_json', '')
            elif dl.get('type') == 'text_delta':
                text.append(dl.get('text', ''))
    return names, blocks, tool, ''.join(text)


def anthropic_checks(gw, model, where):
    """Tools (forced, streamed input), plain text, json_schema (output_config.format) over /v1/messages."""
    st, evs, _, _ = stream('/v1/messages', anthropic_body(model, True, tools=[anthropic_tool()],
                                                          tool_choice={'type': 'any'}), gw=gw, anthropic=True)
    names, blocks, tool, _ = anthropic_sse(evs)
    ok = st == 200 and 'message_start' in names and 'message_stop' in names and 'tool_use' in blocks.values() \
        and any(args_ok(t) for t in tool.values())
    check(ok, f'{where} /v1/messages stream + tools: status {st}, blocks {sorted(set(blocks.values()))}, '
              f'input {list(tool.values())[:1]} {str(evs[-1:])[:200] if st != 200 else ""}')
    st, js, _ = post('/v1/messages', dict(model=model, max_tokens=2048, temperature=0, messages=[
        {'role': 'user', 'content': ASK_CITY}], output_config={'format': {'type': 'json_schema', 'schema': CITY}}),
        gw=gw, anthropic=True)
    text = ''.join(b.get('text', '') for b in (js.get('content') or []) if b.get('type') == 'text') \
        if isinstance(js, dict) else ''
    try:
        ok = st == 200 and json.loads(text)['city'].lower() == 'paris'
    except (ValueError, KeyError, TypeError, AttributeError):
        ok = False
    (warn if gw else check)(ok, f'{where} /v1/messages json_schema (output_config.format): status {st} {text[:80]!r}'
                            + (' (the gateway bridge may not map it)' if gw else ''))


@step(3)
def gateway():
    """Both API families through the gateway: tools, streaming, json_schema; native /v1/messages on the engine."""
    m = gw_model()
    for name in gw_models():
        st, js, dt = chat('Say OK.', mt=1024, gw=True, model=name)
        check(st == 200 and text_of(js).strip(), f'gateway model {name}: short chat {text_of(js).strip()[:30]!r}')
    # OpenAI chat: forced tool call, streamed arguments
    st, evs, _, _ = stream('/v1/chat/completions', dict(model=m, messages=[{'role': 'user', 'content': ASK_WEATHER}],
                                                        max_tokens=2048, stream=True, tools=[oa_tool()],
                                                        tool_choice='required', **LOW), gw=True)
    calls, fin = {}, None
    for _, d in evs:
        for c in d.get('choices') or []:
            for tc in (c.get('delta') or {}).get('tool_calls') or []:
                e = calls.setdefault(tc.get('index', 0), {'name': '', 'args': ''})
                e['name'] += (tc.get('function') or {}).get('name') or ''
                e['args'] += (tc.get('function') or {}).get('arguments') or ''
            fin = c.get('finish_reason') or fin
    check(st == 200 and calls and calls[0]['name'] == 'get_weather' and args_ok(calls[0]['args']) and fin == 'tool_calls',
          f'chat stream + tools: status {st}, calls {calls}, finish {fin}')
    # OpenAI chat: streamed text with usage
    st, evs, _, _ = stream('/v1/chat/completions', dict(model=m, messages=[{'role': 'user', 'content': 'Count to five.'}],
                                                        max_tokens=1024, stream=True,
                                                        stream_options={'include_usage': True}, **LOW), gw=True)
    text = ''.join((c.get('delta') or {}).get('content') or '' for _, d in evs for c in d.get('choices') or [])
    check(st == 200 and text.strip() and any(d.get('usage') for _, d in evs),
          f'chat stream + usage: {text.strip()[:40]!r}')
    # OpenAI chat: json_schema
    st, js, _ = chat(ASK_CITY, gw=True, model=m, response_format={
        'type': 'json_schema', 'json_schema': {'name': 'c', 'schema': CITY, 'strict': True}})
    try:
        ok = st == 200 and json.loads(text_of(js))['city'].lower() == 'paris'
    except (ValueError, KeyError, TypeError, AttributeError):
        ok = False
    check(ok, f'chat json_schema: {text_of(js)[:80]!r}')
    # Responses: forced tool, streamed; a hosted tool declared next to it is dropped (qwengine prod's behaviour)
    st, evs, _, _ = stream('/v1/responses', dict(model=m, input=ASK_WEATHER, stream=True, max_output_tokens=2048,
                                                 temperature=0, reasoning={'effort': 'low'}, tool_choice='required',
                                                 tools=[dict(oa_tool()['function'], type='function'),
                                                        {'type': 'web_search_preview'}]), gw=True)
    done = next((d['response'] for _, d in evs if d.get('type') in ('response.completed', 'response.incomplete')), {})
    fc = [o for o in done.get('output') or [] if o.get('type') == 'function_call']
    check(st == 200 and fc and fc[0]['name'] == 'get_weather' and args_ok(fc[0]['arguments']),
          f'responses stream + tools (+ web_search_preview declared): status {st}, calls {fc[:1]} '
          f'{str(evs[-1:])[:200] if not fc else ""}')
    st, js, _ = post('/v1/responses', dict(model=m, input=ASK_CITY, max_output_tokens=2048, temperature=0,
                                           reasoning={'effort': 'low'}, text={'format': {
                                               'type': 'json_schema', 'name': 'c', 'schema': CITY, 'strict': True}}), gw=True)
    out = ''.join(p.get('text', '') for o in (js.get('output') or [] if isinstance(js, dict) else [])
                  if o.get('type') == 'message' for p in o.get('content') or [])
    try:
        ok = st == 200 and json.loads(out)['city'].lower() == 'paris'
    except (ValueError, KeyError, TypeError, AttributeError):
        ok = False
    check(ok, f'responses json_schema: status {st} {out[:80]!r}')
    # Anthropic through the gateway: Claude-Code-shaped (thinking budget, top_k, stop_sequences, system, a hosted
    # web search declared), then tools / json_schema
    st, evs, _, _ = stream('/v1/messages', anthropic_body(
        m, True, system='You are a helpful assistant.', top_k=40, stop_sequences=['XYZZY'],
        thinking={'type': 'enabled', 'budget_tokens': 1024},
        messages=[{'role': 'user', 'content': 'Say OK.'}],
        tools=[{'type': 'web_search_20250305', 'name': 'web_search', 'max_uses': 1}]), gw=True, anthropic=True)
    names, blocks, _, text = anthropic_sse(evs)
    check(st == 200 and text.strip() and 'message_stop' in names,
          f'gateway /v1/messages Claude-Code-shaped: status {st}, blocks {sorted(set(blocks.values()))}, {text[:40]!r} '
          f'{str(evs[-1:])[:200] if st != 200 else ""}')
    anthropic_checks(True, m, 'gateway')
    anthropic_checks(False, 'm', 'engine-native')


@step(1)
def video():
    """A 5-minute video: 200, TTFT <= 35 s; through the gateway: WARN only."""
    with tempfile.TemporaryDirectory() as d:
        vid = os.path.join(d, 'v.mp4')
        subprocess.run(['ffmpeg', '-v', 'error', '-f', 'lavfi', '-i', 'testsrc=size=640x360:rate=4', '-t', '300',
                        '-pix_fmt', 'yuv420p', vid], check=True)
        with open(vid, 'rb') as f:
            url = 'data:video/mp4;base64,' + base64.b64encode(f.read()).decode()
    part = [{'type': 'video_url', 'video_url': {'url': url}}, {'type': 'text', 'text': 'What is shown?'}]
    st, js, dt = post('/v1/chat/completions', dict(model='m', messages=[{'role': 'user', 'content': part}],
                                                   max_tokens=1, temperature=0))
    n = (js.get('usage') or {}).get('prompt_tokens') if isinstance(js, dict) else None
    check(st == 200 and dt <= 35, f'300 s video: status {st}, {n} prompt tokens, {dt:.1f} s (<= 35)')
    st, js, dt = chat(part, mt=1024, gw=True, model=gw_model())
    warn(st == 200 and text_of(js).strip(), f'300 s video through the gateway: status {st} {text_of(js).strip()[:60]!r}')


@step(2)
def vip():
    """A VIP while busy: 60k prefill + 20k waiter + a short priority-10 request ends first."""
    prio = os.environ.get('MG_PRIORITY', '0') == '1'
    p0, done, tag = metric('preemptions'), {}, str(int(time.time()))

    def go(name, n, pr, delay):
        time.sleep(delay)
        doc, _ = codes_doc(name + tag, n, 0)
        t0 = time.time()
        st, js, _ = chat(doc + '\n\nReply OK.', mt=256, priority=pr)
        done[name] = time.time()
        u = js.get('usage', {}) if isinstance(js, dict) else {}
        log(f'  {name}: start +{t0 - T0:.1f} s, done +{done[name] - T0:.1f} s, '
            f'prompt {u.get("prompt_tokens")}, out {u.get("completion_tokens")}')
        return st
    T0 = time.time()
    sts = parallel([lambda: go('long', 61440, 0, 0), lambda: go('wait', 20480, 0, 0.5),
                    lambda: go('vip', 200, 10, 1.0)])
    check(all(s == 200 for s in sts), f'statuses {sts}')
    pre = metric('preemptions') - p0
    if prio:  # lesson 5: priority orders the queue, never pauses running work
        check(pre == 0, 'no running prefill / decode was preempted')
    else:     # prod's arrival order: the short request still overtakes the 20k one by short-first (same level)
        log(f'  info: preemptions +{pre:.0f} (MG_PRIORITY=0: short-first may park the 20k prefill for the short one)')
    order = 'before' if done['vip'] < done['wait'] else 'after'
    check(order == 'before', f'the short VIP finished {order} the earlier 20k waiter (MG_PRIORITY={int(prio)})')


@step(2)
def queue():
    """~178k prompt with 6 x ~20k queued behind it: every code found, 0 restarts / OOMs."""
    r0, o0, res, tag = restarts(), metric('ooms'), {}, str(int(time.time()))

    def run(name, n):
        doc, codes = codes_doc(name + tag, n)
        st, js, dt = chat(doc + ask(codes))
        res[name] = (st, score(text_of(js), codes), len(codes), dt, (js.get('usage') or {}).get('prompt_tokens')
                     if isinstance(js, dict) else None)
    th = [threading.Thread(target=run, args=('big', 178000))]
    th[0].start()
    time.sleep(3)
    for i in range(6):
        th.append(threading.Thread(target=run, args=(f'q{i}', 20000)))
        th[-1].start()
        time.sleep(0.3)
    for t in th:
        t.join()
    for k in sorted(res):
        st, got, n, dt, pt = res[k]
        check(st == 200 and got == n, f'{k}: status {st}, codes {got}/{n}, prompt {pt}, {dt:.0f} s')
    check(restarts() == r0 and metric('ooms') == o0, f'no restart, no OOM (restarts {restarts()}, ooms {metric("ooms")})')
    check(VRAM.low >= 300, f'free VRAM floor {VRAM.low} MiB (>= 300)')


def turn(msgs):
    st, js, dt = chat(msgs, timings=True)
    tm = (js.get('timings') or [{}])[0] if isinstance(js, dict) else {}
    return st, text_of(js), tm, (js.get('usage') or {}).get('prompt_tokens', 0) if isinstance(js, dict) else 0


@step(6)
def restore():
    """Agent turns: ~60k chat, container restart, the next turn restores from SSD; 3 more from the GPU."""
    tag = 'main' + str(int(time.time()))
    doc, codes = codes_doc(tag, 60000, 8)
    msgs = [{'role': 'user', 'content': doc + '\n\nRead this archive.'},
            {'role': 'assistant', 'content': 'I have read the archive.'}, {'role': 'user', 'content': ask(codes)}]
    st, text, tm, pt = turn(msgs)
    check(st == 200 and score(text, codes) == len(codes),
          f'cold: codes {score(text, codes)}/{len(codes)}, prompt {pt}, TTFT {tm.get("ttft_s")} s, src {tm.get("src")}')
    cold = tm.get('ttft_s') or 0
    time.sleep(15)  # (the snapshot writes are asynchronous)
    log('  restarting the container: GPU parks are gone, the SSD cache stays')
    subprocess.run(['docker', 'restart', '-t', '60', CONTAINER], check=True, capture_output=True)
    for _ in range(120):
        try:
            if json.load(urllib.request.urlopen(URL + '/health', timeout=5)).get('ok'):
                break
        except (OSError, ValueError):
            pass
        time.sleep(5)
    else:
        raise Fail('not healthy 10 min after the restart')
    d0 = metric('disk_restores') or 0
    msgs += [{'role': 'assistant', 'content': text}, {'role': 'user', 'content': 'List them again, same format.'}]
    st, text, tm, pt = turn(msgs)
    log(f'  SSD turn: TTFT {tm.get("ttft_s")} s (cold {cold:.2f}), cached {tm.get("cached_tokens")} of {pt}, '
        f'src {tm.get("src")}, disk restores +{(metric("disk_restores") or 0) - d0:.0f}')
    check(st == 200 and score(text, codes) == len(codes), f'SSD turn answers: codes {score(text, codes)}/{len(codes)}')
    check(tm.get('src') == 'disk' and (tm.get('cached_tokens') or 0) >= 0.9 * pt,
          f'restored from SSD: src {tm.get("src")}, cached {tm.get("cached_tokens")} of {pt} (>= 90%)')
    check((tm.get('ttft_s') or 1e9) < 0.5 * cold, f'SSD turn TTFT {tm.get("ttft_s")} s < half of cold {cold:.2f} s')
    for t in range(3):
        msgs += [{'role': 'assistant', 'content': text},
                 {'role': 'user', 'content': codes_doc(f'tool{t}{tag}', 1500, 0)[0] + '\n\nReply OK.'}]
        prev = pt
        st, text, tm, pt = turn(msgs)
        log(f'  agent turn {t + 3}: prompt {pt}, cached {tm.get("cached_tokens")}, TTFT {tm.get("ttft_s")} s, '
            f'src {tm.get("src")}')
        check(st == 200 and (tm.get('cached_tokens') or 0) >= prev, f'agent turn {t + 3} restored its previous turn '
                                                                    f'(cached {tm.get("cached_tokens")} >= {prev})')


@step(17)
def needle():
    """~1M-token haystack streamed through the gateway (byte gap < 60 s), 2 code words; the 2nd question restores."""
    t = tok()
    from tests.gpu_window_b import filler
    words = (f'KESTREL-{random.randrange(1000, 9999)}', f'MARLIN-{random.randrange(1000, 9999)}')
    hay = t.decode(filler(t, 1_000_000, int(time.time()), needles=[(0.2, f'The first code word is {words[0]}.'),
                                                                   (0.7, f'The second code word is {words[1]}.')]))
    msgs = lambda q: [{'role': 'user', 'content': hay}, {'role': 'assistant', 'content': 'I have read it.'},  # noqa
                      {'role': 'user', 'content': q}]
    q = lambda w: f'What is the {w} code word? Answer with the code word only.'  # noqa: E731
    t0 = time.time()
    st, evs, gap, _ = stream('/v1/chat/completions', dict(model=gw_model(), messages=msgs(q('first')), max_tokens=1024,
                                                          stream=True, stream_options={'include_usage': True}, **LOW),
                             gw=True, timeout=3600)
    text = ''.join((c.get('delta') or {}).get('content') or '' for _, d in evs for c in d.get('choices') or [])
    usage = next((d['usage'] for _, d in evs if d.get('usage')), {})
    log(f'  haystack {usage.get("prompt_tokens")} tokens, cold via the gateway in {time.time() - t0:.0f} s, '
        f'longest byte gap {gap:.0f} s')
    check(st == 200 and words[0] in text, f'first code word: {text.strip()[:60]!r} {str(evs[-1:])[:200] if st != 200 else ""}')
    check(gap < 60, f'longest silence on the gateway stream {gap:.0f} s (< 60: Cloudflare cuts at 100)')
    st, js, dt = chat(msgs(q('second')), mt=1024)
    cached = ((js.get('usage') or {}).get('prompt_tokens_details') or {}).get('cached_tokens', 0) \
        if isinstance(js, dict) else 0
    check(st == 200 and words[1] in text_of(js), f'second code word: {text_of(js).strip()[:60]!r} in {dt:.1f} s')
    check(cached >= (usage.get('prompt_tokens') or 0) - 2048, f'the haystack was restored (cached {cached})')


def main():
    global VRAM
    ap = argparse.ArgumentParser()
    ap.add_argument('--list', action='store_true')
    ap.add_argument('--steps', default=','.join(STEPS))
    a = ap.parse_args()
    if a.list:
        for name, (_, est, doc) in STEPS.items():
            print(f'{name:8s} ~{est:2d} min  {doc}')
        print(f'total ~{sum(e for _, e, _ in STEPS.values())} min')
        return 0
    want = [s for s in a.steps.split(',') if s]
    bad = [s for s in want if s not in STEPS]
    if bad:
        print(f'unknown steps {bad}; --list')
        return 2
    VRAM = Vram()
    t0, r0 = time.time(), restarts()
    log(f'window C: steps {want}; container {CONTAINER} restarts {r0}')
    try:
        for name in want:
            t1 = time.time()
            log(f'== {name}: {STEPS[name][2]}')
            STEPS[name][0]()
            log(f'   {name} passed in {time.time() - t1:.0f} s')
    except Fail as e:
        print(f'\nWINDOW C FAILED: {e}', flush=True)
        return 1
    log(f'WINDOW C PASSED in {(time.time() - t0) / 60:.1f} min; free VRAM floor {VRAM.low} MiB; '
        f'OOMs {metric("ooms")}, errors {metric("errors")}')
    for w in WARN:
        log(f'  warn: {w}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
