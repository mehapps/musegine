"""Phase 1, CPU, tokenizer only: grammar.py masks (random logits + masks -> always valid output) and Request.feed
(parser events, stop strings, max_tokens, logprobs, streamed tool calls, never an empty call, tool-search injection),
cache_keys over media spans."""
import json
import os

import pytest
import torch

import grammar as G
from chat.tok import EOM, EOS, EOT, START, Tok
from engine_api import Media, Prompt, Request, Sampling, cache_keys

MODEL = os.path.join(os.environ.get('MG_MODELS', os.path.expanduser('~/llm/models')), 'Muse-Glimmer-1.5-30B-NVFP4')
pytestmark = pytest.mark.skipif(not os.path.isdir(MODEL), reason='checkpoint not downloaded')
W = {'type': 'object', 'properties': {'city': {'type': 'string'}, 'days': {'type': 'integer'}}, 'required': ['city']}
BASH = {'type': 'object', 'properties': {'command': {'type': 'string'}, 'timeout': {'type': 'number'},
                                         'mode': {'type': 'string', 'enum': ['fast', 'slow']}}, 'required': ['command']}
SCHEMA = {'type': 'object', 'properties': {'city': {'type': 'string'}, 'pop': {'type': 'number'}},
          'required': ['city', 'pop'], 'additionalProperties': False}


@pytest.fixture(scope='module')
def tok():
    return Tok(MODEL)


def call_text(name, args):
    from chat.render import render_atem
    return render_atem({'function': {'name': name, 'arguments': args}})


def drive(tok, c, text):
    for t in tok.encode(text):
        assert c.allows(t), (tok.decode([t]), c.state, c.kind)
        c.accept(t)


def sample_run(tok, c, seed, bias, steps=600):
    """Random logits (+ bias(lg, ids)), masked, sampled until the turn ends. -> ids."""
    g, ids = torch.Generator().manual_seed(seed), []
    for _ in range(steps):
        lg = torch.randn(G.VOCAB, generator=g) * 3
        bias(lg, ids)
        G.apply(lg, c.mask())
        t = int(torch.softmax(lg, -1).multinomial(1, generator=g))
        c.accept(t)
        ids.append(t)
        if c.done:
            return ids
    raise AssertionError('turn did not end: ' + tok.decode(ids)[-300:])


def test_bits(tok):
    a = torch.rand(G.VOCAB) > 0.5
    assert torch.equal(G.unpack(G.pack(a)), a) and G.WORDS * 32 == G.VOCAB == 202048
    b = G.const_bits(only=(5, EOT))
    assert G.allowed(b, 5) and G.allowed(b, EOT) and not G.allowed(b, 6)
    row = torch.zeros(G.VOCAB)
    G.apply(row, G.const_bits(ban=(EOM,)))
    assert row[EOM] == float('-inf') and torch.isfinite(row).sum() == G.VOCAB - 1


def test_no_constraint(tok):
    assert G.compile_turn(tok) is None and G.compile_turn(tok, {}, 'auto') is None


def test_auto_lazy(tok):
    """tool_choice auto: reasoning / text bodies untouched; the header names only declared recipients; a call is held
    to its schema; after it the turn can end."""
    c = G.Turn(G.compile_turn(tok, {'get_weather': W}, 'auto'))
    drive(tok, c, ' to=self<|message|>')
    assert c.mask() is None  # free reasoning (lesson 6: never banned)
    drive(tok, c, 'Let me check <b>.<|eom|><|start|>assistant to=commentary<|message|>One sec.<|eom|>')
    drive(tok, c, '<|start|>assistant to=get_')
    assert not c.allows(tok.encode('time')[0]) and c.allows(tok.encode('weather')[0])
    drive(tok, c, 'weather<|message|>')
    body = call_text('get_weather', {'days': 3, 'city': 'Paris'})  # (any order)
    drive(tok, c, body)
    assert c.allows(EOM) and c.allows(EOT)
    drive(tok, c, '<|eot|>')
    assert c.done
    c = G.Turn(G.compile_turn(tok, {'get_weather': W}, 'auto'))
    drive(tok, c, ' to=user<|message|>')
    assert c.mask() is None
    drive(tok, c, 'Plain answer.<|eot|>')
    assert c.done


def test_call_schema(tok):
    c = G.Turn(G.compile_turn(tok, {'Bash': BASH}, 'auto'))
    drive(tok, c, ' to=Bash<|message|><atem:function_calls>\n<atem:invoke name="Bash">\n')
    m = c.m
    assert not m.accept_string('<atem:parameter name="timeout_ms">')  # additionalProperties false (template default)
    assert m.accept_string('<atem:parameter name="mode">fast</atem:parameter>\n')
    assert not m.accept_string('<atem:parameter name="mode">')  # each parameter once (<= 4: exact any-order)
    assert not m.accept_string('</atem:invoke>')  # required `command` missing
    assert m.accept_string('<atem:parameter name="command">ls <a> | "x"\n</atem:parameter>\n</atem:invoke>\n'
                           '</atem:function_calls>')
    c = G.Turn(G.compile_turn(tok, {'Bash': BASH}, 'auto'))
    drive(tok, c, ' to=Bash<|message|><atem:function_calls>\n<atem:invoke name="Bash">\n<atem:parameter name="mode">')
    assert not c.m.accept_string('medium<')
    c = G.Turn(G.compile_turn(tok, {'Bash': BASH}, 'auto'))
    drive(tok, c, ' to=Bash<|message|><atem:function_calls>\n<atem:invoke name="Bash">\n<atem:parameter name="timeout">')
    assert not c.m.accept_string('"30"') and not c.allows(EOT)
    many = {'type': 'object', 'properties': {f'p{i}': {'type': 'string'} for i in range(6)}}
    c = G.Turn(G.compile_turn(tok, {'m': many}, 'auto'))  # > 4 parameters: any order, any count
    drive(tok, c, ' to=m<|message|>' + call_text('m', {'p5': 'a', 'p0': 'b'}) + '<|eot|>')


def test_raw_value_cannot_contain_close_or_specials(tok):
    c = G.Turn(G.compile_turn(tok, {'Bash': BASH}, 'auto'))
    drive(tok, c, ' to=Bash<|message|><atem:function_calls>\n<atem:invoke name="Bash">\n<atem:parameter name="command">')
    assert not c.allows(EOT) and not c.allows(EOM) and not c.allows(START)
    m = c.m
    assert not m.accept_string('a</atem:parameter>x')  # the closer ends the value; then only a parameter / </invoke>


def test_json_schema_random(tok):
    spec = G.compile_turn(tok, response_format={'type': 'json_schema', 'json_schema': {'schema': SCHEMA}})
    close = [tok.encode(s)[0] for s in ('"', '}', '1', '.', ',')]

    def bias(lg, ids):
        lg[close] += 12
    for seed in range(8):
        c = G.Turn(spec)
        drive(tok, c, ' to=self<|message|>reasoning is free<|eom|><|start|>assistant to=')
        assert not c.allows(tok.encode('comment')[0])  # (JSON mode: the visible text is the JSON alone)
        drive(tok, c, 'user<|message|>')
        ids = sample_run(tok, c, seed, bias)
        d = json.loads(tok.decode(ids[:-1]))
        assert set(d) == {'city', 'pop'} and isinstance(d['city'], str), d
        assert ids[-1] == EOT


def test_forced(tok):
    """required / named: reasoning allowed, then a call; EOS / EOT banned until it; named = one call then <|eot|>;
    the reasoning budget closes `self`."""
    tools = {'get_weather': W, 'now': {}}
    for choice in ('required', 'get_weather'):
        c = G.Turn(G.compile_turn(tok, tools, choice, max_tokens=200))
        drive(tok, c, ' to=self<|message|>I will')
        assert not c.allows(EOT) and not c.allows(EOS) and c.allows(EOM)
        drive(tok, c, ' call.<|eom|>')
        assert c.mask() is not None and not c.allows(EOT) and c.allows(START)
        drive(tok, c, '<|start|>assistant to=')
        assert not c.allows(tok.encode('user')[0])
        drive(tok, c, 'get_weather<|message|>' + call_text('get_weather', {'city': 'X'}))
        assert c.allows(EOT) and c.allows(EOM) == (choice == 'required')
    c = G.Turn(G.compile_turn(tok, tools, 'required', max_tokens=20))  # think_max = 10
    drive(tok, c, ' to=self<|message|>a' + ' a' * 9)
    assert c.reasoned >= 10 and [t for t in (EOM, EOT, 64) if c.allows(t)] == [EOM]
    drive(tok, c, '<|eom|><|start|>assistant to=')
    assert not c.allows(tok.encode('self')[0])


def test_forced_random(tok):
    CLOSE = tok.encode('</atem:parameter>\n</atem:invoke>\n</atem:function_calls>')

    def closer(lg, ids):  # the model "wants" to stop (EOT/EOS boosted); a value closes now and then
        lg[EOT] += 20
        lg[EOS] += 20
        k = next(k for k in range(len(CLOSE) - 1, -1, -1) if k == 0 or ids[-k:] == CLOSE[:k])
        lg[CLOSE[k]] += 40 if k else 8

    """Random logits that want to answer in text: the forced call always comes, valid."""
    for seed in range(4):
        c = G.Turn(G.compile_turn(tok, {'get_weather': W}, 'get_weather', max_tokens=300))
        drive(tok, c, ' to=self<|message|>x<|eom|><|start|>assistant to=get_weather<|message|>')
        ids = sample_run(tok, c, seed, closer)
        text = tok.decode(ids)
        from chat.parse import parse_tool_body
        name, args = parse_tool_body(text.removesuffix('<|eot|>'), W)
        assert name == 'get_weather' and isinstance(args['city'], str), text[-300:]


def test_none_and_max_calls(tok):
    c = G.Turn(G.compile_turn(tok, {'get_weather': W}, 'none'))
    drive(tok, c, ' to=')
    assert not c.allows(tok.encode('get')[0]) and c.allows(tok.encode('self')[0])
    c = G.Turn(G.compile_turn(tok, {'get_weather': W}, 'auto', parallel=False))
    drive(tok, c, ' to=get_weather<|message|>' + call_text('get_weather', {'city': 'X'}))
    assert not c.allows(EOM) and c.allows(EOT)  # parallel off: the turn ends after the call
    c = G.Turn(G.compile_turn(tok, {'get_weather': W}, 'auto', max_calls=2))
    drive(tok, c, ' to=get_weather<|message|>' + call_text('get_weather', {'city': 'X'}) + '<|eom|>')
    drive(tok, c, '<|start|>assistant to=get_weather<|message|>' + call_text('get_weather', {'city': 'Y'}))
    assert not c.allows(EOM)


def test_budget_only(tok):
    c = G.Turn(G.compile_turn(tok, think_budget=3))
    assert c.mask() is None
    drive(tok, c, ' to=self<|message|>')
    drive(tok, c, 'one two three')
    assert [t for t in (EOM, EOT, 64) if c.allows(t)] == [EOM]


def test_search_ends_turn(tok):
    from api import toolsearch
    spec = G.compile_turn(tok, {'get_weather': W}, 'auto', search=('tool_search', toolsearch.params('bm25')))
    c = G.Turn(spec)
    drive(tok, c, ' to=tool_search<|message|>' + call_text('tool_search', {'query': 'weather'}))
    assert c.allows(EOT) and not c.allows(EOM)
    c.accept(EOT)
    c.new_turn()
    drive(tok, c, ' to=get_weather<|message|>')


# ------------------------------------------------------------------------------------------------ Request.feed

def req(tok, tools=None, choice='auto', **kw):
    evs = []
    names = set(tools or ())
    spec = G.compile_turn(tok, tools, choice) if tools else None
    r = Request(Prompt([1, 2, 3]), tok, max_tokens=kw.pop('max_tokens', 1000), sp=kw.pop('sp', Sampling(seed=1)),
                cons=G.Turn(spec) if spec else None, schemas=tools or {}, names=names,
                emit=lambda k, v: evs.append(v), **kw)
    return r, evs


def feed(r, tok, text, info=None):
    for t in tok.encode(text):
        if not r.feed(t, info):
            break


def texts(evs, k):
    return ''.join(e[2] for e in evs if e[0] == 'text' and e[1] == k)


def test_feed_basic(tok):
    r, evs = req(tok)
    feed(r, tok, ' to=self<|message|>think<|eom|><|start|>assistant to=commentary<|message|>Wait.<|eom|>'
                 '<|start|>assistant to=user<|message|>Done<|eot|>')
    assert [e[:2] for e in evs if e[0] != 'text'] == [('open', 'reasoning'), ('close', 'reasoning'),
                                                      ('open', 'commentary'), ('close', 'commentary'),
                                                      ('open', 'answer'), ('close', 'answer')]
    assert texts(evs, 'reasoning') == 'think' and texts(evs, 'answer') == 'Done' and r.done
    assert r.stats['finish_reason'] == 'stop' and r.stats['reasoning_tokens'] == len(tok.encode('think'))


def test_stop_strings(tok):
    r, evs = req(tok, stop=['STOP', 'xyz'])
    feed(r, tok, ' to=self<|message|>no STOP here<|eom|><|start|>assistant to=user<|message|>abc ST')
    assert texts(evs, 'answer') == 'abc ' and not r.done  # 'ST' held back
    feed(r, tok, 'OP tail<|eot|>')
    assert texts(evs, 'reasoning') == 'no STOP here' and texts(evs, 'answer') == 'abc ' and r.done
    assert r.stats['stop_sequence'] == 'STOP' and r.stats['finish_reason'] == 'stop'
    r, evs = req(tok, stop=['zz'])
    feed(r, tok, ' to=user<|message|>ends with z<|eot|>')
    assert texts(evs, 'answer') == 'ends with z'  # held tail flushed at the close


def test_stop_ids_max_tokens_logprobs(tok):
    stop_id = tok.encode('!')[0]
    r, evs = req(tok, stop_ids=[stop_id])
    feed(r, tok, ' to=user<|message|>hi! more')
    assert r.done and texts(evs, 'answer') == 'hi' and r.stats['finish_reason'] == 'stop'
    r, evs = req(tok, max_tokens=6)
    feed(r, tok, ' to=user<|message|>one two three four five six')
    assert r.done and len(r.out) == 6 and r.stats['finish_reason'] == 'length' and ('close', 'answer') in evs
    r, evs = req(tok, sp=Sampling(seed=1, logprobs=2))
    feed(r, tok, ' to=self<|message|>x<|eom|><|start|>assistant to=user<|message|>a b<|eot|>', (-0.25, [(5, -0.25),
                                                                                                   (6, -2.0), (7, -3.0)]))
    lps = [x for e in evs if e[0] == 'text' and e[1] == 'answer' for x in e[3] or []]
    assert [x['token'] for x in lps] == ['a', ' b'] and all(len(x['top_logprobs']) == 2 and x['logprob'] == -0.25
                                                            for x in lps)
    r, _ = req(tok, sp=Sampling(seed=1, min_tokens=3))
    assert EOT in r.ban()
    feed(r, tok, ' to=user<|message|>')
    assert r.ban() == ()


def test_streamed_call(tok):
    tools = {'Bash': BASH}
    r, evs = req(tok, tools)
    args = {'command': 'ls -la\n"q" </x> é', 'timeout': 30, 'mode': 'fast'}
    feed(r, tok, ' to=Bash<|message|>' + call_text('Bash', args) + '<|eot|>')
    kinds = [e[0] for e in evs]
    assert kinds[0] == 'call_start' and kinds[-1] == 'call_end' and kinds.count('call_args') >= 3
    streamed = ''.join(e[1] for e in evs if e[0] == 'call_args')
    end = evs[-1][1]
    assert streamed == end['arguments'] and json.loads(streamed) == args == end['args'], (streamed, end)
    assert r.stats['tool_calls'] == [end] and r.done


def test_never_an_empty_call(tok):
    """A body that isn't a call of a declared tool comes out as text; a call cut short by max_tokens keeps what
    streamed (a named call, never a nameless one)."""
    r, evs = req(tok, {'Bash': BASH})
    r.cons = None  # (unconstrained: what an unparseable body does)
    feed(r, tok, ' to=Bash<|message|>oops, not a call<|eot|>')
    assert texts(evs, 'answer') == 'oops, not a call' and not r.stats['tool_calls']
    r, evs = req(tok, {'Bash': BASH})
    r.cons = None
    feed(r, tok, ' to=Other<|message|>' + call_text('Other', {'a': 1}) + '<|eot|>')
    assert not r.stats['tool_calls'] and '<atem:invoke name="Other">' in texts(evs, 'answer')
    full = ' to=Bash<|message|>' + call_text('Bash', {'command': 'ls', 'timeout': 5})
    k = len(tok.encode(' to=Bash<|message|>' + call_text('Bash', {'command': 'ls', 'timeout': 5}).split('<atem:parameter name="timeout">')[0])) + 2
    r, evs = req(tok, {'Bash': BASH}, max_tokens=k)
    feed(r, tok, full)
    assert r.stats['finish_reason'] == 'length' and r.stats['tool_calls'][0]['args'] == {'command': 'ls'}
    r, evs = req(tok, {'Bash': BASH}, max_tokens=5)
    feed(r, tok, full)
    assert not r.stats['tool_calls'] and not any(e[0].startswith('call') for e in evs)


def test_search_injection(tok):
    from api import toolsearch
    deferred = [('get_weather', {'name': 'get_weather', 'description': 'Weather forecast for a city', 'parameters': W}),
                ('send_mail', {'name': 'send_mail', 'description': 'Send an email', 'parameters': {}})]
    s = toolsearch.ToolSearch('bm25', deferred)
    assert s.run({'query': 'weather forecast'})[0] == ['get_weather']
    assert toolsearch.ToolSearch('regex', deferred).run({'pattern': 'mail|xyz'})[0] == ['send_mail']
    assert 'error' in toolsearch.ToolSearch('regex', deferred).run({'pattern': '('})[1]
    tools = {'get_weather': W}
    spec = G.compile_turn(tok, tools, 'auto', search=('tool_search', toolsearch.params('bm25')))
    evs = []
    r = Request(Prompt([1]), tok, max_tokens=500, cons=G.Turn(spec), schemas=dict(tools, tool_search={}),
                names={'get_weather', 'tool_search'}, search=s, emit=lambda k, v: evs.append(v))
    feed(r, tok, ' to=tool_search<|message|>' + call_text('tool_search', {'query': 'weather'}) + '<|eot|>')
    assert not r.done and evs[-1][0] == 'search' and evs[-1][2]['names'] == ['get_weather']
    text = tok.decode(r.pending)
    assert text.startswith('<|eot|><|start|>tool tool_search<|message|><tool_output name="tool_search">\nLoaded tools:')
    assert text.endswith('</tool_output><|eot|><|start|>assistant') and r.injected == len(r.pending) - 1
    feed(r, tok, ' to=get_weather<|message|>' + call_text('get_weather', {'city': 'Oslo'}) + '<|eot|>')
    assert r.done and [c['name'] for c in r.stats['tool_calls']] == ['get_weather']
    assert not any(e[0] == 'call_start' and e[1] == 'tool_search' for e in evs)


def test_cache_keys_video_spans():
    """Media keys cover the real placeholder runs: a video's stamps / separators between pair runs keep their ids."""
    ids = [9, 10, 7, 7, 7, 11, 12, 7, 7, 7, 13]  # VID_START-ish, stamp, 3 pads, separator, stamp, 3 pads, end
    m = Media('video', b'v', 1234, [(2, 3), (7, 3)], (2, 2, 2))
    k = cache_keys(Prompt(ids, [m]))
    assert k[:2] == [9, 10] and k[5:7] == [11, 12] and k[10] == 13
    assert k[2:5] == [-1 - (1234 + i) for i in range(3)] and k[7:10] == [-1 - (1234 + i) for i in range(3, 6)]
    m2 = Media('video', b'w', 99, [(2, 3), (7, 3)], (2, 2, 2))
    assert cache_keys(Prompt(ids, [m2]))[2] != k[2] and cache_keys(Prompt(ids, [m2]))[5] == k[5]


def test_raw_utf8(tok):
    evs = []
    r = Request(Prompt([1]), tok, max_tokens=50, raw=True, emit=lambda k, v: evs.append(v))
    feed(r, tok, 'é 🚀 日本語<|eot|>')
    assert ''.join(e[2] for e in evs if e[0] == 'text') == 'é 🚀 日本語' and r.stats['finish_reason'] == 'stop'


def test_draft_states(tok):
    """Host + tools spec: grammar.Drafts forks never move the request's Turn; jump() = the forced continuation (one-token
    masks, then xgrammar's forced string); spec.tree over grammar states never holds a refused node, follows a node
    with its one-token-mask run, and gram.states[i] is row i's state (the anchor, then each node after its path)."""
    import spec
    c = G.Turn(G.compile_turn(tok, {'get_weather': W}, 'get_weather', max_tokens=200))
    drive(tok, c, ' to=self<|message|>ok<|eom|>')
    g = G.Drafts(c)
    assert G.single(g.mask(g.root)) == START  # (strict: the next message must open)
    j = g.jump(g.root, 12)
    assert j[0] == START and c.state == 'gap' and len(j) >= 2
    want = tok.encode('<|start|>assistant to=get_weather<|message|>')
    assert j[:2] == want[:2], (tok.decode(j), tok.decode(want))
    assert g.jump(g.root, 12, exact=True) == [START]
    assert g.child(g.root, EOT) is None and g.child(g.root, START) is not None
    # a tree from a lattice whose row 0 holds refused candidates and START
    k = 6
    cand = torch.randint(1000, 90000, (k, 16), generator=torch.Generator().manual_seed(0))
    cand[0, 5] = START
    S = torch.randn(k, 16, 16, generator=torch.Generator().manual_seed(1))
    ids, par, dep = spec.tree(cand, S, 15, gram=g)
    assert len(g.states) == len(ids) + 1 and g.states[0] is g.root
    assert ids[0] == START and par[0] == -1
    for i, (t, p) in enumerate(zip(ids, par)):  # every node: allowed after its parent's state, states chain
        ps = g.states[p + 1]
        assert G.allowed(g.mask(ps), t) and g.child(ps, t) is g.states[i + 1]
        assert dep[i] == (0 if p < 0 else dep[p] + 1)
    assert c.state == 'gap' and c.m is None  # (the request's own Turn never moved)
    # unconstrained: the same lattice tree as without gram
    assert spec.tree(cand, S, 15) == spec.tree(cand, S, 15, gram=G.Drafts(G.Turn(G.compile_turn(tok, None,
                                                                                        think_budget=10 ** 6))))
