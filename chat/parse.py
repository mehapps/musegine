"""Incremental parser for one generated assistant turn, on token ids.

The prompt ends with `<|start|>assistant`; the model continues with a sequence of messages
` to=R<|message|>BODY<|eom|>` / `<|start|>assistant to=R<|message|>BODY<|eom|>` ... and ends the turn with `<|eot|>`
(chat_template.jinja; tokenizer_config.json `response_template`). R decides the kind:
  self -> 'reasoning', commentary -> 'commentary', user -> 'answer', anything else -> 'tool' (the tool name).
A tool body is `<atem:function_calls>\n<atem:invoke name="N">\n<atem:parameter name="K">V</atem:parameter>\n...
</atem:invoke>\n</atem:function_calls>`; V is raw text for string parameters, else JSON (Meta's value parser: json,
allow_non_json, no strip). Names are attribute-escaped by the template (esc_attr) and unescaped here.

Events from feed():
  ('start', kind, recipient)      a message body begins
  ('delta', kind, text)           reasoning / commentary / answer text (tool bodies are buffered)
  ('tool_call', name, args, raw)  at the end of a tool message; args is None when the body doesn't parse
  ('stop', kind)                  the message ended (<|eom|>, <|eot|> or end of text)
  ('end', reason)                 'eot' or 'eos'; later tokens are ignored
"""
import codecs
import html
import json
import re

from chat.tok import EOM, EOS, EOT, MESSAGE, START

KINDS = {'self': 'reasoning', 'commentary': 'commentary', 'user': 'answer'}
_HEADER = re.compile(r'\bto=(.*)\Z', re.S)
_INVOKE = re.compile(r'<atem:invoke\b[^>]*?\bname="(?P<name>[^"]+)">', re.S)
_PARAM = re.compile(r'<atem:parameter\b[^>]*?\bname="(?P<key>[^"]+)"[^>]*?>(?P<value>.*?)</atem:parameter>', re.S)


def parse_tool_body(body, schema=None):
    """-> (name, args) or None. schema: the tool's JSON-schema parameters; string-typed properties stay raw text."""
    m = _INVOKE.search(body)
    if m is None or '</atem:invoke>' not in body[m.end():]:
        return None
    props = (schema or {}).get('properties') or {}
    args = {}
    for p in _PARAM.finditer(body, m.end()):
        key, raw = html.unescape(p['key']), p['value']
        if (props.get(key) or {}).get('type') == 'string':
            args[key] = raw
            continue
        try:
            args[key] = json.loads(raw)
        except ValueError:
            args[key] = raw
    return html.unescape(m['name']), args


class Parser:
    def __init__(self, tok, schemas=None):
        """schemas: {tool name: parameters schema}, for string-typed arguments."""
        self.tok, self.schemas = tok, schemas or {}
        self.state = 'header'
        self.header = bytearray(b'assistant')  # the prompt's `<|start|>assistant`
        self.kind = self.recipient = None
        self.body = []
        self.utf8 = None
        self.done = False

    def feed(self, ids):
        ev = []
        for t in ids:
            if self.done:
                break
            if t in (EOT, EOS):
                self._stop(ev)
                ev.append(('end', 'eot' if t == EOT else 'eos'))
                self.done = True
            elif self.state == 'body':
                if t == EOM:
                    self._stop(ev)
                    self.state = 'between'
                else:
                    self._text(self.tok.token_bytes(t), ev)
            elif t == START:
                self.state, self.header = 'header', bytearray()
            elif t == MESSAGE:
                h = self.header.decode('utf-8', 'replace')
                m = _HEADER.search(h)
                self.recipient = m[1].strip() if m else 'user'
                self.kind = KINDS.get(self.recipient, 'tool')
                self.state, self.body = 'body', []
                self.utf8 = codecs.getincrementaldecoder('utf-8')('replace')
                ev.append(('start', self.kind, self.recipient))
            else:  # header text (also stray tokens between messages)
                self.header += self.tok.token_bytes(t)
        return ev

    def _text(self, b, ev):
        s = self.utf8.decode(b)
        if s:
            self._emit(s, ev)

    def _emit(self, s, ev):
        if self.kind == 'tool':
            self.body.append(s)
        else:
            ev.append(('delta', self.kind, s))

    def _stop(self, ev):
        if self.state != 'body':
            return
        s = self.utf8.decode(b'', final=True)
        if s:
            self._emit(s, ev)
        if self.kind == 'tool':
            raw = ''.join(self.body)
            r = parse_tool_body(raw, self.schemas.get(self.recipient))
            ev.append(('tool_call', r[0] if r else self.recipient, r[1] if r else None, raw))
        ev.append(('stop', self.kind))
        self.state = 'between'
