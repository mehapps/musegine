"""Engine-run tool search (ARCHITECTURE §14.5): BM25 or regex over the request's own deferred tools.

The model sees one function, `tool_search` (the name the template's deferred-tool notes point to). Its call ends the
turn; Request.feed runs the search, injects the result as that tool's output and generation resumes in the same
request. The output text is `loaded_text()` of the found tools, the same function the API layers use to re-render a
search from the history (Anthropic tool_search_tool_result / tool_reference, Responses tool_search_output), so the next
turn's prompt re-encodes to the same tokens and the prefix cache runs through it (§5 snapshot 2)."""
import math
import re
from collections import Counter

from chat.render import DEFERRED_FN, fn_line

NAME = 'tool_search'
DESC = {'bm25': 'Search the deferred tools (names, descriptions, argument names and descriptions) with a natural '
                'language query and load the best matches, so they can be called.',
        'regex': 'Search the deferred tools (names, descriptions, argument names and descriptions) with a Python regular '
                 'expression (re.search, case-insensitive) and load the matches, so they can be called.'}
LIMIT = 5
_WORD = re.compile(r'[a-z0-9]+')


def params(kind):
    q = {'query': {'type': 'string', 'description': 'What the tool should do.'}} if kind == 'bm25' else \
        {'pattern': {'type': 'string', 'description': 'A Python regular expression.'}}
    return {'type': 'object', 'properties': dict(q, limit={'type': 'integer', 'description': f'Most tools to load '
                                                          f'(default {LIMIT}).'}), 'required': list(q)}


def function(kind):
    return {'type': 'function', 'function': {'name': NAME, 'description': DESC[kind], 'parameters': params(kind)}}


def loaded_text(pairs):
    """[(name, function dict)] -> the tool output the model reads: their full definitions, one JSON line each (as the
    system prompt renders an eager function), or a no-match note."""
    if not pairs:
        return 'No matching tools.'
    return 'Loaded tools:' + ''.join(fn_line(n, dict(f, defer_loading=False), False, 'tool_name_and_description')
                                     for n, f in pairs)


def _doc(name, fn):
    p = fn.get('parameters') or {}
    parts = [name, (fn.get('description') or '').replace(DEFERRED_FN, '')]
    for k, v in (p.get('properties') or {}).items():
        parts += [k, (v or {}).get('description', '') if isinstance(v, dict) else '']
    return ' '.join(parts)


def _words(s):
    s = re.sub(r'([a-z])([A-Z])', r'\1 \2', s).lower().replace('_', ' ').replace('.', ' ')
    return _WORD.findall(s)


class ToolSearch:
    def __init__(self, kind, deferred, name=NAME):
        """kind 'bm25' | 'regex'; deferred: [(callable name, function dict)] it searches."""
        self.kind, self.name, self.tools = kind, name, list(deferred)
        self.docs = [_doc(n, f) for n, f in self.tools]
        self.tf = [Counter(_words(d)) for d in self.docs]
        self.avg = sum(sum(c.values()) for c in self.tf) / max(len(self.tf), 1)
        df = Counter(w for c in self.tf for w in c)
        N = len(self.tf)
        self.idf = {w: math.log(1 + (N - n + 0.5) / (n + 0.5)) for w, n in df.items()}

    def find(self, args):
        """-> matching indices (best first). ValueError on a bad query."""
        limit = args.get('limit', LIMIT)
        limit = LIMIT if not isinstance(limit, int) or isinstance(limit, bool) or limit < 1 else min(limit, 10000)
        if self.kind == 'regex':
            pat = args.get('pattern', args.get('query'))
            if not isinstance(pat, str) or not pat or len(pat) > 200:
                raise ValueError('pattern must be a regular expression of 1..200 characters')
            try:
                rx = re.compile(pat, re.I)
            except re.error as e:
                raise ValueError(f'invalid regular expression: {e}')
            return [i for i, d in enumerate(self.docs) if rx.search(d)][:limit]
        q = args.get('query', args.get('pattern'))
        if not isinstance(q, str) or not q.strip() or len(q) > 500:
            raise ValueError('query must be 1..500 characters')
        k1, b = 1.5, 0.75
        scores = []
        for i, tf in enumerate(self.tf):
            L = sum(tf.values())
            s = sum(self.idf.get(w, 0) * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * L / (self.avg or 1)))
                    for w in set(_words(q)) if w in tf)
            if s > 0:
                scores.append((-s, i))
        return [i for _, i in sorted(scores)[:limit]]

    def run(self, args):
        """-> (names found, output text). A bad query is reported in the text (the model can retry)."""
        try:
            idx = self.find(args if isinstance(args, dict) else {})
        except ValueError as e:
            return [], f'Tool search error: {e}'
        pairs = [self.tools[i] for i in idx]
        return [n for n, _ in pairs], loaded_text(pairs)
