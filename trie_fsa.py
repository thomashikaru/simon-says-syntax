"""Linear-time FSA construction for literal-alternation lark terminals.

`BoolCFG.from_lark` routes every terminal regex through interegular's
generic union-determinization (`parse_pattern(...).to_fsm()`), which is
super-linear in the number of alternatives: ~9s for a 1,000-word category,
~455s for 16,000 (measured; ~98% inside `fsm.parallel/crawl/follow`). But
every terminal `lexicon_lark` emits is a pure alternation of string
literals, and the determinized union of literals is exactly a character
trie — buildable in one linear pass with no subset construction.

Importing this module patches `interegular_to_wfsa` *inside
genlm.grammar.lark_interface only*: patterns that decode to a literal
alternation take the trie path; anything with real regex syntax falls back
to interegular unchanged. Weights use the same local 1/K pseudo-uniform
scheme as the original (BoolCFG booleanizes them, so only support matters,
but keeping the scheme means weighted callers see equivalent structure).
"""

from genlm.grammar import Float, WFSA
from genlm.grammar import lark_interface as _li

_slow_interegular_to_wfsa = _li.interegular_to_wfsa

# Unescaped occurrences of any of these mean the pattern is a real regex.
_METACHARS = set("[](){}?*+.^$")


def literal_alternatives(pattern):
    """Decode a regex that is a pure alternation of re.escape'd literals.

    Returns the list of literal strings, or None if the pattern uses any
    regex syntax beyond `(?:...|...)` over escaped literals. lark emits
    exactly this shape for `TERM: "lit" | "lit" | ...` definitions
    (PatternStr -> single escaped literal, PatternRE -> `(?:a|b|c)`).
    """
    s = pattern
    if s.startswith("(?:") and s.endswith(")"):
        s = s[3:-1]  # escaped parens inside literals appear as \( \), never bare
    words, cur = [], []
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c == "\\":
            if i + 1 >= n:
                return None
            nxt = s[i + 1]
            if nxt.isalnum():
                return None  # \d, \w, \s ... — a character class, not an escape
            cur.append(nxt)
            i += 2
        elif c == "|":
            words.append("".join(cur))
            cur = []
            i += 1
        elif c in _METACHARS:
            return None
        else:
            cur.append(c)
            i += 1
    words.append("".join(cur))
    if any(not w for w in words):
        return None  # empty alternative: not a word list
    return words


def trie_wfsa(words, name=lambda x: x):
    """WFSA accepting exactly `words`, built as a character trie.

    Matches interegular_to_wfsa's output conventions: initial weight 1,
    per-state fanout weights 1/K with K = out-arcs + (1 if final).
    """
    children = [{}]  # node id -> {char: child id}
    final = set()
    for w in words:
        cur = 0
        for ch in w:
            nxt = children[cur].get(ch)
            if nxt is None:
                nxt = len(children)
                children.append({})
                children[cur][ch] = nxt
            cur = nxt
        final.add(cur)

    m = WFSA(Float)
    m.add_I(name(0), 1)
    for i, kids in enumerate(children):
        K = len(kids) + (i in final)
        if i in final:
            m.add_F(name(i), 1 / K)
        for ch, j in kids.items():
            m.add_arc(name(i), ch, name(j), 1 / K)
    return m


def fast_interegular_to_wfsa(pattern, charset="core", name=lambda x: x):
    words = literal_alternatives(pattern)
    if words is None:
        return _slow_interegular_to_wfsa(pattern, charset=charset, name=name)
    return trie_wfsa(words, name=name)


_li.interegular_to_wfsa = fast_interegular_to_wfsa
