"""Tree-comparison and diversity metrics. nltk only — no torch/benepar here
(benepar parsing of generated sentences lives in expkit/parsing.py; this
module scores already-parsed trees so it is unit-testable without models).

Two bracket-F1 variants are provided and BOTH are reported:

- `f1_xefteri`: a faithful port of Xefteri et al.'s released
  evaluation.py::precision_recall_f1 / extract_constituents — labeled
  constituents as a SET of (start, end, label) INCLUDING preterminal (POS)
  spans and the TOP root. Nonstandard vs. evalb, but it is the number their
  Table 3 reports, so it is the comparable one.
- `f1_evalb`: standard evalb conventions — labeled bracket MULTISET over
  internal nodes, EXCLUDING preterminals and the TOP root.

Match metrics follow the paper's *stated* definitions (§5 Evaluation):
their released `correct_same_tree_structure` is dead code after an
unconditional `continue` (it only compares split-string lengths), so
`structure_match` here implements the sentence "match ... in structure
(ignoring labels)" as unlabeled-bracket multiset equality; the discrepancy
is documented in benchmarks/data/xefteri301/PROVENANCE.md.
"""

import re
from collections import Counter

import nltk

# PTB-ish word tokenizer, duplicated from structural_score.tokenize so that
# importing metrics never pulls in torch/benepar. Keep the two in sync.
# Dotted abbreviations (s.r.p) and digit-letter tokens (1970s) stay single
# tokens — the benchmark's gold leaves keep them whole, and splitting them
# made the re-parse leaf-misaligned (reference_selfparse_probe, 2026-07-14).
# Ellipsis `...` is one token (PTB `:` convention) and hyphens split off as
# their own token ("self-recognition" -> self/-/recognition, the OntoNotes/
# spaCy HYPH convention the benchmark's gold trees follow) — the LM writes
# both solid; this scoring-side split is the adapter (user decision
# 2026-07-14, docs/PLAN-empty-residue.md).
_WORD_RE = re.compile(r"n't|[A-Za-z]+(?=n't)|[A-Za-z]+(?:\.[A-Za-z]+)+"
                      r"|\d+[A-Za-z]+|[A-Za-z]+|\d+|'[A-Za-z]*"
                      r"|\.\.\.|[-.,!?;:]")


def word_tokenize(text):
    return _WORD_RE.findall(text)


# ---------------------------------------------------------------------------
# Trees
# ---------------------------------------------------------------------------

def as_tree(tree_or_str, wrap_top=True):
    """Accept a bracketed string (with or without a TOP root) or an
    nltk.Tree; return an nltk.Tree rooted at TOP."""
    if isinstance(tree_or_str, str):
        s = tree_or_str.strip()
        tree = nltk.Tree.fromstring(s if s.startswith("(TOP")
                                    else "(TOP " + s + ")")
    else:
        tree = tree_or_str.copy(deep=True)
        if tree.label() != "TOP" and wrap_top:
            tree = nltk.Tree("TOP", [tree])
    return tree


def qstring(tree_or_str):
    """Canonical single-line ?-leaf bracketed string WITHOUT the TOP wrapper
    (the format of the benchmark's gold trees). Used for exact match."""
    tree = as_tree(tree_or_str)
    for pos in tree.treepositions("leaves"):
        tree[pos] = "?"
    inner = tree[0] if len(tree) == 1 else tree
    if len(tree) > 1:  # multi-child TOP: keep children side by side
        return " ".join(t.pformat(margin=10 ** 9) for t in tree)
    return inner.pformat(margin=10 ** 9)


def n_leaves(tree_or_str):
    return len(as_tree(tree_or_str).leaves())


# ---------------------------------------------------------------------------
# Bracket extraction
# ---------------------------------------------------------------------------

def constituents_xefteri(tree_or_str):
    """Faithful port of their extract_constituents: the SET of
    (start, end, label) over every non-leaf node with start != end —
    preterminals and the TOP root included."""
    tree = as_tree(tree_or_str)

    def helper(node, start):
        if isinstance(node, str):
            return start + 1, set()
        end, out = start, set()
        for child in node:
            end, sub = helper(child, end)
            out |= sub
        if node.label() is not None and start != end:
            out.add((start, end, node.label()))
        return end, out

    _, out = helper(tree, 0)
    return out


def brackets_evalb(tree_or_str, labeled=True):
    """evalb-style labeled/unlabeled bracket MULTISET: internal nodes only,
    excluding preterminals and the TOP root."""
    tree = as_tree(tree_or_str)
    out = Counter()

    def helper(node, start):
        if isinstance(node, str):
            return start + 1
        if len(node) == 1 and isinstance(node[0], str):  # preterminal
            return start + 1
        end = start
        for child in node:
            end = helper(child, end)
        if node.label() != "TOP":
            out[(start, end, node.label() if labeled else None)] += 1
        return end

    helper(tree, 0)
    return out


# ---------------------------------------------------------------------------
# Pairwise scores (gold vs. one predicted tree)
# ---------------------------------------------------------------------------

def _prf(gold_set, pred_set, tp):
    p = tp / len(pred_set) if pred_set else 0.0
    r = tp / len(gold_set) if gold_set else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def f1_xefteri(gold, pred):
    g, q = constituents_xefteri(gold), constituents_xefteri(pred)
    tp = len(g & q)
    p, r, f1 = _prf(g, q, tp)
    return {"precision": p, "recall": r, "f1": f1,
            "accuracy": tp / len(g) if g else 0.0}  # their 4th number


def f1_evalb(gold, pred):
    g, q = brackets_evalb(gold), brackets_evalb(pred)
    tp = sum((g & q).values())
    p, r, f1 = _prf(list(g.elements()), list(q.elements()), tp)
    return {"precision": p, "recall": r, "f1": f1}


def exact_match(gold, pred):
    """Labels + structure identical (?-string equality, their definition)."""
    return qstring(gold) == qstring(pred)


def structure_match(gold, pred):
    """Same tree shape ignoring labels: equal leaf counts and equal unlabeled
    bracket multisets (paper's stated definition; see module docstring re
    their released implementation)."""
    return (n_leaves(gold) == n_leaves(pred)
            and brackets_evalb(gold, labeled=False)
            == brackets_evalb(pred, labeled=False))


def claim_structure_match(gold, pred):
    """Claim-aligned structure match (benchmark-v2 primary metric): labeled
    tree equality under the re-parse filter's shape() — phrase labels kept,
    inflectional tags coarsened (VB*/NN*/RP tables), unary chains collapsed.
    Delegates to reparse_check.shape as the single source of truth, so the
    reported metric IS the filter's certification, applied identically to
    any system's outputs. Lazy import: reparse_check pulls genlm.control,
    which this module must not require at import time."""
    if gold is None or pred is None:
        return False
    from reparse_check import shape
    return shape(as_tree(gold)) == shape(as_tree(pred))


def correct_length(gold, pred_or_sentence):
    """Word-count match. `pred_or_sentence` may be a tree or a raw sentence
    string (tokenized with the repo tokenizer)."""
    if isinstance(pred_or_sentence, str) and not \
            pred_or_sentence.lstrip().startswith("("):
        n = len(word_tokenize(pred_or_sentence))
    else:
        n = n_leaves(pred_or_sentence)
    return n_leaves(gold) == n


def score_pair(gold, pred):
    """All pairwise tree metrics in one dict (pred may be None: unparseable)."""
    if pred is None:
        return {"parseable": False, "f1_xefteri": 0.0, "f1_evalb": 0.0,
                "exact_match": False, "structure_match": False,
                "correct_length": False}
    return {
        "parseable": True,
        "f1_xefteri": f1_xefteri(gold, pred)["f1"],
        "f1_evalb": f1_evalb(gold, pred)["f1"],
        "exact_match": exact_match(gold, pred),
        "structure_match": structure_match(gold, pred),
        "correct_length": correct_length(gold, pred),
    }


# ---------------------------------------------------------------------------
# Diversity (per benchmark item, across that item's generated sentences)
# ---------------------------------------------------------------------------

def distinct_ngrams(sentences, n, tokenizer=word_tokenize):
    """Their diversity metric: distinct n-grams across the sentence set,
    normalized by the TOTAL unigram count (same denominator for every n —
    that is how their evaluation.py computes it). Sentences are lowercased.
    Returns None for an empty set (skipped item, matching their `continue`)."""
    tokenized = [tokenizer(s.lower()) for s in sentences]
    total_unigrams = sum(len(toks) for toks in tokenized)
    if total_unigrams == 0:
        return None
    grams = set()
    for toks in tokenized:
        grams.update(zip(*(toks[i:] for i in range(n))))
    return len(grams) / total_unigrams


def diversity_summary(sentences, prefix="diversity"):
    return {f"{prefix}_{n}gram": distinct_ngrams(sentences, n)
            for n in (1, 2, 3)}


# ---------------------------------------------------------------------------
# Prompt echo (per benchmark item, across that item's generated sentences)
# ---------------------------------------------------------------------------

# Closed-class words that never count as echo: copying "the" or "about" from
# the prompt is grammar, not leakage. Everything else in the prompt is fair
# game — including instruction verbs ("write", "describe") and meta-nouns
# ("sentence", "topic", "story"), which are exactly the words we watch for.
_FUNCTION_WORDS = frozenset("""
    a an the this that these those some any each every no one
    i you he she it we they me him her us them
    my your his its our their mine yours hers ours theirs
    is are was were be been being am do does did done have has had
    will would can could shall should may might must
    and or but nor so yet if because while when where which who whom whose
    what how why whether than as
    of in on at by for with about from to into onto over under after before
    between through during until against among within without
    not n't very too also just only there here then now
""".split())


def content_words(text):
    return {w.lower() for w in word_tokenize(text or "")
            if w[0].isalpha() and w.lower() not in _FUNCTION_WORDS}


def _inflections(word):
    """The word plus regular inflected forms. Exact matching missed 13
    'described' fills under the 'Describe {topic}.' template (2026-07-11
    trial_prompt_templates); a full stemmer would over-match ('story' ~
    'store'), so expand the scaffold set instead with regular morphology."""
    out = {word, word + "s", word + "es", word + "d", word + "ed",
           word + "ing"}
    if word.endswith("e"):
        out |= {word[:-1] + "ing"}
    if word.endswith("y"):
        out |= {word[:-1] + "ies", word[:-1] + "ied"}
    return out


def _inflect_all(words):
    return set().union(*(map(_inflections, words))) if words else set()


def echo_summary(sentences, prompt_text, topic, reference):
    """Verbatim-copy diagnostics: which content words of the conditioning
    text resurface in the generated sentences? `sentences` must be in rank
    order (support order) so [0] is the selected top-1.

    Two disjoint word sets, scored separately:

    - scaffold: content words of the prompt that belong to neither the topic
      string nor the reference — the prompt's own meta-language ("sentence",
      "write", "following", plus the "One sentence:" cue when the caller
      appends it). Any hit is leakage: the 2026-07-11 romance probe's
      "I believe that this *sentence* is mainly the greatest love in the
      world" is the failure mode this flags.
    - topic: the topic string's content words. Hits mean steering worked
      *verbatim*; associative steering (high PMI without topic hits) is the
      subtler success mode, so read this next to support_pmi_mean.

    Reference words are excluded from both sets: they are frozen skeleton
    slots or legitimate reference-shaped fills, not echo. Both sets are
    expanded with regular inflections ("describe" also catches "described"),
    after the exclusions so a reference word never suppresses a distinct
    scaffold word that merely shares its stem.
    """
    ref_words = content_words(reference)
    scaffold = _inflect_all(
        content_words(prompt_text) - content_words(topic) - ref_words)
    topic_only = _inflect_all(content_words(topic) - ref_words)
    if not sentences:
        return {"echo_scaffold_rate": None, "echo_topic_rate": None,
                "echo_scaffold_top1": None, "echo_scaffold_words": []}
    hits = Counter()
    n_scaffold = n_topic = 0
    for s in sentences:
        words = content_words(s)
        echoed = words & scaffold
        if echoed:
            n_scaffold += 1
            hits.update(echoed)
        if words & topic_only:
            n_topic += 1
    return {
        "echo_scaffold_rate": n_scaffold / len(sentences),
        "echo_topic_rate": n_topic / len(sentences),
        "echo_scaffold_top1": bool(content_words(sentences[0]) & scaffold),
        "echo_scaffold_words": sorted(hits, key=lambda w: (-hits[w], w)),
    }
