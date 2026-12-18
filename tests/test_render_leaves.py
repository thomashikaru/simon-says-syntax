"""Unit tests for the S1 orthography normalization
(docs/PLAN-empty-results-mitigation.md §1.3): mimic_neural.render_leaves,
the pure-punctuation / junction freeze guards, the extended
canonicality._CHUNK_RE, and the skeleton round-trip on normalized surfaces.

    .venv/bin/python -m pytest tests/test_render_leaves.py -q

No model, no network: the heaviest dependency is BoolCFG.from_lark on
hand-sized skeletons.
"""

import asyncio
import sys
from pathlib import Path

import nltk
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from canonicality import chunk_strings  # noqa: E402
from mimic_neural import (JUNCTION_LEAVES, leaf_str,  # noqa: E402
                          render_leaves, skeleton_from_tree, slot_types)

# Building a skeleton resolves word lists, which needs a lexicon_parsed-built
# lexicon (see tests/conftest.py).
pytestmark = pytest.mark.usefixtures("parsed_lexicon")


def surface(leaves):
    return "".join(render_leaves(leaves))


# --------------------------------------------------------------------------- #
# The normalization map (R3), case by case                                    #
# --------------------------------------------------------------------------- #

def test_healthy_leaves_identical_to_leaf_str():
    leaves = ["you", "'re", "not", "planning", "on", "staying", "long",
              ",", "are", "you", "?"]
    assert render_leaves(leaves) == [leaf_str(w) for w in leaves]


def test_detached_clitic_attaches_and_downstream_unchanged():
    assert surface(["i", "'", "m", "not", "stopping", "."]) == \
        " i'm not stopping."
    assert surface(["you", "'", "ve", "got", "thoughts", "."]) == \
        " you've got thoughts."


def test_attached_clitics_and_gonna_untouched():
    # the 66 passing attached-clitic items and gon na/wan na stay as-is
    assert surface(["let", "'s", "go", "."]) == " let's go."
    assert surface(["you", "'re", "gon", "na", "hate", "me", "."]) == \
        " you're gon na hate me."


def test_ellipsis_attaches_left():
    assert surface(["today", "you", "have", "a", "contract", "..."]) == \
        " today you have a contract..."
    assert surface(["everything", "else", "...", "are", "just", "toys",
                    "."]) == " everything else... are just toys."
    # clitic after ellipsis keeps attaching (x301_300)
    assert surface(["the", "mountain", "...", "'s", "a", "shore", "!"]) == \
        " the mountain...'s a shore!"


def test_backtick_quotes_normalize():
    assert surface(["`", "`", "what", "am", "i", "saying", "?", "''"]) == \
        ' "what am i saying?"'


def test_spaced_hyphen_compounds_attach():
    assert surface(["self", "-", "recognition"]) == " self-recognition"
    assert surface(["non", "-", "killing", "weapons"]) == \
        " non-killing weapons"
    # a leading or trailing bare hyphen keeps the old spaced rendering
    assert render_leaves(["-", "x"])[0] == " -"
    assert render_leaves(["x", "-"])[-1] == " -"


# --------------------------------------------------------------------------- #
# Trie expressibility: chunk_strings must cover every normalized byte         #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("leaves", [
    ["i", "'", "m", "not", "stopping", "."],
    ["today", "you", "have", "a", "contract", "..."],
    ["everything", "else", "...", "are", "just", "toys", "."],
    ["the", "mountain", "...", "'s", "a", "shore", "!"],
    ["`", "`", "what", "am", "i", "saying", "?", "''"],
    ["self", "-", "recognition", "and", "alcohol", "."],
    ["ms", ".", "honeychurch", "will", "marry", "mr", ".", "vyse", "."],
    ["thunder", "11", ",", "i", "have", "located", "three", "objectives",
     "."],
])
def test_chunk_strings_cover_normalized_surface(leaves):
    s = surface(leaves)
    assert "".join(chunk_strings(s)) == s


# --------------------------------------------------------------------------- #
# Freeze guards                                                               #
# --------------------------------------------------------------------------- #

def _tree(spec):
    return nltk.Tree.fromstring(spec)


def _type_of(spec, word, **kw):
    t = _tree(spec)
    return dict(zip(t.leaves(), slot_types(t, **kw)))[word]


def test_pure_punctuation_frozen_under_any_tag():
    # the "ms ." abbreviation period arrives tagged NN (corpus noise)
    assert _type_of("(TOP (NP (NN ms) (NN .)))", ".") is None
    assert _type_of("(TOP (NP (NNS ...)))", "...") is None


def test_alnum_carrying_words_not_caught_by_punct_guard():
    # s.r.p (NN) and 1970s (NNS) must keep whatever slot type they had
    assert _type_of("(TOP (NP (DT the) (NNS 1970s)))", "1970s") == "N_PL"
    assert _type_of("(TOP (NP (DT an) (NN s.r.p)))", "s.r.p") == "N_DET"


def test_junction_leaf_freezes_following_leaf():
    # "m" after the bare apostrophe must be a frozen literal even where
    # leaf_category would relax it: fills like " am" cannot follow "i'".
    t = _tree("(TOP (S (NP (PRP i)) (VP (VBP ') (VP (VBP m) "
              "(VP (VBG stopping)))) (. .)))")
    grammar = skeleton_from_tree(t)
    assert '"m"' in grammar


# --------------------------------------------------------------------------- #
# Skeleton round-trip on normalized surfaces (incl. empty-literal filtering)  #
# --------------------------------------------------------------------------- #

def _accepts(grammar, text):
    from genlm.control import BoolCFG
    cfg = BoolCFG.from_lark(grammar)
    return asyncio.run(cfg.complete(list(text.encode()))) == 0


@pytest.mark.parametrize("spec, leaves", [
    ("(TOP (S (NP (PRP i)) (VP (VBP ') (VP (VBP m) (VP (VBG stopping)))) "
     "(. .)))",
     ["i", "'", "m", "stopping", "."]),
    ("(TOP (SQ (`` `) (`` `) (WHNP (WP what)) (SQ (VBP am) (NP (PRP i)) "
     "(VP (VBG saying))) (. ?) ('' '')))",
     ["`", "`", "what", "am", "i", "saying", "?", "''"]),
    ("(TOP (S (NP (NN self) (HYPH -) (NN recognition)) (. .)))",
     ["self", "-", "recognition", "."]),
])
def test_skeleton_accepts_normalized_reference(spec, leaves):
    t = _tree(spec)
    assert t.leaves() == leaves
    grammar = skeleton_from_tree(t)
    assert _accepts(grammar, surface(leaves))


def test_hyphen_compound_head_freezes():
    """The leaf BEFORE a junction hyphen freezes with its tail: an open slot
    there fills with arbitrary class words ("gullible-conscious") and, worse,
    demands a '-' commit the canonicality trie must special-case. The whole
    compound is one frozen unit (2026-07-15 regression)."""
    t = _tree("(TOP (S (NP (PRP it)) (VP (VBZ is) (ADJP (NN self) (HYPH -) "
              "(JJ conscious))) (. .)))")
    grammar = skeleton_from_tree(t)
    assert '" self" "-" "conscious"' in grammar
    assert _accepts(grammar, surface(t.leaves()))


def test_trailing_hyphen_does_not_freeze_neighbor():
    # a sentence-final bare hyphen renders spaced (not a junction, same
    # condition as render_leaves): the preceding leaf keeps its open slot
    t = _tree("(TOP (S (NP (PRP it)) (VP (VBZ is) (ADJP (JJ nice))) "
              "(HYPH -)))")
    grammar = skeleton_from_tree(t)
    adjp_rule = next(l for l in grammar.splitlines() if l.startswith("adjp"))
    assert "ADJ" in adjp_rule and '" nice"' not in adjp_rule
    assert _accepts(grammar, surface(t.leaves()))
