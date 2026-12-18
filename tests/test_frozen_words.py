"""Unit tests for user freeze markers ('[word]' in the reference), which pin
specific leaves to their reference surface during generation:
mimic_neural.parse_freeze_markers (marker -> leaf indices) and the
skeleton_from_tree(frozen_leaves=...) pin.

    .venv/bin/python -m pytest tests/test_frozen_words.py -q

No model, no network: parse_freeze_markers is regex-only, and the skeleton
assertions use hand-built trees + BoolCFG.from_lark (no benepar round-trip).
"""

import asyncio
import sys
from pathlib import Path

import nltk
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mimic_neural import (parse_freeze_markers,  # noqa: E402
                          render_leaves, skeleton_from_tree)
from structural_score import tokenize  # noqa: E402

# Building a skeleton resolves word lists, which needs a lexicon_parsed-built
# lexicon (see tests/conftest.py).
pytestmark = pytest.mark.usefixtures("parsed_lexicon")


# --------------------------------------------------------------------------- #
# parse_freeze_markers: markers -> (clean text, frozen leaf indices)          #
# The invariant every case checks: the frozen indices, read back out of       #
# tokenize(clean), recover exactly the bracketed words — the same alignment   #
# parse_reference_neural relies on (tree.leaves() == tokenize(clean)).        #
# --------------------------------------------------------------------------- #

def frozen_words(raw):
    clean, frozen = parse_freeze_markers(raw)
    toks = tokenize(clean)
    return clean, [toks[i] for i in sorted(frozen)]


def test_no_brackets_is_inert():
    raw = "Hardly had he reached his front door."
    assert parse_freeze_markers(raw) == (raw, set())


def test_single_word_initial():
    clean, words = frozen_words(
        "[Hardly] had he reached his front door when he heard the phone "
        "ringing.")
    assert clean == ("Hardly had he reached his front door when he heard the "
                     "phone ringing.")
    assert words == ["Hardly"]


def test_multi_word_span_freezes_each():
    clean, words = frozen_words("Hardly [had he reached] his front door.")
    assert clean == "Hardly had he reached his front door."
    assert words == ["had", "he", "reached"]


def test_two_separate_brackets():
    clean, words = frozen_words("[Hardly] had he [reached] his front door.")
    assert clean == "Hardly had he reached his front door."
    assert words == ["Hardly", "reached"]


def test_bracket_adjacent_to_punctuation():
    # the comma is outside the bracket and must not freeze
    clean, words = frozen_words("[Hardly], he said.")
    assert clean == "Hardly, he said."
    assert words == ["Hardly"]


def test_unclosed_bracket_freezes_to_end():
    clean, words = frozen_words("[Hardly had he")
    assert clean == "Hardly had he"
    assert words == ["Hardly", "had", "he"]


def test_stray_close_bracket_dropped():
    clean, frozen = parse_freeze_markers("Hardly] had")
    assert clean == "Hardly had"
    assert frozen == set()


# --------------------------------------------------------------------------- #
# skeleton_from_tree(frozen_leaves=...): pinned leaves emit as literals        #
# --------------------------------------------------------------------------- #

def _tree(spec):
    return nltk.Tree.fromstring(spec)


def _accepts(grammar, text):
    from genlm.control import BoolCFG
    cfg = BoolCFG.from_lark(grammar)
    return asyncio.run(cfg.complete(list(text.encode()))) == 0


def surface(leaves):
    return "".join(render_leaves(leaves))


# "it is great." — only the adjective (leaf 2) relaxes; the rest freezes.
_ADJ_TREE = "(TOP (S (NP (PRP it)) (VP (VBZ is) (ADJP (JJ great)))) (. .))"


def _adjp_line(grammar):
    return next(l for l in grammar.splitlines() if l.startswith("adjp"))


def test_default_relaxes_the_slot():
    grammar = skeleton_from_tree(_tree(_ADJ_TREE))
    assert "ADJ" in _adjp_line(grammar)          # relaxes to the shared class
    assert '" great"' not in _adjp_line(grammar)


def test_frozen_leaf_emitted_as_literal():
    grammar = skeleton_from_tree(_tree(_ADJ_TREE), frozen_leaves={2})
    assert '" great"' in _adjp_line(grammar)       # pinned to the reference
    assert "ADJ" not in _adjp_line(grammar)


def test_frozen_leaf_accepts_reference_rejects_substitute():
    t = _tree(_ADJ_TREE)
    ref = surface(t.leaves())                       # " it is great."
    subst = ref.replace("great", "big")             # "big" is in the ADJ class
    unfrozen = skeleton_from_tree(t)
    frozen = skeleton_from_tree(t, frozen_leaves={2})
    # Unfrozen relaxes, so both the reference and an in-class substitute parse.
    assert _accepts(unfrozen, ref) and _accepts(unfrozen, subst)
    # Frozen keeps the reference but rejects the substitute.
    assert _accepts(frozen, ref)
    assert not _accepts(frozen, subst)


def test_empty_frozen_leaves_is_byte_identical():
    t = _tree(_ADJ_TREE)
    base = skeleton_from_tree(t)
    assert skeleton_from_tree(t, frozen_leaves=()) == base
    assert skeleton_from_tree(t, frozen_leaves=set()) == base
    assert skeleton_from_tree(t, frozen_leaves={2}) != base   # the pin bites


# A bracketed first word is reproduced exactly as written, case-sensitively
# (user ruling 2026-09-22, docs/BUG-frozen-first-word-bait.md §5): one
# spelling, no second casing. An unbracketed first word that freezes because
# it is closed-class ("he") keeps both casings.
_ADV_TREE = ("(TOP (S (ADVP (RB deeply)) (NP (PRP he)) (VP (VBD slept))) "
             "(. .))")
_ADV_TREE_CAP = _ADV_TREE.replace("(RB deeply)", "(RB Deeply)")
_PRON_TREE = "(TOP (S (NP (PRP he)) (VP (VBD slept))) (. .))"


def test_frozen_initial_leaf_is_exact_lowercase():
    grammar = skeleton_from_tree(_tree(_ADV_TREE), frozen_leaves={0})
    assert '" Deeply"' not in grammar
    assert _accepts(grammar, " deeply he slept.")
    assert not _accepts(grammar, " Deeply he slept.")


def test_frozen_initial_leaf_is_exact_capitalized():
    fills = {}
    grammar = skeleton_from_tree(_tree(_ADV_TREE_CAP), frozen_leaves={0},
                                 leaf_fills=fills)
    assert fills[0] == [" Deeply"]
    assert _accepts(grammar, " Deeply he slept.")
    assert not _accepts(grammar, " deeply he slept.")


def test_unbracketed_initial_closed_class_stays_dual_cased():
    fills = {}
    grammar = skeleton_from_tree(_tree(_PRON_TREE), leaf_fills=fills)
    assert fills[0] == [" he", " He"]
    assert _accepts(grammar, " he slept.") and _accepts(grammar, " He slept.")
