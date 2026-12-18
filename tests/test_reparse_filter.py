"""Unit tests for the benepar completion filter plumbing
(docs/PLAN-benepar-complete-check.md): the word-tokenizer additions, the
COARSE/shape comparison semantics, StructureFiltered gating with a stubbed
parser (no benepar model, no network), and the config-hash elision that
keeps archived slugs stable under the new `benepar_check` key.

    .venv/bin/python -m pytest tests/test_reparse_filter.py -q
"""

import asyncio
import sys
from pathlib import Path

import nltk
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import reparse_check  # noqa: E402
import structural_score  # noqa: E402
from expkit import metrics  # noqa: E402
from expkit.specs import assert_runnable, config_hash, resolve_config  # noqa: E402
from reparse_check import StructureFiltered, shape  # noqa: E402

from genlm.control import BoolCFG  # noqa: E402

T = nltk.Tree.fromstring


# ---------------------------------------------------------------------------
# Tokenizer (Phase A2a)
# ---------------------------------------------------------------------------

def test_tokenizer_dotted_abbreviation_stays_whole():
    assert metrics.word_tokenize("an s.r.p .") == ["an", "s.r.p", "."]


def test_tokenizer_digit_letter_stays_whole():
    assert metrics.word_tokenize("the 1970s emerged .") == \
        ["the", "1970s", "emerged", "."]


def test_tokenizer_ellipsis_is_one_token():
    assert metrics.word_tokenize("today you have a contract...") == \
        ["today", "you", "have", "a", "contract", "..."]
    # ellipsis followed by a clitic (x301_300 shape)
    assert metrics.word_tokenize("the mountain...'s a shore!") == \
        ["the", "mountain", "...", "'s", "a", "shore", "!"]
    # four dots = ellipsis + sentence period
    assert metrics.word_tokenize("wait....") == ["wait", "...", "."]


def test_tokenizer_hyphen_splits_off():
    assert metrics.word_tokenize("self-recognition and alcohol.") == \
        ["self", "-", "recognition", "and", "alcohol", "."]
    assert metrics.word_tokenize("non-killing weapons") == \
        ["non", "-", "killing", "weapons"]


def test_tokenizer_unchanged_cases():
    # single trailing period is NOT an internal dot
    assert metrics.word_tokenize("mr. queen") == ["mr", ".", "queen"]
    # clitics and n't splitting untouched
    assert metrics.word_tokenize("i'm sure you don't") == \
        ["i", "'m", "sure", "you", "do", "n't"]
    # decimal numbers keep splitting (no digit-dot-digit token existed before)
    assert metrics.word_tokenize("3.5 feet") == ["3", ".", "5", "feet"]


def test_tokenizer_copies_in_sync():
    assert metrics._WORD_RE.pattern == structural_score._WORD_RE.pattern


# ---------------------------------------------------------------------------
# shape() comparison semantics (Phase A2b)
# ---------------------------------------------------------------------------

def test_shape_agreement_coarsened():
    assert shape(T("(NP (NNS dogs))")) == shape(T("(NP (NN dog))"))
    assert shape(T("(VP (VBZ runs))")) == shape(T("(VP (VBP run))"))


def test_shape_proper_nouns_coarsened():
    # lowercased benchmark: proper-noun-hood is invisible to a fresh parse
    assert shape(T("(NP (NNP queen))")) == shape(T("(NP (NN queen))"))
    assert shape(T("(NP (NNPS alps))")) == shape(T("(NP (NNS alp))"))


def test_shape_particle_adverb_coarsened():
    assert shape(T("(X (RP down))")) == shape(T("(X (RB down))"))


def test_shape_unary_chain_collapsed():
    assert shape(T("(NP (NP (PRP it)))")) == shape(T("(NP (PRP it))"))
    assert shape(T("(S (VP (VB go)))")) == shape(T("(VP (VB go))"))


def test_shape_detects_reattachment():
    on_vp = T("(S (VP (VB saw) (NP (DT the) (NN man)) "
              "(PP (IN with) (NP (DT the) (NN scope)))))")
    in_np = T("(S (VP (VB saw) (NP (NP (DT the) (NN man)) "
              "(PP (IN with) (NP (DT the) (NN scope))))))")
    assert shape(on_vp) != shape(in_np)


def test_shape_detects_label_change():
    assert shape(T("(X (DT that))")) != shape(T("(X (WDT that))"))


# ---------------------------------------------------------------------------
# StructureFiltered gating (stubbed parser)
# ---------------------------------------------------------------------------

REF_TREE = T("(S (NP (DT the) (NN cat)) (VP (VBZ sleeps)) (. .))")
SAME_SHAPE = T("(S (NP (DT the) (NN dog)) (VP (VBP sleep)) (. .))")
DIFF_SHAPE = T("(S (NP (DT the) (NN cat)) (VP (VBZ sleeps) (ADVP (RB "
               "here))) (. .))")
# same COARSE tags as REF_TREE, but the noun carries a cosmetic unary wrap —
# the one unary case shape() preserves (phrase label over a preterminal)
WOBBLE_SHAPE = T("(S (NP (DT the) (ADJP (NN pig))) (VP (VBZ snores)) (. .))")

GRAMMAR = (r'''start: "the cat sleeps." | "the dog sleeps." | "the cow moos."'''
           r''' | "the pig snores."''' + '\n%ignore " "\n')


@pytest.fixture
def stub_parses(monkeypatch):
    parses = {"the cat sleeps.": REF_TREE, "the dog sleeps.": SAME_SHAPE,
              "the cow moos.": DIFF_SHAPE, "the pig snores.": WOBBLE_SHAPE}
    calls = []

    def fake_parse(text):
        calls.append(text)
        return parses[text]  # KeyError -> structure_ok rejects

    monkeypatch.setattr(reparse_check, "_parse", fake_parse)
    return calls


def _filtered():
    return StructureFiltered(BoolCFG.from_lark(GRAMMAR), REF_TREE)


def test_tree_anchored_init_never_parses(stub_parses):
    _filtered()
    assert stub_parses == []  # the tree is used as-is, no benepar round-trip


def test_complete_gates_on_shape(stub_parses):
    f = _filtered()
    ok = asyncio.run(f.complete(list(b"the dog sleeps.")))
    bad = asyncio.run(f.complete(list(b"the cow moos.")))
    assert ok == 0.0  # same shape, different words/agreement -> passes
    assert bad == float("-inf")  # extra ADVP -> filtered
    assert f.parses == 2 and f.rejected == 1


def test_cfg_reject_short_circuits_parser(stub_parses):
    f = _filtered()
    w = asyncio.run(f.complete(list(b"the fox jumps.")))
    assert w == float("-inf")
    assert stub_parses == []  # CFG said no; benepar never consulted


def test_parse_cache_and_selfcheck_warms_it(stub_parses):
    f = _filtered()
    assert f.check(" the cat sleeps.") is True  # pipeline self-check (strips)
    asyncio.run(f.complete(list(b"the cat sleeps.")))
    asyncio.run(f.complete(list(b"the cat sleeps.")))
    assert f.parses == 1  # one distinct string, one parse
    assert stub_parses == ["the cat sleeps."]


def test_text_reference_still_parses(stub_parses):
    f = StructureFiltered(BoolCFG.from_lark(GRAMMAR), "the cat sleeps.")
    assert f.ref_shape == shape(REF_TREE)
    assert stub_parses == ["the cat sleeps."]


def test_inner_exposed_for_trie_unwrap():
    f = _filtered()
    # mimic._run_seeds hands getattr(cfg, "inner", cfg) to the chunk trie
    assert isinstance(f.inner, BoolCFG)


# ---------------------------------------------------------------------------
# Config-hash elision (Phase C2, unit half). Since 2026-07-15 the full preset
# resolves benepar_check ON, so "at default" for elision purposes means the
# key's *introduction-era* OFF value, pinned explicitly — that is what keeps
# every archived pre-gate config on its on-disk hash/slug.
# ---------------------------------------------------------------------------

def test_benepar_check_elided_at_archival_off():
    cfg = resolve_config({"model": "unsloth/Llama-3.2-1B",
                          "benepar_check": False})
    pre_key = {k: v for k, v in cfg.items() if k != "benepar_check"}
    assert config_hash(cfg) == config_hash(pre_key)


def test_benepar_check_changes_hash_when_on():
    off = resolve_config({"model": "unsloth/Llama-3.2-1B",
                          "benepar_check": False})
    on = resolve_config({"model": "unsloth/Llama-3.2-1B",
                         "benepar_check": True})
    assert config_hash(off) != config_hash(on)
    # the full preset's default IS the on state
    default = resolve_config({"model": "unsloth/Llama-3.2-1B"})
    assert config_hash(default) == config_hash(on)


# The removed near-tie tolerance survives only as a legacy hash key
# (specs.LEGACY_KEYS): archived configs keep their hashes, the live recipe
# does not carry it, and a nonzero value cannot run.

def test_live_recipe_has_no_tolerance_key():
    assert "benepar_check_gap" not in resolve_config({})


def test_legacy_tolerance_keeps_archived_hashes():
    live = resolve_config({"model": "unsloth/Llama-3.2-1B"})
    at_none = resolve_config({"model": "unsloth/Llama-3.2-1B",
                              "benepar_check_gap": None})
    assert config_hash(at_none) == config_hash(live)
    tolerant = resolve_config({"model": "unsloth/Llama-3.2-1B"},
                              defaults_as_of="2026-09-26")
    assert tolerant["benepar_check_gap"] == 1.0
    assert config_hash(tolerant) != config_hash(live)


def test_nonzero_tolerance_refuses_to_run():
    assert_runnable(resolve_config({"benepar_check_gap": 0}))
    with pytest.raises(ValueError):
        assert_runnable(resolve_config({}, defaults_as_of="2026-09-26"))
