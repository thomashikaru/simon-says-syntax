"""The pipeline's self-checks run on the exemplar as written.

On the cased benchmark (xefteri301.v3) an item's stored first leaf is
lowercase (the grammar admits both casings of it), so the rendered leaves
are not the exemplar. build_pipeline must check the exemplar itself —
grammar acceptance and the exact re-parse check — and on a lowercase (v2)
exemplar nothing changes. The parser is stubbed: no benepar model.
"""

import asyncio

import nltk
import pytest

import reparse_check
from expkit import pipeline
from expkit.specs import resolve_config

pytestmark = pytest.mark.usefixtures("parsed_lexicon")

GOLD = "(S (NP (DT ?) (NN ?)) (VP (VBZ ?)) (. ?))"
PARSE = nltk.Tree.fromstring("(TOP (S (NP (DT the) (NN cat)) (VP (VBZ sleeps)) (. .)))")


@pytest.fixture
def parsed(monkeypatch):
    calls = []

    def fake_parse(text):
        calls.append(text)
        return PARSE

    monkeypatch.setattr(reparse_check, "_parse", fake_parse)
    monkeypatch.setattr(pipeline, "verify_pinned_tree", lambda item, tree: None)
    return calls


def _item(reference):
    return {"id": "t_000", "reference": reference, "gold_tree": GOLD,
            "leaf_words": ["the", "cat", "sleeps", "."], "source": "test"}


def _build(item):
    cfg = resolve_config({"benepar_check": True})
    return asyncio.run(pipeline.build_pipeline(item, cfg))


def test_cased_exemplar_is_what_gets_checked(parsed):
    pipe = _build(_item("The cat sleeps."))
    assert parsed == ["The cat sleeps."]  # not the lowercased rendering
    assert pipe["accepts_reference"] is True
    assert pipe["reference_selfparse_ok"] is True
    assert pipe["normalized"].strip() == "the cat sleeps."  # record unchanged


def test_lowercase_exemplar_unchanged(parsed):
    pipe = _build(_item("the cat sleeps."))
    assert parsed == ["the cat sleeps."]
    assert pipe["accepts_reference"] is True
