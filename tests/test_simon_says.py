"""Unit tests for the high-level Python API in simon_says.py.

Runs without loading any LLM (uses benepar + lexicon.parsed2.json).
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import simon_says as ss  # noqa: E402


def test_filter_lexicon_preserves_meta_and_filters_open_classes(tmp_path):
    vocab = {"dog", "cat", "garden", "runs", "sleeps", "quietly", "happy"}
    out_path = tmp_path / "custom_lexicon.json"
    data = ss.filter_lexicon(
        vocab,
        output_path=out_path,
        keep_closed_classes=True,
    )
    assert out_path.exists()
    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded["meta"]["builder"] == "lexicon_parsed"
    assert loaded["meta"]["filtered_vocab_size"] == len(vocab)
    assert set(loaded["categories"]["N_DET"]) <= vocab
    assert "dog" in loaded["categories"]["N_DET"]
    # Closed classes preserved by default
    assert len(loaded["categories"]["DET"]) > 0
    assert "the" in loaded["categories"]["DET"]


def test_filter_lexicon_can_restrict_closed_classes_too():
    vocab = {"the", "a", "dog", "sleeps"}
    data = ss.filter_lexicon(vocab, keep_closed_classes=False)
    assert set(data["categories"]["DET"]) <= vocab
    assert "the" in data["categories"]["DET"]


def test_inspect_skeleton_with_pinning_and_strict_mode():
    info_lenient = ss.inspect_skeleton(
        "[As far as] I know, the store closes early.",
        strict=False,
        slot_audit=True,
    )
    assert info_lenient.reference == "As far as I know, the store closes early."
    assert info_lenient.frozen_words == ["As", "far", "as"]
    assert any(s["pinned"] and s["word"] == "As" for s in info_lenient.slots)
    assert any(s["slot_type"] == "N_DET" and s["word"] == "store" for s in info_lenient.slots)

    info_strict = ss.inspect_skeleton(
        "After the meeting, she quietly left the room.",
        strict=True,
        slot_audit=False,
    )
    # In strict mode, determiners/pronouns/prepositions freeze
    det_slots = [s for s in info_strict.slots if s["pos"] == "DT"]
    assert det_slots and all(s["slot_type"] == "FROZEN" for s in det_slots)


def test_generation_result_novel_filtering():
    cands = [
        ss.Candidate(text="The cat sleeps.", logp=-10.0, pooled_weight=0.6, is_reference=True),
        ss.Candidate(text="The dog barks.", logp=-11.2, pooled_weight=0.4, is_reference=False),
    ]
    res = ss.GenerationResult(
        reference="The cat sleeps.",
        prompt="Topic: pets.",
        candidates=cands,
        tree_str="(TOP (S ...))",
        grammar_text="start: ...",
        frozen_words=[],
        n_verified_parses=2,
        elapsed_s=1.2,
    )
    assert res.best.text == "The cat sleeps."
    assert res.best_novel.text == "The dog barks."
    assert len(res.novel_candidates) == 1
