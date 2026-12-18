"""Stored sentences are exactly the generated text (2026-09-28): no recasing,
and casing variants of a sentence are separate support entries."""

from expkit.methods import _merge_by_text
from mimic import sentence_text


def test_sentence_text_trims_whitespace_and_never_recases():
    assert sentence_text(" mr. cross spent his years alone.\n") == \
        "mr. cross spent his years alone."
    assert sentence_text(" Is it your fault?") == "Is it your fault?"


def test_casing_variants_stay_separate():
    merged = _merge_by_text({
        " mr. x left.": {"pooled_prob": 0.2, "frequency": 1, "logp_rescore": -3.0},
        "mr. x left.": {"pooled_prob": 0.1, "frequency": 2, "logp_rescore": -2.0},
        " Mr. x left.": {"pooled_prob": 0.7, "frequency": 4, "logp_rescore": -1.0},
    })
    assert set(merged) == {"mr. x left.", "Mr. x left."}
    low = merged["mr. x left."]  # whitespace-only variants of one string merge
    assert low["frequency"] == 3 and low["logp_rescore"] == -2.0
    assert abs(low["pooled_prob"] - 0.3) < 1e-9
    assert merged["Mr. x left."]["frequency"] == 4
