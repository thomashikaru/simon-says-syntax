"""Regression tests for expkit.methods record accounting (imports genlm via
mimic, so unlike test_expkit.py these need the full venv).

    .venv/bin/python -m pytest tests/test_methods.py -q
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from expkit.evaluate import _normalize_record  # noqa: E402
from expkit.methods import completion_counts  # noqa: E402

NEG_INF = float("-inf")


class FakeSequences:
    """completion_counts only touches .contexts and .log_weights."""

    def __init__(self, contexts, log_weights):
        self.contexts = contexts
        self.log_weights = log_weights


EOS = "<eos-sentinel>"  # any non-bytes token reads as the EOS sentinel


def test_completion_counts_excludes_awrs_killed_particles():
    """A fully dead run (all particles AWRS-killed at token one) must count
    zero completions — killed particles end with the EOS sentinel and used
    to surface as a phantom "" completion (2026-07-10 trial, gemma dg_01)."""
    dead = FakeSequences([[EOS]] * 4, [NEG_INF] * 4)
    assert completion_counts(dead) == {}


def test_completion_counts_mixed_run():
    seqs = FakeSequences(
        [[b"a cat", EOS],          # completed, finite weight -> counts
         [b"a cat", EOS],          # duplicate -> frequency 2
         [b"a dog"],               # truncated (no sentinel) -> ignored
         [b"a co", EOS],           # killed mid-run -> ignored
         [EOS]],                   # killed at token one -> ignored
        [-1.0, -2.0, -3.0, NEG_INF, NEG_INF])
    assert completion_counts(seqs) == {"a cat": 2}


def test_normalize_record_strips_phantom_support():
    """Records written before the fix carry an empty-sentence support entry
    and any_completed=True; evaluate must read them as not completed."""
    rec = {"support": [{"sentence": "", "frequency": 96, "pooled_prob": 0.0}],
           "top1": "", "any_completed": True}
    rec = _normalize_record(rec)
    assert rec["support"] == []
    assert rec["top1"] is None
    assert rec["any_completed"] is False


def test_normalize_record_leaves_clean_records_alone():
    rec = {"support": [{"sentence": "A cat sat."}],
           "top1": "A cat sat.", "any_completed": True}
    assert _normalize_record(dict(rec)) == rec
