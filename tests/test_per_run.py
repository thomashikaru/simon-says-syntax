"""Tests for the saved particle state (expkit.methods.particle_state) and the
per-run evaluation built on it (expkit.per_run). Imports genlm via mimic, so
these need the full venv.

    .venv/bin/python -m pytest tests/test_per_run.py -q
"""

import json
import math
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from genlm.control.constant import EOS  # noqa: E402
from genlm.control.sampler.sequence import Sequences  # noqa: E402

from expkit import per_run  # noqa: E402
from expkit.methods import particle_state  # noqa: E402

NEG_INF = float("-inf")


def _sequences():
    return Sequences(
        [[b" a", b" cat", EOS],        # finished
         [b" a", b" cat", EOS],        # duplicate sentence
         [b" a caf\xc3", b"\xa9", EOS],  # UTF-8 character split over tokens
         [b" a", b" dog"],             # truncated: no EOS
         [b" a", b" co", EOS],         # killed: EOS with weight -inf
         [EOS]],                       # killed at token one
        [-1.0, -2.0, -1.5, -0.5, NEG_INF, NEG_INF])


def test_particle_state_is_lossless():
    seqs = _sequences()
    state = particle_state(seqs)
    assert [p["sentence"] for p in state] == [
        "a cat", "a cat", "a café", None, None, None]
    assert [p["eos"] for p in state] == [True, True, True, False, True, True]
    assert [p["log_weight"] for p in state] == list(seqs.log_weights)
    for p, ctx in zip(state, seqs.contexts):
        assert [t.encode("latin-1") for t in p["tokens"]] == [
            t for t in ctx if isinstance(t, bytes)]
    json.loads(json.dumps(state))  # JSON-ready, -inf included


def test_run_posterior_matches_genlm():
    seqs = _sequences()
    ours = per_run.run_posterior(particle_state(seqs))
    theirs = {t.strip(): p for t, p in seqs.decoded_posterior.items() if p > 0}
    assert ours.keys() == theirs.keys()
    for s in ours:
        assert ours[s] == pytest.approx(theirs[s])
    assert sum(ours.values()) == pytest.approx(1.0)


def test_run_posterior_of_a_dead_run_is_empty():
    dead = Sequences([[EOS]] * 3, [NEG_INF] * 3)
    assert per_run.run_posterior(particle_state(dead)) == {}
    assert per_run.select({}, "sample", rng=random.Random(0)) is None


def _particle(sentence, log_weight):
    return {"tokens": [], "eos": sentence is not None,
            "log_weight": log_weight, "sentence": sentence}


def _record(item_id="x0"):
    """Run 0 kept its first attempt; run 1 died once and was retried."""
    return {
        "item_id": item_id,
        "runs": [
            {"seed": 0, "attempt": 0, "dead_attempts": [],
             "particles": [_particle("b", math.log(3)),
                           _particle("a", math.log(1)),
                           _particle(None, 0.0)]},
            {"seed": 3, "attempt": 1,
             "dead_attempts": [{"seed": 1,
                                "particles": [_particle(None, NEG_INF)]}],
             "particles": [_particle("c", 0.0)]},
        ],
        "support": [
            {"sentence": "a", "pooled_prob": 0.2, "frequency": 1,
             "logp_rescore": -10.0},
            {"sentence": "b", "pooled_prob": 0.6, "frequency": 1,
             "logp_rescore": -20.0},
            {"sentence": "c", "pooled_prob": 0.2, "frequency": 1,
             "logp_rescore": -30.0},
        ],
    }


def test_selection_rules():
    rec = _record()
    assert per_run.selections(rec, "top_weight", "all", 0) == ["b", "c"]
    assert per_run.selections(rec, "top_lm", "all", 0) == ["a", "c"]
    # first attempts only: run 1's first attempt finished nothing
    assert per_run.selections(rec, "top_weight", "first", 0) == ["b", None]


def test_sample_is_seeded_and_follows_the_weights():
    rec = _record()
    draws = [per_run.selections(rec, "sample", "all", seed)[0]
             for seed in range(2000)]
    assert draws == [per_run.selections(rec, "sample", "all", seed)[0]
                     for seed in range(2000)]
    assert set(draws) == {"a", "b"}
    assert draws.count("b") / len(draws) == pytest.approx(0.75, abs=0.03)


def test_records_without_particles_are_refused():
    rec = _record()
    del rec["runs"][0]["particles"]
    with pytest.raises(ValueError, match="no saved particles"):
        per_run.selections(rec, "sample", "all", 0)


def test_pool_check():
    rec = _record()
    assert per_run.pool_mismatches(rec) == []
    rec["support"][0]["pooled_prob"] = 0.3
    assert any("pooled_prob" in p for p in per_run.pool_mismatches(rec))
    rec = _record()
    rec["support"].pop()
    assert any("sentence sets" in p for p in per_run.pool_mismatches(rec))


def test_evaluate_config(tmp_path):
    (tmp_path / "items").mkdir()
    for item_id in ("x0", "x1"):
        rec = _record(item_id)
        if item_id == "x1":  # run 1 never finishes anything on this item
            rec["runs"][1]["particles"] = [_particle(None, NEG_INF)]
            rec["support"].pop()
        (tmp_path / "items" / f"{item_id}.json").write_text(json.dumps(rec))
    f1 = {"a": 1.0, "b": 0.5, "c": 0.8}
    (tmp_path / "sentence_scores.jsonl").write_text("".join(
        json.dumps({"item_id": i, "sentence": s, "parseable": True,
                    "sm": s != "b", "f1": f1[s]}) + "\n"
        for i in ("x0", "x1") for s in "abc"))
    (tmp_path / "fluency_scores.json").write_text(json.dumps({"items": {
        i: {"fluency_logp": {"a": -10.0, "b": -20.0, "c": -30.0}}
        for i in ("x0", "x1")}}))

    r = per_run.evaluate_config(tmp_path, "top_weight", "all")
    run0, run1 = r["per_run"]
    # run 0 picks "b" on both items; run 1 picks "c" on x0 and nothing on x1
    assert (run0["completion"], run0["sm"], run0["f1_all"]) == (1.0, 0.0, 0.5)
    assert (run1["completion"], run1["sm"], run1["f1_all"]) == (0.5, 1.0, 0.4)
    assert (run0["fluency"], run1["fluency"]) == (-20.0, -30.0)
    s = r["summary"]
    assert s["completion"]["mean"] == pytest.approx(0.75)
    assert s["completion"]["sd"] == pytest.approx(0.5 / math.sqrt(2))
    assert s["naturalness"] is None  # no ratings file
    assert r["missing_scores"] == {"structure": 0, "fluency": 0,
                                   "naturalness": 3}
    assert (tmp_path / "per_run__top_weight__all.json").exists()
