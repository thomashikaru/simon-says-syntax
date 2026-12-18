"""Unit tests for the model-free parts of expkit (specs, bench, metrics).

    .venv/bin/python -m pytest tests/test_expkit.py -q

No torch/benepar/genlm imports — these run anywhere, including the cluster
login node.
"""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from expkit import metrics, specs  # noqa: E402
from expkit.bench import load_benchmark  # noqa: E402

GOLD = "(S (NP (DT ?) (NN ?)) (VP (VBZ ?) (ADVP (RB ?))) (. ?))"
SAME = "(S (NP (DT ?) (NN ?)) (VP (VBZ ?) (ADVP (RB ?))) (. ?))"
RELAB = "(S (NP (DT ?) (NN ?)) (VP (VBZ ?) (PRT (RB ?))) (. ?))"   # label diff
SHAPE = "(S (NP (DT ?) (NN ?)) (VP (VBZ ?) (RB ?)) (. ?))"          # flattened


# ---------------------------------------------------------------- specs ----

def test_resolve_config_presets_and_overrides():
    cfg = specs.resolve_config({"method": "gcd"})
    assert cfg["grammar"] and not cfg["canonical"]
    assert cfg["selection"] == "frequency"
    # explicit key beats the preset
    cfg = specs.resolve_config({"method": "gcd", "selection": "pooled"})
    assert cfg["selection"] == "pooled"


def test_resolve_config_rejects_unknown_keys():
    try:
        specs.resolve_config({"partciles": 3})
    except ValueError as e:
        assert "partciles" in str(e)
    else:
        raise AssertionError("typo key accepted")


def test_sweep_expansion_grid_and_hash_stability():
    sweep = {"name": "t", "benchmark": "b",
             "base": {"particles": 4},
             "grid": {"method": ["full", "gcd"], "ess_threshold": [0.0, 0.5]}}
    cfgs = specs.sweep_configs(sweep)
    assert len(cfgs) == 4
    slugs = [s for s, _ in cfgs]
    assert len(set(slugs)) == 4
    # same input -> same slugs (hash stability)
    assert slugs == [s for s, _ in specs.sweep_configs(sweep)]


def test_shards_never_cross_configs():
    items = [{"id": f"i{k}"} for k in range(5)]
    sweep = {"name": "t", "benchmark": "b",
             "grid": {"method": ["full", "gcd"]}}
    runs = specs.expand_runs(sweep, items)
    shards = specs.make_shards(runs, items_per_shard=3)
    assert len(shards) == 4  # 5 items -> shards of 3+2, per config
    for shard in shards:
        assert len({runs[i][0] for i in shard}) == 1


def test_plan_resume_filter(tmp_path):
    items = [{"id": "a"}, {"id": "b"}]
    sweep = {"name": "t", "benchmark": "b", "grid": {"method": ["full"]}}
    p = specs.plan(sweep, items, results_root=tmp_path, items_per_shard=8)
    assert p["remaining_items"] == 2
    slug = p["runs"][0][0]
    done = specs.run_path(tmp_path, "t", slug, "a")
    done.parent.mkdir(parents=True)
    done.write_text("{}")
    p2 = specs.plan(sweep, items, results_root=tmp_path, items_per_shard=8)
    assert p2["remaining_items"] == 1
    assert p2["shards_with_work"] == [0]


def test_item_selection():
    items = [{"id": f"i{k}"} for k in range(10)]
    assert len(specs.select_items(items, {"limit": 3})) == 3
    assert len(specs.select_items(items, {"stride": 4})) == 3
    assert [it["id"] for it in specs.select_items(items, {"ids": ["i7"]})] \
        == ["i7"]


# ---------------------------------------------------------------- bench ----

def test_xefteri_benchmark_is_clean():
    items = load_benchmark(ROOT / "benchmarks" / "xefteri301.jsonl")
    assert len(items) == 301
    assert all(it["gold_tree"] for it in items)
    clean = [it for it in items if it["leaf_words"]]
    assert len(clean) == 301
    for it in clean:
        assert it["meta"]["n_leaves"] == len(it["leaf_words"])


def test_depgen_benchmark_has_topics():
    items = load_benchmark(ROOT / "benchmarks" / "depgen20.jsonl")
    assert len(items) == 20
    assert all(it["topic"] for it in items)
    assert all(it["gold_tree"] is None for it in items)


# --------------------------------------------------------------- metrics ---

def test_f1_identical_trees():
    assert metrics.f1_xefteri(GOLD, SAME)["f1"] == 1.0
    assert metrics.f1_evalb(GOLD, SAME)["f1"] == 1.0
    assert metrics.exact_match(GOLD, SAME)
    assert metrics.structure_match(GOLD, SAME)
    assert metrics.correct_length(GOLD, SAME)


def test_label_change_breaks_exact_not_structure():
    assert not metrics.exact_match(GOLD, RELAB)
    assert metrics.structure_match(GOLD, RELAB)
    assert metrics.f1_xefteri(GOLD, RELAB)["f1"] < 1.0
    assert metrics.f1_evalb(GOLD, RELAB)["f1"] < 1.0


def test_shape_change_breaks_structure():
    assert not metrics.structure_match(GOLD, SHAPE)
    assert metrics.correct_length(GOLD, SHAPE)  # same leaf count
    assert 0.0 < metrics.f1_evalb(GOLD, SHAPE)["f1"] < 1.0


def test_xefteri_f1_counts_preterminals_and_top():
    # A bare preterminal: evalb sees no brackets at all; the Xefteri variant
    # counts the POS span and TOP, so identical trees still score 1.0.
    one = "(NN ?)"
    assert metrics.f1_evalb(one, one)["f1"] == 0.0
    assert metrics.f1_xefteri(one, one)["f1"] == 1.0
    cons = metrics.constituents_xefteri(one)
    assert (0, 1, "NN") in cons and (0, 1, "TOP") in cons


def test_qstring_strips_words_and_top():
    worded = "(S (NP (DT the) (NN cat)) (VP (VBZ sleeps)) (. .))"
    assert metrics.qstring(worded) == \
        "(S (NP (DT ?) (NN ?)) (VP (VBZ ?)) (. ?))"


def test_correct_length_on_raw_sentence():
    assert metrics.correct_length(GOLD, "The cat sleeps quietly .")
    assert not metrics.correct_length(GOLD, "The cat sleeps .")


def test_diversity_matches_their_normalization():
    # 2 sentences, 6 total unigrams; 4 distinct unigrams; 3 distinct bigrams
    # ("the cat" repeats). Denominator is TOTAL UNIGRAMS for every n (their
    # normalization).
    sents = ["the cat sleeps", "the cat runs"]
    assert metrics.distinct_ngrams(sents, 1) == 4 / 6
    assert metrics.distinct_ngrams(sents, 2) == 3 / 6
    assert metrics.distinct_ngrams([], 1) is None


def test_score_pair_handles_unparseable():
    s = metrics.score_pair(GOLD, None)
    assert not s["parseable"] and s["f1_xefteri"] == 0.0


# ------------------------------------------------------------ gold trees ---

def test_gold_tree_leaf_fill_roundtrip():
    """Filling a gold tree's ? leaves and re-stripping them is identity —
    the invariant the gold_tree skeleton path rests on."""
    import nltk
    items = load_benchmark(ROOT / "benchmarks" / "xefteri301.jsonl")
    for it in items[:25]:
        tree = nltk.Tree.fromstring("(TOP " + it["gold_tree"] + ")")
        for pos, w in zip(tree.treepositions("leaves"), it["leaf_words"]):
            tree[pos] = w
        assert metrics.qstring(tree) == metrics.qstring(it["gold_tree"])


def test_dead_run_retries_default_keeps_archived_hashes():
    # the key postdates every archive: at its default it must not enter the
    # hash, and any other value must
    base = specs.resolve_config({})
    assert base["dead_run_retries"] == 2
    without = {k: v for k, v in base.items() if k != "dead_run_retries"}
    assert specs.config_hash(base) == specs.config_hash(without)
    assert specs.config_hash(specs.resolve_config({"dead_run_retries": 0})) != specs.config_hash(base)
