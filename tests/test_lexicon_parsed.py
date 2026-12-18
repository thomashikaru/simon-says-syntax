"""Unit tests for Rule 2 — word lists from the parsed corpus
(lexicon_parsed.py, docs/PLAN-parser-derived-lexicon.md) — and for the guard
that keeps the new slot rules from being paired with an old lexicon.

    .venv/bin/python -m pytest tests/test_lexicon_parsed.py -q

No corpus, no parser: the shards are hand-written bracketed trees, so what is
under test is the counting rule, the threshold arithmetic, and the loader.
"""

import argparse
import gzip
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import lexicon_parsed as lp  # noqa: E402
import mimic  # noqa: E402
import mimic_neural as mn  # noqa: E402

from conftest import write_parsed_lexicon  # noqa: E402

CAT = "(TOP (S (NP (DT the) (NN cat)) (VP (VBZ sleeps)) (. .)))"
CAR_KEYS = "(TOP (S (NP (DT the) (NN car) (NNS keys)) (VP (VBP sit)) (. .)))"
CLITIC = ("(TOP (S (NP (PRP i)) (VP (VBP ca) (RB n't) (VP (VB sleep))) "
          "(. .)))")
DIGITS = "(TOP (S (NP (CD 1970s) (NNS cats)) (VP (VBP sleep)) (. .)))"


def count(lines, limit=None):
    # the hand trees below are lowercase fragments; the well-formedness rule
    # (tested on its own further down) is bypassed so they count
    return lp.count_trees(lines, mn.slot_types, mn.is_clitic, limit=limit,
                          wellformed=lambda leaves: True)


# --- the well-formedness rule (corpus_parse.is_wellformed) -----------------

from corpus_parse import is_wellformed  # noqa: E402

TABLE_ROW = ("(TOP (NP (CD 2000) (: -) (CD 01) (NN rowspan) (CD 5) "
             "(NNP Plymouth) (NNP Argyle)))")
CAP_CAT = "(TOP (S (NP (DT The) (NN cat)) (VP (VBZ sleeps)) (. .)))"
STRAY = "(TOP (S (NP (PRP I)) (VP (VBD d) (VP (VB like) (NP (NN tea)))) (. .)))"


@pytest.mark.parametrize("tokens,ok", [
    ("The cat sleeps .".split(), True),
    ("I am a cat !".split(), True),          # a and I are the one-letter words
    ("Is it a cat ?".split(), True),
    ("the cat sleeps .".split(), False),      # no capital
    ("The cat sleeps".split(), False),        # no terminal punctuation
    ("The cat sleeps ,".split(), False),
    ("I d like tea .".split(), False),        # stray letter (stripped apostrophe)
    ("I ll go .".split(), False),             # clitic remnant (stripped apostrophe)
    ("They re here .".split(), False),
    ("We ve won .".split(), False),
    ("I will go .".split(), True),
    ("2000 - 01 rowspan 5 Plymouth Argyle".split(), False),
    (["Hi"], False),
])
def test_wellformed_rule(tokens, ok):
    assert is_wellformed(tokens) is ok


def test_count_skips_trees_that_are_not_wellformed():
    c = lp.count_trees([CAP_CAT, CAT, TABLE_ROW, STRAY, "", CAP_CAT],
                       mn.slot_types, mn.is_clitic)
    assert c["n_trees"] == 2                  # the two capitalized sentences
    assert c["n_skipped_wellformed"] == 3     # lowercase, table row, stray d
    assert c["n_failed"] == 1
    assert c["slot"]["N_DET"] == {"cat": 2}
    assert "rowspan" not in c["form"] and "d" not in c["form"]


def test_merge_sums_skipped_wellformed():
    a = {"slot": {}, "form": {}, "n_trees": 1, "n_failed": 0,
         "n_skipped_wellformed": 2, "n_leaves": 3, "n_words": 3}
    b = dict(a, n_skipped_wellformed=5)
    assert lp.merge_counts([a, b])["n_skipped_wellformed"] == 7


# --- what gets counted ------------------------------------------------------

def test_counts_use_slot_types():
    """A modifier noun lands in N_MOD, not in a bare-noun class — the point of
    running the production slot rules over the corpus."""
    c = count([CAR_KEYS])
    assert c["slot"]["N_MOD"] == {"car": 1}
    assert c["slot"]["N_PL"] == {"keys": 1}
    assert c["slot"]["DET"] == {"the": 1}


def test_frozen_leaves_are_not_counted():
    c = count([CAT])
    counted = {w for words in c["slot"].values() for w in words}
    assert "." not in counted            # punctuation freezes
    assert counted == {"the", "cat", "sleeps"}


def test_clitic_host_is_not_counted():
    """"ca" in "ca n't" is an artifact of the clitic split, not a word that can
    fill the slot."""
    c = count([CLITIC])
    counted = {w for words in c["slot"].values() for w in words}
    assert "ca" not in counted and "n't" not in counted
    assert "sleep" in counted            # the rest of the sentence is fine


def test_non_alphabetic_forms_are_not_counted():
    c = count([DIGITS])
    counted = {w for words in c["slot"].values() for w in words}
    assert "1970s" not in counted
    assert "cats" in counted


def test_form_totals_cover_every_leaf():
    c = count([CAT])
    assert c["form"] == {"the": 1, "cat": 1, "sleeps": 1, ".": 1}
    assert c["n_leaves"] == 4
    assert c["n_words"] == 3          # the period carries no alphanumeric


def test_empty_lines_are_failed_parses():
    c = count([CAT, "", "  ", CAT])
    assert c["n_trees"] == 2 and c["n_failed"] == 2


def test_limit_stops_early():
    assert count([CAT] * 10, limit=3)["n_trees"] == 3


# --- Rule 2 arithmetic ------------------------------------------------------

@pytest.mark.parametrize("n_words,k", [
    (0, 0), (400_000, 0), (500_000, 0), (600_000, 1), (1_000_000, 1),
    (1_499_999, 1), (1_500_001, 2), (36_678_971, 37),
])
def test_threshold_is_once_per_million(n_words, k):
    assert lp.threshold(n_words) == k


def test_membership_is_at_the_threshold_not_above_it():
    counts = {"slot": {"N_DET": {"in": 3, "out": 2}},
              "form": {"in": 3, "out": 2}, "n_words": 3_000_000}
    cats, k = lp.build_categories(counts, ("N_DET",))
    assert k == 3
    assert cats["N_DET"] == ["in"]


def test_membership_needs_a_share_of_the_words_uses():
    # "there" as a determiner: 30 uses, but a tiny share of all its uses
    # (a parser mistag); "me" as a subject: a real share, so it stays.
    counts = {"slot": {"DET": {"there": 30, "the": 900},
                       "PRON_NOM": {"me": 110}},
              "form": {"there": 30_000, "the": 1000, "me": 1000},
              "n_words": 10_000_000}
    cats, _ = lp.build_categories(counts, ("DET", "PRON_NOM"))
    assert cats["DET"] == ["the"]
    assert cats["PRON_NOM"] == ["me"]
    at_share = {"slot": {"DET": {"x": 10}}, "form": {"x": 1000},
                "n_words": 1_000_000}
    assert lp.build_categories(at_share, ("DET",))[0]["DET"] == ["x"]


def test_blocklist_drops_members():
    counts = {"slot": {"N_DET": {"cat": 5, "damn": 5}},
              "form": {"cat": 5, "damn": 5}, "n_words": 1_000_000}
    cats, _ = lp.build_categories(counts, ("N_DET",), blocklist={"damn"})
    assert cats["N_DET"] == ["cat"]


def test_blocklist_file_is_lowercased():
    path = ROOT / "blocklist_en.txt"
    words = lp.load_blocklist(path)
    assert words and all(w == w.lower() for w in words)


def test_every_inventory_class_is_written_even_when_empty():
    counts = {"slot": {"N_DET": {"cat": 5}}, "form": {"cat": 5},
              "n_words": 1_000_000}
    cats, _ = lp.build_categories(counts, mn.LEXICON_SLOT_TYPES)
    assert set(cats) == set(mn.LEXICON_SLOT_TYPES)
    assert cats["N_PL"] == []          # empty is legitimate
    assert cats["N_DET"] == ["cat"]


def test_the_in_code_paradigms_are_not_lexicon_classes():
    """BE_FIN/DO_FIN/HAVE_FIN stay as the fixed forms of be/do/have."""
    for name in ("BE_FIN", "DO_FIN", "HAVE_FIN"):
        assert name in mn.SLOT_TYPES
        assert name not in mn.LEXICON_SLOT_TYPES


# --- merge ------------------------------------------------------------------

def test_merge_sums_slot_form_and_totals():
    a, b = count([CAT]), count([CAT, CAR_KEYS])
    merged = lp.merge_counts([a, b])
    assert merged["n_trees"] == 3
    assert merged["n_leaves"] == a["n_leaves"] + b["n_leaves"]
    assert merged["n_words"] == a["n_words"] + b["n_words"]
    assert merged["slot"]["N_DET"] == {"cat": 2}
    assert merged["slot"]["N_MOD"] == {"car": 1}
    assert merged["form"]["the"] == 3


# --- end to end: count -> merge -> build -> load ----------------------------

@pytest.fixture
def built(tmp_path):
    """Run the three subcommands over a hand-written shard."""
    trees = tmp_path / "corpus_trees"
    trees.mkdir()
    # the CLI applies the well-formedness rule, so the shard holds real
    # sentences: capitalized, with terminal punctuation
    cap = lambda t: t.replace("(DT the)", "(DT The)").replace("(PRP i)", "(PRP I)")
    with gzip.open(trees / "shard_0000.trees.gz", "wt") as f:
        f.write("\n".join([cap(CAT), cap(CAR_KEYS), ""] * 4) + "\n")
    with gzip.open(trees / "shard_0001.trees.gz", "wt") as f:
        f.write("\n".join([cap(CLITIC)] * 4) + "\n")

    counts_dir = tmp_path / "corpus_counts"
    for shard in (0, 1):
        lp.cmd_count(argparse.Namespace(shard=shard, trees=str(trees),
                                        out=str(counts_dir), limit=None))
    merged = tmp_path / "lexicon_counts.json.gz"
    lp.cmd_merge(argparse.Namespace(counts=str(counts_dir), out=str(merged)))

    out = tmp_path / "lexicon.parsed.json"
    lp.cmd_build(argparse.Namespace(
        counts=str(merged), manifest=str(tmp_path / "missing.json"),
        out=str(out), blocklist=str(ROOT / "blocklist_en.txt"), force=False))
    return out


def test_end_to_end_writes_a_loadable_lexicon(built):
    body = json.loads(built.read_text())
    assert body["meta"]["builder"] == "lexicon_parsed"
    assert body["meta"]["k"] == 0            # a 12-tree corpus: k rounds to 0
    assert body["meta"]["n_trees"] == 12
    assert body["meta"]["git_head"]
    assert body["meta"]["corpus_manifest_sha256"] is None   # no manifest
    assert set(body["categories"]) == set(mn.LEXICON_SLOT_TYPES)
    assert body["categories"]["N_MOD"] == ["car"]
    assert body["categories"]["ADJ_EST_PRED"] == []


def test_build_refuses_to_overwrite(built):
    with pytest.raises(SystemExit):
        lp.cmd_build(argparse.Namespace(
            counts=str(built.parent / "lexicon_counts.json.gz"),
            manifest=None, out=str(built), blocklist=None, force=False))


def test_built_lexicon_passes_the_guard(built):
    saved = (dict(mimic.LEXICON), mimic.LEXICON_META, mimic.LEXICON_SOURCE)
    try:
        mimic.load_lexicon(str(built))
        assert mn.category_words("N_MOD") == ["car"]
        assert mn.category_words("N_PL") == ["keys"]
        assert mn.category_words("BE_FIN") == mn.CLOSED["BE_FIN"]
    finally:
        mimic.LEXICON.clear()
        mimic.LEXICON.update(saved[0])
        mimic.LEXICON_META, mimic.LEXICON_SOURCE = saved[1], saved[2]


def test_manifest_provenance_is_recorded(tmp_path):
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"total_lines": 7, "total_tokens": 42,
                                    "budgets_whitespace_words": {"x": 1}}))
    counts = {"slot": {}, "form": {}, "n_words": 10, "n_trees": 1,
              "n_failed": 0}
    body = lp.build_lexicon(counts, ("N_DET",), manifest_path=str(manifest))
    assert len(body["meta"]["corpus_manifest_sha256"]) == 64
    assert body["meta"]["manifest"]["total_lines"] == 7


# --- the loader guard -------------------------------------------------------

@pytest.fixture
def restore_lexicon():
    saved = (dict(mimic.LEXICON), mimic.LEXICON_META, mimic.LEXICON_SOURCE)
    yield
    mimic.LEXICON.clear()
    mimic.LEXICON.update(saved[0])
    mimic.LEXICON_META, mimic.LEXICON_SOURCE = saved[1], saved[2]


def _write_legacy_lexicon(path):
    """Minimal non-parsed lexicon (no meta.builder == 'lexicon_parsed')."""
    body = {"meta": {"tier": "T3s"}, "categories": {"N_DET": ["cat", "dog"]}}
    path.write_text(json.dumps(body))
    return str(path)


def test_old_lexicon_refuses_to_resolve_a_list(tmp_path, restore_lexicon):
    """A non-parsed lexicon loads fine — resolving a word list from it is what
    raises, and the message names the builder required."""
    legacy = _write_legacy_lexicon(tmp_path / "lexicon.T3s.json")
    mimic.load_lexicon(legacy)
    with pytest.raises(RuntimeError) as exc:
        mn.category_words("N_DET")
    msg = str(exc.value)
    assert "lexicon_parsed" in msg and "pre-parsed-lexicon" in msg
    assert "lexicon.T3s.json" in msg


def test_guard_covers_every_lexicon_resolved_class(tmp_path, restore_lexicon):
    legacy = _write_legacy_lexicon(tmp_path / "lexicon.T3s.json")
    mimic.load_lexicon(legacy)
    for cat in ("DET", "PREP", "MODAL", "PRON", "TV_ANY", "ADV_PRE"):
        with pytest.raises(RuntimeError):
            mn.category_words(cat)
    with pytest.raises(RuntimeError):
        mn.closed_class_words()
    # the in-code paradigms never touch the lexicon and stay available
    assert mn.category_words("BE_FIN") == mn.CLOSED["BE_FIN"]
    assert mn.category_words("AUX_ANY") == mn.AUX_ANY


def test_guard_passes_for_a_parsed_lexicon(tmp_path, restore_lexicon):
    mimic.load_lexicon(write_parsed_lexicon(tmp_path / "lex.json"))
    assert mn.category_words("DET")
    assert set(mn.category_words("TV_ANY")) == (
        set(mimic.LEXICON["TV_SG"]) | set(mimic.LEXICON["TV_PL"]))
    assert set(mn.category_words("PRON")) == (
        set(mimic.LEXICON["PRON_NOM"]) | set(mimic.LEXICON["PRON_ACC"]))


def test_closed_class_words_come_from_the_lexicon(tmp_path, restore_lexicon):
    """A closed-class word missing here can never be generated: this set is
    what the canonical-spelling trie is built from."""
    mimic.load_lexicon(write_parsed_lexicon(tmp_path / "lex.json"))
    words = mn.closed_class_words()
    for cat in mn.CLOSED_SLOT_TYPES:
        assert set(mimic.LEXICON[cat]) <= words, cat
    assert set(mn.CLOSED["BE_FIN"]) <= words      # in-code paradigms too
    assert set(mn.AUX_ANY) <= words


def test_hand_grammar_is_left_alone_by_a_parsed_lexicon(tmp_path,
                                                        restore_lexicon):
    """mimic.py's own hand-grammar mode embeds DET_SG/N_SG/... — categories a
    parsed lexicon does not carry — so FULL_GRAMMAR must not be rebuilt from
    one (it would lose every terminal STRUCTURE references)."""
    before = mimic.FULL_GRAMMAR
    mimic.load_lexicon(write_parsed_lexicon(tmp_path / "lex.json"))
    assert mimic.FULL_GRAMMAR == before
