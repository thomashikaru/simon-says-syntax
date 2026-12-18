"""Metric pass over finished runs: benepar round-trip + tree metrics +
diversity (+ optional LM scores). Generation and evaluation are separate so
the cluster can generate while any machine evaluates, and so metrics can be
recomputed/extended without re-running SMC.

    .venv/bin/python -m expkit.evaluate --sweep sweeps/e2_ladder.json
    .venv/bin/python -m expkit.evaluate --sweep ... --config <slug-suffix> \
        --lm-scores --fluency-model Qwen/Qwen2.5-3B --fluency-top-n 1

Primary metric suite (benchmark v2, PLAN-benchmark-v2-selfconsistent §3.3):
- `sm`  claim-aligned structure match: the re-parsed output equals the
        target tree under reparse_check.shape() — the same comparison the
        generation-time filter certifies (metrics.claim_structure_match)
- `f1`  standard labeled bracketing F1 (evalb conventions) vs the target
Legacy suite (Xefteri et al.'s EM/SM/F1) under `legacy_*` keys, scored
against `meta.gold_tree_xefteri` (their published trees) when present, else
the item's own gold tree — so re-evaluating a pre-v2 archive reproduces the
previously published numbers via the same code path.

Gold-tree source per item: the benchmark's gold_tree when present (the
pinned parse of the reference), else the run record's own reference parse
(reference_tree). Recorded as "gold_source" so the two are never mixed.

Per config dir this writes:
- metrics.jsonl        one line per item (all pairwise + support metrics)
- metrics_summary.json means/rates over items
- sentence_scores.jsonl primary-suite scores of every pooled sentence
                        (item_id, sentence, sm, f1, ...), for selections other
                        than the pooled top-1 (expkit.per_run)
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from .bench import load_benchmark, load_provenance
from .metrics import (claim_structure_match, diversity_summary, echo_summary,
                      f1_evalb, score_pair, structure_match)
from .specs import RESULTS_ROOT, load_sweep

# What mimic._set_prompt appends under style="plain"; the echo metric must
# see it because its "sentence" is candidate scaffold. Keep in sync with
# mimic.PROMPT_TEMPLATE (not imported: mimic pulls torch, this pass is light).
_PLAIN_CUE = "\nOne sentence:"

# Non-completion taxonomy (docs/PLAN-empty-results-mitigation.md §1.1/§1.3):
# O = orthography-forced structural death (the census patterns below make the
#     frozen surface inexpressible by the canonicality chunk trie),
# S = skeleton rejects the reference (grammar/surface contradiction),
# L = satisfiable-but-lost lottery (opener starvation at narrow menus, or a
#     mid-sentence crushed forced chunk under open menus / ESS collapse),
# R = resource dead-end (timeout / memory watchdog).
_ORTHO_CENSUS = [re.compile(p) for p in
                 (r" ' [a-z]", r"\.\.\.", r"`|''", r" - ")]
_PROBE_JSON = (Path(__file__).resolve().parent.parent
               / "results_pub/audit_empty_results/probe_chunk_mass.T3.json")
_probe_cache = None


def _probe_row(item_id):
    """Kill-site data from the archived R1 probe, when present."""
    global _probe_cache
    if _probe_cache is None:
        _probe_cache = {}
        if _PROBE_JSON.exists():
            for r in json.loads(_PROBE_JSON.read_text())["items"]:
                _probe_cache[r["item_id"]] = {
                    "empty_kill_pos": r["kill_pos"],
                    "empty_kill_chunk": r["kill_chunk"],
                    "empty_kill_kind": r["kill_kind"],
                }
    return _probe_cache.get(item_id, {})


def empty_class(rec, item):
    """Class tag for a non-completed item (None when it completed)."""
    if rec.get("error"):
        if rec.get("error") == "skeleton_rejects_reference":
            return "S"
        kind = rec.get("error_kind")
        return ("R" if kind in ("timeout", "memory_runaway", "pool_starvation")
                else "error")
    if rec.get("any_completed", False):
        return None
    if rec.get("accepts_reference") is False:
        return "S"
    if rec.get("benepar_rejected", 0) > 0:
        return "F"  # benepar_check filtered every CFG-complete hypothesis
    ref = rec.get("reference") or item.get("reference", "")
    if any(p.search(ref) for p in _ORTHO_CENSUS):
        return "O"
    return "L"


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _rate(xs):
    xs = [bool(x) for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def _normalize_record(rec):
    """Records written before the 2026-07-10 completion_counts fix can carry
    a phantom empty-sentence support entry from fully dead runs (AWRS-killed
    particles end with the EOS sentinel and were miscounted as completions),
    inflating completion_rate. Strip it so historical records evaluate
    correctly; clean records pass through unchanged."""
    support = [e for e in rec.get("support", []) if e.get("sentence")]
    if len(support) != len(rec.get("support", [])):
        rec["support"] = support
        rec["top1"] = support[0]["sentence"] if support else None
        rec["any_completed"] = bool(support)
    return rec


def _score_v2(gold, pred):
    """Primary pair scores vs the target tree (pred may be None)."""
    if pred is None:
        return {"parseable": False, "sm": False, "f1": 0.0}
    return {"parseable": True,
            "sm": claim_structure_match(gold, pred),
            "f1": f1_evalb(gold, pred)["f1"]}


def evaluate_config(cfg_dir, items_by_id, max_support, lm=None,
                    fluency_style="plain", scorer_name=None, fluency_top_n=1,
                    benchmark_name=None, benchmark_provenance=None):
    """Evaluate every finished item under one config dir. Returns the
    (metrics_rows, summary) it also writes."""
    from .parsing import parse_sentences

    records = []
    for path in sorted((cfg_dir / "items").glob("*.json")):
        records.append(_normalize_record(json.loads(path.read_text())))

    # ---- collect every sentence to parse, across items, one batch ----
    jobs = []  # (record_idx, support_idx, sentence)
    for ri, rec in enumerate(records):
        if rec.get("error"):
            continue
        for si, entry in enumerate(rec.get("support", [])[:max_support]):
            jobs.append((ri, si, entry["sentence"]))
    parsed = parse_sentences([s for _, _, s in jobs])
    trees = {}
    for (ri, si, _), tree in zip(jobs, parsed):
        trees[(ri, si)] = tree

    rows = []
    sentence_rows = []  # one per pooled sentence -> sentence_scores.jsonl
    for ri, rec in enumerate(records):
        row = {"item_id": rec.get("item_id"),
               "error": rec.get("error"),
               "any_completed": rec.get("any_completed", False),
               "n_support": len(rec.get("support", [])),
               "total_elapsed_s": rec.get("total_elapsed_s"),
               "log_ml_per_run": [r["log_ml"] for r in rec.get("runs", [])],
               "n_completed_per_run": [r["n_completed"]
                                       for r in rec.get("runs", [])],
               "n_particles_per_run": [r["n_particles"]
                                       for r in rec.get("runs", [])]}
        item = items_by_id.get(rec["item_id"], {})
        cls = empty_class(rec, item)
        if cls is not None:
            row["empty_class"] = cls
            row.update(_probe_row(rec.get("item_id")))
        if rec.get("error"):
            rows.append(row)
            continue

        gold = item.get("gold_tree") or rec.get("reference_tree")
        row["gold_source"] = ("benchmark" if item.get("gold_tree")
                              else "reference_parse" if gold else "none")
        # Legacy suite target: the published Xefteri tree when the benchmark
        # carries one (v2 files), else the item's own gold tree (v1 files —
        # identical trees, so pre-v2 numbers reproduce exactly).
        gold_legacy = ((item.get("meta") or {}).get("gold_tree_xefteri")
                       or item.get("gold_tree"))

        support = rec.get("support", [])[:max_support]
        sentences = [e["sentence"] for e in support]
        conforming, legacy_conforming = [], []
        if gold:
            v2 = [_score_v2(gold, trees.get((ri, si)))
                  for si in range(len(support))]
            row["top1"] = rec.get("top1")
            row["top1_scores"] = v2[0] if v2 else None
            row["support_sm_rate"] = _rate([s["sm"] for s in v2])
            sentence_rows.extend(
                {"item_id": rec.get("item_id"), "sentence": sent, **s}
                for sent, s in zip(sentences, v2))
            conforming = [sent for sent, s in zip(sentences, v2) if s["sm"]]
        if gold_legacy:
            legacy = [score_pair(gold_legacy, trees.get((ri, si)))
                      for si in range(len(support))]
            row["top1_scores_legacy"] = legacy[0] if legacy else None
            row["legacy_support_structure_match_rate"] = _rate(
                [s["structure_match"] for s in legacy])
            row["legacy_support_exact_match_rate"] = _rate(
                [s["exact_match"] for s in legacy])
            legacy_conforming = [sent for sent, s in zip(sentences, legacy)
                                 if s["structure_match"]]
        row.update(diversity_summary(sentences, prefix="diversity"))
        row.update(diversity_summary(conforming,
                                     prefix="conforming_diversity"))
        row.update(diversity_summary(legacy_conforming,
                                     prefix="legacy_conforming_diversity"))
        prompt_text = rec.get("prompt", "")
        if rec["config"].get("prompt_style", "plain") == "plain":
            prompt_text += _PLAIN_CUE
        row.update(echo_summary(sentences, prompt_text,
                                rec.get("topic_used"),
                                rec.get("reference", "")))

        if lm is not None and sentences:
            import asyncio

            from .scoring import fluency_logp, pmi_topicality
            neutral = rec["config"].get("neutral_prompt", "Write a sentence.")
            top_n = sentences[:fluency_top_n] if fluency_top_n else sentences
            flu = asyncio.run(fluency_logp(lm, top_n, neutral,
                                           style=fluency_style))
            row["top1_fluency_logp"] = flu.get(rec.get("top1"))
            row["support_fluency_logp_mean"] = _mean(list(flu.values()))
            if rec.get("prompt_mode_used") == "topic":
                pmi = asyncio.run(pmi_topicality(lm, top_n,
                                                 rec["prompt"], neutral,
                                                 style=fluency_style))
                row["top1_pmi"] = pmi.get(rec.get("top1"))
                row["support_pmi_mean"] = _mean(list(pmi.values()))
        rows.append(row)

    scored = [r for r in rows if r.get("top1_scores")]
    legacy_scored = [r for r in rows if r.get("top1_scores_legacy")]
    class_counts = {}
    for r in rows:
        if r.get("empty_class"):
            class_counts[r["empty_class"]] = (
                class_counts.get(r["empty_class"], 0) + 1)
    summary = {
        "n_items": len(rows),
        # provenance: which trees and which scorer produced these numbers
        # (metric files are recomputable, so this disambiguates re-evals)
        "benchmark": benchmark_name,
        "benchmark_provenance": benchmark_provenance,
        "fluency_scorer": scorer_name if lm is not None else None,
        "fluency_top_n": fluency_top_n if lm is not None else None,
        "n_errors": sum(1 for r in rows if r.get("error")),
        "empty_class_counts": class_counts,
        # which text the sentences are: "generated" (verbatim system output,
        # 2026-09-28+), "recovered" (older recased records repaired by
        # experiments/recover_generated_text.py), "unmarked" (older records
        # and external baselines, evaluated as stored)
        "sentence_form_counts": dict(sorted(Counter(
            rec.get("sentence_form", "unmarked") for rec in records).items())),
        "completion_rate": _rate([r.get("any_completed") for r in rows
                                  if not r.get("error")]),
        "mean_n_support": _mean([r.get("n_support") for r in rows
                                 if not r.get("error")]),
        "mean_elapsed_s": _mean([r.get("total_elapsed_s") for r in rows]),
        # top-1 primary suite (claim-aligned SM + evalb F1 vs target trees)
        "top1_parseable_rate": _rate([r["top1_scores"]["parseable"]
                                      for r in scored]),
        "top1_sm": _rate([r["top1_scores"]["sm"] for r in scored]),
        "top1_f1": _mean([r["top1_scores"]["f1"] for r in scored]),
        # verified rate: SM over every pooled output, not only the top-1
        "support_sm_rate": _mean([r.get("support_sm_rate")
                                  for r in scored]),
    }
    # all-items variants: every non-completion (empty or error) scores 0, so
    # the denominator is the full benchmark — the number a skeptic computes.
    # The plain top1_* aggregates above are conditional on completion and
    # must be read next to completion_rate.
    summary["n_items_scored"] = len(scored)
    n_unscored = len(rows) - len(scored)
    summary["top1_sm_all_items"] = _rate(
        [r["top1_scores"]["sm"] for r in scored] + [False] * n_unscored)
    summary["top1_f1_all_items"] = _mean(
        [r["top1_scores"]["f1"] for r in scored] + [0.0] * n_unscored)
    # Under the exact re-parse check SM is 100% by construction: every stored
    # sentence passed it, and this pass parses the same string with the same
    # parser and shape(). A miss is a bug to localize (parser drift between
    # nodes, target-tree mismatch, stored text != checked text), never a
    # result. Tolerant-check records (benepar_check_gap > 0) are exempt.
    exact = [r for r, rec in zip(rows, records)
             if (rec.get("config") or {}).get("benepar_check")
             and not (rec.get("config") or {}).get("benepar_check_gap")
             and r.get("top1_scores")]
    misses = {
        "top1": [r["item_id"] for r in exact if not r["top1_scores"]["sm"]],
        "support": [r["item_id"] for r in exact
                    if r.get("support_sm_rate") is not None
                    and r["support_sm_rate"] < 1.0],
    }
    summary["sm_misses_despite_check"] = misses
    if misses["top1"] or misses["support"]:
        print(f"WARNING {cfg_dir.name}: SM misses despite the exact re-parse "
              f"check (a bug, not a result): top1={misses['top1']} "
              f"support={misses['support']}", file=sys.stderr)
    # legacy suite (Xefteri et al. metrics vs their published trees) — the
    # appendix continuity numbers; reproduces pre-v2 summaries exactly when
    # pointed at a v1 benchmark file.
    if legacy_scored:
        n_legacy_unscored = len(rows) - len(legacy_scored)
        summary.update({
            "legacy_top1_f1_xefteri": _mean(
                [r["top1_scores_legacy"]["f1_xefteri"]
                 for r in legacy_scored]),
            "legacy_top1_f1_evalb": _mean(
                [r["top1_scores_legacy"]["f1_evalb"]
                 for r in legacy_scored]),
            "legacy_top1_exact_match": _rate(
                [r["top1_scores_legacy"]["exact_match"]
                 for r in legacy_scored]),
            "legacy_top1_structure_match": _rate(
                [r["top1_scores_legacy"]["structure_match"]
                 for r in legacy_scored]),
            "legacy_top1_correct_length": _rate(
                [r["top1_scores_legacy"]["correct_length"]
                 for r in legacy_scored]),
            "legacy_support_structure_match_rate": _mean(
                [r.get("legacy_support_structure_match_rate")
                 for r in legacy_scored]),
            "legacy_top1_f1_xefteri_all_items": _mean(
                [r["top1_scores_legacy"]["f1_xefteri"]
                 for r in legacy_scored] + [0.0] * n_legacy_unscored),
            "legacy_top1_exact_match_all_items": _rate(
                [r["top1_scores_legacy"]["exact_match"]
                 for r in legacy_scored] + [False] * n_legacy_unscored),
            "legacy_top1_structure_match_all_items": _rate(
                [r["top1_scores_legacy"]["structure_match"]
                 for r in legacy_scored] + [False] * n_legacy_unscored),
        })
    for key in ("diversity_1gram", "diversity_2gram", "diversity_3gram",
                "conforming_diversity_1gram", "conforming_diversity_2gram",
                "conforming_diversity_3gram",
                "legacy_conforming_diversity_1gram",
                "legacy_conforming_diversity_2gram",
                "legacy_conforming_diversity_3gram",
                "top1_fluency_logp",
                "top1_pmi", "support_pmi_mean",
                "echo_scaffold_rate", "echo_topic_rate"):
        summary[key] = _mean([r.get(key) for r in rows])
    summary["top1_echo_scaffold_rate"] = _rate(
        [r.get("echo_scaffold_top1") for r in rows])

    (cfg_dir / "metrics.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n")
    (cfg_dir / "metrics_summary.json").write_text(
        json.dumps(summary, indent=2))
    (cfg_dir / "sentence_scores.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in sentence_rows))
    return rows, summary


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--results-root", default=RESULTS_ROOT)
    ap.add_argument("--benchmark", default=None,
                    help="score against this benchmark file instead of the "
                         "sweep's (e.g. benchmarks/xefteri301.v2.jsonl)")
    ap.add_argument("--config", default=None,
                    help="evaluate only the config dir matching this slug "
                         "or slug/hash suffix (default: all)")
    ap.add_argument("--max-support", type=int, default=64,
                    help="cap on support sentences parsed per item")
    ap.add_argument("--lm-scores", action="store_true",
                    help="also compute fluency/PMI (loads a model)")
    ap.add_argument("--fluency-model", default=None,
                    help="held-out scorer model; default: each config's own "
                         "generator model")
    ap.add_argument("--fluency-top-n", type=int, default=1,
                    help="with --lm-scores, score fluency/PMI for the top-N "
                         "pool sentences only (0 = whole pool)")
    args = ap.parse_args()

    sweep = load_sweep(args.sweep)
    bench_path = Path(args.benchmark or sweep["benchmark"])
    items_by_id = {it["id"]: it for it in load_benchmark(bench_path)}
    provenance = load_provenance(bench_path)
    root = Path(args.results_root) / sweep["name"]
    cfg_dirs = sorted(d for d in root.iterdir()
                      if (d / "items").is_dir()) if root.is_dir() else []
    if args.config:
        cfg_dirs = [d for d in cfg_dirs
                    if d.name == args.config or d.name.endswith(args.config)
                    or args.config in d.name]
        if not cfg_dirs:
            sys.exit(f"no config dir matching {args.config!r} under {root}")
    if not cfg_dirs:
        sys.exit(f"no config dirs with items under {root}")

    lm = None
    lm_model = None
    for cfg_dir in cfg_dirs:
        if args.lm_scores:
            from mimic import make_llm
            cfg = json.loads((cfg_dir / "config.json").read_text())["config"]
            want = args.fluency_model or cfg["model"]
            if want != lm_model:
                lm = make_llm(want, temperature=1.0)
                lm_model = want
        _, summary = evaluate_config(cfg_dir, items_by_id, args.max_support,
                                     lm=lm, scorer_name=lm_model,
                                     fluency_top_n=args.fluency_top_n,
                                     benchmark_name=bench_path.name,
                                     benchmark_provenance=provenance)
        print(f"{cfg_dir.name}:")
        for k, v in summary.items():
            if v is not None:
                print(f"    {k}: {v:.4f}" if isinstance(v, float)
                      else f"    {k}: {v}")


if __name__ == "__main__":
    main()
