"""Per-run evaluation: one sentence per run, metrics per run, mean and standard
deviation over the runs.

The pooled evaluation (expkit.evaluate) merges an item's best_of runs and
scores the single top-1 sentence of the pool. This one keeps the runs apart.
For every item it takes one sentence from each run, computes each metric over
the benchmark separately for run 0, run 1, ..., and reports the mean and the
sample standard deviation of those per-run values.

It only joins stored files, so a new sampling seed or selection rule needs no
generation, parsing or scoring. Per config dir it reads:

- items/*.json              runs[].particles, runs[].dead_attempts, support
                            (expkit.methods; records older than 2026-10-06
                            have no particles and cannot be used)
- sentence_scores.jsonl     SM and F1 of every pooled sentence (expkit.evaluate)
- fluency_scores.json       fluency of every pooled sentence
                            (expkit.score_fluency --fluency-top-n 0)
- naturalness_scores.json   optional; experiments/rate_naturalness.py --pool

    python -m expkit.per_run --sweep sweeps/perrun_6x6_v3.json
    python -m expkit.per_run --sweep ... --select sample --sample-seed 1
    python -m expkit.per_run --sweep ... --select top_weight --attempts first
    python -m expkit.per_run --sweep ... --check-pool

Selection rules (--select), each applied within one run:
- sample      one draw from the run's posterior over finished sentences
              (probability = normalized weight, as in genlm's
              decoded_posterior); seeded by (--sample-seed, item, run)
- top_weight  the sentence with the most posterior mass in the run
- top_lm      the sentence with the highest exact LM log-probability
              (support[].logp_rescore), the pooled selection rule applied to
              one run

--attempts all (default) uses the attempt the run kept, so a run that found no
finished sentence was retried up to twice. --attempts first uses only the
first attempt: exactly `particles` particles per run.

A run with no finished sentence is a non-completion: it scores 0 in f1_all
and is left out of the SM, fluency and naturalness means, like a non-completed
item in the pooled evaluation.

Writes <cfg_dir>/per_run__<select>[-seed<N>]__<attempts>.json. Stdlib only.
"""

import argparse
import json
import math
import random
import statistics
import sys
from pathlib import Path

from .specs import RESULTS_ROOT, load_sweep

SELECTIONS = ("sample", "top_weight", "top_lm")
METRICS = ("completion", "sm", "f1_all", "fluency", "naturalness",
           "grammaticality")


def run_posterior(particles):
    """{sentence: probability} over a run's finished sentences; {} when no
    particle finished."""
    logw = {}
    for p in particles:
        if p["sentence"] is None:
            continue
        logw.setdefault(p["sentence"], []).append(p["log_weight"])
    if not logw:
        return {}
    top = max(max(ws) for ws in logw.values())
    mass = {s: sum(math.exp(w - top) for w in ws) for s, ws in logw.items()}
    total = sum(mass.values())
    return {s: m / total for s, m in mass.items()}


def attempt_particles(run, attempts):
    """The particles of the attempt to evaluate for one run slot."""
    if attempts == "first" and run["dead_attempts"]:
        return run["dead_attempts"][0]["particles"]
    return run["particles"]


def select(posterior, rule, *, rescore=None, rng=None):
    """One sentence from a run's posterior, or None when it is empty. Ties
    break on the sentence text, so the result never depends on dict order."""
    if not posterior:
        return None
    sentences = sorted(posterior)
    if rule == "sample":
        return rng.choices(sentences,
                           weights=[posterior[s] for s in sentences])[0]
    if rule == "top_weight":
        return max(sentences, key=lambda s: posterior[s])
    if rule == "top_lm":
        return max(sentences, key=lambda s: rescore[s])
    raise ValueError(f"unknown selection rule {rule!r}")


def selections(record, rule, attempts, sample_seed):
    """[sentence or None] for each run slot of one item record."""
    if any("particles" not in run for run in record.get("runs", [])):
        raise ValueError(f"{record['item_id']}: record has no saved "
                         "particles (generated before 2026-10-06)")
    rescore = {e["sentence"]: e["logp_rescore"]
               for e in record.get("support", [])}
    out = []
    for slot, run in enumerate(record.get("runs", [])):
        # str seeds hash with SHA-512 inside random.Random: stable across
        # processes and Python versions, unlike hash()
        rng = random.Random(f"{sample_seed}|{record['item_id']}|{slot}")
        posterior = run_posterior(attempt_particles(run, attempts))
        out.append(select(posterior, rule, rescore=rescore, rng=rng))
    return out


def pool_mismatches(record, tol=2e-6):
    """Check that the saved particles reproduce the record's pooled support:
    same sentences, same frequencies, same pooled probabilities (stored
    rounded to 6 places). Returns a list of problems, empty when they agree."""
    logw, freq = {}, {}
    for run in record["runs"]:
        for p in run["particles"]:
            if p["sentence"] is None:
                continue
            logw.setdefault(p["sentence"], []).append(p["log_weight"])
            freq[p["sentence"]] = freq.get(p["sentence"], 0) + 1
    stored = {e["sentence"]: e for e in record.get("support", [])}
    problems = []
    if set(logw) != set(stored):
        problems.append(f"sentence sets differ: particles-only "
                        f"{sorted(set(logw) - set(stored))}, support-only "
                        f"{sorted(set(stored) - set(logw))}")
        return problems
    if not logw:
        return problems
    top = max(max(ws) for ws in logw.values())
    mass = {s: sum(math.exp(w - top) for w in ws) for s, ws in logw.items()}
    total = sum(mass.values())
    for s, e in stored.items():
        if abs(mass[s] / total - e["pooled_prob"]) > tol:
            problems.append(f"pooled_prob {s!r}: particles "
                            f"{mass[s] / total:.6f} vs stored "
                            f"{e['pooled_prob']:.6f}")
        if freq[s] != e["frequency"]:
            problems.append(f"frequency {s!r}: particles {freq[s]} vs "
                            f"stored {e['frequency']}")
    return problems


def _mean(xs):
    return sum(xs) / len(xs) if xs else None


def load_scores(cfg_dir):
    """Per-sentence score tables keyed by (item_id, sentence). A missing
    file gives an empty table; evaluate_config counts the misses."""
    structure, fluency, natural = {}, {}, {}
    path = cfg_dir / "sentence_scores.jsonl"
    if path.exists():
        for line in path.read_text().splitlines():
            r = json.loads(line)
            structure[(r["item_id"], r["sentence"])] = r
    path = cfg_dir / "fluency_scores.json"
    if path.exists():
        for item_id, e in json.loads(path.read_text())["items"].items():
            for sentence, lp in (e.get("fluency_logp") or {}).items():
                fluency[(item_id, sentence)] = lp
    path = cfg_dir / "naturalness_scores.json"
    if path.exists():
        for item_id, by_sentence in json.loads(
                path.read_text())["items"].items():
            for sentence, e in by_sentence.items():
                natural[(item_id, sentence)] = e
    return structure, fluency, natural


def evaluate_config(cfg_dir, rule="sample", attempts="all", sample_seed=0):
    """Per-run metrics for one config dir. Returns the result dict it also
    writes."""
    records = [json.loads(p.read_text())
               for p in sorted((cfg_dir / "items").glob("*.json"))]
    structure, fluency, natural = load_scores(cfg_dir)
    n_runs = {len(r.get("runs", [])) for r in records if not r.get("error")}
    if len(n_runs) != 1:
        raise ValueError(f"{cfg_dir.name}: items disagree on the number of "
                         f"runs ({sorted(n_runs)})")
    (n_runs,) = n_runs

    chosen = {}  # item_id -> [sentence or None] per run
    for rec in records:
        chosen[rec["item_id"]] = ([None] * n_runs if rec.get("error") else
                                  selections(rec, rule, attempts, sample_seed))

    per_run, missing = [], {"structure": 0, "fluency": 0, "naturalness": 0}
    for slot in range(n_runs):
        picks = [(item_id, sents[slot]) for item_id, sents in chosen.items()]
        done = [(i, s) for i, s in picks if s is not None]
        sm, f1, flu, nat, gram = [], [], [], [], []
        for key in done:
            if key in structure:
                sm.append(bool(structure[key]["sm"]))
                f1.append(structure[key]["f1"])
            else:
                missing["structure"] += 1
            if key in fluency:
                flu.append(fluency[key])
            else:
                missing["fluency"] += 1
            if key in natural:
                nat.append(natural[key]["naturalness"])
                gram.append(natural[key]["grammaticality"])
            else:
                missing["naturalness"] += 1
        per_run.append({
            "run": slot,
            "n_completed": len(done),
            "completion": len(done) / len(picks),
            "sm": _mean(sm),
            # over all items: a non-completion scores 0
            "f1_all": (sum(f1) / len(picks)
                       if len(f1) == len(done) else None),
            "fluency": _mean(flu),
            "naturalness": _mean(nat),
            "grammaticality": _mean(gram),
        })

    summary = {}
    for m in METRICS:
        values = [r[m] for r in per_run if r[m] is not None]
        summary[m] = ({"mean": statistics.mean(values),
                       "sd": statistics.stdev(values) if len(values) > 1
                       else None,
                       "n_runs": len(values)}
                      if len(values) == n_runs else None)
    result = {
        "config_dir": cfg_dir.name,
        "select": rule,
        "sample_seed": sample_seed if rule == "sample" else None,
        "attempts": attempts,
        "n_items": len(records),
        "n_errors": sum(1 for r in records if r.get("error")),
        "n_runs": n_runs,
        "missing_scores": missing,
        "summary": summary,
        "per_run": per_run,
        "selections": chosen,
    }
    tag = rule + (f"-seed{sample_seed}" if rule == "sample" else "")
    (cfg_dir / f"per_run__{tag}__{attempts}.json").write_text(
        json.dumps(result, indent=1, ensure_ascii=False))
    return result


def _fmt(cell, scale=1.0, places=1):
    if cell is None:
        return "--"
    sd = "" if cell["sd"] is None else f" ± {scale * cell['sd']:.{places}f}"
    return f"{scale * cell['mean']:.{places}f}{sd}"


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--results-root", default=RESULTS_ROOT)
    ap.add_argument("--config", default=None,
                    help="only the config dir matching this slug or "
                         "slug/hash suffix (default: all)")
    ap.add_argument("--select", choices=SELECTIONS, default="sample")
    ap.add_argument("--sample-seed", type=int, default=0)
    ap.add_argument("--attempts", choices=("all", "first"), default="all")
    ap.add_argument("--check-pool", action="store_true",
                    help="only verify that the saved particles reproduce "
                         "each record's pooled support; exit 1 on a mismatch")
    args = ap.parse_args()

    sweep = load_sweep(args.sweep)
    root = Path(args.results_root) / sweep["name"]
    cfg_dirs = sorted(d for d in root.iterdir()
                      if (d / "items").is_dir()) if root.is_dir() else []
    if args.config:
        cfg_dirs = [d for d in cfg_dirs if args.config in d.name]
    if not cfg_dirs:
        sys.exit(f"no config dirs with items under {root}")

    if args.check_pool:
        bad = 0
        for cfg_dir in cfg_dirs:
            n = n_bad = 0
            for path in sorted((cfg_dir / "items").glob("*.json")):
                rec = json.loads(path.read_text())
                if rec.get("error"):
                    continue
                n += 1
                problems = pool_mismatches(rec)
                if problems:
                    n_bad += 1
                    print(f"  {cfg_dir.name}/{rec['item_id']}: {problems[0]}")
            print(f"{cfg_dir.name}: {n - n_bad}/{n} records reproduce "
                  "their pooled support")
            bad += n_bad
        sys.exit(1 if bad else 0)

    print(f"select={args.select}"
          + (f" sample_seed={args.sample_seed}" if args.select == "sample"
             else "") + f" attempts={args.attempts}; mean ± sd over runs")
    print(f"{'config':58s} {'Compl.':>11s} {'SM':>12s} {'F1 (all)':>11s} "
          f"{'Fluency':>12s} {'Nat.':>11s}")
    for cfg_dir in cfg_dirs:
        r = evaluate_config(cfg_dir, args.select, args.attempts,
                            args.sample_seed)
        s = r["summary"]
        print(f"{cfg_dir.name[:58]:58s} {_fmt(s['completion'], 100):>11s} "
              f"{_fmt(s['sm'], 100):>12s} {_fmt(s['f1_all'], 100):>11s} "
              f"{_fmt(s['fluency']):>12s} {_fmt(s['naturalness'], 1, 2):>11s}")
        if r["n_errors"] or any(r["missing_scores"].values()):
            print(f"    WARNING: {r['n_errors']} item errors; selected "
                  f"sentences without a score: {r['missing_scores']}")


if __name__ == "__main__":
    main()
