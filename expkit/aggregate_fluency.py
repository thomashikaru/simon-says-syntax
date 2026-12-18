"""Overlay a GPU fluency sidecar (expkit.score_fluency) onto the CPU structural
metrics (expkit.evaluate), producing the final metrics_summary.json.

This is the join step of the split eval: benepar structure match runs on CPU
(expkit.evaluate, no --lm-scores) and fluency runs on GPU (expkit.score_fluency
-> fluency_scores.json); this merges the two so metrics_summary.json carries
GPU fluency next to the untouched structural columns. It recomputes ONLY the
fluency aggregate keys and provenance; every structural field (sm, f1,
completion, diversity, legacy) is left byte-identical, so a locked SM column
cannot drift when fluency is re-scored.

    python -m expkit.aggregate_fluency --sweep sweeps/e4_models.json

Idempotent: re-running overlays the current sidecar again. Stdlib only (no
torch, no benepar) so it runs anywhere, including the login node or the laptop.
"""

import argparse
import json
import sys
from pathlib import Path

from .specs import RESULTS_ROOT, load_sweep

# Per-row fluency fields the overlay owns (mirrors expkit.evaluate). Rows with
# no sidecar entry (errors / empty pools) get these cleared to None.
_ROW_KEYS = ("top1_fluency_logp", "support_fluency_logp_mean",
             "top1_pmi", "support_pmi_mean")
# Summary aggregates recomputed from the overlaid rows (the subset of
# expkit.evaluate's summary loop that depends on the scorer).
_SUMMARY_MEAN_KEYS = ("top1_fluency_logp", "top1_pmi", "support_pmi_mean")


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def aggregate_config(cfg_dir):
    """Overlay cfg_dir/fluency_scores.json onto its metrics.jsonl +
    metrics_summary.json. Returns (n_overlaid, before_mean, after_mean)."""
    sidecar = cfg_dir / "fluency_scores.json"
    metrics = cfg_dir / "metrics.jsonl"
    summary_path = cfg_dir / "metrics_summary.json"
    if not sidecar.exists():
        raise FileNotFoundError(f"no fluency_scores.json in {cfg_dir} "
                                "(run expkit.score_fluency first)")
    if not metrics.exists() or not summary_path.exists():
        raise FileNotFoundError(f"no structural metrics in {cfg_dir} "
                                "(run expkit.evaluate first)")
    sc = json.loads(sidecar.read_text())
    entries = sc["items"]
    rows = [json.loads(ln) for ln in metrics.read_text().splitlines() if ln]
    summary = json.loads(summary_path.read_text())
    before = summary.get("top1_fluency_logp")

    for r in rows:
        e = entries.get(r.get("item_id"))
        for k in _ROW_KEYS:
            r[k] = None
        if e is not None:
            for k in _ROW_KEYS:
                if k in e:
                    r[k] = e[k]

    summary["fluency_scorer"] = sc["fluency_scorer"]
    summary["fluency_top_n"] = sc["fluency_top_n"]
    summary["fluency_device"] = sc.get("fluency_device")
    summary["fluency_source"] = "gpu-sidecar"
    for k in _SUMMARY_MEAN_KEYS:
        summary[k] = _mean([r.get(k) for r in rows])

    metrics.write_text("\n".join(json.dumps(r) for r in rows) + "\n")
    summary_path.write_text(json.dumps(summary, indent=2))
    n = sum(1 for r in rows if r.get("top1_fluency_logp") is not None)
    return n, before, summary.get("top1_fluency_logp")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--results-root", default=RESULTS_ROOT)
    ap.add_argument("--config", default=None,
                    help="aggregate only the config dir matching this slug or "
                         "slug/hash suffix (default: all)")
    args = ap.parse_args()

    sweep = load_sweep(args.sweep)
    root = Path(args.results_root) / sweep["name"]
    cfg_dirs = sorted(d for d in root.iterdir()
                      if (d / "fluency_scores.json").exists()) \
        if root.is_dir() else []
    if args.config:
        cfg_dirs = [d for d in cfg_dirs
                    if d.name == args.config or d.name.endswith(args.config)
                    or args.config in d.name]
    if not cfg_dirs:
        sys.exit(f"no config dirs with fluency_scores.json under {root}"
                 + (f" matching {args.config!r}" if args.config else ""))

    for cfg_dir in cfg_dirs:
        n, before, after = aggregate_config(cfg_dir)
        def fmt(x):
            return f"{x:.3f}" if isinstance(x, float) else str(x)
        print(f"{cfg_dir.name}: {n} items overlaid | "
              f"top1_fluency_logp {fmt(before)} -> {fmt(after)}")


if __name__ == "__main__":
    main()
