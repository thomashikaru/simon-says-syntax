"""Aggregate a sweep's per-config summaries into one tidy table.

    .venv/bin/python -m expkit.aggregate --sweep sweeps/e2_ladder.json

Reads each config dir's config.json + metrics_summary.json (run
expkit.evaluate first; configs without metrics still appear with their
generation-side stats), writes <sweep>/summary.csv and summary.md, and
prints the markdown. Columns: the config keys that VARY across the sweep,
then the metric summary fields. STDLIB ONLY.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

from .specs import RESULTS_ROOT, load_sweep

METRIC_ORDER = [
    "n_items", "n_errors", "completion_rate", "mean_n_support",
    "top1_sm", "top1_f1", "top1_sm_all_items", "top1_f1_all_items",
    "support_sm_rate", "top1_parseable_rate",
    "diversity_1gram", "diversity_2gram", "diversity_3gram",
    "conforming_diversity_1gram", "conforming_diversity_2gram",
    "conforming_diversity_3gram",
    "top1_fluency_logp", "top1_pmi", "support_pmi_mean",
    "mean_elapsed_s",
    "legacy_top1_f1_xefteri", "legacy_top1_exact_match",
    "legacy_top1_structure_match",
    # pre-v2 summaries (old key names) still render: unknown keys are
    # simply absent from METRIC_ORDER and hidden; re-evaluate to refresh.
]


def _fmt(v):
    if v is None:
        return ""
    if isinstance(v, float):
        return f"{v:.3f}"
    return str(v)


def collect(root):
    rows = []
    for cfg_dir in sorted(d for d in root.iterdir() if d.is_dir()):
        cfg_path = cfg_dir / "config.json"
        if not cfg_path.exists():
            continue
        cfg = json.loads(cfg_path.read_text())["config"]
        row = {"slug": cfg_dir.name, "_config": cfg}
        n_done = len(list((cfg_dir / "items").glob("*.json"))) \
            if (cfg_dir / "items").is_dir() else 0
        row["items_done"] = n_done
        summary_path = cfg_dir / "metrics_summary.json"
        if summary_path.exists():
            row.update(json.loads(summary_path.read_text()))
        rows.append(row)
    return rows


def varying_keys(rows):
    configs = [r["_config"] for r in rows]
    if not configs:
        return []
    keys = sorted(configs[0])
    return [k for k in keys
            if len({json.dumps(c.get(k), sort_keys=True)
                    for c in configs}) > 1]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--results-root", default=RESULTS_ROOT)
    args = ap.parse_args()

    sweep = load_sweep(args.sweep)
    root = Path(args.results_root) / sweep["name"]
    rows = collect(root)
    if not rows:
        sys.exit(f"no config dirs under {root}")

    vary = varying_keys(rows)
    metric_cols = [m for m in METRIC_ORDER + ["items_done"]
                   if any(m in r for r in rows)]
    header = vary + metric_cols + ["slug"]

    table = []
    for r in rows:
        table.append([_fmt(r["_config"].get(k)) for k in vary]
                     + [_fmt(r.get(m)) for m in metric_cols]
                     + [r["slug"]])

    with open(root / "summary.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(table)

    md = ["| " + " | ".join(header) + " |",
          "|" + "|".join("---" for _ in header) + "|"]
    md += ["| " + " | ".join(row) + " |" for row in table]
    text = "\n".join(md)
    (root / "summary.md").write_text(text + "\n")
    print(text)
    print(f"\nwrote {root / 'summary.csv'} and summary.md")


if __name__ == "__main__":
    main()
