#!/usr/bin/env python
"""Publication-experiment driver: plan / run sweeps of (config x item) runs.

Supports both local serial execution (`--serial`) and deterministic sharding
for cluster array jobs (`--plan` + `--shard-index`).

    # preflight (STDLIB ONLY — safe on a login node, no ML env needed)
    python3 run_exp.py --sweep sweeps/perrun_32x6_v3.json --plan

    # run one shard (a SLURM array task, or by hand)
    .venv/bin/python run_exp.py --sweep sweeps/perrun_32x6_v3.json --shard-index 0

    # run everything remaining locally, in-process
    .venv/bin/python run_exp.py --sweep sweeps/smoke.json --serial

Resume-safe: finished items are skipped (delete their JSON to redo). Shard
membership is derived deterministically from (sweep, benchmark,
--items-per-shard), so it is stable across resubmits; only the
remaining-work filter changes.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from expkit.bench import load_benchmark  # noqa: E402
from expkit.specs import RESULTS_ROOT, load_sweep, plan  # noqa: E402


def main():
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--sweep", required=True, help="sweep JSON (see sweeps/)")
    ap.add_argument("--plan", action="store_true",
                    help="print the resume-aware plan and exit (stdlib-only)")
    ap.add_argument("--shard-index", type=int, default=None)
    ap.add_argument("--items-per-shard", type=int, default=8,
                    help="max runs per shard; shards never cross configs")
    ap.add_argument("--results-root", default=RESULTS_ROOT)
    ap.add_argument("--serial", action="store_true",
                    help="run ALL remaining runs in-process (local use)")
    args = ap.parse_args()

    sweep = load_sweep(args.sweep)
    items = load_benchmark(sweep["benchmark"])
    p = plan(sweep, items, results_root=args.results_root,
             items_per_shard=args.items_per_shard)

    if args.plan or (args.shard_index is None and not args.serial):
        print(f"OUTPUT_DIR={Path(args.results_root).resolve() / p['sweep_name']}")
        print(f"NUM_SHARDS={p['num_shards']}")
        print(f"REMAINING_ITEMS={p['remaining_items']}")
        print(f"SHARDS_WITH_WORK={','.join(map(str, p['shards_with_work']))}")
        print(f"NUM_CONFIGS={len(p['configs'])}")
        for slug in p["configs"]:
            total = sum(1 for s, _, _ in p["runs"] if s == slug)
            rem = sum(1 for shard in p["remaining_by_shard"]
                      for i in shard if p["runs"][i][0] == slug)
            print(f"# config {slug}: {rem}/{total} remaining")
        if not args.plan:
            print("\n(nothing executed: pass --shard-index N or --serial)")
        return 0

    if args.serial:
        indices = [i for shard in p["remaining_by_shard"] for i in shard]
    else:
        if not 0 <= args.shard_index < p["num_shards"]:
            sys.exit(f"shard index {args.shard_index} out of range "
                     f"(NUM_SHARDS={p['num_shards']})")
        indices = p["remaining_by_shard"][args.shard_index]
    if not indices:
        print("nothing to do (all runs complete for this selection)")
        return 0

    import asyncio

    from expkit.runner import execute_runs
    runs = [p["runs"][i] for i in indices]
    asyncio.run(execute_runs(p["sweep_name"], runs, args.results_root))
    return 0


if __name__ == "__main__":
    sys.exit(main())
