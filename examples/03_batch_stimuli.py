"""Example 3: Batch-generating matched stimuli to CSV.

Useful for psycholinguistics experiments or building synthetic datasets: reads
a list of (id, reference, prompt) items, generates novel variants whose
structure is verified by benepar, reuses a single LLM instance while clearing
KV caches between items, and exports results to CSV.

Usage:
    python -W ignore examples/03_batch_stimuli.py
    python -W ignore examples/03_batch_stimuli.py --output outputs/stimuli.csv --particles 8 --best-of 3
"""

import argparse
import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simon_says import SyntacticGenerator

DEFAULT_ITEMS = [
    {
        "id": "rel_clause_01",
        "reference": "The student who won the prize thanked her teacher.",
        "prompt": "Topic: sports.",
    },
    {
        "id": "preposed_pp_02",
        "reference": "Before the heavy storm, the sailors lowered the sails.",
        "prompt": "Topic: winter travel.",
    },
    {
        "id": "question_03",
        "reference": "Why did the baker leave the oven open?",
        "prompt": "Topic: science.",
    },
]


def load_items(path: str | None) -> list[dict]:
    if path is None:
        return DEFAULT_ITEMS
    items = []
    with Path(path).open(encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                items.append(json.loads(line))
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description="Batch-generate matched stimuli.")
    ap.add_argument("--input", default=None, help="Optional JSONL with {id, reference, prompt}.")
    ap.add_argument("--output", default=None, help="Optional output CSV path.")
    ap.add_argument("--model", default="unsloth/Llama-3.2-1B")
    ap.add_argument("--particles", type=int, default=8)
    ap.add_argument("--best-of", type=int, default=3)
    ap.add_argument("--strict", action="store_true")
    args = ap.parse_args()

    items = load_items(args.input)
    gen = SyntacticGenerator(model=args.model)

    rows = []
    for item in items:
        res = gen.generate(
            reference=item["reference"],
            prompt=item.get("prompt", "Write a sentence."),
            particles=args.particles,
            best_of=args.best_of,
            strict=args.strict,
        )
        pick = res.best_novel or res.best
        row = {
            "id": item["id"],
            "reference": res.reference,
            "prompt": res.prompt,
            "generated": pick.text if pick else "",
            "is_novel": (not pick.is_reference) if pick else False,
            "logp": f"{pick.logp:.3f}" if pick else "",
            "n_candidates": len(res.candidates),
            "elapsed_s": f"{res.elapsed_s:.2f}",
        }
        rows.append(row)
        print(f"[{row['id']}] {row['generated'] or '(no completion)'}  ({row['elapsed_s']}s)")

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with out_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)
        print(f"\nWrote {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
