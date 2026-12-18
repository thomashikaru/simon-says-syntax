"""Example 1: Quickstart — generate sentences matching the syntax of a reference.

Usage:
    python -W ignore examples/01_quickstart.py
    python -W ignore examples/01_quickstart.py --model gpt2 --particles 8 --best-of 2
    python -W ignore examples/01_quickstart.py \\
        --reference "After the long meeting, she quietly left the room." \\
        --prompt "Topic: cooking."
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simon_says import SyntacticGenerator, inspect_skeleton


def main() -> None:
    ap = argparse.ArgumentParser(description="Quickstart syntactic generation.")
    ap.add_argument(
        "--reference",
        default="After the long meeting, she quietly left the room.",
        help="Exemplar sentence whose parse structure will be matched.",
    )
    ap.add_argument(
        "--prompt",
        default="Topic: cooking.",
        help="Semantic or topic prompt for the base LLM.",
    )
    ap.add_argument("--model", default="unsloth/Llama-3.2-1B")
    ap.add_argument("--particles", type=int, default=8)
    ap.add_argument("--best-of", type=int, default=3)
    ap.add_argument("--strict", action="store_true", help="Freeze function words.")
    args = ap.parse_args()

    # 1. Inspect the compiled skeleton first (fast, no LLM needed).
    info = inspect_skeleton(args.reference, strict=args.strict)
    print(f"Reference: {info.reference}")
    print("Compiled slots:")
    for slot in info.slots:
        tag = f"{slot['slot_type']} ({slot['n_candidates']} candidates)"
        if slot["pinned"]:
            tag = "PINNED"
        print(f"  {slot['word']:<12} {slot['pos']:<5} -> {tag}")

    # 2. Generate structure-matching sentences on the target topic.
    gen = SyntacticGenerator(model=args.model)
    result = gen.generate(
        reference=args.reference,
        prompt=args.prompt,
        particles=args.particles,
        best_of=args.best_of,
        strict=args.strict,
    )

    print(
        f"\nPrompt: {args.prompt!r}  "
        f"({len(result.candidates)} unique verified candidates in {result.elapsed_s:.1f}s)"
    )
    if not result.candidates:
        print("No candidate completed within this budget. Try raising --particles or --best-of.")
        return

    print("Top candidates (ranked by exact LM log-probability):")
    for cand in result.candidates[:5]:
        echo = " [reference]" if cand.is_reference else ""
        print(f"  {cand.logp:7.2f}  w={cand.pooled_weight:.3f}  {cand.text}{echo}")


if __name__ == "__main__":
    main()
