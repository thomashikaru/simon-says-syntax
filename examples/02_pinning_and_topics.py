"""Example 2: Pinning target constructions across multiple topics.

Useful for language-teaching worksheets and grammar drills: wrap the target
construction in square brackets `[...]` so that it appears verbatim in every
output, while the rest of the sentence adapts to each topic.

Usage:
    python -W ignore examples/02_pinning_and_topics.py
    python -W ignore examples/02_pinning_and_topics.py --model gpt2 --particles 8 --best-of 2
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simon_says import SyntacticGenerator


def main() -> None:
    ap = argparse.ArgumentParser(description="Pin constructions across topics.")
    ap.add_argument("--model", default="unsloth/Llama-3.2-1B")
    ap.add_argument("--particles", type=int, default=8)
    ap.add_argument("--best-of", type=int, default=3)
    args = ap.parse_args()

    # Load the LLM once and reuse it across every topic.
    gen = SyntacticGenerator(model=args.model)

    reference = "[As far as] I know, the store closes early."
    topics = ["weather", "travel", "music"]

    print(f"Reference with pinned phrase: {reference}\n")
    for topic in topics:
        result = gen.generate(
            reference=reference,
            prompt=f"Topic: {topic}.",
            particles=args.particles,
            best_of=args.best_of,
        )
        best = result.best_novel or result.best
        if best is None:
            print(f"  [{topic}] (no completion — try larger budget)")
        else:
            print(f"  [{topic}] {best.text}  (logp={best.logp:.2f}, {result.elapsed_s:.1f}s)")


if __name__ == "__main__":
    main()
