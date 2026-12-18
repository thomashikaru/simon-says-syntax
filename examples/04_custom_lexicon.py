"""Example 4: Restricting generation to a custom vocabulary.

Shows how to filter `lexicon.parsed2.json` to a custom word list for learners
or a specific domain while preserving the metadata schema required by
`mimic_neural.py`. By default, the filter keeps closed-class function words
intact (determiners, pronouns, prepositions, and auxiliaries) and restricts
only content words to your list.

Usage:
    python -W ignore examples/04_custom_lexicon.py
    python -W ignore examples/04_custom_lexicon.py --model gpt2 --particles 8 --best-of 2
"""

import argparse
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from simon_says import SyntacticGenerator, filter_lexicon

# A small example beginner-level vocabulary (food, animals, everyday actions).
BEGINNER_VOCAB = {
    # Nouns
    "apple", "apples", "bread", "cake", "cat", "cats", "child", "children",
    "coffee", "cook", "cup", "dinner", "dog", "dogs", "family", "fish",
    "food", "friend", "friends", "fruit", "garden", "house", "kitchen",
    "lunch", "market", "meal", "milk", "morning", "park", "plate", "rice",
    "room", "school", "soup", "student", "table", "tea", "teacher", "water",
    # Verbs
    "ate", "bought", "cooked", "drank", "eat", "eats", "enjoyed", "found",
    "gave", "got", "left", "liked", "made", "make", "makes", "opened",
    "played", "prepared", "read", "ran", "sat", "saw", "shared", "slept",
    "smiled", "took", "visited", "walked", "washed", "watched",
    # Adjectives & adverbs
    "big", "bright", "clean", "cold", "early", "easy", "fast", "fresh",
    "good", "happy", "hot", "late", "little", "long", "new", "nice",
    "old", "quiet", "quietly", "quick", "quickly", "ready", "safe",
    "short", "slow", "slowly", "small", "sweet", "warm", "young",
}


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate with a custom vocabulary.")
    ap.add_argument("--model", default="unsloth/Llama-3.2-1B")
    ap.add_argument("--particles", type=int, default=8)
    ap.add_argument("--best-of", type=int, default=3)
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmpdir:
        custom_lex = Path(tmpdir) / "beginner_lexicon.json"
        lex_data = filter_lexicon(
            BEGINNER_VOCAB,
            output_path=custom_lex,
            keep_closed_classes=True,
        )
        n_open = sum(
            len(v) for k, v in lex_data["categories"].items()
            if k in {"N_DET", "N_PL", "TV_PAST", "ADJ_ATTR"}
        )
        print(
            f"Built filtered lexicon ({custom_lex.name}): "
            f"{len(BEGINNER_VOCAB)} target words -> {n_open} tagged entries across core open classes."
        )

        gen = SyntacticGenerator(model=args.model, lexicon=custom_lex)
        result = gen.generate(
            reference="After the long meeting, she quietly left the room.",
            prompt="Topic: dinner at home.",
            particles=args.particles,
            best_of=args.best_of,
        )

        print(f"\nReference: {result.reference}")
        if not result.candidates:
            print("No candidate completed within this budget.")
            return
        print("Generated sentences using only the filtered vocabulary:")
        for cand in result.candidates[:5]:
            print(f"  {cand.logp:7.2f}  {cand.text}")


if __name__ == "__main__":
    main()
