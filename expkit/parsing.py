"""benepar round-trip parsing of generated sentences (the E5 audit surface).

Uses the same parser instance as skeleton extraction (mimic_neural._PARSER,
benepar_en3) so generation-side and evaluation-side parses can never diverge
by model version. Batch-first with a per-sentence fallback so one weird
string can't sink an evaluation pass.
"""

from .metrics import word_tokenize


def _ensure_parser():
    import mimic_neural as mn
    if mn._PARSER is None:
        mn.parse_reference_neural("The cat sleeps.")
    return mn._PARSER


def parse_sentences(sentences):
    """[sentence] -> [nltk.Tree | None], index-aligned. None for empty or
    unparseable inputs."""
    import benepar
    parser = _ensure_parser()

    word_lists = [word_tokenize(s or "") for s in sentences]
    idx = [i for i, ws in enumerate(word_lists) if ws]
    out = [None] * len(sentences)
    if not idx:
        return out
    inputs = [benepar.InputSentence(words=word_lists[i]) for i in idx]
    try:
        trees = list(parser.parse_sents(inputs))
        for i, tree in zip(idx, trees):
            out[i] = tree
    except Exception:  # noqa: BLE001 — batch failed; retry one by one
        for i in idx:
            try:
                out[i] = parser.parse(
                    benepar.InputSentence(words=word_lists[i]))
            except Exception:  # noqa: BLE001 — that sentence stays None
                pass
    return out
