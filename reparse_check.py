"""Round-trip structural check + a hard completion filter built on it.

The skeleton CFG only tests context-free membership in a grammar extracted from the
reference's 1-best tree; generation never re-runs benepar on the output (in the sampler,
`condition.complete()` is Earley parsing, not neural). So a generated string can satisfy
the CFG yet, parsed fresh by benepar, receive a DIFFERENT constituency analysis, because
the words drive the parse. `structure_matches` verifies the round trip; `StructureFiltered`
wraps a BoolCFG so that verification runs as a hard filter at completion — a particle whose
fresh benepar parse doesn't match the reference's structure has its completing EOS rejected,
so it never enters the final posterior.

Shapes are compared modulo (a) agreement/number at the leaves and (b) unary-chain
projections, so legitimate lexical relaxation (she->I, wants->want, book->campus) and
benepar's cosmetic unary nodes (NP-over-NP, S-over-VP) don't count as structural change,
while genuine reattachment (a PP landing inside the object NP instead of on the verb) does.

Run:  .venv/bin/python -W ignore reparse_check.py       # demo on earlier outputs
"""

import nltk
from genlm.control.potential.base import Potential

# Coarsen agreement/number at the leaves so relaxed slots don't read as structure change.
# NNP/NNPS also land on NN: relaxed noun slots legitimately swap proper/common
# fills, and the parser's proper-noun call depends on casing (on the lowercase
# v2 benchmark, x301_208 "mr. queen" was gold NNP but reparsed NN). RP~RB is the classic
# particle/adverb tag flip (x301_058 "settle down") — evalb-tradition equivalent.
COARSE = {"VBZ": "VB", "VBP": "VB", "VBD": "VB", "VBG": "VB", "VBN": "VB", "MD": "VB",
          "NNS": "NN", "NNP": "NN", "NNPS": "NN", "RP": "RB"}


def _is_preterm(node):
    return len(node) == 1 and isinstance(node[0], str)


def shape(node):
    """Labeled bracketing: leaf words dropped, agreement coarsened, unary chains collapsed.

    Unary nonterminal projections A->B are skipped, keeping the lowest node's label — so
    (NP (NP (PRP it))) and (S (VP …)) normalize to (NP (PRP …)) and (VP …), matching the
    reference's un-projected shapes. Branching nodes and preterminals stop the descent.
    """
    while len(node) == 1 and not isinstance(node[0], str) and not _is_preterm(node[0]):
        node = node[0]
    if _is_preterm(node):
        return COARSE.get(node.label(), node.label())
    return (node.label(), tuple(shape(c) for c in node))


def structure_matches(ref_tree, out_tree):
    return shape(ref_tree) == shape(out_tree)


def _parse(text):
    """benepar parse of arbitrary text (lazy import breaks the mimic_neural cycle)."""
    from mimic_neural import parse_reference_neural
    return parse_reference_neural(text)[0]


def reference_shape(reference):
    """Shape of the reference structure. An nltk.Tree is used as-is (the
    skeleton-source tree — for gold_tree items the benchmark's own target,
    with no parser round-trip); text is benepar re-parsed."""
    if isinstance(reference, nltk.Tree):
        return shape(reference)
    return shape(_parse(reference))


def structure_ok(text, ref_shape):
    """True iff benepar re-parses `text` to `ref_shape`. Parse failure -> reject."""
    try:
        return shape(_parse(text)) == ref_shape
    except Exception:  # noqa: BLE001 — an unparseable candidate is not verifiable
        return False


class StructureFiltered(Potential):
    """A BoolCFG plus a hard benepar round-trip check at completion.

    prefix()/logw_next() delegate to the inner CFG unchanged — no intermediate pruning
    yet (that would live in prefix()). complete() asks the CFG first; only when the CFG
    accepts the full string does it re-parse with benepar and require the structure to
    match the reference. benepar runs at most once per distinct completed string (cached),
    and never on CFG-incomplete prefixes.
    """

    def __init__(self, inner, reference):
        self.inner = inner
        self.ref_tree = (reference if isinstance(reference, nltk.Tree)
                         else _parse(reference))
        self.ref_shape = shape(self.ref_tree)
        self._cache = {}
        self.parses = 0        # distinct completed strings benepar-parsed
        self.rejected = 0      # ... of which failed the structure check
        super().__init__(list(inner.vocab), token_type=inner.token_type, eos=inner.eos)

    def check(self, text):
        """Cached round-trip verdict for a completed sentence string. Also
        used at pipeline-build time for the reference self-check, warming
        the exact cache entry a canonical reference clone hits later."""
        text = text.strip()
        if text not in self._cache:
            self.parses += 1
            self._cache[text] = self._verdict(text)
            if not self._cache[text]:
                self.rejected += 1
        return self._cache[text]

    def _verdict(self, text):
        try:
            tree = _parse(text)
        except Exception:  # noqa: BLE001 — unparseable is not verifiable
            return False
        return shape(tree) == self.ref_shape

    async def prefix(self, context):
        return await self.inner.prefix(context)

    async def logw_next(self, context):
        return await self.inner.logw_next(context)

    async def batch_prefix(self, contexts):
        return await self.inner.batch_prefix(contexts)

    async def complete(self, context):
        w = await self.inner.complete(context)
        if w != 0:  # CFG already rejects -> skip benepar entirely
            return w
        text = bytes(context).decode("utf-8", errors="replace")
        return 0.0 if self.check(text) else float("-inf")

    async def batch_complete(self, contexts):
        import numpy as np
        return np.array([await self.complete(c) for c in contexts])


# --------------------------------------------------------------------------
# Demo: re-parse earlier CFG-accepted outputs and report structural fidelity.
# --------------------------------------------------------------------------

REFERENCE = "She wants you to give the big black book to the tall woman."
OUTPUTS = [
    "She wants me to meet the new presidential candidate before the big speech.",
    "I need you to attend the upcoming senior night of the presidential debate.",
    "I love it to see the whole new campus on a first day.",
    "I found it to explain a valuable secret life to a federal investigation.",
]


def main():
    ref_tree = _parse(REFERENCE)
    ref_shape = shape(ref_tree)
    print("REFERENCE:", repr(REFERENCE))
    print(ref_tree.pformat(margin=100))
    print("\n" + "=" * 90)
    for out in OUTPUTS:
        out_tree = _parse(out)
        ok = shape(out_tree) == ref_shape
        print(f"\n{'MATCH   ' if ok else 'DIVERGES'}  {out!r}")
        if not ok:
            print(out_tree.pformat(margin=100))


if __name__ == "__main__":
    main()
