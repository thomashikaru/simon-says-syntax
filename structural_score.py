"""Soft structural twist for the neural-skeleton generator.

`reparse_check.StructureFiltered` is a HARD gate: a completed sentence whose fresh
benepar re-parse doesn't match the reference's constituency is rejected outright
(completing EOS -> -inf). That works but STARVES the particle set exactly where it
is needed (deep-control references, where fidelity is low): when every completion
diverges, every completion is killed and the posterior empties.

This module replaces the hard gate with a continuous, twist-based penalty. The signal
is benepar's max-margin **score gap** (NOT its marginals — the model is margin-trained,
so `TreeCRF.marginals` are uncalibrated). For a candidate parse we score a tree by
summing its constituent spans' scores under the candidate's OWN chart, and take

    gap = tree_score(candidate_argmax_tree) - tree_score(reference_bracketing)

both under the candidate's chart. gap >= 0; gap == 0 means the reference bracketing is
co-optimal for these words (no structural divergence); a persistent positive gap means
the words genuinely drove a different analysis. A soft penalty `-lambda * gap` naturally
debounces: transient argmax tiebreaks contribute ~nothing, persistent drift piles up.

`StructuralCritic` wires this in as a genlm-control twisted-SMC critic (a `Potential`
passed as `critic=` to `AWRS.smc`, separate from the BoolCFG target):
  - `complete()` returns `-lambda_c * gap_full` -> baked into the final particle weight
    at finish (correctness lives here). One benepar parse per distinct completion, cached.
  - `prefix()` optionally returns `-lambda_p * gap_prefix` -> a self-correcting twist that
    telescopes away each step (cannot bias the posterior; pure resampling heuristic).

Run:  .venv/bin/python -W ignore structural_score.py     # gap self-test (also smoke-tests
                                                          # the benepar chart-access API)
"""

import re

import numpy as np

from genlm.control.potential.base import Potential

# --------------------------------------------------------------------------
# benepar chart access. The parser is loaded lazily by mimic_neural; we reach
# its internals (ChartParser + ChartDecoder) once loaded. Imports of mimic_neural
# are deferred inside functions to avoid an import cycle (mimic_neural imports us).
# --------------------------------------------------------------------------

_CP = None   # benepar ChartParser
_DEC = None  # ChartDecoder


def _ensure_parser():
    """Load benepar (via mimic_neural) and cache the chart parser + decoder handles."""
    global _CP, _DEC
    if _CP is not None:
        return
    import benepar  # noqa: F401  (ensures the package is importable here too)
    import mimic_neural
    if mimic_neural._PARSER is None:
        mimic_neural.parse_reference_neural("warm up.")  # side effect: loads _PARSER
    _CP = mimic_neural._PARSER._parser          # ChartParser
    _DEC = _CP.decoder                          # ChartDecoder


def parse_words(words):
    """Parse a word list (a prefix or a full sentence) with benepar.

    Returns (tree, nscores):
      tree    : the top-1 nltk Tree.
      nscores : (N, N, L) span-label scores, normalized so the null label (index 0)
                is 0 everywhere (`scores - scores[..., :1]`). Index into the L dim with
                the label id from `chart_from_tree`.
    """
    _ensure_parser()
    import benepar
    import mimic_neural
    inp = benepar.InputSentence(words=list(words), space_after=[True] * len(words))
    scores = np.asarray(list(_CP.parse([inp], return_scores=True))[0])
    nscores = scores - scores[..., :1]
    tree = mimic_neural._PARSER.parse(benepar.InputSentence(words=list(words)))
    return tree, nscores


def parse_words_batch(word_lists):
    """Batched parse_words: one parser pass for charts, one for trees.

    Returns (tree, nscores) pairs index-aligned with `word_lists`.
    """
    _ensure_parser()
    import benepar
    import mimic_neural
    charts = list(_CP.parse(
        [benepar.InputSentence(words=list(ws), space_after=[True] * len(ws))
         for ws in word_lists],
        return_scores=True,
    ))
    trees = list(mimic_neural._PARSER.parse_sents(
        [benepar.InputSentence(words=list(ws)) for ws in word_lists]))
    out = []
    for scores, tree in zip(charts, trees):
        s = np.asarray(scores)
        out.append((tree, s - s[..., :1]))
    return out


def tree_score(tree, nscores):
    """Sum of the tree's labeled-constituent span scores under `nscores`.

    `chart_from_tree` returns an (n, n) int array whose (i, j) entry is the label id of
    the span i..j (0 = no constituent). We add nscores[i, j, label] for every labeled span.
    """
    chart = _DEC.chart_from_tree(tree)
    n = chart.shape[0]
    return sum(
        float(nscores[i, j, int(chart[i, j])])
        for i in range(n)
        for j in range(i, n)
        if chart[i, j] > 0
    )


def gap(out_tree, ref_tree, out_nscores):
    """Structural divergence of `out_tree` from `ref_tree`, both scored under out's chart.

    >= 0, and 0 iff imposing the reference bracketing on these words is co-optimal with
    the words' own argmax parse. `out_tree` is the words' argmax parse; `ref_tree` is the
    reference bracketing (same length). Both must have `len(words)` leaves.
    """
    return tree_score(out_tree, out_nscores) - tree_score(ref_tree, out_nscores)


def tree_score_region(tree, nscores, hi):
    """Like `tree_score` but only over spans i..j fully inside the prefix [0, hi).

    Used by the region-restricted splice gap (PLAN-tail-splice §3): scoring only the
    constituents contained in the emitted prefix avoids charging a semantically-odd
    splice for argmax perturbations that live in the (fixed) reference tail. Loses the
    global >= 0 guarantee `gap` has, so its difference can be slightly negative; harmless
    for a telescoping twist but muddier to interpret — use only if the full gap
    false-positives on the control.
    """
    chart = _DEC.chart_from_tree(tree)
    n = chart.shape[0]
    return sum(
        float(nscores[i, j, int(chart[i, j])])
        for i in range(n)
        for j in range(i, n)
        if chart[i, j] > 0 and j < hi
    )


def splice_gap(pref_words, refs, k, region=False):
    """gap of (pref[:k] + reference tail) vs the reference bracketing (PLAN-tail-splice).

    Splices the particle's emitted k-word prefix onto the reference's own remaining
    words and parses the *full* length-n sentence (unambiguous — benepar has full
    context). This isolates one counterfactual: holding the future fixed at the
    reference, have the first k words *already* broken the reference structure? It fires
    on EARLY structural commitments that a bare k-word prefix parse is blind to.

    Reuses `gap`, so >= 0 and 0 when the emitted prefix is structurally reference-
    compatible (a lexically-different-but-faithful prefix -> gap ~= 0). `region=True`
    restricts scoring to constituents inside [0, k) (see `tree_score_region`).
    """
    spliced = list(pref_words[:k]) + list(refs.words[k:])   # length refs.n
    out_tree, out_nscores = parse_words(spliced)
    if region:
        return (tree_score_region(out_tree, out_nscores, k)
                - tree_score_region(refs.full_tree, out_nscores, k))
    return gap(out_tree, refs.full_tree, out_nscores)


# --------------------------------------------------------------------------
# Tokenization / casing. Single source of truth for the word regex —
# parse_reference_neural imports `tokenize` from here, so reference parsing,
# the critic's re-parse of generated text, and the slot audit all split words
# identically. First word lowercased unless it is "I" (proper-noun-initial
# references are out of scope for the low-fidelity constructions this targets).
# --------------------------------------------------------------------------

# PTB-style clitic splitting: "baker's" -> baker 's ; "didn't" -> did n't ;
# "boys'" -> boys ' . The apostrophe stays ON the clitic token so downstream
# spacing (mimic_neural.leaf_str) can attach it without a space — dropping it
# (the old [A-Za-z]+-only regex) froze possessives as a floating " s" literal.
# Dotted abbreviations (s.r.p) and digit-letter tokens (1970s) stay single
# tokens, matching the benchmark's gold leaves (reference_selfparse_probe).
# Ellipsis `...` is one token and hyphens split off as their own token —
# the conventions the benchmark's gold trees follow (PTB `:` / HYPH); the
# LM writes both solid, the scorer re-splits (2026-07-14 decision).
# Duplicated in expkit/metrics.py — keep the two in sync.
_WORD_RE = re.compile(r"n't|[A-Za-z]+(?=n't)|[A-Za-z]+(?:\.[A-Za-z]+)+"
                      r"|\d+[A-Za-z]+|[A-Za-z]+|\d+|'[A-Za-z]*"
                      r"|\.\.\.|[-.,!?;:]")


def tokenize(text):
    return _WORD_RE.findall(text)


def normalize_words(words):
    words = list(words)
    if words and words[0] != "I":
        words[0] = words[0].lower()
    return words


class ReferencePrefixes:
    """Precomputes the reference's bracketing for each prefix length k = 2..n.

    `full_tree` (k = n) drives `complete()`; per-prefix trees drive the optional
    `prefix()` twist and are parsed lazily (only when the prefix twist is on).
    """

    def __init__(self, reference_text):
        self.words = normalize_words(tokenize(reference_text))
        self.n = len(self.words)
        self._trees = {}
        self.full_tree = self.tree_for(self.n)

    def tree_for(self, k):
        if k not in self._trees:
            self._trees[k] = parse_words(self.words[:k])[0]
        return self._trees[k]


# --------------------------------------------------------------------------
# The critic.
# --------------------------------------------------------------------------


class StructuralCritic(Potential):
    """A twisted-SMC critic that softly down-weights structurally-divergent generations.

    Passed as `critic=` to `AWRS.smc` (the BoolCFG stays the sampler's target). Mirrors
    `reparse_check.StructureFiltered`'s Potential shape so it coerces cleanly to the LLM
    token type, but it never gates tokens — it only twists:

      complete(context) -> -lambda_c * gap(full output vs reference bracketing)
                           (baked into the final weight at finish; cached per string)
      prefix(context)   -> -lambda_p * (prefix gap), applied only past `min_prefix_len`
                           and with probability `p`; else 0.0 (a telescoping twist —
                           cannot bias the posterior). Two modes:
                             "prefix" — gap(output k-prefix parse vs reference k-prefix).
                                        Signal arrives late (a bare prefix is ambiguous).
                             "splice" — gap(k-prefix + reference tail vs reference). The
                                        fixed tail disambiguates the parse, so an EARLY
                                        structural commitment shows up at small k, where
                                        resampling can still cull it (PLAN-tail-splice).

    `hard=True` restores the hard gate at completion (-inf on divergence) for A/B.

    Non-scoring methods (logw_next, vocab, eos, token_type, batch_*) delegate to the inner
    BoolCFG so the critic is well-formed for coercion; at runtime only prefix/complete run.
    """

    def __init__(self, inner, reference_text, lambda_c=3.0, lambda_p=0.0, p=0.0,
                 min_prefix_len=8, hard=False, hard_tol=1e-6,
                 prefix_mode="prefix", splice_region=False):
        self.inner = inner
        self.lambda_c = lambda_c
        self.lambda_p = lambda_p
        self.p = p
        self.min_prefix_len = min_prefix_len
        self.hard = hard
        self.hard_tol = hard_tol
        assert prefix_mode in ("prefix", "splice"), prefix_mode
        self.prefix_mode = prefix_mode      # "prefix" (default) | "splice" (tail-splice)
        self.splice_region = splice_region  # region-restricted splice gap (§3 refinement)
        self.refs = ReferencePrefixes(reference_text)
        self._complete_cache = {}
        self._prefix_cache = {}
        self.parses = 0            # distinct sentences parsed (cache misses)
        self.parse_calls = 0       # benepar invocations: == parses when looping, but one
                                   # per BATCH under the batched splice path (the collapse)
        import random
        self._rng = random.Random(0)
        super().__init__(list(inner.vocab), token_type=inner.token_type, eos=inner.eos)

    # --- scoring -----------------------------------------------------------

    def _gap_for(self, words, ref_tree):
        """gap(out_tree, ref_tree, out_nscores) for `words`; raises on parser/shape error."""
        out_tree, out_nscores = parse_words(words)
        return gap(out_tree, ref_tree, out_nscores)

    def _prefix_gap(self, words, k):
        """Per-mode prefix gap for a k-word prefix (raises on parser/shape error).

        "prefix": gap of the k-word prefix parse vs the reference's k-word bracketing.
        "splice": gap of (prefix + reference tail) vs the reference bracketing (§3).
        """
        if self.prefix_mode == "splice":
            return splice_gap(words, self.refs, k, region=self.splice_region)
        return self._gap_for(words, self.refs.tree_for(k))

    async def complete(self, context):
        text = bytes(context).decode("utf-8", errors="replace").strip()
        if text not in self._complete_cache:
            self.parses += 1
            self._complete_cache[text] = self._complete_score(text)
        return self._complete_cache[text]

    def _complete_score(self, text):
        words = normalize_words(tokenize(text))
        if len(words) != self.refs.n:
            # The skeleton CFG fixes the terminal count, so a mismatch means a
            # tokenization edge case; can't align to the reference -> no twist.
            return 0.0
        try:
            g = self._gap_for(words, self.refs.full_tree)
        except Exception:  # noqa: BLE001 — an unparseable candidate just gets no twist
            return 0.0
        if self.hard:
            return 0.0 if g <= self.hard_tol else float("-inf")
        return -self.lambda_c * g

    async def prefix(self, context):
        if self.lambda_p == 0.0 or self.p == 0.0:
            return 0.0
        text = bytes(context).decode("utf-8", errors="replace")
        words = normalize_words(tokenize(text))
        k = len(words)
        if k < max(2, self.min_prefix_len) or k >= self.refs.n:
            return 0.0  # too short to inform, or full-length (that's complete()'s job)
        if self.prefix_mode == "splice" and tuple(words) == tuple(self.refs.words[:k]):
            return 0.0  # particle tracks the reference -> splice == reference -> gap 0
        if self._rng.random() >= self.p:
            return 0.0  # stochastic gate: trades cost for ESS, cannot bias (twist only)
        key = tuple(words)
        if key not in self._prefix_cache:
            self.parses += 1
            self.parse_calls += 1     # looping: one benepar invocation per sentence
            try:
                self._prefix_cache[key] = self._prefix_gap(words, k)
            except Exception:  # noqa: BLE001
                self._prefix_cache[key] = 0.0
        return -self.lambda_p * self._prefix_cache[key]

    # --- delegation (coercion well-formedness; unused at runtime) -----------

    async def logw_next(self, context):
        return await self.inner.logw_next(context)

    async def batch_prefix(self, contexts):
        """Score a batch of prefixes. In splice mode this is the cost lever (§3): all
        surviving splices are parsed in ONE `parse_words_batch` call instead of N
        sequential parses. Reached only when the critic is autobatched (see
        `autobatched_splice_critic`); otherwise the per-particle `prefix` path runs.
        """
        if self.prefix_mode != "splice" or self.lambda_p == 0.0 or self.p == 0.0:
            return np.array([await self.prefix(c) for c in contexts])

        out = np.zeros(len(contexts))
        to_parse = []  # (idx, key, spliced_words, k) for survivors that need a parse
        for i, ctx in enumerate(contexts):
            words = normalize_words(tokenize(
                bytes(ctx).decode("utf-8", errors="replace")))
            k = len(words)
            if k < max(2, self.min_prefix_len) or k >= self.refs.n:
                continue
            if tuple(words) == tuple(self.refs.words[:k]):
                continue
            if self._rng.random() >= self.p:
                continue
            key = tuple(words)
            if key in self._prefix_cache:
                out[i] = -self.lambda_p * self._prefix_cache[key]
                continue
            to_parse.append((i, key, list(words[:k]) + list(self.refs.words[k:]), k))
        if not to_parse:
            return out

        self.parses += len(to_parse)
        self.parse_calls += 1          # ONE benepar invocation for the whole batch
        try:
            parses = parse_words_batch([s for (_, _, s, _) in to_parse])
        except Exception:  # noqa: BLE001 — whole-batch failure: no twist for any
            for (i, key, _s, _k) in to_parse:
                self._prefix_cache[key] = 0.0
            return out
        for (i, key, _s, k), (out_tree, out_nscores) in zip(to_parse, parses):
            try:
                if self.splice_region:
                    g = (tree_score_region(out_tree, out_nscores, k)
                         - tree_score_region(self.refs.full_tree, out_nscores, k))
                else:
                    g = gap(out_tree, self.refs.full_tree, out_nscores)
            except Exception:  # noqa: BLE001
                g = 0.0
            self._prefix_cache[key] = g
            out[i] = -self.lambda_p * g
        return out

    async def batch_complete(self, contexts):
        return np.array([await self.complete(c) for c in contexts])


def autobatched_splice_critic(critic):
    """Wrap a StructuralCritic in genlm's AutoBatchedPotential (PLAN-tail-splice §3 cost).

    The SMC steps all particles concurrently (`asyncio.gather`), each calling
    `critic.score` -> `prefix`. Wrapping collects those concurrent per-particle `prefix`
    calls and dispatches them to the critic's batched `batch_prefix`, which parses every
    surviving splice in ONE benepar pass per step instead of N sequential parses. Coerce
    the RETURNED potential (`autobatched_splice_critic(c).coerce(llm, f=...)`); the
    Coerced layer above it still drives score/eos dispatch exactly as for a bare critic.
    """
    from genlm.control.potential.autobatch import AutoBatchedPotential
    return AutoBatchedPotential(critic)


# --------------------------------------------------------------------------
# Self-test: verifies the gap machinery AND smoke-tests the benepar chart API.
# --------------------------------------------------------------------------

REFERENCE = "She wants you to give the big black book to the tall woman."
DIVERGENT = "I need you to attend the upcoming senior night of the presidential debate."


def _selftest():
    ref_words = normalize_words(tokenize(REFERENCE))
    ref_tree, ref_nscores = parse_words(ref_words)
    print(f"reference ({len(ref_words)} tokens): {ref_words}")

    g_self = gap(ref_tree, ref_tree, ref_nscores)
    print(f"gap(ref, ref)        = {g_self:.4f}   (expect 0.0)")
    assert abs(g_self) < 1e-9, "gap of a tree against itself must be exactly 0"

    div_words = normalize_words(tokenize(DIVERGENT))
    div_tree, div_nscores = parse_words(div_words)
    print(f"divergent ({len(div_words)} tokens): {div_words}")
    assert len(div_words) == len(ref_words), (
        f"self-test needs equal length; got {len(div_words)} vs {len(ref_words)}"
    )

    # Impose the reference bracketing on the divergent output's chart.
    g_div = gap(div_tree, ref_tree, div_nscores)
    print(f"gap(div, ref | div)  = {g_div:.4f}   (expect > 0)")
    assert g_div > 0, "a known-divergent output must have positive gap vs the reference"

    # And a self-consistency check on the divergent output.
    g_div_self = gap(div_tree, div_tree, div_nscores)
    print(f"gap(div, div)        = {g_div_self:.4f}   (expect 0.0)")
    assert abs(g_div_self) < 1e-9

    print("\nself-test OK")


def _splice_selftest():
    """PLAN-tail-splice §5.1: splice detects EARLY divergence, deterministically (no SMC).

    Faithful early prefix: splicing the reference's own k-word prefix reproduces the
    reference -> gap 0. Divergent early prefix: one early word swapped for a different
    category ('you' -> the adverb 'quickly') already breaks the structure -> gap > 0
    even at k=3 of 14, where the divergence is fully upstream of the (fixed) tail.
    """
    refs = ReferencePrefixes(REFERENCE)
    print(f"\nsplice self-test — reference ({refs.n} tokens): {refs.words}")

    print("faithful early prefix  splice_gap(ref[:k]):")
    for k in (2, 3, 4):
        g = splice_gap(refs.words[:k], refs, k)
        print(f"  k={k}  splice_gap = {g:.4f}   (expect 0.0)")
        assert abs(g) < 1e-9, "splicing the reference's own prefix must give gap 0"

    div_prefix = ["she", "wants", "quickly"]   # 'you' (ECM subject) -> adverb: early break
    k = len(div_prefix)
    g_div = splice_gap(div_prefix, refs, k)
    print(f"divergent early prefix {div_prefix} (k={k}):")
    print(f"  splice_gap = {g_div:.4f}   (expect > 0 — early structural break detected)")
    assert g_div > 0, "an early structural break must have positive splice_gap"

    # Region-restricted variant (§3): scored only over spans inside [0, k). Still detects.
    g_reg = splice_gap(div_prefix, refs, k, region=True)
    print(f"  splice_gap(region) = {g_reg:.4f}   (region-restricted; §3 refinement)")

    print("\nsplice self-test OK")


if __name__ == "__main__":
    _selftest()
    _splice_selftest()
