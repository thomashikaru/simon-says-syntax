"""Per-slot token legality and the exact restricted sampler
(docs/BUG-frozen-first-word-bait.md §7, "root fix"). Off by default
(`slot_legality` in mimic._run_seeds / expkit / --slot-legality).

The bug. The shipped condition is the byte grammar x CanonicalChunkTrie with a
one-byte joint lookahead. The trie is global (every word the skeleton could
use anywhere), so a token is accepted if it canonically opens SOME known word
and the grammar allows its next byte. At a fixed first word "As" | "as" the
token " A" passes: " A"+"sexual" is a canonical spelling in the trie, and the
grammar's next byte after " A" is "s". Every continuation then fails and the
particle dies. " A" is 20x likelier than " As", so whole runs die.

The fix. mimic_neural skeletons are one fill list per reference leaf, in
order, with no coupling between leaves (M0, docs/PLAN-resample-move.md §9).
So the sentence language is the product of the leaves' fill lists, and its
canonical token spellings are exactly the paths through the per-unit token
tries of resample_move.SlotTries (units glue leaves whose junction is not a
pre-tokenizer boundary, so unit spellings concatenate canonically).

- `SlotLegality` walks those tries. A token is legal iff it starts or
  continues an allowed canonical spelling of the CURRENT slot. Every trie
  node leads to a complete fill, so a legal prefix can always be completed:
  there are no dead ends and no bait.
- `SlotTwist` is LookaheadTwist over the exact legal set: prefix(x) = log of
  the LM mass of the tokens legal after x.
- `SlotSampler` draws every token from the LM restricted to the exact legal
  set, with incremental weight log Z (the set's total mass). This is the
  forced step (canonicality.ForcedStepAWRS) at every step, with no trigger:
  properly weighted for the same target AWRS estimates, zero bias, lower
  variance (the weight is exact, not an estimate), and no rejection loop.

The sampler's condition is still the full product (byte grammar x benepar
filter x SlotLegality). EOS is offered only if the condition accepts
completion, which is where the benepar filter acts. A drawn token is
re-checked against the full condition as a backstop; if it is rejected (the
slot tries and the grammar disagree, which should never happen for these
skeletons) it is dropped, the draw is repeated, and the event is counted in
`SlotTwist.disagreements`.

Scope. Only skeletons that report `leaf_fills` (mimic_neural.skeleton_from_
tree). The hand-written-grammar path in mimic.py can produce ambiguous
skeletons and keeps the chunk-trie machinery.
"""

import warnings

import numpy as np

from genlm.control.potential.base import Potential
from genlm.control.sampler.token import AWRS

NEG_INF = float("-inf")


class SlotLegality(Potential):
    """Boolean condition: the token path must follow the canonical spelling
    of an allowed fill of each slot in turn (resample_move.SlotTries).

    A walk state is a tuple of readings (unit index, trie node). There is
    usually one reading; two when a fill is a token-prefix of another fill of
    the same slot (" dog" vs " dog"+"go"). States and legal sets are memoized
    per context, so an accept check is one dict transition."""

    def __init__(self, llm, tries):
        self.tries = tries
        self.units = tries.units
        start = ((0, self.units[0].root),) if self.units else ()
        self._states = {(): start}
        self._legal = {}    # frozenset of reading keys -> (id array, eos ok)
        super().__init__(list(llm.vocab), token_type=llm.token_type,
                         eos=llm.eos)

    def _ends_unit(self, j, node):
        return node.fill is not None and node is not self.units[j].root

    def _step(self, state, tid):
        out, seen = [], set()
        last = len(self.units) - 1
        for j, node in state:
            cands = []
            ch = node.children.get(tid)
            if ch is not None:
                cands.append((j, ch))
            if self._ends_unit(j, node) and j < last:
                ch = self.units[j + 1].root.children.get(tid)
                if ch is not None:
                    cands.append((j + 1, ch))
            for j2, n2 in cands:
                if (j2, id(n2)) not in seen:
                    seen.add((j2, id(n2)))
                    out.append((j2, n2))
        return tuple(out)

    def state(self, context):
        key = tuple(context)
        st = self._states.get(key)
        if st is None:
            st = self._step(self.state(context[:-1]), context[-1].token_id)
            self._states[key] = st
        return st

    def legal_next(self, context):
        """(token-id array, eos_legal) for the tokens that may follow
        `context`. eos_legal: the last slot is complete (the full condition's
        completion check, e.g. benepar, is the sampler's business)."""
        st = self.state(context)
        key = frozenset((j, id(n)) for j, n in st)
        hit = self._legal.get(key)
        if hit is None:
            last = len(self.units) - 1
            ids, eos = set(), False
            for j, node in st:
                ids.update(node.children)
                if self._ends_unit(j, node):
                    if j < last:
                        ids.update(self.units[j + 1].first_ids)
                    else:
                        eos = True
            hit = self._legal[key] = (np.fromiter(sorted(ids), np.int64), eos)
        return hit

    async def prefix(self, context):
        return 0.0 if self.state(context) else NEG_INF

    async def complete(self, context):
        last = len(self.units) - 1
        return (0.0 if any(j == last and self._ends_unit(j, n)
                           for j, n in self.state(context)) else NEG_INF)


class SlotTwist(Potential):
    """One-step legal-mass prefix twist over the exact per-slot legal set:
    prefix(x) = log(LM mass of the tokens legal after x, EOS included when
    the last slot is complete), complete(x) = 0. Same contract as
    canonicality.LookaheadTwist (genlm untwists each step; with complete()=0
    the twist only steers resampling), and it doubles as SlotSampler's
    legal-set cache."""

    LOG_FLOOR = -60.0

    def __init__(self, llm, legality):
        self._llm = llm
        self.legality = legality
        self._id2pos = None
        self._eos_pos = None
        self._cache = {}          # context tuple -> (z1, positions, eos_ok)
        self.disagreements = 0    # drawn tokens the full condition rejected
        super().__init__(list(llm.vocab), token_type=llm.token_type,
                         eos=llm.eos)

    def _positions(self, lws, ids):
        if self._id2pos is None:
            n = max(t.token_id for t in self._llm.vocab) + 1
            self._id2pos = np.full(n, -1, dtype=np.int64)
            for t in self._llm.vocab:
                self._id2pos[t.token_id] = lws.encode[t]
            self._eos_pos = lws.encode[self._llm.eos]
        return self._id2pos[ids]

    async def legal_next(self, context):
        """(z1, weight-array positions, eos_legal), cached per context."""
        key = tuple(context)
        hit = self._cache.get(key)
        if hit is None:
            ids, eos = self.legality.legal_next(context)
            lws = await self._llm.logw_next(context)
            pos = self._positions(lws, ids)
            arr = lws.weights[pos].astype(np.float64)
            if eos:
                arr = np.append(arr, np.float64(lws.weights[self._eos_pos]))
            z1 = _logsumexp(arr)
            hit = self._cache[key] = (max(z1, self.LOG_FLOOR), pos, eos)
        return hit

    async def prefix(self, context):
        return (await self.legal_next(context))[0]

    async def complete(self, context):
        return 0.0


def _logsumexp(a):
    if not a.size:
        return NEG_INF
    m = a.max()
    if m == NEG_INF:
        return NEG_INF
    return float(m + np.log(np.exp(a - m).sum()))


async def slot_exact_sample(llm, condition, twist, eos, rng, context):
    """One exact restricted draw: tok ~ p_LM(tok | ctx) over the legal set,
    weight = log Z of that set. Returns genlm's (token, weight, logp)."""
    _, pos, eos_ok = await twist.legal_next(context)
    lws = await llm.logw_next(context)
    w = lws.weights[pos].astype(np.float64)
    toks = [None] * len(pos)          # decoded lazily: only drawn tokens
    if eos_ok and await condition.complete(context) == 0:
        w = np.append(w, np.float64(lws.weights[twist._eos_pos]))
        toks.append(eos)
    while True:
        z = _logsumexp(w)
        if z == NEG_INF:
            return eos, NEG_INF, np.nan   # nothing legal: exact death
        idx = int(np.argmax(w + rng.gumbel(size=w.size)))
        tok = toks[idx]
        if tok is eos:
            return eos, z, np.nan         # completion already verified
        tok = lws.decode[pos[idx]]
        if await condition.prefix(list(context) + [tok]) == 0:
            return tok, z, np.nan
        # Backstop: the slot tries admitted a token the full condition
        # rejects. Drop it and redraw; count it (should stay 0).
        if twist.disagreements == 0:
            warnings.warn(f"slot legality admitted {bytes(tok)!r} after "
                          f"{len(context)} tokens but the condition rejects "
                          "it; dropping (counted in SlotTwist.disagreements)")
        twist.disagreements += 1
        w[idx] = NEG_INF


class SlotSampler(AWRS):
    """Token sampler over the exact per-slot legal set (see module doc).

    Subclasses AWRS only for its target (llm x condition), vocabulary
    bookkeeping and seeded rng; AWRS's rejection loop never runs."""

    def __init__(self, llm, condition, twist, seed=None, **kwargs):
        super().__init__(llm, condition, seed=seed, **kwargs)
        self._llm = llm
        self._twist = twist

    async def sample(self, context, verbosity=0):
        return await slot_exact_sample(self._llm, self.condition, self._twist,
                                       self.target.eos, self.rng, context)
