"""Canonical-tokenization constraint for AWRS (fixes BPE spelling drift).

Why: the grammar condition is byte-level, so AWRS accepts ANY token spelling
of a grammatical byte string, while the LM proposes tokens at their marginal
probability. Every short high-mass token that byte-prefixes a slot word is
bait: ' the'->themes/theatre (the visible "trap"), but equally ' A'+'t' for
"At", ' he'+'l'+'p' for "helpful", ' of'+'f'+'ici' for "official". Measured
2026-07-09 (sports case, 16 particles): 0 of 15 completed particles were
canonical — essentially the WHOLE budget rides miscalibrated spellings whose
weights are then crushed, which is where the huge log_ml spreads and low
effective diversity come from. Non-canonical paths also never match what
rescore_exact scores (it re-encodes canonically).

What (two pieces, composed by mimic._run_seeds under canonical=True):

- `CanonicalChunkTrie` — the fix. A boolean prefix-time condition, producted
  into the AWRS constraint: token paths must follow the canonical spelling
  of some known chunk (" word" / "'s" / "," / ...) at every position, tracked
  by walking a token-level trie built from tokenizer.encode of every chunk
  the skeleton could emit (lexicon words in both casings + reference chunks
  + punctuation). ' A' is rejected at an " At" leaf the moment it is
  proposed — no wasted particle, and no dead ends, because every trie path
  is a complete canonical spelling (unlike pairwise-canonicality filters,
  which starved AWRS: prefix-closure of an intersection is not the
  intersection of prefix-closures).

- `CanonicalComplete` — an exact completion-time backstop critic: at EOS,
  re-encode the decoded text and zero the weight unless the particle's path
  IS the canonical spelling. Catches anything the chunk approximation
  misses (e.g. a mid-chunk committal that strands a particle between two
  words' spellings). Cached per token path.

Why not genlm's pairwise FastCanonicalityFilterBPE (tried, REJECTED — do not
redo): as a prefix condition it starved completely (0/2 runs; dead ends as
above), and it has false positives on Llama-3 — it rejects the canonical
pair (' tow','ed') because the HF-converted merge list does not faithfully
encode tiktoken rank order. `CanonicalComplete` needs no merge rules at all.
"""

import math
import re

import numpy as np

from genlm.control.potential.base import Potential
from genlm.control.sampler.token import AWRS

# Approximates the tokenizer's pre-tokenizer segmentation for our sentences:
# clitics split PTB-style at the apostrophe ("didn't" -> " didn" + "'t"),
# letter chunks carry their leading space, digit runs keep their space too
# (their canonical spelling then starts with a bare ' ' token). BPE merges
# never cross these boundaries, so per-chunk canonical spellings concatenate
# to the sentence's canonical spelling. The chunk boundaries must be a
# SUBSET of the pre-tokenizer's boundaries (a boundary inside a chunk is
# harmless; a chunk boundary inside a pre-tokenizer chunk breaks canonical
# concatenation) — verified for the Llama-3 and GPT-2 pre-tokenizers.
# `-word` (hyphenated-compound tail) and punctuation RUNS (`...`, `?"`,
# optionally space-led like ` "`) mirror the normalized orthography of
# mimic_neural.render_leaves (PLAN-empty-results §1.3): without them the
# regex silently DROPS those bytes and the trie x byte-CFG legal set at the
# chunk is empty — every particle dies deterministically (measured, R1).
# The apostrophe belongs to the punct-run class (the pre-tokenizers' own
# punct class is ALL non-letter/digit): llama encodes `...'s` as `...'`+`s`,
# so the run must absorb a trailing apostrophe or the chunk boundary lands
# inside a pre-tokenizer chunk (measured on x301_300). Clitics still win at
# `'`+letters — their alternative is listed first.
_CHUNK_RE = re.compile(r" ?[A-Za-z]+| ?\d+|'[A-Za-z]+|-[A-Za-z]+"
                       r"| ?[.,!?;:\"']+")


def chunk_strings(text):
    """Pre-tokenizer-style chunks of `text` (each carrying its own space)."""
    return _CHUNK_RE.findall(text)


class CanonicalChunkTrie(Potential):
    """Boolean prefix-time condition: the token path must, at every point, be
    walking the canonical token spelling of some known chunk.

    `words` are bare word forms; the trie stores canonical spellings of
    " word" and " Word" for each, plus any extra `chunks` verbatim (reference
    chunks incl. clitics/digits) and sentence punctuation. Walk state is the
    set of live trie nodes for the current (possibly incomplete) chunk; a
    completed chunk returns to the roots. States are memoized per context
    prefix, so an AWRS accept check is one dict transition.

    `byte_cfg` (the skeleton BoolCFG, byte-level) drives a one-byte joint
    lookahead at accept time. Without it, the conjunction (byte-CFG x trie)
    dead-ends AWRS even though each side is prefix-consistent alone —
    prefix-closure of an intersection is not the intersection of prefix
    closures. Measured example: the trie knows the article " A" (a complete
    chunk), the CFG is mid-way through the frozen word " At"; the particle
    accepts ' A' with the chunk-closed reading, then no token satisfies both
    sides and it dies with -inf (1/64 particles completed). The lookahead
    kills such readings at the accept: a chunk-boundary reading survives only
    if the CFG can accept a chunk-start byte (derived from the trie's own
    chunk starts: space/clitic/punct/hyphen-tail/quote) or can complete;
    a mid-chunk reading survives only if the CFG can accept some trie child's
    first byte. Probes are memoized per context and only run for tokens that
    already passed both membership checks (~1-2 per particle-step).
    """

    def __init__(self, llm, words, chunks=(), byte_cfg=None):
        self._cfg = byte_cfg
        tok = llm.model.tokenizer
        id2bytes = {t.token_id: t.byte_string for t in llm.token_maps.decode}
        all_chunks = {",", ".", "!", "?", ";", ":"}
        all_chunks.update(chunks)
        for w in words:
            all_chunks.add(" " + w)
            if w[:1].isalpha():
                all_chunks.add(" " + w[0].upper() + w[1:])
                all_chunks.add(" " + w[0].lower() + w[1:])
        chunk_list = sorted(all_chunks)
        encodings = tok(chunk_list, add_special_tokens=False)["input_ids"]
        self._root = {}  # token bytes -> node; node = [children dict, terminal]
        for ids in encodings:
            node, path = None, self._root
            for i in ids:
                t = id2bytes[i]
                node = path.setdefault(t, [{}, False])
                path = node[0]
            if node is not None:
                node[1] = True
        # Chunk-start bytes for the joint lookahead's chunk-closed probe,
        # derived from the trie itself (first byte of every chunk's canonical
        # first token) so they stay in sync with _CHUNK_RE by construction. A
        # hard-coded set (b" '.,!?;:") silently missed `-` when hyphen-tail
        # chunks were added: no completed fill before a "-conscious" chunk
        # could ever be committed — the probe found no viable byte, so every
        # particle died at the junction (self-conscious regression,
        # 2026-07-15). Attached close-quote chunks (`"`) had the same gap.
        self._chunk_start_bytes = bytes(sorted({bs[0] for bs in self._root}))
        self._states = {(): (self._root,)}  # context tuple -> live node dicts
        self._viable = {(): True}           # context tuple -> joint lookahead ok
        super().__init__(list(llm.vocab), token_type=llm.token_type, eos=llm.eos)

    def _state(self, context):
        key = tuple(context)
        state = self._states.get(key)
        if state is None:
            prev = self._state(context[:-1])
            state = self._step(prev, bytes(context[-1]))
            self._states[key] = state
        return state

    def _step(self, state, token):
        out, seen = [], set()
        for children in state:
            node = children.get(token)
            if node is None:
                continue
            nxts = []
            if node[1]:  # chunk complete: a new chunk may start next
                nxts.append(self._root)
            if node[0]:  # chunk may also continue (e.g. " theat" + "res")
                nxts.append(node[0])
            for nxt in nxts:
                if id(nxt) not in seen:
                    seen.add(id(nxt))
                    out.append(nxt)
        return tuple(out)

    async def _joint_viable(self, context):
        """One-byte joint lookahead: can BOTH the byte-CFG and some live trie
        reading extend past this context? Memoized per context prefix."""
        key = tuple(context)
        v = self._viable.get(key)
        if v is None:
            bts = list(b"".join(bytes(t) for t in context))
            v = False
            for children in self._state(context):
                if children is self._root:  # chunk closed: a new one must start
                    if await self._cfg.complete(bts) == 0:
                        v = True
                    else:
                        for b in self._chunk_start_bytes:
                            if await self._cfg.prefix(bts + [b]) == 0:
                                v = True
                                break
                else:  # mid-chunk: some child spelling must stay byte-viable
                    for b in {t[0] for t in children}:
                        if await self._cfg.prefix(bts + [b]) == 0:
                            v = True
                            break
                if v:
                    break
            self._viable[key] = v
        return v

    async def prefix(self, context):
        if not self._state(context):
            return float("-inf")
        if self._cfg is None:
            return 0.0
        return 0.0 if await self._joint_viable(context) else float("-inf")

    async def complete(self, context):
        # complete iff the last chunk closed (the walk is back at the roots)
        return (0.0 if any(s is self._root for s in self._state(context))
                else float("-inf"))


class LookaheadTwist(Potential):
    """One-step legal-mass prefix twist: a critic whose

        prefix(x)   = log Z1(x) = logsumexp of the LM's next-token log-mass
                      over the trie x byte-CFG legal next-token set at x
        complete(x) = 0.0

    Why: at open T2/T3 slots most trie-legal first-token mass sits on
    function-word tokens that canonically open rare words (' a'+'ye' ->
    "aye"); the trie then forces the rare completion and the weight crush
    lands only after the particle's budget is spent. Z1(x) IS that crush,
    one step earlier: it is exactly the mass AWRS will find allowed at the
    next step, so with ess_threshold > 0 the resampler prunes bait lineages
    one token after the bite — before the forced step and before the AWRS
    tolerance kill. This is the Pimentel & Meister / Oh & Schuler (EMNLP
    2024) token->word "Bug Fix 1" correction with the beginning-of-word set
    generalized to trie legality, applied post-commit as a twist (their
    "free" observation: the needed forward pass is the sampler's own next
    step, cached by the backend's TokenTrie).

    The legal set is enumerated from the trie's live readings, with each
    reading filtered by the byte-CFG at one-byte granularity (measured
    2026-07-10, "sing" T3 trap: every bait token is itself a complete
    function-word chunk, so the post-bait state carries a root re-entry
    reading whose ~23k chunk openers absorb the LM mass — trie-only Z1 is
    -0.002..-0.15 where the filtered Z1 shows the -7..-14 crush. The filter
    is load-bearing, hence the byte_cfg requirement). EOS mass is included
    iff a reading is chunk-closed and the byte-CFG can complete.

    Bias: none, at any Z1 accuracy. genlm untwists each step's prefix twist
    before the next (llamppl untwist/twist), and with complete()=0 the net
    critic contribution to every completed particle is exactly 0 — the
    twist only steers resampling. prefix() never returns -inf (floored at
    LOG_FLOOR) so it cannot zero a particle the target might complete.
    Inert at ess_threshold=0 (genlm applies critics only at completion
    then). Z1 values are cached per context tuple (resampled clones share).
    """

    LOG_FLOOR = -60.0

    # Forced-step regime (shared with ForcedStepAWRS): a step whose legal
    # mass sits at/below K x the AWRS tolerance (genlm hard-codes 1e-5 as a
    # local) is one AWRS mostly rejects through the vocabulary on — and
    # often kills outright. legal_next retains the candidate positions only
    # there, and only when the set is small enough to verify exactly (the
    # big-set/low-mass case is the bait regime — AWRS + twist handle it).
    LOG_TRIGGER = math.log(100 * 1e-5)
    MAX_FORCED_SET = 32

    def __init__(self, llm, trie):
        if trie._cfg is None:
            raise ValueError(
                "LookaheadTwist requires a CanonicalChunkTrie built with "
                "byte_cfg: without the one-byte CFG filter the root "
                "re-entry reading hides the bait crush entirely")
        self._llm = llm
        self._trie = trie
        self._pos = None     # token byte-string -> weight-array index array
        self._eos_pos = None
        self._groups = {}    # id(children dict) -> {first byte: index array}
        self._cache = {}     # context tuple -> Z1
        self._forced = {}    # context tuple -> forced-chunk first token id (or None)
        self._id2tok = None  # token id -> llm token object (lazy)
        super().__init__(list(llm.vocab), token_type=llm.token_type, eos=llm.eos)

    def _build_pos(self, lws):
        """Token byte-string -> positions in the logw_next weight array
        (several token ids can share one byte string — Z1 sums them all).
        The array layout is fixed per llm instance, so build maps once."""
        pos = {}
        for tok in self._llm.vocab:
            pos.setdefault(bytes(tok), []).append(lws.encode[tok])
        self._pos = {bs: np.asarray(ix) for bs, ix in pos.items()}
        self._eos_pos = lws.encode[self._llm.eos]

    def _group(self, children):
        """First byte -> weight-array positions of `children`'s tokens,
        cached per trie node (node dicts are static after trie build)."""
        g = self._groups.get(id(children))
        if g is None:
            by_byte = {}
            for bs in children:
                p = self._pos.get(bs)
                if p is not None:
                    by_byte.setdefault(bs[0], []).append(p)
            g = {b: np.concatenate(ps) for b, ps in by_byte.items()}
            self._groups[id(children)] = g
        return g

    async def legal_next(self, context):
        """(z1, positions, include_eos) for the trie x one-byte-CFG legal
        next-token set at `context`. `positions` (weight-array indices,
        eos excluded) is retained only in the forced-step regime
        (z1 <= LOG_TRIGGER and set size <= MAX_FORCED_SET), else None —
        position arrays at open slots are large and the sampler delegates
        there anyway. Cached per context tuple (twist and sampler share)."""
        key = tuple(context)
        hit = self._cache.get(key)
        if hit is None:
            hit = self._cache[key] = await self._legal_next(context)
        return hit

    async def _legal_next(self, context):
        state = self._trie._state(context)
        if not state:
            # exact knowledge: the legal set is EMPTY — a forced-step
            # sampler dies instantly instead of AWRS grinding the vocab
            return (self.LOG_FLOOR, np.empty(0, dtype=np.int64), False)
        lws = await self._llm.logw_next(context)
        if self._pos is None:
            self._build_pos(lws)
        cfg = self._trie._cfg
        bts = list(b"".join(bytes(t) for t in context))
        viable = {}
        parts = []
        include_eos = False
        for children in state:
            for b, pos in self._group(children).items():
                v = viable.get(b)
                if v is None:
                    v = viable[b] = (await cfg.prefix(bts + [b])) == 0
                if v:
                    parts.append(pos)
            if children is self._trie._root:
                if await cfg.complete(bts) == 0:
                    include_eos = True
        w = lws.weights
        pos_arr = (np.concatenate(parts) if parts
                   else np.empty(0, dtype=np.int64))
        arr = w[pos_arr].astype(np.float64)
        if include_eos:
            arr = np.append(arr, np.float64(w[self._eos_pos]))
        if not arr.size:
            return (self.LOG_FLOOR, pos_arr, include_eos)
        m = arr.max()
        if m == float("-inf"):  # every legal token carries zero LM mass
            return (self.LOG_FLOOR, np.empty(0, dtype=np.int64), False)
        z1 = max(float(m + np.log(np.exp(arr - m).sum())), self.LOG_FLOOR)
        keep = (z1 <= self.LOG_TRIGGER
                and pos_arr.size <= self.MAX_FORCED_SET)
        return (z1, pos_arr if keep else None, include_eos)

    async def prefix(self, context):
        return (await self.legal_next(context))[0]

    async def complete(self, context):
        return 0.0

    async def forced_chunk(self, llm, context):
        """(token, log p_LM(token|context)) forcing the canonical first token of
        a grammar-forced word at this chunk boundary — or None.

        The one-byte lookahead's blind spot: when the byte-CFG forces a specific
        word (a frozen literal — closed-class, a substitution slot pinned to one
        option, a `[bracketed]` reference word, punctuation), every byte-prefix
        of that word passes the accept check, so AWRS rides the highest-mass
        prefix TOKEN (' so' for a forced ' soon', ~100x the mass) into a dead end
        the trie only discovers a token later. `legal_next`/`z1` cannot see this
        either: at a word boundary the one-byte filter admits the whole
        space-initial vocab, so z1 sits far above LOG_TRIGGER and the step looks
        healthy. Here we ask the grammar directly — `_grammar_forced_bytes` walks
        its uniquely-forced continuation — and, if it names a whole word, emit
        that word's canonical spelling (`tokenizer.encode`) rather than sampling
        a prefix. The bait tokens carry zero completable mass (they strand the
        trie), so forcing the canonical token at its own log-prob is the exact,
        zero-variance weight — the same contract as the |set|=1 forced step.

        Fires only at a chunk boundary (a root trie reading): mid-chunk
        multi-token words are already pinned by the trie's own canonical
        continuation. Inert unless the byte-CFG exposes `logw_next` (real
        BoolCFG; the one-byte stub in the unit tests does not), and cached per
        context so resampled clones share the walk."""
        cfg = self._trie._cfg
        if not hasattr(cfg, "logw_next"):
            return None
        key = tuple(context)
        if key not in self._forced:
            self._forced[key] = await self._forced_first_id(llm, context)
        first_id = self._forced[key]
        if first_id is None:
            return None
        if self._id2tok is None:
            self._id2tok = {t.token_id: t for t in llm.token_maps.decode}
        tok = self._id2tok.get(first_id)
        if tok is None:
            return None
        lws = await llm.logw_next(context)
        w = float(lws.weights[lws.encode[tok]])
        return None if w == float("-inf") else (tok, w)

    async def _forced_first_id(self, llm, context):
        trie = self._trie
        if not any(s is trie._root for s in trie._state(context)):
            return None  # mid-chunk: the trie already pins the canonical token
        bts = list(b"".join(bytes(t) for t in context))
        fb = await _grammar_forced_bytes(trie._cfg, bts)
        if not fb:
            return None  # the next byte is already a choice — an open slot
        try:
            text = fb.decode("utf-8")
        except UnicodeDecodeError:
            return None  # the forced boundary split a multibyte char
        chunks = chunk_strings(text)
        if not chunks:
            return None  # forced bytes carry no complete word (e.g. a lone space)
        if (len(chunks[0]) == len(text)
                and await trie._cfg.complete(bts + list(fb)) != 0):
            # The forced span ends INSIDE its first word, at a byte the
            # grammar leaves open: chunks[0] is then only the shared prefix
            # of several slot fills, not a forced word. Forcing it strands
            # the trie mid-chunk with no jointly-legal continuation (an open
            # DO_FIN slot forces ' d' from do/does/did and the whole pool
            # dies — every do-support empty in the expanded arms). A word is
            # proven whole only when the span runs past it into the next
            # boundary, or the grammar can end right after it.
            return None
        ids = llm.model.tokenizer(
            [chunks[0]], add_special_tokens=False)["input_ids"][0]
        return ids[0] if ids else None


async def _grammar_forced_bytes(cfg, bts, limit=64):
    """The longest byte string the byte-CFG forces to follow `bts`: each next
    position admits exactly one byte and cannot legally end there. Empty when
    the very next byte is already a choice (an open slot) — so this is cheap at
    open slots (one `logw_next`) and only walks through frozen spans."""
    forced = bytearray()
    cur = list(bts)
    neg_inf = float("-inf")
    for _ in range(limit):
        lw = await cfg.logw_next(cur)
        only = None
        for b in cfg.vocab:
            if lw[b] > neg_inf:
                if only is not None:  # a second legal byte -> a real choice
                    only = None
                    break
                only = b
        else:
            if only is None:  # zero legal bytes -> dead / must-complete
                break
            if await cfg.complete(cur) == 0:  # ending is an alternative -> not forced
                break
            cur.append(only)
            forced.append(only)
            continue
        break
    return bytes(forced)


class ForcedStepAWRS(AWRS):
    """AWRS with an exact bypass at enumerable crushed steps
    (docs/PLAN-empty-results-mitigation.md §7, "S2").

    At a context whose trie x byte-CFG legal next-token set is small and
    whose legal mass Z1 sits at/below LookaheadTwist.LOG_TRIGGER, AWRS's
    Gumbel scan mostly rejects through the vocabulary — burning the wall
    clock (the Class-R grind) and frequently killing the particle on
    genlm's hard-coded 1e-5 tolerance even though the step is perfectly
    satisfiable (a frozen crushed chunk, a rare-word opener at narrow
    menus). The bypass samples the exact renormalized legal set instead:

        tok ~ p_LM(tok | ctx) * 1[condition accepts] / Z,   weight = log Z

    a restricted proposal with its exact importance weight — properly
    weighted for the same target AWRS estimates (`AWRS.sample`'s weight IS
    an estimate of this log Z), zero bias, strictly less variance. The
    degenerate |set|=1 case forces the token at weight log p(tok|ctx).

    Exactness guard: the twist's enumeration filters candidates by ONE
    byte of CFG lookahead, so it can over-admit a token whose full byte
    string the CFG rejects; AWRS would catch that at accept time, so the
    bypass re-verifies each candidate against the full condition (cheap:
    the trigger caps the set at MAX_FORCED_SET). EOS is included iff the
    condition accepts completion at the context. An empty verified set
    returns (eos, -inf): the honest instant death AWRS would have reached
    after grinding.

    Frozen-word bypass (LookaheadTwist.forced_chunk, runs before the z1
    trigger): at a chunk boundary a word boundary's one-byte-legal set is the
    whole space-initial vocab, so z1 sits far above the trigger and this step
    looks healthy — yet if the grammar forces a UNIQUE next word (a frozen
    literal), every byte-prefix of it is accept-legal and AWRS rides the
    highest-mass prefix token (' so' for ' soon') into a dead end. The bypass
    reads the forced word off the grammar and emits its canonical spelling
    directly. See forced_chunk.

    Healthy steps (Z1 above trigger and no forced word, or a large legal set)
    delegate to AWRS unchanged — same rng, so forced_step=False runs reproduce
    byte-identically and =True diverges only at steps AWRS handles badly
    (crushed menus and frozen-word boundaries).
    """

    def __init__(self, llm, condition, twist, seed=None, **kwargs):
        super().__init__(llm, condition, seed=seed, **kwargs)
        self._llm = llm
        self._twist = twist

    async def sample(self, context, verbosity=0):
        out = await forced_step_sample(self._llm, self.condition,
                                       self._twist, self.target.eos,
                                       self.rng, context)
        if out is None:  # healthy step: not in the forced regime
            return await super().sample(context, verbosity)
        return out


async def forced_step_sample(llm, condition, twist, eos, rng, context):
    """The ForcedStepAWRS bypass, factored out for stub-LM unit testing.
    Returns None to signal 'not in the forced regime — delegate to AWRS',
    else the (token, weight, logp) triple genlm's TokenSampler expects."""
    # Frozen-word bypass (runs regardless of z1): when the grammar forces a
    # whole next word, emit its canonical spelling instead of letting AWRS ride
    # a byte-prefix bait into a dead end. Verified condition-legal (its bytes
    # are grammar-forced and canonical, so this all but always holds) before
    # committing — a word missing from the trie falls through to AWRS.
    forced = await twist.forced_chunk(llm, context)
    if forced is not None:
        tok, w = forced
        if await condition.prefix(list(context) + [tok]) == 0:
            return tok, w, np.nan
    z1, positions, include_eos = await twist.legal_next(context)
    if positions is None:
        return None
    lws = await llm.logw_next(context)
    cand = []
    for p in positions:
        tok = lws.decode[p]
        if await condition.prefix(list(context) + [tok]) == 0:
            cand.append((tok, float(lws.weights[p])))
    if include_eos and await condition.complete(context) == 0:
        cand.append((eos, float(lws.weights[twist._eos_pos])))
    ws = np.array([w for _, w in cand], dtype=np.float64)
    if not ws.size or ws.max() == float("-inf"):
        return eos, float("-inf"), np.nan
    m = ws.max()
    z = float(m + np.log(np.exp(ws - m).sum()))
    probs = np.exp(ws - z)
    idx = rng.choice(len(cand), p=probs / probs.sum())
    return cand[idx][0], z, np.nan


class CanonicalComplete(Potential):
    """Boolean complete-only critic: weight *= 1 iff the finished particle's
    token path equals the tokenizer's canonical encoding of its text.

    Same vocab/token_type/eos as `llm` (a PromptedLLM), so it composes with
    other token-level critics (DetemperCritic) via Product and needs no
    coercion. Checks are cached per token path (resampled clones share).
    """

    def __init__(self, llm):
        self._tok = llm.model.tokenizer
        self._id2bytes = {t.token_id: t.byte_string for t in llm.token_maps.decode}
        self._cache = {}
        super().__init__(list(llm.vocab), token_type=llm.token_type, eos=llm.eos)

    def _is_canonical(self, context):
        path = [bytes(t) for t in context]
        try:
            text = b"".join(path).decode("utf-8")
        except UnicodeDecodeError:
            return False
        ids = self._tok.encode(text, add_special_tokens=False)
        return path == [self._id2bytes[i] for i in ids]

    async def complete(self, context):
        key = tuple(context)
        if key not in self._cache:
            self._cache[key] = self._is_canonical(context)
        return 0.0 if self._cache[key] else float("-inf")

    async def prefix(self, context):
        return 0.0
