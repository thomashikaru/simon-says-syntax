"""Block Metropolis–Hastings moves inside SMC ("resample-move").

docs/PLAN-resample-move.md is the spec. This module holds the static
structure (units, per-unit token tries, barriers) and the MH kernel; the SMC
loop that pauses particles at barriers and calls the kernel is smc_moves.py.

Static structure. The skeleton is one terminal per reference leaf, in order
(mimic_neural.skeleton_from_tree, `leaf_fills` side output), so the language
is the product of per-leaf fill lists. A *unit* is a maximal run of leaves
glued by boundaries that are not always pre-tokenizer chunk boundaries
("did" + "n't" -> " didn" + "'t" puts a token across the leaf boundary);
unit boundaries are therefore always token boundaries, and a unit's fills
tokenize independently of their neighbours (checked on real skeletons in
M0, and re-checked on every proposal: a proposal whose tokens do not follow
the unit tries is impossible by construction). A unit is *open* if it has
more than one fill; a single-fill unit is *frozen*.

Barriers sit after every maximal run of frozen units that follows at least
one open unit since the previous barrier and does not end the sentence.
Only there does every particle cross a known token boundary exactly once.
"""

import asyncio
import math
import time
from dataclasses import dataclass, field

import numpy as np

from canonicality import chunk_strings


# --------------------------------------------------------------------------- #
# Static structure: units, tries, barriers                                    #
# --------------------------------------------------------------------------- #

def pretokenizer_chunks(tokenizer):
    """The model's own pre-tokenizer as a chunking function (BPE never merges
    across its chunks), so unit boundaries are exact for that model. Falls
    back to canonicality.chunk_strings, a pattern verified for the GPT-2 and
    Llama-3 pre-tokenizers, when the tokenizer exposes none."""
    backend = getattr(tokenizer, "backend_tokenizer", None)
    pre = getattr(backend, "pre_tokenizer", None)
    if pre is None:
        return chunk_strings
    return lambda text: [c for c, _ in pre.pre_tokenize_str(text)]


def _always_chunk_boundary(left_fills, right_fills, chunk=chunk_strings):
    """True iff every (left, right) fill pair splits into chunks exactly at
    the junction. A right fill that starts with a space always does (every
    pre-tokenizer we use starts a chunk at a space before a word)."""
    rights = [r for r in right_fills if not r.startswith(" ")]
    if not rights:
        return True
    left_chunks = {l: chunk(l) for l in left_fills}
    for r in rights:
        rc = chunk(r)
        for l, lc in left_chunks.items():
            if chunk(l + r) != lc + rc:
                return False
    return True


def group_units(leaf_fills, chunk=chunk_strings):
    """Leaf fill lists (leaf order) -> list of unit dicts
    {leaves: [leaf indices], fills: [str]}.

    Adjacent leaves merge when their boundary is not always a chunk
    boundary; a merged unit's fills are the product of its leaves' fills.
    Empty leaves (a split open quote's second half) join their left
    neighbour."""
    leaves = sorted(leaf_fills)
    units = []
    for k in leaves:
        fills = list(dict.fromkeys(leaf_fills[k]))
        if units and (fills == [""] or not _always_chunk_boundary(
                units[-1]["fills"], fills, chunk)):
            u = units[-1]
            u["leaves"].append(k)
            u["fills"] = list(dict.fromkeys(a + b for a in u["fills"]
                                            for b in fills))
        else:
            units.append({"leaves": [k], "fills": fills})
    return units


class _Node:
    __slots__ = ("children", "fill")

    def __init__(self):
        self.children = {}   # token id -> _Node
        self.fill = None     # the fill string when a complete fill ends here


@dataclass
class Unit:
    index: int
    leaves: list
    fills: list
    root: _Node
    first_ids: frozenset     # token ids that can start this unit

    @property
    def open(self):
        return len(self.fills) > 1


@dataclass
class SlotTries:
    """Units, their canonical-spelling token tries, and barrier positions.

    `barriers` holds unit indices j: a barrier sits right after unit j."""
    units: list
    barriers: list = field(default_factory=list)

    @classmethod
    def build(cls, leaf_fills, tokenizer):
        raw = group_units(leaf_fills, pretokenizer_chunks(tokenizer))
        units = []
        for i, u in enumerate(raw):
            enc = tokenizer(list(u["fills"]), add_special_tokens=False)[
                "input_ids"]
            root = _Node()
            for fill, ids in zip(u["fills"], enc):
                if not ids:
                    raise ValueError(f"unit {i}: fill {fill!r} has no tokens")
                node = root
                for t in ids:
                    node = node.children.setdefault(t, _Node())
                node.fill = fill
            units.append(Unit(i, u["leaves"], u["fills"], root,
                              frozenset(root.children)))
        st = cls(units)
        st.barriers = st._barriers()
        return st

    def _barriers(self):
        out, seen_open = [], False
        n = len(self.units)
        for j, u in enumerate(self.units):
            if u.open:
                seen_open = True
                continue
            run_ends = j + 1 < n and self.units[j + 1].open
            if run_ends and seen_open:
                out.append(j)
                seen_open = False
        return out

    @property
    def n_open(self):
        return sum(u.open for u in self.units)

    def open_between(self, lo, hi):
        """Open units with index in [lo, hi)."""
        return sum(u.open for u in self.units[lo:hi])

    # -- segmentation ------------------------------------------------------ #

    def segment(self, token_ids):
        """Deterministic segmentation of a token-id sequence into units.

        Returns (bounds, state): `bounds` is a list of (start, end) token
        spans, one per COMPLETED unit (in unit order); `state` is (j, node)
        for the unit currently being spelled (node is the trie node reached,
        root if the next token starts unit j). None if the sequence falls
        off the tries or is ambiguous (two readings survive to the end):
        such a particle is never paused and never moved.
        """
        # readings: (unit j, node, start index of unit j, bounds tuple)
        readings = [(0, self.units[0].root, 0, ())] if self.units else []
        for i, t in enumerate(token_ids):
            nxt = []
            for j, node, start, bounds in readings:
                child = node.children.get(t)
                if child is not None:
                    nxt.append((j, child, start, bounds))
                if node.fill is not None and node is not self.units[j].root:
                    # unit j may end before token i; token i starts unit j+1
                    if j + 1 < len(self.units):
                        c2 = self.units[j + 1].root.children.get(t)
                        if c2 is not None:
                            nxt.append((j + 1, c2, i,
                                        bounds + ((start, i),)))
            readings = nxt
            if not readings:
                return None
        # close the current unit if it is complete and nothing continues
        if len(readings) != 1:
            return None
        j, node, start, bounds = readings[0]
        return list(bounds), (j, node, start)

    def barrier_status(self, token_ids):
        """Barrier index b if `token_ids` ends exactly at the end of barrier
        b's frozen run (unambiguously), else None."""
        if not self.barriers:
            return None
        seg = self.segment(token_ids)
        if seg is None:
            return None
        _, (j, node, _start) = seg
        if node.fill is None or node.children:
            return None  # mid-unit (a frozen unit's trie is a chain)
        if j in self.barriers:
            return self.barriers.index(j)
        return None


# --------------------------------------------------------------------------- #
# Log-space helpers                                                           #
# --------------------------------------------------------------------------- #

NEG_INF = float("-inf")
EOS_ID = -1   # the EOS "token id" inside legal-set arrays and scorer requests


def _logsumexp(a):
    a = np.asarray(a, dtype=np.float64)
    if not a.size:
        return NEG_INF
    m = a.max()
    if m == NEG_INF:
        return NEG_INF
    return float(m + np.log(np.exp(a - m).sum()))


# --------------------------------------------------------------------------- #
# Scorers: log p of a whole token sequence + legal-set masses per position    #
# --------------------------------------------------------------------------- #

class HFScorer:
    """One padded forward over many sequences on the backend's HF module.

    For each request (ids, legal) returns (tok_logp, legal_logz): per
    position i, log p(ids[i] | prompt + ids[:i]) and the log of the LM mass
    of the legal token-id set `legal[i]` at that position. `legal` may be one
    longer than `ids`; the extra position predicts EOS (EOS_ID), whose mass
    is the sum over the PromptedLLM's EOS token ids, exactly as genlm's
    `complete` computes it. Temperature must be 1 (the sampler's LM is the
    untempered model in every shipped config).

    The HF module (`llm.model.model`) is the one coupling point to genlm's
    backend; tests/test_resample_move_model.py pins it against
    PromptedLLM.prefix."""

    def __init__(self, llm, max_batch=16):
        import torch
        if getattr(llm, "temperature", 1.0) != 1.0:
            raise NotImplementedError("HFScorer supports temperature 1 only")
        self.torch = torch
        self.llm = llm
        self.hf = llm.model.model
        self.device = next(self.hf.parameters()).device
        self.eos_ids = torch.tensor(list(llm.token_maps.eos_idxs),
                                    device=self.device)
        self.max_batch = max_batch
        self.pad_id = 0

    async def score(self, requests):
        out = []
        for i in range(0, len(requests), self.max_batch):
            out.extend(self._score(requests[i:i + self.max_batch]))
        return out

    def _score(self, requests):
        torch = self.torch
        prompt = list(self.llm.prompt_ids)
        P = len(prompt)
        seqs = [prompt + list(ids) for ids, _ in requests]
        T = max(len(s) for s in seqs)
        inp = torch.full((len(seqs), T), self.pad_id, dtype=torch.long)
        mask = torch.zeros((len(seqs), T), dtype=torch.long)
        for b, s in enumerate(seqs):
            inp[b, :len(s)] = torch.tensor(s)
            mask[b, :len(s)] = 1
        inp, mask = inp.to(self.device), mask.to(self.device)
        with torch.no_grad():
            body = self.hf.base_model(input_ids=inp, attention_mask=mask)
            h = body.last_hidden_state
            # rows predicting each generated position (and EOS if asked)
            rows_b, rows_t = [], []
            for b, (ids, legal) in enumerate(requests):
                n = len(legal)
                rows_b.extend([b] * n)
                rows_t.extend(range(P - 1, P - 1 + n))
            hs = h[torch.tensor(rows_b, device=self.device),
                   torch.tensor(rows_t, device=self.device)]
            logits = self.hf.get_output_embeddings()(hs).float()
            norm = torch.logsumexp(logits, dim=-1)
            # actual-token log p
            tgt, is_eos = [], []
            for ids, legal in requests:
                for i in range(len(legal)):
                    t = ids[i] if i < len(ids) else EOS_ID
                    tgt.append(max(t, 0))
                    is_eos.append(t == EOS_ID)
            tgt = torch.tensor(tgt, device=self.device)
            is_eos = torch.tensor(is_eos, device=self.device)
            r = torch.arange(len(tgt), device=self.device)
            tok = logits[r, tgt]
            eos_mass = torch.logsumexp(logits[:, self.eos_ids], dim=-1)
            tok = torch.where(is_eos, eos_mass, tok) - norm
            # legal-set masses: flatten (row, id) pairs, segment-logsumexp
            seg_rows, seg_ids, eos_rows = [], [], []
            row = 0
            for ids, legal in requests:
                for arr in legal:
                    arr = np.asarray(arr)
                    if (arr == EOS_ID).any():
                        eos_rows.append(row)
                        arr = arr[arr != EOS_ID]
                    seg_rows.append(np.full(arr.size, row))
                    seg_ids.append(arr)
                    row += 1
            sr = torch.from_numpy(np.concatenate(seg_rows)).to(self.device)
            si = torch.from_numpy(np.concatenate(seg_ids)).to(self.device)
            vals = logits[sr, si]
            mx = torch.full((row,), NEG_INF, device=self.device)
            mx = mx.scatter_reduce(0, sr, vals, reduce="amax")
            if eos_rows:
                er = torch.tensor(eos_rows, device=self.device)
                mx[er] = torch.maximum(mx[er], eos_mass[er])
            safe = torch.where(torch.isfinite(mx), mx, torch.zeros_like(mx))
            acc = torch.zeros((row,), device=self.device)
            acc = acc.index_add(0, sr, torch.exp(vals - safe[sr]))
            if eos_rows:
                acc[er] = acc[er] + torch.exp(eos_mass[er] - safe[er])
            logz = torch.log(acc) + safe - norm
            tok = tok.cpu().double().numpy()
            logz = logz.cpu().double().numpy()
        res, row = [], 0
        for ids, legal in requests:
            n = len(legal)
            res.append((tok[row:row + n], logz[row:row + n]))
            row += n
        return res


class LogwScorer:
    """Scorer over any object with genlm's `logw_next` (weights over vocab +
    EOS). Exact and slow: one call per position. Used by the stub-LM tests
    (and usable as a reference against HFScorer)."""

    def __init__(self, llm):
        self.llm = llm
        self._pos = None

    def _positions(self, lws):
        if self._pos is None:
            self._pos = {t.token_id: lws.encode[t] for t in self.llm.vocab}
            self._eos = lws.encode[self.llm.eos]
        return self._pos

    async def score(self, requests):
        out = []
        id2tok = {t.token_id: t for t in self.llm.vocab}
        for ids, legal in requests:
            toks = [id2tok[i] for i in ids]
            tl, lz = [], []
            for i in range(len(legal)):
                lws = await self.llm.logw_next(toks[:i])
                pos = self._positions(lws)
                w = lws.weights
                t = ids[i] if i < len(ids) else EOS_ID
                tl.append(float(w[self._eos if t == EOS_ID else pos[t]]))
                lz.append(_logsumexp([w[self._eos if x == EOS_ID else pos[x]]
                                      for x in np.asarray(legal[i])]))
            out.append((np.array(tl), np.array(lz)))
        return out


# --------------------------------------------------------------------------- #
# The kernel                                                                  #
# --------------------------------------------------------------------------- #

@dataclass
class _State:
    """A particle's sentence as the kernel sees it."""
    toks: list            # genlm Token objects (no EOS)
    ids: tuple            # their token ids
    eos: bool             # completion state (target includes EOS)
    spans: list           # (start, end) token span per unit in the prefix
    n_units: int          # units covered (all complete)


class BlockMH:
    """Surprisal-guided block Metropolis–Hastings on SMC particles.

    Target at completion:   p_LM(x + EOS) · 1[condition complete] · exp(critic.complete(x))
    Target at a barrier:    p_LM(x) · 1[condition prefix] · exp(critic.prefix(x))
                            (critic term only when the SMC twists with it)
    Every factor is exactly what the particle's weight is proper for, so
    weights never change; at a barrier the stored twist becomes the new
    state's critic.prefix. `condition` is prefix-closed along trie paths
    (the grammar is; the chunk trie's joint lookahead is implied by the
    next token's legality), so 1[prefix legal at x] equals the product of
    per-step indicators the sampler enforced.

    `selection`: "surprisal" (the plan's s(B|x) with floor eps) or
    "uniform". `hastings=False` drops the s(B|x')/s(B|x) term — a
    deliberately WRONG kernel used only as the tests' negative control.
    """

    def __init__(self, llm, tries, scorer, condition, critic=None,
                 twist_with_critic=True, selection="surprisal", eps=0.1,
                 max_block=3, rng=None, hastings=True, check_weights=True):
        self.llm = llm
        self.tries = tries
        self.scorer = scorer
        self.condition = condition
        self.critic = critic
        self.twist = bool(critic is not None and twist_with_critic)
        self.eps = 1.0 if selection == "uniform" else eps
        self.selection = selection
        self.max_block = max_block
        self.rng = rng if rng is not None else np.random.default_rng()
        self.hastings = hastings
        self.check_weights = check_weights
        self.id2tok = {t.token_id: t for t in llm.vocab}
        self._pos = None                # token id -> logw_next array index
        self._arr_cache = {}            # legal-set arrays (token ids)
        self._score_cache = {}          # (ids, eos) -> (logp, u)
        self.stats = MoveStats()

    # -- legal sets -------------------------------------------------------- #

    def _ids_arr(self, key, build):
        a = self._arr_cache.get(key)
        if a is None:
            a = self._arr_cache[key] = np.unique(
                np.fromiter(build(), dtype=np.int64))
        return a

    def _legal(self, readings, c, r1):
        """Token-id array legal after `readings` inside a block that ends at
        unit c (exclusive), plus whether some reading can END the block by
        emitting r1 next."""
        parts, ends = [], False
        for k, node in readings:
            parts.append(("n", id(node)))
            if node.fill is not None and node is not self.tries.units[k].root:
                if k + 1 < c:
                    parts.append(("u", k + 1))
                elif k == c - 1:
                    ends = True
        key = (tuple(sorted(set(parts))), r1 if ends else None)
        nodes = {id(node): node for _, node in readings}

        def build():
            for kind, v in key[0]:
                if kind == "n":
                    yield from nodes[v].children
                else:
                    yield from self.tries.units[v].first_ids
            if key[1] is not None:
                yield key[1]
        return self._ids_arr(key, build), ends

    def _advance(self, readings, t, c):
        nxt, seen = [], set()
        for k, node in readings:
            cands = []
            ch = node.children.get(t)
            if ch is not None:
                cands.append((k, ch))
            if (node.fill is not None and node is not self.tries.units[k].root
                    and k + 1 < c):
                ch2 = self.tries.units[k + 1].root.children.get(t)
                if ch2 is not None:
                    cands.append((k + 1, ch2))
            for k2, n2 in cands:
                if (k2, id(n2)) not in seen:
                    seen.add((k2, id(n2)))
                    nxt.append((k2, n2))
        return nxt

    def _positions(self, lws, ids):
        if self._pos is None:
            self._pos = {t.token_id: lws.encode[t] for t in self.llm.vocab}
            self._eos_pos = lws.encode[self.llm.eos]
        return np.array([self._eos_pos if i == EOS_ID else self._pos[i]
                         for i in ids], dtype=np.int64)

    async def _walk(self, L, a, c, r1, forced=None):
        """Sample (forced=None) or evaluate (forced=token ids) a block that
        fills units [a, c) after left context L and ends when r1 is emitted
        from a block-end reading. Returns (block token ids, log q) with
        log q = -inf when `forced` is impossible under this procedure."""
        readings = [(a, self.tries.units[a].root)]
        out, logq = [], 0.0
        ctx = list(L)
        i = 0
        while True:
            legal, ends = self._legal(readings, c, r1)
            if not legal.size:
                return None, NEG_INF
            lws = await self.llm.logw_next(ctx)
            w = lws.weights[self._positions(lws, legal)].astype(np.float64)
            z = _logsumexp(w)
            if z == NEG_INF:
                return None, NEG_INF
            if forced is None:
                p = np.exp(w - z)
                j = int(self.rng.choice(len(legal), p=p / p.sum()))
            else:
                if i > len(forced):
                    return None, NEG_INF
                t_forced = forced[i] if i < len(forced) else r1
                hit = np.nonzero(legal == t_forced)[0]
                if not hit.size:
                    return None, NEG_INF
                j = int(hit[0])
            t = int(legal[j])
            logq += float(w[j] - z)
            i += 1
            if ends and t == r1:
                if forced is not None and i != len(forced) + 1:
                    return None, NEG_INF
                return out, logq
            readings = self._advance(readings, t, c)
            if not readings:
                return None, NEG_INF
            out.append(t)
            ctx.append(self.id2tok[t])
            if len(out) > 256:
                return None, NEG_INF

    # -- states and scores ------------------------------------------------- #

    def state_of(self, token_ctx, barrier=None):
        """_State for a particle context (Token list, maybe EOS-terminated),
        or None if it cannot be segmented into complete units at a barrier
        / completion."""
        eos = bool(token_ctx) and not isinstance(token_ctx[-1], bytes)
        toks = list(token_ctx[:-1] if eos else token_ctx)
        ids = tuple(t.token_id for t in toks)
        seg = self.tries.segment(ids)
        if seg is None:
            return None
        bounds, (j, node, start) = seg
        if node.fill is None:
            return None
        spans = list(bounds) + [(start, len(ids))]
        if eos and j != len(self.tries.units) - 1:
            return None
        if not eos and (barrier is None or j != self.tries.barriers[barrier]):
            return None
        return _State(toks, ids, eos, spans, j + 1)

    def _position_legals(self, st):
        """Per-position legal-set arrays (unit NFA along st's segmentation),
        plus the EOS position at completion."""
        units = self.tries.units
        out = []
        prev_node = None
        for k, (s, e) in enumerate(st.spans):
            node = units[k].root
            for i in range(s, e):
                if i == s:
                    if prev_node is None:
                        arr = self._ids_arr(("u", k),
                                            lambda k=k: iter(units[k].first_ids))
                    else:
                        pn = prev_node
                        arr = self._ids_arr(
                            ("nu", id(pn), k),
                            lambda pn=pn, k=k: iter(set(pn.children)
                                                    | units[k].first_ids))
                else:
                    nd = node
                    nxt = (units[k + 1].first_ids if k + 1 < len(units)
                           else frozenset([EOS_ID]))
                    arr = self._ids_arr(
                        ("nf", id(nd), k),
                        lambda nd=nd, nxt=nxt: iter(
                            set(nd.children)
                            | (set(nxt) if nd.fill is not None else set())))
                out.append(arr)
                node = node.children[st.ids[i]]
            prev_node = node
        if st.eos:
            pn = prev_node
            out.append(self._ids_arr(
                ("ne", id(pn)), lambda pn=pn: iter(set(pn.children) | {EOS_ID})))
        return out

    async def _scores(self, states):
        """Fill the score cache for `states`: (log p, per-position u)."""
        todo = [s for s in states
                if (s.ids, s.eos) not in self._score_cache]
        uniq = {}
        for s in todo:
            uniq.setdefault((s.ids, s.eos), s)
        if uniq:
            reqs = [(list(s.ids), self._position_legals(s))
                    for s in uniq.values()]
            res = await self.scorer.score(reqs)
            for key, (tl, lz) in zip(uniq, res):
                u = np.maximum(lz - tl, 0.0)
                self._score_cache[key] = (float(tl.sum()), u)
        return [self._score_cache[(s.ids, s.eos)] for s in states]

    def blocks(self, st):
        """Candidate blocks (a, c): 1..max_block units with an open unit,
        inside the prefix and never containing the barrier's last unit.
        Depends only on (n_units, eos), so it is the same for x and x'."""
        last = st.n_units if st.eos else st.n_units - 1
        out = []
        for a in range(last):
            for c in range(a + 1, min(a + self.max_block, last) + 1):
                if self.tries.open_between(a, c):
                    out.append((a, c))
        return out

    def select_probs(self, st, u, blocks):
        n = len(blocks)
        if self.eps >= 1.0:
            return np.full(n, 1.0 / n)
        S = np.empty(n)
        for i, (a, c) in enumerate(blocks):
            s0 = st.spans[a][0]
            e0 = st.spans[c - 1][1]
            S[i] = u[s0:e0].sum() + (u[e0] if e0 < len(u) else 0.0)
        tot = S.sum()
        if not tot > 0:
            return np.full(n, 1.0 / n)
        return (1 - self.eps) * S / tot + self.eps / n

    # -- one MH iteration over a batch of particles ------------------------- #

    async def _critic_term(self, st):
        if self.critic is None:
            return 0.0
        if st.eos:
            return float(await self.critic.complete(st.toks))
        return float(await self.critic.prefix(st.toks)) if self.twist else 0.0

    async def _propose(self, job):
        st = job["st"]
        blocks = job["blocks"]
        _, u = self._score_cache[(st.ids, st.eos)]
        s_x = self.select_probs(st, u, blocks)
        bi = int(self.rng.choice(len(blocks), p=s_x / s_x.sum()))
        a, c = blocks[bi]
        s0, e0 = st.spans[a][0], st.spans[c - 1][1]
        L = st.toks[:s0]
        b = list(st.ids[s0:e0])
        r1 = st.ids[e0] if e0 < len(st.ids) else EOS_ID
        job.update(block=(a, c), bi=bi, log_s_x=float(np.log(s_x[bi])))
        b_new, logq_fwd = await self._walk(L, a, c, r1)
        if b_new is None:
            job["outcome"] = "proposal_dead"
            return
        _, logq_rev = await self._walk(L, a, c, r1, forced=b)
        if logq_rev == NEG_INF:
            job["outcome"] = "reverse_impossible"
            return
        if b_new == b:
            job["outcome"] = "same"
            return
        new_ids = st.ids[:s0] + tuple(b_new) + st.ids[e0:]
        toks = [self.id2tok[i] for i in new_ids]
        eos_tail = [self.llm.eos] if st.eos else []
        st2 = self.state_of(toks + eos_tail, job.get("barrier"))
        # the proposed span must BE block (a, c) of x' (symmetric check)
        if (st2 is None or st2.spans[:a] != st.spans[:a]
                or st2.spans[a][0] != s0
                or st2.spans[c - 1][1] != s0 + len(b_new)):
            job["outcome"] = "segmentation"
            return
        job.update(st2=st2, logq_fwd=logq_fwd, logq_rev=logq_rev)

    async def _decide_crit(self, job):
        """Phase C1: the new state's critic term (the twist φ(x') at a
        barrier: one LM call + legal-set enumeration)."""
        job["crit2"] = await self._critic_term(job["st2"])

    def _decide_alpha(self, job):
        """The uniform draw against everything except the 0/1 condition."""
        st, st2 = job["st"], job["st2"]
        lp1, _ = self._score_cache[(st.ids, st.eos)]
        lp2, u2 = self._score_cache[(st2.ids, st2.eos)]
        log_s_x2 = float(np.log(self.select_probs(st2, u2, job["blocks"])[
            job["bi"]]))
        log_r = (lp2 - lp1) + (job["logq_rev"] - job["logq_fwd"])
        if self.hastings:
            log_r += log_s_x2 - job["log_s_x"]
        log_r += job["crit2"] - job["crit"]
        if not (log_r > NEG_INF) or np.log(self.rng.random()) >= log_r:
            job["outcome"] = "alpha"

    async def _decide_condition(self, job):
        """Phase C2: the 0/1 condition (grammar x trie prefix; at completion
        also grammar + benepar complete), only for draws that survived."""
        st2 = job["st2"]
        if await self.condition.prefix(st2.toks) != 0:
            job["outcome"] = "prefix_illegal"
        elif st2.eos and await self.condition.complete(st2.toks) != 0:
            job["outcome"] = "complete_rejected"
        else:
            job["outcome"] = "accepted"

    async def run(self, particles, iters, barrier=None):
        """`iters[i]` MH iterations on `particles[i]` (llamppl particles with
        token_ctx / weight / twist_amount / max_tokens), in lockstep so
        each iteration's proposals share one scorer batch. `barrier` is the
        barrier index each particle is paused at (None = completion)."""
        jobs = []
        for p, n in zip(particles, iters):
            b = None if barrier is None else barrier[len(jobs)]
            st = self.state_of(p.token_ctx, b)
            if st is None or n <= 0:
                if st is None and n > 0:
                    self.stats.untracked += 1
                jobs.append(None)
                continue
            blocks = self.blocks(st)
            if not blocks:
                jobs.append(None)
                continue
            jobs.append({"p": p, "st": st, "left": n, "blocks": blocks,
                         "barrier": b, "w0": p.weight})
        live = [j for j in jobs if j is not None]
        kind = "complete" if barrier is None else "barrier"
        for j in live:
            j["crit"] = await self._critic_term(j["st"])
        while live:
            t0 = time.perf_counter()
            await self._scores([j["st"] for j in live])
            self.stats.t_score += time.perf_counter() - t0
            for j in live:
                j.pop("st2", None)
                j["outcome"] = None
            t0 = time.perf_counter()
            await asyncio.gather(*[self._propose(j) for j in live])
            self.stats.t_propose += time.perf_counter() - t0
            ready = [j for j in live if j["outcome"] is None]
            t0 = time.perf_counter()
            await self._scores([j["st2"] for j in ready])
            self.stats.t_score += time.perf_counter() - t0
            t0 = time.perf_counter()
            await asyncio.gather(*[self._decide_crit(j) for j in ready])
            self.stats.t_critic += time.perf_counter() - t0
            for j in ready:
                self._decide_alpha(j)
            t0 = time.perf_counter()
            await asyncio.gather(*[self._decide_condition(j) for j in ready
                                   if j["outcome"] is None])
            self.stats.t_condition += time.perf_counter() - t0
            for j in live:
                a, c = j["block"] if "block" in j else (0, 0)
                self.stats.record(kind, c - a, j["outcome"],
                                  j.get("block"))
                if j["outcome"] == "accepted":
                    self._apply(j)
                j["left"] -= 1
            live = [j for j in live if j["left"] > 0]
        for j in jobs:
            if j is not None and self.check_weights:
                assert j["p"].weight == j["w0"], "a move changed a weight"

    def _apply(self, job):
        p, st, st2 = job["p"], job["st"], job["st2"]
        dlen = len(st2.ids) - len(st.ids)
        p.token_ctx = list(st2.toks) + ([self.llm.eos] if st2.eos else [])
        if not st2.eos:
            if self.twist:
                p.twist_amount = job["crit2"]
            p.max_tokens -= dlen
        job["st"], job["crit"] = st2, job["crit2"]


@dataclass
class MoveStats:
    """Per-run counters: proposals by kind / block length / outcome, and
    wall-clock split (seconds, batch-level phases of BlockMH.run):
    t_propose = forward + reverse trie walks (genlm logw_next), t_score =
    padded-forward scoring, t_critic = the new state's critic term (the
    twist enumeration at barriers), t_condition = grammar/trie/benepar
    checks for draws that survived; t_moves = all move time."""
    counts: dict = field(default_factory=dict)
    blocks: list = field(default_factory=list)
    untracked: int = 0
    particle_steps: int = 0   # particle-steps taken by the SMC loop
    idle_steps: int = 0       # particle-steps spent paused at a barrier
    t_propose: float = 0.0
    t_score: float = 0.0
    t_critic: float = 0.0
    t_condition: float = 0.0
    t_moves: float = 0.0

    def record(self, kind, length, outcome, block):
        key = (kind, length, outcome)
        self.counts[key] = self.counts.get(key, 0) + 1
        if block is not None:
            self.blocks.append((kind, block, outcome))

    def summary(self):
        tot = sum(self.counts.values())
        acc = sum(v for (k, l, o), v in self.counts.items()
                  if o == "accepted")
        by = {}
        for (k, l, o), v in self.counts.items():
            by.setdefault(f"{k}/len{l}", {}).setdefault(o, 0)
            by[f"{k}/len{l}"][o] += v
        blocks = {}
        for kind, (a, c), o in self.blocks:
            d = blocks.setdefault(f"{kind}/{a}-{c}", {})
            d[o] = d.get(o, 0) + 1
        return {"proposals": tot, "accepted": acc,
                "by_block": blocks,
                "acceptance": acc / tot if tot else None,
                "by_kind_len": by, "untracked": self.untracked,
                "idle_fraction": (self.idle_steps / (self.idle_steps
                                                     + self.particle_steps)
                                  if self.particle_steps else None),
                "t_propose": round(self.t_propose, 3),
                "t_score": round(self.t_score, 3),
                "t_critic": round(self.t_critic, 3),
                "t_condition": round(self.t_condition, 3),
                "t_moves": round(self.t_moves, 3)}
