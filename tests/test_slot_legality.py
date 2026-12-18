"""Tests for per-slot legality and the exact restricted sampler
(slot_legality.py; docs/BUG-frozen-first-word-bait.md).

    .venv/bin/python -m pytest tests/test_slot_legality.py -q

No model, no network. The bait world mirrors the bug: the first word is fixed
to " as" | " As", the stub LM puts 90% of its first-step mass on " A", and a
byte-level stub condition (standing in for the grammar x global chunk trie)
accepts " A" because it byte-prefixes " As". The shipped sampler rides " A"
and dies; the slot sampler must never draw it, must keep every particle alive,
and must stay properly weighted.
"""

import asyncio
import itertools
import sys
import zlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from genlm.backend.tokenization import Token  # noqa: E402
from genlm.control.constant import EOS  # noqa: E402
from genlm.control.typing import Atomic  # noqa: E402
from genlm.control.util import LazyWeights  # noqa: E402

from resample_move import SlotTries  # noqa: E402
from slot_legality import (SlotLegality, SlotTwist,  # noqa: E402
                           slot_exact_sample)

NEG_INF = float("-inf")

# --------------------------------------------------------------------------- #
# The bait world                                                              #
# --------------------------------------------------------------------------- #

PIECES = {b" as": 1, b" As": 2, b" A": 3, b"s": 4, b"sexual": 5,
          b" far": 6, b" fast": 7, b".": 8, b" dog": 9, b"go": 10}
SPELLING = {" as": [1], " As": [2], " far": [6], " fast": [7], ".": [8],
            " dog": [9], " doggo": [9, 10]}
LEAF_FILLS = {0: [" as", " As"], 1: [" far", " fast", " dog", " doggo"],
              2: ["."]}
REJECTED = {" as dog."}   # stub benepar verdict at completion


class StubTokenizer:
    def __call__(self, chunks, add_special_tokens=False):
        return {"input_ids": [SPELLING[c] for c in chunks]}


def _h(*parts):
    return zlib.crc32(repr(parts).encode())


class StubLLM:
    """logw_next over vocab + EOS. At the empty context " A" carries 90% of
    the mass (the bait); elsewhere seeded pseudo-random log-softmax."""

    def __init__(self):
        self.vocab = [Token(i, bs) for bs, i in PIECES.items()]
        self.eos = EOS
        self.token_type = Atomic(bytes)
        self._vocab_eos = self.vocab + [EOS]
        self._encode = {t: i for i, t in enumerate(self._vocab_eos)}
        self.token_maps = SimpleNamespace(decode=list(self.vocab))
        self.model = SimpleNamespace(tokenizer=StubTokenizer())
        self._cache = {}

    async def logw_next(self, context):
        key = tuple(t.token_id for t in context)
        w = self._cache.get(key)
        if w is None:
            if not key:
                p = np.full(len(self._vocab_eos), 0.1 / (len(self._vocab_eos)
                                                          - 1))
                p[self._encode[self.vocab[2]]] = 0.9      # " A"
                w = np.log(p)
            else:
                rng = np.random.default_rng(_h("lm", key))
                z = rng.normal(size=len(self._vocab_eos)) * 2.0
                w = z - np.log(np.exp(z).sum())
            self._cache[key] = w
        return LazyWeights(w.copy(), self._encode, self._vocab_eos, log=True)


def sentences():
    out = []
    for fills in itertools.product(*[LEAF_FILLS[k] for k in sorted(LEAF_FILLS)]):
        out.append(("".join(fills),
                    tuple(i for f in fills for i in SPELLING[f])))
    return out


class ByteCondition:
    """Byte-level condition (the grammar side): a context is legal iff its
    BYTES prefix some sentence; complete iff they spell one not rejected.
    It accepts the bait " A" (a byte prefix of " As"), like the real
    grammar x global-trie condition does."""

    def __init__(self):
        self.texts = {t.encode() for t, _ in sentences()}
        self.reject = set()   # token byte strings to reject (backstop test)

    async def prefix(self, context):
        if context and bytes(context[-1]) in self.reject:
            return NEG_INF
        b = b"".join(bytes(t) for t in context)
        return 0.0 if any(t.startswith(b) for t in self.texts) else NEG_INF

    async def complete(self, context):
        b = b"".join(bytes(t) for t in context)
        ok = b in self.texts and b.decode() not in REJECTED
        return 0.0 if ok else NEG_INF


class Product:
    """condition = byte condition x slot legality (what _run_seeds builds)."""

    def __init__(self, *parts):
        self.parts = parts

    async def prefix(self, context):
        return sum([await p.prefix(context) for p in self.parts])

    async def complete(self, context):
        return sum([await p.complete(context) for p in self.parts])


def make_world():
    llm = StubLLM()
    tries = SlotTries.build(LEAF_FILLS, llm.model.tokenizer)
    legality = SlotLegality(llm, tries)
    byte_cond = ByteCondition()
    return SimpleNamespace(
        llm=llm, legality=legality, byte_cond=byte_cond,
        cond=Product(byte_cond, legality), twist=SlotTwist(llm, legality),
        tok={bytes(t): t for t in llm.vocab})


def run(coro):
    return asyncio.run(coro)


async def _lm_logp(llm, toks, eos=True):
    total, ctx = 0.0, []
    for t in list(toks) + ([EOS] if eos else []):
        lws = await llm.logw_next(ctx)
        total += float(lws.weights[lws.encode[t]])
        ctx.append(t)
    return total


# --------------------------------------------------------------------------- #
# Tests                                                                       #
# --------------------------------------------------------------------------- #

def test_bait_is_real_in_this_world():
    """The byte condition alone accepts " A" at step 1: the trap exists."""
    w = make_world()
    assert run(w.byte_cond.prefix([w.tok[b" A"]])) == 0.0
    assert run(w.legality.prefix([w.tok[b" A"]])) == NEG_INF


def test_first_step_never_draws_bait_and_weight_is_exact():
    w = make_world()
    rng = np.random.default_rng(0)
    lws = run(w.llm.logw_next([]))
    exact = np.logaddexp(lws.weights[lws.encode[w.tok[b" as"]]],
                         lws.weights[lws.encode[w.tok[b" As"]]])
    seen = set()
    for _ in range(2000):
        tok, wt, _ = run(slot_exact_sample(w.llm, w.cond, w.twist, EOS, rng, []))
        seen.add(bytes(tok))
        assert wt == pytest.approx(exact)
    assert seen == {b" as", b" As"}


def test_no_particle_dies_and_is_is_exact():
    """Sequential IS with the slot sampler: every particle completes unless
    it reaches the rejected completion, and the self-normalized estimate
    matches the exact target LM x condition."""
    w = make_world()
    rng = np.random.default_rng(1)
    n = 6000
    logw, texts = np.zeros(n), []
    for i in range(n):
        ctx = []
        while True:
            tok, wt, _ = run(slot_exact_sample(w.llm, w.cond, w.twist, EOS,
                                               rng, ctx))
            logw[i] += wt
            if tok is EOS:
                break
            ctx.append(tok)
        texts.append(b"".join(bytes(t) for t in ctx).decode())
    # The only deaths are at the stub-benepar-rejected completion: no bait.
    dead = {t for t, lw in zip(texts, logw) if not np.isfinite(lw)}
    assert dead <= REJECTED
    assert np.isfinite(logw[[t not in REJECTED for t in texts]]).all()
    est = {}
    p = np.exp(logw - logw.max())
    for t, pi in zip(texts, p / p.sum()):
        if pi > 0:
            est[t] = est.get(t, 0.0) + pi
    exact = {}
    for text, ids in sentences():
        if text in REJECTED:
            continue
        toks = [w.tok[bytes(next(t for t in w.llm.vocab if t.token_id == i))]
                for i in ids]
        exact[text] = run(_lm_logp(w.llm, toks))
    m = max(exact.values())
    z = sum(np.exp(v - m) for v in exact.values())
    exact = {k: np.exp(v - m) / z for k, v in exact.items()}
    assert REJECTED.isdisjoint(est)
    tv = 0.5 * sum(abs(est.get(k, 0) - exact.get(k, 0))
                   for k in set(est) | set(exact))
    # Measured TV 0.043 / 0.022 / 0.010 at n = 6k / 24k / 96k (ESS ~ n/7):
    # the 1/sqrt(n) rate of an unbiased estimator. Tolerance ~2x the noise.
    assert tv < 0.08


def test_ambiguous_readings_and_completion():
    """" dog" is both a complete fill and the start of " doggo": after it,
    both "go" and the next slot's "." are legal; EOS only after "."."""
    w = make_world()
    ctx = [w.tok[b" as"], w.tok[b" dog"]]
    ids, eos = w.legality.legal_next(ctx)
    assert set(ids) == {10, 8} and not eos
    assert run(w.legality.complete(ctx)) == NEG_INF
    done = ctx + [w.tok[b"."]]
    assert w.legality.legal_next(done)[1]
    assert run(w.legality.complete(done)) == 0.0
    assert run(w.legality.prefix(ctx + [w.tok[b" far"]])) == NEG_INF


def test_rejected_completion_is_not_offered():
    """EOS is offered only when the full condition accepts completion (the
    benepar filter's job): at " as dog." it must never be drawn."""
    w = make_world()
    rng = np.random.default_rng(2)
    ctx = [w.tok[b" as"], w.tok[b" dog"], w.tok[b"."]]
    tok, wt, _ = run(slot_exact_sample(w.llm, w.cond, w.twist, EOS, rng, ctx))
    assert tok is EOS and wt == NEG_INF      # nothing else legal: exact death


def test_backstop_drops_and_counts_disagreements():
    w = make_world()
    w.byte_cond.reject.add(b" As")
    rng = np.random.default_rng(3)
    lws = run(w.llm.logw_next([]))
    with pytest.warns(UserWarning, match="slot legality admitted"):
        for _ in range(200):
            tok, wt, _ = run(slot_exact_sample(w.llm, w.cond, w.twist, EOS,
                                               rng, []))
            assert bytes(tok) == b" as"
    assert w.twist.disagreements > 0
    # Weight after the drop is the mass of the remaining legal token.
    assert wt == pytest.approx(lws.weights[lws.encode[w.tok[b" as"]]])


def test_twist_is_legal_mass():
    w = make_world()
    lws = run(w.llm.logw_next([]))
    z1 = run(w.twist.prefix([]))
    assert z1 == pytest.approx(np.logaddexp(
        lws.weights[lws.encode[w.tok[b" as"]]],
        lws.weights[lws.encode[w.tok[b" As"]]]))
    assert run(w.twist.complete([])) == 0.0
