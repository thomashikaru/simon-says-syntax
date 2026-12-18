"""Unit tests for the forced-step bypass (canonicality.forced_step_sample /
ForcedStepAWRS — PLAN-empty-results-mitigation §7, "S2") and the
LookaheadTwist.legal_next refactor it rides on.

    .venv/bin/python -m pytest tests/test_forced_step.py -q

Same stub pattern as tests/test_twist.py: real trie/twist code over a toy
vocabulary, a settable stub LLM, a one-byte stub byte-CFG for the twist's
lookahead, and a settable full-condition stub standing in for the coerced
grammar x trie product AWRS consults at accept time. No model, no network.

Toy trie topology (from WORDS): after ' a' the trie carries BOTH a
chunk-closed root re-entry (" a" terminal) and a mid-chunk reading {b'ye'}
(" aye" continues) — the boundary-ambiguity case; " love" is terminal with
no children.
"""

import asyncio
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from canonicality import (CanonicalChunkTrie, LookaheadTwist,  # noqa: E402
                          _grammar_forced_bytes, forced_step_sample)

from genlm.backend.tokenization import Token  # noqa: E402
from genlm.control.constant import EndOfSequence  # noqa: E402
from genlm.control.potential.built_in.wcfg import BoolCFG  # noqa: E402
from genlm.control.typing import Atomic  # noqa: E402
from genlm.control.util import LazyWeights  # noqa: E402

NEG_INF = float("-inf")

PIECES = {
    b" a": 1, b"ye": 2, b" to": 3, b"il": 4, b" love": 5,
    b",": 6, b".": 7, b"!": 8, b"?": 9, b";": 10, b":": 11,
    b" A": 12, b" Aye": 13, b" To": 14, b" Toil": 15, b" Love": 16,
}
SPELLING = {
    ",": [6], ".": [7], "!": [8], "?": [9], ";": [10], ":": [11],
    " a": [1], " A": [12], " aye": [1, 2], " Aye": [13],
    " to": [3], " To": [14], " toil": [3, 4], " Toil": [15],
    " love": [5], " Love": [16],
}
WORDS = ["aye", "a", "toil", "to", "love"]

# LookaheadTwist.LOG_TRIGGER is log(1e-3); masses at/below CRUSHED keep the
# step in the forced regime, masses at HEALTHY leave it.
CRUSHED = -12.0
HEALTHY = -0.5


class StubTokenizer:
    def __init__(self, spelling):
        self._spelling = spelling

    def __call__(self, chunk_list, add_special_tokens=False):
        return {"input_ids": [self._spelling[c] for c in chunk_list]}


class StubCFG:
    """One-byte lookahead stub (the twist's filter)."""

    def __init__(self):
        self.allowed = set()
        self.complete_ok = False

    async def prefix(self, byte_list):
        if not byte_list:
            return 0.0
        return 0.0 if byte_list[-1] in self.allowed else NEG_INF

    async def complete(self, byte_list):
        return 0.0 if self.complete_ok else NEG_INF


class StubCondition:
    """Full-condition stub (what AWRS consults at accept time): token-level
    prefix/complete with per-byte-string rejection."""

    def __init__(self):
        self.reject = set()      # byte strings rejected on full lookahead
        self.complete_ok = True

    async def prefix(self, toks):
        return NEG_INF if bytes(toks[-1]) in self.reject else 0.0

    async def complete(self, toks):
        return 0.0 if self.complete_ok else NEG_INF


class StubLLM:
    def __init__(self, tokens, tok, eos):
        self.vocab = list(tokens)
        self.token_type = Atomic(bytes)
        self.eos = eos
        self.model = SimpleNamespace(tokenizer=tok)
        self.token_maps = SimpleNamespace(decode=list(tokens))
        self._vocab_eos = self.vocab + [eos]
        self._encode = {t: i for i, t in enumerate(self.vocab)}
        self._encode[eos] = len(self.vocab)
        self.eos_index = len(self.vocab)
        self._logp = np.full(len(self._vocab_eos), NEG_INF, dtype=np.float64)
        self._idx_by_bytes = {}
        for i, t in enumerate(self.vocab):
            self._idx_by_bytes.setdefault(bytes(t), []).append(i)

    def set_bytes(self, byte_string, logp):
        for i in self._idx_by_bytes[byte_string]:
            self._logp[i] = logp

    def set_eos(self, logp):
        self._logp[self.eos_index] = logp

    async def logw_next(self, context):
        return LazyWeights(self._logp.copy(), self._encode, self._vocab_eos,
                           log=True)


def make_env():
    tokens = [Token(tid, bs) for bs, tid in PIECES.items()]
    tok = StubTokenizer(SPELLING)
    eos = EndOfSequence("STUB_EOS")
    llm = StubLLM(tokens, tok, eos)
    cfg = StubCFG()
    trie = CanonicalChunkTrie(llm, WORDS, chunks=(), byte_cfg=cfg)
    twist = LookaheadTwist(llm, trie)
    cond = StubCondition()
    return llm, cfg, twist, cond


def draw(llm, twist, cond, context=(), seed=0):
    rng = np.random.default_rng(seed)
    return asyncio.run(forced_step_sample(llm, cond, twist, llm.eos, rng,
                                          tuple(context)))


# --------------------------------------------------------------------------- #

def test_healthy_step_delegates_to_awrs():
    llm, cfg, twist, cond = make_env()
    cfg.allowed = {ord(" ")}
    llm.set_bytes(b" love", HEALTHY)          # plenty of legal mass
    assert draw(llm, twist, cond) is None     # -> super().sample()


def test_singleton_forced_token_weight_is_logp():
    llm, cfg, twist, cond = make_env()
    cfg.allowed = {ord(" ")}
    llm.set_bytes(b" love", CRUSHED)          # the only legal, crushed token
    tok, w, _ = draw(llm, twist, cond)
    assert bytes(tok) == b" love"
    assert w == pytest.approx(CRUSHED)


def test_small_set_weight_is_exact_logsumexp_and_sampling_tracks_mass():
    llm, cfg, twist, cond = make_env()
    cfg.allowed = {ord(" ")}
    llm.set_bytes(b" love", CRUSHED)              # ~90% of the legal mass
    llm.set_bytes(b" to", CRUSHED + np.log(1 / 9))  # ~10%
    z_expect = np.logaddexp(CRUSHED, CRUSHED + np.log(1 / 9))
    counts = Counter()
    for seed in range(400):
        tok, w, _ = draw(llm, twist, cond, seed=seed)
        assert w == pytest.approx(z_expect)
        counts[bytes(tok)] += 1
    assert counts[b" love"] / 400 == pytest.approx(0.9, abs=0.06)
    assert counts[b" to"] / 400 == pytest.approx(0.1, abs=0.06)


def test_boundary_ambiguity_counts_both_readings():
    # after ' a' the trie is chunk-closed AND mid-chunk {b'ye'}: with the
    # CFG allowing both a chunk start and the continuation, the legal set
    # is {new-chunk openers} + {b'ye'}
    llm, cfg, twist, cond = make_env()
    a = llm.vocab[0]
    assert bytes(a) == b" a"
    cfg.allowed = {ord(" "), ord("y")}
    llm.set_bytes(b"ye", CRUSHED)
    llm.set_bytes(b" to", CRUSHED)
    tok, w, _ = draw(llm, twist, cond, context=(a,))
    assert bytes(tok) in (b"ye", b" to")
    assert w == pytest.approx(np.logaddexp(CRUSHED, CRUSHED))


def test_eos_included_when_chunk_closed_and_cfg_completes():
    llm, cfg, twist, cond = make_env()
    a = llm.vocab[0]
    cfg.allowed = set()
    cfg.complete_ok = True                    # byte-CFG can end here
    cond.complete_ok = True
    llm.set_eos(CRUSHED)
    tok, w, _ = draw(llm, twist, cond, context=(a,))
    assert tok is llm.eos
    assert w == pytest.approx(CRUSHED)


def test_unsatisfiable_state_dies_instantly_with_neg_inf():
    llm, cfg, twist, cond = make_env()
    cfg.allowed = set()                       # no byte survives the CFG
    cfg.complete_ok = False
    tok, w, _ = draw(llm, twist, cond)
    assert tok is llm.eos and w == NEG_INF


def test_exact_condition_filter_removes_one_byte_false_positives():
    # the twist's one-byte filter admits both tokens; the full condition
    # rejects one — the weight must be the mass of the SURVIVORS only,
    # else the step is biased
    llm, cfg, twist, cond = make_env()
    cfg.allowed = {ord(" ")}
    llm.set_bytes(b" love", CRUSHED)
    llm.set_bytes(b" to", CRUSHED)
    cond.reject = {b" to"}
    for seed in range(50):
        tok, w, _ = draw(llm, twist, cond, seed=seed)
        assert bytes(tok) == b" love"
        assert w == pytest.approx(CRUSHED)


def test_twist_prefix_unchanged_by_refactor():
    # legal_next is also LookaheadTwist.prefix's engine: z1 must still be
    # the logsumexp over the one-byte-filtered legal set (twist semantics),
    # NOT the post-exact-filter mass (sampler semantics)
    llm, cfg, twist, cond = make_env()
    cfg.allowed = {ord(" ")}
    llm.set_bytes(b" love", CRUSHED)
    llm.set_bytes(b" to", CRUSHED)
    z1 = asyncio.run(twist.prefix(()))
    assert z1 == pytest.approx(np.logaddexp(CRUSHED, CRUSHED))


# --- frozen-word bypass (forced_chunk / _grammar_forced_bytes) -------------- #

def test_grammar_forced_bytes_walks_the_frozen_span():
    # a real byte-CFG: two frozen words then a branching slot. From empty
    # context the walk forces ' soon to ' and stops where ' a'/' the' diverge
    # (the shared leading space is forced; the first letter is the choice).
    cfg = BoolCFG.from_lark('start: " soon" " to" SLOT\nSLOT: " a" | " the"')
    assert asyncio.run(_grammar_forced_bytes(cfg, list(b""))) == b" soon to "
    # resuming mid-span forces only the remainder
    assert asyncio.run(_grammar_forced_bytes(cfg, list(b" soon"))) == b" to "
    # sitting AT the open slot forces nothing (the next byte is already a choice)
    assert asyncio.run(_grammar_forced_bytes(cfg, list(b" soon to "))) == b""


def test_grammar_forced_bytes_stops_when_ending_is_allowed():
    # after the one forced word the sentence may end: ' word' is uniquely the
    # only continuation byte-wise, but completion is an alternative, so the
    # boundary space is NOT forced.
    cfg = BoolCFG.from_lark('start: " word" TAIL\nTAIL: | " more"')
    assert asyncio.run(_grammar_forced_bytes(cfg, list(b" word"))) == b""


class WalkCFG:
    """Byte-CFG stub that forces a fixed byte string then branches — with the
    logw_next / vocab surface the frozen-word bypass reads (the one-byte StubCFG
    above deliberately lacks it, so forced_chunk stays inert in those tests)."""

    def __init__(self, forced, branch=(ord("a"), ord("t"))):
        self.forced = forced
        self.branch = branch
        self.vocab = list(range(256))

    async def logw_next(self, byte_list):
        arr = np.full(256, NEG_INF)
        n = len(byte_list)
        if n < len(self.forced):
            arr[self.forced[n]] = 0.0
        else:
            for b in self.branch:
                arr[b] = 0.0
        return arr

    async def prefix(self, byte_list):
        return 0.0

    async def complete(self, byte_list):
        return NEG_INF


def make_forced_env(soon_logp, so_logp):
    """A frozen ' soon' word (canonical single token) whose byte-prefix ' so'
    carries `so_logp` >> `soon_logp` of LM mass — the exact bait trap."""
    tokens = [Token(100, b" soon"), Token(101, b" so"), Token(102, b"on")]
    spelling = {" soon": [100], " Soon": [], "soon": [100]}
    tok = StubTokenizer(_DefaultDict(spelling))
    eos = EndOfSequence("STUB_EOS")
    llm = StubLLM(tokens, tok, eos)
    cfg = WalkCFG(b" soon ")
    trie = CanonicalChunkTrie(llm, ["soon"], chunks=(), byte_cfg=cfg)
    twist = LookaheadTwist(llm, trie)
    cond = StubCondition()
    llm.set_bytes(b" soon", soon_logp)
    llm.set_bytes(b" so", so_logp)
    return llm, twist, cond


class _DefaultDict(dict):
    def __missing__(self, key):
        return []


def test_forced_chunk_forces_canonical_word_over_higher_mass_bait():
    # ' so' outweighs ' soon' 100:1, but the grammar forces the word ' soon';
    # the bypass must emit its canonical spelling, not the bait prefix.
    llm, twist, cond = make_forced_env(soon_logp=-11.0, so_logp=-5.0)
    tok, w, _ = asyncio.run(
        forced_step_sample(llm, cond, twist, llm.eos, np.random.default_rng(0), ()))
    assert bytes(tok) == b" soon"
    assert w == pytest.approx(-11.0)          # weight is the word's own log-prob


def test_forced_chunk_inert_without_logw_next():
    # the one-byte StubCFG has no logw_next: forced_chunk must no-op so the
    # z1-triggered path (and every existing test) is unaffected.
    llm, cfg, twist, cond = make_env()
    assert asyncio.run(twist.forced_chunk(llm, ())) is None


def test_forced_chunk_refuses_shared_prefix_of_open_slot():
    # DO_FIN regression (x301_258 "the papers don't sell."): {do, did} share
    # the prefix ' d', so the grammar-forced span stops mid-word at the o/i
    # choice. Forcing the partial ' d' strands the trie mid-chunk and the
    # whole pool dies — the bypass must decline and leave the step to AWRS.
    tokens = [Token(100, b" do"), Token(101, b" did"), Token(102, b" d")]
    spelling = {" d": [102], " do": [100], " Do": [], "do": [100],
                " did": [101], " Did": [], "did": [101]}
    tok = StubTokenizer(_DefaultDict(spelling))
    eos = EndOfSequence("STUB_EOS")
    llm = StubLLM(tokens, tok, eos)
    cfg = WalkCFG(b" d", branch=(ord("o"), ord("i")))
    trie = CanonicalChunkTrie(llm, ["do", "did"], chunks=(), byte_cfg=cfg)
    twist = LookaheadTwist(llm, trie)
    assert asyncio.run(twist.forced_chunk(llm, ())) is None
    # and the step as a whole delegates to AWRS (healthy z1, no forcing)
    llm.set_bytes(b" do", -0.7)
    llm.set_bytes(b" did", -1.5)
    llm.set_bytes(b" d", -6.0)
    assert draw(llm, twist, StubCondition()) is None


def test_forced_chunk_forces_final_word_when_grammar_can_end():
    # The complement edge: the forced span ends exactly at the word because
    # the grammar may END there — the word IS whole, forcing must survive.
    class EndCFG(WalkCFG):
        async def complete(self, byte_list):
            return 0.0 if bytes(byte_list) == b" soon" else NEG_INF

    tokens = [Token(100, b" soon"), Token(101, b" so")]
    spelling = {" soon": [100], "soon": [100], " Soon": []}
    tok = StubTokenizer(_DefaultDict(spelling))
    eos = EndOfSequence("STUB_EOS")
    llm = StubLLM(tokens, tok, eos)
    cfg = EndCFG(b" soon", branch=())
    trie = CanonicalChunkTrie(llm, ["soon"], chunks=(), byte_cfg=cfg)
    twist = LookaheadTwist(llm, trie)
    llm.set_bytes(b" soon", -2.0)
    llm.set_bytes(b" so", -0.5)
    out = asyncio.run(twist.forced_chunk(llm, ()))
    assert out is not None
    tok_out, w = out
    assert bytes(tok_out) == b" soon"
    assert w == pytest.approx(-2.0)
