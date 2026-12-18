"""Unit tests for canonicality.LookaheadTwist (the one-step legal-mass prefix
twist) and the mimic._run_seeds guard that gates it.

    .venv/bin/python -m pytest tests/test_twist.py -q

These run the REAL LookaheadTwist / CanonicalChunkTrie code paths against tiny
in-file stubs (no model download, no network): a hand-spelled tokenizer, a
stub PromptedLLM whose next-token log-masses are set per test, and a stub
byte-CFG whose one-byte prefix/complete answers are set per scenario. The toy
lexicon is engineered so that after the token ' a' the chunk trie carries BOTH
a chunk-closed root re-entry (" a" is terminal) and a mid-chunk reading
{b'ye'} (" aye" continues), which is exactly the bait topology the twist
exists to price.
"""

import asyncio
import math
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mimic  # noqa: E402
from expkit.specs import resolve_config  # noqa: E402
from canonicality import CanonicalChunkTrie, LookaheadTwist  # noqa: E402

from genlm.backend.tokenization import Token  # noqa: E402
from genlm.control.constant import EndOfSequence  # noqa: E402
from genlm.control.typing import Atomic  # noqa: E402
from genlm.control.util import LazyWeights  # noqa: E402

NEG_INF = float("-inf")


# --------------------------------------------------------------------------- #
# Toy vocabulary                                                              #
# --------------------------------------------------------------------------- #
# byte-string -> token id.  Designed so the chunk trie built from WORDS has:
#   root[b' a']  = terminal (" a") AND child {b'ye'} (" aye" = [' a','ye'])
#   root[b' to'] = terminal (" to") AND child {b'il'} (" toil" = [' to','il'])
#   root[b' love'] = terminal, no children (" love" = [' love'])
PIECES = {
    b" a": 1, b"ye": 2, b" to": 3, b"il": 4, b" love": 5,
    b",": 6, b".": 7, b"!": 8, b"?": 9, b";": 10, b":": 11,
    b" A": 12, b" Aye": 13, b" To": 14, b" Toil": 15, b" Love": 16,
}

# chunk string -> canonical spelling (list of token ids). Must cover every
# chunk the trie constructor emits: punctuation + " word"/" Word"/" word".
SPELLING = {
    ",": [6], ".": [7], "!": [8], "?": [9], ";": [10], ":": [11],
    " a": [1], " A": [12], " aye": [1, 2], " Aye": [13],
    " to": [3], " To": [14], " toil": [3, 4], " Toil": [15],
    " love": [5], " Love": [16],
}

WORDS = ["aye", "a", "toil", "to", "love"]


class StubTokenizer:
    """Callable spelling table: tok(chunks, add_special_tokens=False)."""

    def __init__(self, spelling):
        self._spelling = spelling

    def __call__(self, chunk_list, add_special_tokens=False):
        return {"input_ids": [self._spelling[c] for c in chunk_list]}


class StubCFG:
    """Byte-level BoolCFG stub. Its one-byte answers are set per scenario:

      * `allowed`      – set of legal *next* bytes (ints); prefix(x) == 0 iff
                         x's last byte is allowed (empty x is always a prefix).
      * `complete_ok`  – whether complete(x) == 0.
    """

    def __init__(self):
        self.allowed = set()
        self.complete_ok = False

    async def prefix(self, byte_list):
        if not byte_list:
            return 0.0
        return 0.0 if byte_list[-1] in self.allowed else NEG_INF

    async def complete(self, byte_list):
        return 0.0 if self.complete_ok else NEG_INF


class StubLLM:
    """Minimal PromptedLLM-shaped stub. `vocab` is a list of Token objects
    (bytes subclass; distinct ids can share a byte string, which is what the
    Potential base's duplicate check and _build_pos's summing both require).
    Next-token log-masses live in a mutable array set via set_bytes/set_eos."""

    def __init__(self, tokens, tok, eos):
        self.vocab = list(tokens)
        self.token_type = Atomic(bytes)          # accepts Token (a bytes subclass)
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

        self.logw_next_calls = 0

    def set_bytes(self, byte_string, logp):
        """Set the log-mass of every vocab token spelling `byte_string`."""
        for i in self._idx_by_bytes[byte_string]:
            self._logp[i] = logp

    def set_eos(self, logp):
        self._logp[self.eos_index] = logp

    async def logw_next(self, context):
        self.logw_next_calls += 1
        return LazyWeights(self._logp.copy(), self._encode, self._vocab_eos,
                           log=True)


def make_env(extra_tokens=()):
    """Build (llm, cfg, trie, twist) over the toy lexicon.

    `extra_tokens` is a list of (token_id, byte_string) added to the vocab
    (used to give two ids the same byte string for the summing test).
    """
    tokens = [Token(tid, bs) for bs, tid in PIECES.items()]
    tokens += [Token(tid, bs) for (tid, bs) in extra_tokens]
    tok = StubTokenizer(SPELLING)
    eos = EndOfSequence("STUB_EOS")
    llm = StubLLM(tokens, tok, eos)
    cfg = StubCFG()
    trie = CanonicalChunkTrie(llm, WORDS, chunks=(), byte_cfg=cfg)
    twist = LookaheadTwist(llm, trie)
    return llm, cfg, trie, twist


# --------------------------------------------------------------------------- #
# Tests                                                                        #
# --------------------------------------------------------------------------- #

def test_net_contribution_zero():
    """The llamppl twist ledger over a completed particle telescopes to
    complete(): genlm untwists each step's prefix twist before the next, and
    with complete()==0 the net critic contribution is exactly 0 (regardless
    of the prefix values along the way)."""
    llm, cfg, trie, twist = make_env()
    cfg.allowed = set(range(256))
    cfg.complete_ok = True
    llm.set_bytes(b" love", -0.7)
    llm.set_eos(-1.2)

    async def go():
        ledger = 0.0
        prev = 0.0
        for ctx in ([], [b" love"]):              # successive prefixes
            ledger -= prev
            prev = await twist.prefix(ctx)
            ledger += prev
        full = [b" love"]
        ledger -= prev
        comp = await twist.complete(full)
        ledger += comp
        return ledger, comp

    ledger, comp = asyncio.run(go())
    assert ledger == 0.0
    assert comp == 0.0


def test_z1_bait_forced_set():
    """Context [b' a'] carries both a root re-entry and the mid-chunk {b'ye'}
    reading. With only ord('y') CFG-legal (chunk-start bytes NOT allowed,
    complete False) Z1 must be exactly the b'ye' mass -- none of the root
    opener mass leaks in."""
    llm, cfg, trie, twist = make_env()
    cfg.allowed = {ord("y")}
    cfg.complete_ok = False
    llm.set_bytes(b"ye", -1.5)
    # sanity: root openers carry real mass that must be excluded
    llm.set_bytes(b" love", -0.1)
    llm.set_bytes(b" to", -0.1)

    z = asyncio.run(twist.prefix([b" a"]))
    assert z == -1.5


def test_z1_narrow_forced_token():
    """Context [b' to'] with only ord('i') viable -> Z1 == logp(b'il')."""
    llm, cfg, trie, twist = make_env()
    cfg.allowed = {ord("i")}
    cfg.complete_ok = False
    llm.set_bytes(b"il", -2.2)

    z = asyncio.run(twist.prefix([b" to"]))
    assert z == -2.2


def test_z1_eos_and_root():
    """After a completed word (" love", state = root only): EOS mass is
    included iff the chunk is closed AND the CFG can complete."""
    # (a) complete=True, no next-bytes -> Z1 == eos mass exactly.
    llm, cfg, trie, twist = make_env()
    cfg.allowed = set()
    cfg.complete_ok = True
    llm.set_eos(-1.1)
    z = asyncio.run(twist.prefix([b" love"]))
    assert z == -1.1

    # (b) also allow ord(',') -> Z1 == logaddexp(eos, b',').  Fresh env so the
    # twist's per-context cache does not return (a)'s value.
    llm2, cfg2, trie2, twist2 = make_env()
    cfg2.allowed = {ord(",")}
    cfg2.complete_ok = True
    llm2.set_eos(-1.1)
    llm2.set_bytes(b",", -0.9)
    z2 = asyncio.run(twist2.prefix([b" love"]))
    assert z2 == pytest.approx(float(np.logaddexp(-1.1, -0.9)))


def test_floor_not_inf():
    """prefix() never returns -inf: it is floored at LOG_FLOOR == -60.0."""
    # (a) the only legal continuation has -inf mass.
    llm, cfg, trie, twist = make_env()
    cfg.allowed = {ord("y")}
    cfg.complete_ok = False
    llm.set_bytes(b"ye", NEG_INF)
    z = asyncio.run(twist.prefix([b" a"]))
    assert z == -60.0
    assert z == LookaheadTwist.LOG_FLOOR

    # (b) a trie-dead context (token bytes not reachable in the trie).
    llm2, cfg2, trie2, twist2 = make_env()
    cfg2.allowed = set(range(256))
    cfg2.complete_ok = True
    z2 = asyncio.run(twist2.prefix([b"zz"]))
    assert z2 == -60.0


def test_duplicate_byte_strings_summed():
    """Two vocab ids sharing byte string b'ye', each with mass log(0.25),
    contribute a summed log(0.5) to Z1 (bait scenario of the forced-set test)."""
    llm, cfg, trie, twist = make_env(extra_tokens=[(18, b"ye")])
    cfg.allowed = {ord("y")}
    cfg.complete_ok = False
    llm.set_bytes(b"ye", math.log(0.25))          # sets BOTH ids
    # confirm the two ids really are distinct vocab positions
    assert len(llm._idx_by_bytes[b"ye"]) == 2

    z = asyncio.run(twist.prefix([b" a"]))
    assert z == pytest.approx(math.log(0.5))


def test_cache():
    """Z1 is cached per context tuple: two prefix() calls on the same context
    trigger exactly one logw_next."""
    llm, cfg, trie, twist = make_env()
    cfg.allowed = {ord("y")}
    cfg.complete_ok = False
    llm.set_bytes(b"ye", -1.3)

    async def go():
        return await twist.prefix([b" a"]), await twist.prefix([b" a"])

    a, b = asyncio.run(go())
    assert a == b == -1.3
    assert llm.logw_next_calls == 1


def test_guard_requires_canonical():
    """lookahead_twist=True demands canonical=True (guarded before any model
    load) and a byte_cfg-bearing trie."""
    with pytest.raises(ValueError):
        asyncio.run(mimic._run_seeds(None, "", resolve_config(
            {"method": "is", "lookahead_twist": True})))

    # A trie built without byte_cfg must be rejected by LookaheadTwist.
    llm, cfg, trie, twist = make_env()
    trie_nocfg = CanonicalChunkTrie(llm, WORDS, chunks=(), byte_cfg=None)
    with pytest.raises(ValueError):
        LookaheadTwist(llm, trie_nocfg)
