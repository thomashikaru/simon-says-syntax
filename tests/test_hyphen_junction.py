"""Regression tests for the hyphen-junction empty (2026-07-15).

A skeleton with a mid-word hyphen (`N "-" "conscious"`, from the HYPH-split
parse of "self-conscious") demands `-` as the only legal byte after a
completed fill. CanonicalChunkTrie._joint_viable's chunk-closed probe used a
hard-coded byte set without `-`, so the token completing ANY fill was
rejected and every particle died at the junction — deterministically, except
via fills that are strict prefixes of longer trie words ("postgrad" /
"postgraduate" garden path). The probe bytes are now derived from the trie's
own root (first byte of every chunk's canonical first token).

These walk the REAL CanonicalChunkTrie against a REAL BoolCFG built from a
junction-shaped mini skeleton (no model, no network) — and they walk it
STEPWISE: the pre-fix bug is invisible to final-state-only checks (the full
canonical spelling ends chunk-closed at a viable ".", so complete() passes
while every intermediate commit is dead).

    .venv/bin/python -m pytest tests/test_hyphen_junction.py -q
"""

import asyncio
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from canonicality import CanonicalChunkTrie  # noqa: E402

from genlm.backend.tokenization import Token  # noqa: E402
from genlm.control import BoolCFG  # noqa: E402
from genlm.control.constant import EndOfSequence  # noqa: E402
from genlm.control.typing import Atomic  # noqa: E402

NEG_INF = float("-inf")

# Toy vocabulary. " kindness" spells as [' kind', 'ness'] so ' kind' is
# terminal AND extendable (the garden-path topology); ' self' is
# terminal-only (the reading that died pre-fix); '-conscious' spells over
# two tokens so the walk crosses the junction mid-chunk.
PIECES = {b" self": 1, b"-cons": 2, b"cious": 3, b".": 4,
          b" kind": 5, b"ness": 6, b" Self": 7, b" Kind": 8,
          b" Kindness": 9, b",": 10, b"!": 11, b"?": 12, b";": 13, b":": 14}

SPELLING = {",": [10], ".": [4], "!": [11], "?": [12], ";": [13], ":": [14],
            " self": [1], " Self": [7],
            " kind": [5], " Kind": [8],
            " kindness": [5, 6], " Kindness": [9],
            "-conscious": [2, 3]}

WORDS = ["self", "kind", "kindness"]

# The junction shape skeleton_from_tree emits for (NN self)(HYPH -)(JJ
# conscious): an open slot, then the frozen attached tail.
GRAMMAR = 'start: n "-" "conscious" "."\nn: " self" | " kind" | " kindness"\n'

TOK = {bs: Token(tid, bs) for bs, tid in PIECES.items()}


class StubTokenizer:
    def __init__(self, spelling):
        self._spelling = spelling

    def __call__(self, chunk_list, add_special_tokens=False):
        return {"input_ids": [self._spelling[c] for c in chunk_list]}


def make_trie():
    tokens = list(TOK.values())
    llm = SimpleNamespace(
        vocab=tokens,
        token_type=Atomic(bytes),
        eos=EndOfSequence("STUB_EOS"),
        model=SimpleNamespace(tokenizer=StubTokenizer(SPELLING)),
        token_maps=SimpleNamespace(decode=tokens),
    )
    cfg = BoolCFG.from_lark(GRAMMAR)
    return CanonicalChunkTrie(llm, WORDS, chunks=("-conscious",),
                              byte_cfg=cfg)


def prefix(trie, byte_strings):
    return asyncio.run(trie.prefix([TOK[bs] for bs in byte_strings]))


def test_fill_commit_before_hyphen_tail_is_viable():
    """The regression: the token that completes a fill whose only legal
    continuation byte is '-' must be accepted (pre-fix: -inf for ' self',
    the terminal-only reading; ' kind' survived only via its ' kindness'
    garden path)."""
    trie = make_trie()
    assert prefix(trie, [b" self"]) == 0.0
    assert prefix(trie, [b" kind"]) == 0.0


def test_stepwise_canonical_walk_stays_alive():
    """Every intermediate prefix of the reference's own canonical spelling
    must be viable — walked token by token, the way AWRS commits them."""
    trie = make_trie()
    walk = [b" self", b"-cons", b"cious", b"."]
    for i in range(1, len(walk) + 1):
        assert prefix(trie, walk[:i]) == 0.0, walk[:i]
    assert asyncio.run(
        trie.complete([TOK[bs] for bs in walk])) == 0.0


def test_chunk_start_bytes_derived_from_root():
    trie = make_trie()
    assert set(trie._chunk_start_bytes) >= {ord(" "), ord("-"), ord(".")}


def test_cfg_still_filters_closed_chunks():
    """The wider probe set must not blanket-approve: a closed chunk the CFG
    rejects at every derived byte stays dead."""
    trie = make_trie()
    assert prefix(trie, [b"."]) == NEG_INF
