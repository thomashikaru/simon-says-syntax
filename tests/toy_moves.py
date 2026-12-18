"""Enumerable toy world for the resample-move tests (no model, no network).

Five units: {" the", " a"} {" cat", " dog", " doggo"} {" sat"} {" down",
" up"} {"."}. " doggo" is two tokens (" dog" + "go"), so the unit-1 trie has
a word-final node with a child — the ambiguous end-of-word case. " sat" is
frozen mid-sentence, so there is one barrier (after unit 2). The stub LM's
next-token log-probs are deterministic pseudo-random functions of the
context (peaky, so surprisal varies a lot between states). A stub
"benepar" rejects one complete sentence; a stub critic has a varying prefix
twist and a non-trivial complete term (one sentence zeroed).
"""

import itertools
import zlib
from types import SimpleNamespace

import numpy as np

from genlm.backend.tokenization import Token
from genlm.control.constant import EOS, EndOfSequence
from genlm.control.util import LazyWeights

from resample_move import BlockMH, LogwScorer, SlotTries

PIECES = {b" the": 1, b" a": 2, b" cat": 3, b" dog": 4, b"go": 5,
          b" sat": 6, b" down": 7, b" up": 8, b".": 9, b" ran": 10, b"x": 11}
SPELLING = {" the": [1], " a": [2], " cat": [3], " dog": [4],
            " doggo": [4, 5], " sat": [6], " down": [7], " up": [8],
            ".": [9]}
LEAF_FILLS = {0: [" the", " a"], 1: [" cat", " dog", " doggo"],
              2: [" sat"], 3: [" down", " up"], 4: ["."]}
REJECTED = {" a doggo sat up."}          # the stub benepar verdict
CRITIC_ZERO = {" the cat sat down."}      # the stub canonical-style zero


class StubTokenizer:
    def __call__(self, chunks, add_special_tokens=False):
        return {"input_ids": [SPELLING[c] for c in chunks]}


def _h(*parts):
    return zlib.crc32(repr(parts).encode())


class StubLLM:
    """logw_next over vocab + EOS: log-softmax of seeded normal logits."""

    def __init__(self, scale=2.5):
        self.vocab = [Token(i, bs) for bs, i in PIECES.items()]
        self.eos = EOS
        self.scale = scale
        self._vocab_eos = self.vocab + [EOS]
        self._encode = {t: i for i, t in enumerate(self._vocab_eos)}
        self.token_maps = SimpleNamespace(decode=list(self.vocab))
        self.model = SimpleNamespace(tokenizer=StubTokenizer())
        self._cache = {}

    async def logw_next(self, context):
        key = tuple(t.token_id for t in context)
        w = self._cache.get(key)
        if w is None:
            rng = np.random.default_rng(_h("lm", key))
            z = rng.normal(size=len(self._vocab_eos)) * self.scale
            w = self._cache[key] = z - np.log(np.exp(z).sum())
        return LazyWeights(w.copy(), self._encode, self._vocab_eos, log=True)


def sentences():
    """All complete sentences as (text, token ids)."""
    out = []
    for fills in itertools.product(*[LEAF_FILLS[k] for k in sorted(LEAF_FILLS)]):
        text = "".join(fills)
        out.append((text, tuple(i for f in fills for i in SPELLING[f])))
    return out


def barrier_prefixes():
    out = []
    for fills in itertools.product(*[LEAF_FILLS[k] for k in (0, 1, 2)]):
        out.append(("".join(fills),
                    tuple(i for f in fills for i in SPELLING[f])))
    return out


class StubCondition:
    """Token-level condition: prefix of a canonical sentence; complete iff a
    whole sentence not rejected by the stub benepar."""

    def __init__(self):
        self.full = {ids: text for text, ids in sentences()}
        self.prefixes = {ids[:i] for ids in self.full
                         for i in range(len(ids) + 1)}
        self.complete_calls = 0

    async def prefix(self, context):
        ids = tuple(t.token_id for t in context)
        return 0.0 if ids in self.prefixes else float("-inf")

    async def complete(self, context):
        self.complete_calls += 1
        ids = tuple(t.token_id for t in context)
        text = self.full.get(ids)
        return 0.0 if text is not None and text not in REJECTED else float("-inf")


class StubCritic:
    def __init__(self, twist_scale=3.0):
        self.full = {ids: text for text, ids in sentences()}
        self.twist_scale = twist_scale

    async def prefix(self, context):
        ids = tuple(t.token_id for t in context)
        return -self.twist_scale * (_h("tw", ids) % 1000) / 1000.0

    async def complete(self, context):
        ids = tuple(t.token_id for t in context)
        if self.full.get(ids) in CRITIC_ZERO:
            return float("-inf")
        return -1.0 * (_h("cc", ids) % 1000) / 1000.0

    async def score(self, context):
        if context and isinstance(context[-1], EndOfSequence):
            return await self.complete(context[:-1])
        return await self.prefix(context)


def make_world(scale=2.5, twist_scale=3.0, **kernel_kw):
    llm = StubLLM(scale)
    tries = SlotTries.build(LEAF_FILLS, StubTokenizer())
    cond = StubCondition()
    critic = StubCritic(twist_scale)
    kernel = BlockMH(llm, tries, LogwScorer(llm), cond, critic=critic,
                     **kernel_kw)
    return SimpleNamespace(llm=llm, tries=tries, cond=cond, critic=critic,
                           kernel=kernel,
                           id2tok={t.token_id: t for t in llm.vocab})


async def log_lm(llm, ids, eos):
    toks = [t for t in llm.vocab]
    id2 = {t.token_id: t for t in toks}
    ctx, total = [], 0.0
    for i in ids:
        lws = await llm.logw_next(ctx)
        total += float(lws.weights[lws.encode[id2[i]]])
        ctx.append(id2[i])
    if eos:
        lws = await llm.logw_next(ctx)
        total += float(lws.weights[lws.encode[EOS]])
    return total


async def exact_pi(world):
    """Normalized π over complete sentences (text -> prob)."""
    logs = {}
    for text, ids in sentences():
        toks = [world.id2tok[i] for i in ids]
        if await world.cond.complete(toks) != 0:
            continue
        c = await world.critic.complete(toks)
        if c == float("-inf"):
            continue
        logs[text] = await log_lm(world.llm, ids, True) + c
    return _normalize(logs)


async def exact_gamma(world):
    """Normalized γ over barrier prefixes (text -> prob), twist included."""
    logs = {}
    for text, ids in barrier_prefixes():
        toks = [world.id2tok[i] for i in ids]
        logs[text] = (await log_lm(world.llm, ids, False)
                      + await world.critic.prefix(toks))
    return _normalize(logs)


def _normalize(logs):
    m = max(logs.values())
    z = sum(np.exp(v - m) for v in logs.values())
    return {k: float(np.exp(v - m) / z) for k, v in logs.items()}


def tv(p, q):
    keys = set(p) | set(q)
    return 0.5 * sum(abs(p.get(k, 0.0) - q.get(k, 0.0)) for k in keys)


def text_of(ctx):
    return b"".join(t for t in ctx if isinstance(t, bytes)).decode()
