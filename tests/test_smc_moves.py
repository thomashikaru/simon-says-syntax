"""Loop tests for smc_moves (docs/PLAN-resample-move.md M2, parts 1-2).

    .venv/bin/python -m pytest tests/test_smc_moves.py -q

1. With no moves, smc_moves reproduces llamppl's smc_standard exactly
   (contexts and weights) on fixed seeds.
2. End to end on the enumerable toy (tests/toy_moves.py): pooled weighted
   posteriors over complete sentences from many small SMC runs match the
   exact target within TV < 0.03 (a convention) — with barriers + moves,
   with barriers pausing but zero moves (isolates the barrier logic), and
   with the plain loop. A deliberately wrong kernel that keeps the old
   state's twist after a barrier move must FAIL the same bound.

The end-to-end tests use a milder toy (LM logit scale 1.0, twist range
1.0): on the peaky M1 toy the pooled estimator itself is too noisy to test
anything (run-level ESS ~400/4000; plain SMC alone scatters TV 0.01-0.11
across 1000-run batches). Here plain SMC and moves both give TV 0.009-0.015
per 2000-run batch, and the wrong-twist kernel gives 0.072. They take ~25 s
together, so they run only with RUN_SLOW=1:

    RUN_SLOW=1 .venv/bin/python -m pytest tests/test_smc_moves.py -q
"""

import os

import asyncio
import sys
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))

import toy_moves as tm  # noqa: E402
from genlm.control.constant import EOS, EndOfSequence  # noqa: E402
from genlm.control.sampler.sequence import SequenceModel  # noqa: E402
from genlm.control.sampler.token import TokenSampler  # noqa: E402
from genlm.control.typing import Atomic  # noqa: E402
from llamppl import smc_standard  # noqa: E402

from resample_move import BlockMH, LogwScorer  # noqa: E402
from smc_moves import Moves, smc_moves, unpack_particles  # noqa: E402


class ExactSampler(TokenSampler):
    """Samples the next token from p_LM restricted to the condition's legal
    set (EOS legal iff condition.complete), with weight log Z — exactly
    properly weighted for LM x condition."""

    def __init__(self, world, seed):
        async def prefix(ctx):
            return 0.0
        super().__init__(SimpleNamespace(token_type=Atomic(bytes),
                                         prefix=prefix))
        self.w = world
        self.rng = np.random.default_rng(seed)

    async def sample(self, context, draw=None):
        lws = await self.w.llm.logw_next(context)
        cand, ws = [], []
        for t in self.w.llm.vocab:
            if await self.w.cond.prefix(list(context) + [t]) == 0:
                cand.append(t)
                ws.append(lws.weights[lws.encode[t]])
        if await self.w.cond.complete(list(context)) == 0:
            cand.append(EOS)
            ws.append(lws.weights[lws.encode[EOS]])
        if not cand:
            return EOS, float("-inf"), np.nan
        ws = np.array(ws)
        z = float(np.log(np.exp(ws - ws.max()).sum()) + ws.max())
        p = np.exp(ws - z)
        i = int(self.rng.choice(len(cand), p=p / p.sum()))
        return cand[i], z, np.nan


def model_for(world, seed):
    return SequenceModel(unit_sampler=ExactSampler(world, seed),
                         critic=world.critic, max_tokens=20,
                         twist_with_critic=True)


def test_no_moves_reproduces_smc_standard():
    w = tm.make_world()
    for seed in range(5):
        np.random.seed(seed)
        ref = asyncio.run(smc_standard(model_for(w, seed), 8,
                                       ess_threshold=0.9))
        np.random.seed(seed)
        got = asyncio.run(smc_moves(model_for(w, seed), 8, ess_threshold=0.9))
        rc, rw = unpack_particles(ref)
        gc, gw = unpack_particles(got)
        assert [tuple(c) for c in rc] == [tuple(c) for c in gc]
        assert rw == gw


async def pooled(world, runs, moves_factory, n_particles=8, ess=0.5):
    mass = defaultdict(float)
    logws = []
    stats = []
    for r in range(runs):
        np.random.seed(r)
        moves = moves_factory(r)
        ps = await smc_moves(model_for(world, r), n_particles,
                             ess_threshold=ess, moves=moves)
        ctxs, lw = unpack_particles(ps)
        for c, x in zip(ctxs, lw):
            # isinstance, not `is`: resampling deep-copies the EOS sentinel
            if c and isinstance(c[-1], EndOfSequence) and x > float("-inf"):
                logws.append((tm.text_of(c), x))
        if moves is not None:
            stats.append(moves.kernel.stats)
    m = max(x for _, x in logws)
    for t, x in logws:
        mass[t] += np.exp(x - m)
    z = sum(mass.values())
    return {t: v / z for t, v in mass.items()}, stats


def _kernel(world, r):
    return BlockMH(world.llm, world.tries, LogwScorer(world.llm), world.cond,
                   critic=world.critic, twist_with_critic=True,
                   selection="surprisal", rng=np.random.default_rng(1000 + r))


RUNS = 2000
slow = pytest.mark.skipif(not os.environ.get("RUN_SLOW"),
                          reason="end-to-end SMC tests: set RUN_SLOW=1")


class _KeepsOldTwist(BlockMH):
    """WRONG on purpose: after a barrier move, keep the old state's twist."""

    def _apply(self, job):
        tw = job["p"].twist_amount
        super()._apply(job)
        job["p"].twist_amount = tw


def mild_world():
    return tm.make_world(scale=1.0, twist_scale=1.0)


@slow
def test_end_to_end_negative_control_wrong_twist_fails():
    w = mild_world()
    pi = asyncio.run(tm.exact_pi(w))

    def factory(r):
        return Moves(_KeepsOldTwist(
            w.llm, w.tries, LogwScorer(w.llm), w.cond, critic=w.critic,
            twist_with_critic=True, rng=np.random.default_rng(1000 + r)),
            sweeps=1)
    post, _ = asyncio.run(pooled(w, RUNS, factory))
    assert tm.tv(post, pi) >= 0.03, tm.tv(post, pi)


@slow
@pytest.mark.parametrize("mode", ["moves", "barriers_no_moves", "plain"])
def test_end_to_end_pooled_posterior(mode):
    w = mild_world()
    pi = asyncio.run(tm.exact_pi(w))
    if mode == "plain":
        factory = lambda r: None  # noqa: E731
    else:
        sweeps = 1 if mode == "moves" else 0
        factory = lambda r: Moves(_kernel(w, r), sweeps=sweeps)  # noqa: E731
    post, stats = asyncio.run(pooled(w, RUNS, factory))
    assert tm.tv(post, pi) < 0.03, (tm.tv(post, pi), post, pi)
    if mode == "moves":
        kinds = defaultdict(int)
        for s in stats:
            for (kind, _l, _o), v in s.counts.items():
                kinds[kind] += v
        assert kinds["barrier"] > 0 and kinds["complete"] > 0
        assert sum(s.untracked for s in stats) == 0
