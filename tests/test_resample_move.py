"""Exactness tests for the block-MH kernel (docs/PLAN-resample-move.md M1).

    .venv/bin/python -m pytest tests/test_resample_move.py -q

Invariance is tested directly on the enumerable toy world in
tests/toy_moves.py: 20k states drawn i.i.d. from the exactly enumerated
target, each advanced K_STEPS kernel iterations, must still match the
target within TV < 0.02 (a convention). This replaces the plan's single
20k-step chain from a fixed start, whose error on this peaky toy is
dominated by slow mixing (seed-to-seed TV 0.0025-0.018 at 200k steps)
rather than by kernel bias. The negative control drops the Hastings
selection term and must FAIL that bound, proving the test has power.
"""

import asyncio
import sys
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT.parent))

import toy_moves as tm  # noqa: E402
from genlm.control.constant import EOS  # noqa: E402

N_ITERS = 20_000   # independent draws from the exact target
K_STEPS = 3        # kernel iterations applied to each draw


def particle(world, ids, eos, weight=-1.234, twist=0.0):
    ctx = [world.id2tok[i] for i in ids] + ([EOS] if eos else [])
    return SimpleNamespace(token_ctx=ctx, weight=weight, twist_amount=twist,
                           max_tokens=50, len0=len(ctx))


async def from_target(world, target, ids_of, eos, n, k, barrier=None,
                      check=None, seed=0):
    """Invariance check: draw n states i.i.d. from the exact target, apply k
    kernel iterations to each (one lockstep batch), return the empirical
    distribution after the moves. If the kernel leaves the target invariant
    this equals the target for every k."""
    rng = np.random.default_rng(seed)
    keys = sorted(target)
    draws = rng.choice(len(keys), size=n, p=[target[x] for x in keys])
    ps = []
    for d in draws:
        p = particle(world, ids_of[keys[d]], eos)
        if barrier is not None:
            p.twist_amount = await world.critic.prefix(p.token_ctx)
        ps.append(p)
    await world.kernel.run(ps, [k] * n,
                           barrier=None if barrier is None else [barrier] * n)
    visits = Counter(tm.text_of(p.token_ctx) for p in ps)
    if check is not None:
        for p in ps:
            await check(p)
    return {x: v / n for x, v in visits.items()}


async def chain(world, start_ids, eos, n, barrier=None, check=None):
    p = particle(world, start_ids, eos)
    visits = Counter()
    for _ in range(n):
        await world.kernel.run([p], [1],
                               barrier=None if barrier is None else [barrier])
        visits[tm.text_of(p.token_ctx)] += 1
        if check is not None:
            await check(p)
    return p, {k: v / n for k, v in visits.items()}


def start_sentence():
    return next(ids for text, ids in tm.sentences()
                if text == " a dog sat down.")


# --------------------------------------------------------------------------- #
# static structure                                                            #
# --------------------------------------------------------------------------- #

def test_units_barriers_and_segmentation():
    w = tm.make_world()
    assert [u.open for u in w.tries.units] == [True, True, False, True, False]
    assert w.tries.barriers == [2]
    # " a doggo sat" ends exactly at the barrier; " a dog" does not
    assert w.tries.barrier_status((2, 4, 5, 6)) == 0
    assert w.tries.barrier_status((2, 4)) is None
    bounds, (j, node, start) = w.tries.segment((1, 4, 5, 6, 7, 9))
    assert bounds == [(0, 1), (1, 3), (3, 4), (4, 5)] and (j, start) == (4, 5)


def test_blocks_are_state_independent():
    w = tm.make_world()
    a = w.kernel.state_of(particle(w, (1, 3, 6, 7, 9), True).token_ctx)
    b = w.kernel.state_of(particle(w, (2, 4, 5, 6, 8, 9), True).token_ctx)
    assert w.kernel.blocks(a) == w.kernel.blocks(b)
    # a barrier state never offers a block containing the barrier unit
    c = w.kernel.state_of(particle(w, (2, 4, 5, 6), False).token_ctx, 0)
    assert all(cc <= 2 for _, cc in w.kernel.blocks(c))


# --------------------------------------------------------------------------- #
# M1 1-3, 5: invariance at completion                                         #
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("selection", ["uniform", "surprisal"])
def test_kernel_invariance_at_completion(selection):
    w = tm.make_world(selection=selection, rng=np.random.default_rng(1))
    pi = asyncio.run(tm.exact_pi(w))

    async def check(p):  # every visited state satisfies every indicator
        toks = p.token_ctx[:-1]
        assert await w.cond.prefix(toks) == 0
        assert await w.cond.complete(toks) == 0
        assert await w.critic.complete(toks) > float("-inf")
        assert p.weight == -1.234

    ids_of = dict((t, i) for t, i in tm.sentences())
    emp = asyncio.run(from_target(w, pi, ids_of, True, N_ITERS, K_STEPS,
                                  check=check))
    assert tm.tv(emp, pi) < 0.02, (tm.tv(emp, pi), emp, pi)
    s = w.kernel.stats.summary()
    assert 0 < s["acceptance"] < 1


def test_negative_control_without_hastings_term_fails():
    w = tm.make_world(selection="surprisal", hastings=False,
                      rng=np.random.default_rng(1))
    pi = asyncio.run(tm.exact_pi(w))
    ids_of = dict((t, i) for t, i in tm.sentences())
    emp = asyncio.run(from_target(w, pi, ids_of, True, N_ITERS, K_STEPS))
    assert tm.tv(emp, pi) >= 0.02, tm.tv(emp, pi)


# --------------------------------------------------------------------------- #
# M1 4: invariance at a barrier (twisted target, twist bookkeeping)           #
# --------------------------------------------------------------------------- #

def test_kernel_invariance_at_barrier():
    w = tm.make_world(selection="surprisal", rng=np.random.default_rng(2))
    gamma = asyncio.run(tm.exact_gamma(w))

    async def check(p):
        assert await w.cond.prefix(p.token_ctx) == 0
        # stored twist == the current state's critic prefix
        assert p.twist_amount == await w.critic.prefix(p.token_ctx)
        assert p.weight == -1.234
        assert p.max_tokens + len(p.token_ctx) == 50 + p.len0

    ids_of = dict(tm.barrier_prefixes())
    emp = asyncio.run(from_target(w, gamma, ids_of, False, N_ITERS, K_STEPS,
                                  barrier=0, check=check))
    assert tm.tv(emp, gamma) < 0.02, (tm.tv(emp, gamma), emp, gamma)


def test_benepar_style_indicator_runs_only_after_uniform_draw():
    w = tm.make_world(selection="uniform", rng=np.random.default_rng(3))
    asyncio.run(chain(w, start_sentence(), True, 2000))
    s = w.kernel.stats.summary()
    alpha_rejects = sum(v.get("alpha", 0) for v in s["by_kind_len"].values())
    # complete() is evaluated once per proposal that survived the draw,
    # never for alpha-rejected ones
    survived = sum(v.get("accepted", 0) + v.get("complete_rejected", 0)
                   + v.get("prefix_illegal", 0)
                   for v in s["by_kind_len"].values())
    assert w.cond.complete_calls == survived
    assert alpha_rejects > 0
