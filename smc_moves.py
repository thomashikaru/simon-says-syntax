"""SMC with barrier pauses and block-MH moves (docs/PLAN-resample-move.md §3-4).

`smc_moves` is llamppl's `smc_standard` loop (llamppl 0.2.3), re-implemented
here so a move step can run between resampling and the next step — llamppl
has no hook there, and genlm-control/llamppl stay unmodified. With
`moves=None` it performs exactly the same operations in the same order as
`smc_standard` (same numpy RNG draws), which tests/test_smc_moves.py pins.

With `moves` (a `Moves`):
  - after each step, a particle whose context ends exactly at a barrier's
    frozen run PAUSES: it is neither untwisted nor stepped, and keeps its
    twisted weight, which is proper for the barrier target γ;
  - the per-step ESS resampling runs unchanged over all particles (paused
    and finished ones included, as llamppl does with finished ones);
  - when no particle is left stepping, the barrier event runs the kernel on
    every paused particle, then releases them;
  - after the loop, completion moves run on every completed particle.

The stopping-time argument (plan §3.2): the set of contexts ending at a
barrier is prefix-free and each surviving path crosses it at most once, so
paused particles are properly weighted for γ restricted to that set; a
γ-invariant kernel keeps them so with weights unchanged.
"""

import asyncio
import copy
import math
import time
from dataclasses import dataclass

import numpy as np
from llamppl.inference.resampling import get_resampling_fn
from llamppl.util import logsumexp


@dataclass
class Moves:
    """What smc_moves needs: the kernel, its static structure, the budget."""
    kernel: object                 # resample_move.BlockMH
    sweeps: int = 1                # S: one sweep ~ one proposal per open unit
    barriers: bool = True          # run moves at barriers (else completion only)
    completion: bool = True

    @property
    def tries(self):
        return self.kernel.tries

    def barrier_iters(self, b):
        tr = self.tries
        lo = tr.barriers[b - 1] + 1 if b > 0 else 0
        n_new = tr.open_between(lo, tr.barriers[b] + 1)
        return self.sweeps * math.ceil(n_new / 2)

    def completion_iters(self):
        return self.sweeps * math.ceil(self.tries.n_open / 2)


def _ids(p):
    return tuple(t.token_id for t in p.token_ctx)


async def smc_moves(model, n_particles, ess_threshold=0.5, moves=None,
                    resampling_method="multinomial"):
    resample_fn = get_resampling_fn(resampling_method)

    particles = [copy.deepcopy(model) for _ in range(n_particles)]
    await asyncio.gather(*[p.start() for p in particles])
    for p in particles:
        p._rm_pause = None   # barrier index while paused
        p._rm_last = None    # last barrier this lineage was released from
    use_barriers = moves is not None and moves.barriers and moves.tries.barriers

    def active(p):
        return not p.done_stepping() and p._rm_pause is None

    while any(map(lambda p: not p.done_stepping(), particles)):
        stepping = [p for p in particles if active(p)]
        if moves is not None:
            st = moves.kernel.stats
            st.particle_steps += len(stepping)
            st.idle_steps += sum(p._rm_pause is not None for p in particles)
        for p in particles:
            if p._rm_pause is None:
                p.untwist()
        await asyncio.gather(*[p.step() for p in stepping])

        if use_barriers:
            for p in stepping:
                if p.done_stepping():
                    continue
                b = moves.tries.barrier_status(_ids(p))
                if b is not None and b != p._rm_last:
                    p._rm_pause = b

        W = np.array([p.weight for p in particles])
        if np.all(W == -np.inf):
            continue
        w_sum = logsumexp(W)
        normalized_weights = W - w_sum

        if -logsumexp(normalized_weights * 2) < np.log(ess_threshold) + np.log(
            n_particles
        ):
            probs = np.exp(normalized_weights)
            ancestor_indices = resample_fn(probs).tolist()
            particles = [copy.deepcopy(particles[i]) for i in ancestor_indices]
            avg_weight = w_sum - np.log(n_particles)
            for p in particles:
                p.weight = avg_weight

        if use_barriers and not any(map(active, particles)):
            paused = [p for p in particles
                      if p._rm_pause is not None and not p.done_stepping()]
            if paused:
                t0 = time.perf_counter()
                await moves.kernel.run(
                    paused, [moves.barrier_iters(p._rm_pause) for p in paused],
                    barrier=[p._rm_pause for p in paused])
                moves.kernel.stats.t_moves += time.perf_counter() - t0
            for p in particles:
                if p._rm_pause is not None:
                    p._rm_last, p._rm_pause = p._rm_pause, None

    if moves is not None and moves.completion:
        done = [p for p in particles if p.weight > -np.inf and p.token_ctx
                and not isinstance(p.token_ctx[-1], bytes)]
        t0 = time.perf_counter()
        await moves.kernel.run(done, [moves.completion_iters()] * len(done))
        moves.kernel.stats.t_moves += time.perf_counter() - t0
    return particles


def unpack_particles(particles):
    """genlm's `_unpack_particles` (sequence.py), copied rather than imported
    because it is private: contexts and log weights, NaN weights -> -inf."""
    contexts, logws = map(
        list,
        zip(*[(p.token_ctx, float("-inf") if np.isnan(p.weight) else p.weight)
              for p in particles]),
    )
    return contexts, logws
