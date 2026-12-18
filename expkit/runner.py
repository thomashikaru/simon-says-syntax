"""Shard executor: model/lexicon lifecycle + resume-safe result writes.

A shard (specs.make_shards) never mixes (model, lexicon), so the common case
is one model load and one lexicon load per SLURM task. `--serial` local runs
may cross configs; the runner then swaps the model/lexicon when the group key
changes (one LLM held at a time to bound memory).

Every run writes results_pub/<sweep>/<cfg_slug>/items/<item_id>.json
atomically (tmp + rename). Existing files are never recomputed — delete a
file (or a whole config dir) to redo it. Per-item failures are caught and
written as error records so a batch never dies on one item; delete error
files to retry them.
"""

import asyncio
import gc
import json
import os
import subprocess
import time
import traceback
from pathlib import Path

from .specs import run_path

REPO = Path(__file__).resolve().parent.parent

# Per-item compute-budget cap (seconds). A pathological item can send the
# sampler into pool starvation and spin unbounded — the un-twisted T1 path
# (ess=0, no lookahead-twist) burned an entire node for 55+ min on x301_278/279
# without completing, and re-consumed the whole shard wall on every resubmit.
# wait_for bounds each item so a runaway records a timeout dead-end (mirrors the
# exception path; evaluate keys off `error`) and the shard's remaining items
# still run. Calibration matters: legit items are NOT fast — on E1 (llama-1B,
# x86) per-item median ~150s, p95 ~730s, and the slowest *completing* item took
# ~2735s. So the cap sits well above that (3600s) to never false-kill a real
# completion; it only ever trips true runaways. Override per sweep via env
# (e.g. a rerun of known-trapped items can use a tighter ITEM_TIMEOUT_S).
ITEM_TIMEOUT_S = float(os.environ.get("ITEM_TIMEOUT_S", "3600"))

# Memory watchdog (PLAN-empty-results S3): a pure memory runaway can beat the
# time cap by a wide margin (the E1 x301_278 T1 grind OOMed a 64G node in
# ~14 min under a 60-min cap), and an OOM kill takes the whole shard, not
# just the item. While an item runs, RSS is polled every _WATCHDOG_POLL_S;
# over the limit -> the item is cancelled and recorded as an
# `error_kind:"memory_runaway"` dead-end, and the shard continues. Limit
# resolution: ITEM_MEM_LIMIT_GB env if set, else 90% of the SLURM memory
# allocation, else disabled (local/interactive runs). Linux-only (/proc).
_WATCHDOG_POLL_S = 15.0


def _mem_limit_gb():
    env = os.environ.get("ITEM_MEM_LIMIT_GB")
    if env:
        return float(env)
    try:
        if os.environ.get("SLURM_MEM_PER_NODE"):
            return 0.9 * float(os.environ["SLURM_MEM_PER_NODE"]) / 1024
        if os.environ.get("SLURM_MEM_PER_CPU"):
            cpus = float(os.environ.get("SLURM_CPUS_PER_TASK", "1"))
            return 0.9 * float(os.environ["SLURM_MEM_PER_CPU"]) * cpus / 1024
    except ValueError:  # e.g. "32G" suffix form — fall through, stay off
        pass
    return 0.0


MEM_LIMIT_GB = _mem_limit_gb()


def _rss_gb():
    """Current VmRSS in GB, or None where /proc is absent (macOS local runs
    are interactively supervised; the watchdog matters on cluster shards)."""
    proc = Path("/proc/self/status")
    if not proc.exists():
        return None
    return int(proc.read_text().split("VmRSS:")[1].split()[0]) / 1e6


class _MemoryRunaway(Exception):
    def __init__(self, rss_gb):
        super().__init__(f"RSS {rss_gb:.1f}G over limit {MEM_LIMIT_GB:.1f}G")
        self.rss_gb = rss_gb


async def _bounded_run(coro):
    """Run `coro` under the time cap AND the RSS watchdog. Raises
    TimeoutError / _MemoryRunaway; other exceptions propagate unchanged."""
    task = asyncio.ensure_future(coro)
    deadline = time.monotonic() + ITEM_TIMEOUT_S
    while True:
        left = deadline - time.monotonic()
        if left <= 0:
            task.cancel()
            try:
                await task
            except BaseException:  # noqa: BLE001 — cancellation cleanup
                pass
            raise TimeoutError
        try:
            return await asyncio.wait_for(asyncio.shield(task),
                                          timeout=min(_WATCHDOG_POLL_S, left))
        except (asyncio.TimeoutError, TimeoutError):
            rss = _rss_gb()
            if MEM_LIMIT_GB and rss and rss >= MEM_LIMIT_GB:
                task.cancel()
                try:
                    await task
                except BaseException:  # noqa: BLE001
                    pass
                raise _MemoryRunaway(rss) from None


def git_provenance():
    def run(*args):
        return subprocess.run(["git", *args], capture_output=True, text=True,
                              cwd=REPO).stdout.strip()
    try:
        return {"git_head": run("rev-parse", "HEAD"),
                "git_dirty": bool(run("status", "--porcelain"))}
    except Exception:  # noqa: BLE001 — provenance is best-effort
        return {}


def _write_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    # PID-unique tmp: simultaneous shards all write the shared config.json
    # at launch, and a shared tmp name makes their rename calls race.
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False))
    tmp.rename(path)


async def execute_runs(sweep_name, runs, results_root):
    """Execute [(slug, cfg, item), ...] serially, reusing the LLM/lexicon
    across consecutive runs that share them."""
    # Heavy imports live here so `--plan` never touches ML deps.
    from mimic import load_lexicon, make_llm

    from .methods import execute_run

    prov = git_provenance()
    llm, llm_key, lex_current = None, None, None
    done = errors = 0
    t_all = time.perf_counter()

    for n, (slug, cfg, item) in enumerate(runs, 1):
        out = run_path(results_root, sweep_name, slug, item["id"])
        if out.exists():
            continue

        cfg_dir = out.parent.parent
        cfg_json = cfg_dir / "config.json"
        if not cfg_json.exists():
            _write_json(cfg_json, {"slug": slug, "config": cfg, **prov})

        lex = cfg["lexicon"] or "lexicon.json"
        if lex != lex_current:
            load_lexicon(REPO / lex if not Path(lex).is_absolute() else lex)
            lex_current = lex
            print(f"[lexicon] {lex}")

        eff_temp = (cfg["propose_temp"] if cfg["propose_temp"] is not None
                    else cfg["temperature"])
        key = (cfg["model"], eff_temp)
        if key != llm_key:
            if llm is not None:
                del llm
                gc.collect()
            print(f"[model] loading {cfg['model']} (T={eff_temp})")
            llm = make_llm(cfg["model"], temperature=eff_temp)
            llm_key = key

        print(f"[{n}/{len(runs)}] {slug} :: {item['id']} "
              f"ref={item['reference'][:60]!r}")
        try:
            record = await _bounded_run(execute_run(cfg, item, llm))
        except (asyncio.TimeoutError, TimeoutError):
            record = {
                "item_id": item["id"],
                "config": dict(cfg),
                "error": f"item exceeded ITEM_TIMEOUT_S={ITEM_TIMEOUT_S:g}s",
                "error_kind": "timeout",
            }
            errors += 1
            print(f"    TIMEOUT: >{ITEM_TIMEOUT_S:g}s, recorded dead-end")
        except _MemoryRunaway as e:
            record = {
                "item_id": item["id"],
                "config": dict(cfg),
                "error": f"memory runaway: {e}",
                "error_kind": "memory_runaway",
            }
            errors += 1
            print(f"    MEMORY RUNAWAY: {e}, recorded dead-end")
        except Exception as e:  # noqa: BLE001 — keep the batch alive
            record = {
                "item_id": item["id"],
                "config": dict(cfg),
                "error": repr(e),
                "traceback": traceback.format_exc(limit=8),
            }
            errors += 1
            print(f"    ERROR: {e!r}")
        else:
            done += 1
            top = record.get("top1")
            print(f"    -> {record.get('total_elapsed_s', 0):.1f}s  "
                  f"{len(record.get('support', []))} distinct  top={top!r}")
        record["provenance"] = prov
        _write_json(out, record)

        # The hf backend's TokenTrie caches a ~0.5MB logprob row (llama
        # vocab) plus KV tensors for every unique prefix it scores, and
        # never evicts — across a shard's items that is a multi-GB monotonic
        # leak (E1 shards OOMed at 16G and 32G alike). Cache hits are
        # within-item only (paths embed the item's words), so resetting
        # between items forfeits nothing but the prompt re-prefill.
        if llm is not None:
            llm.model.clear_cache()
            if hasattr(llm, "_canonical"):
                llm._canonical._cache.clear()
            gc.collect()
            proc = Path("/proc/self/status")
            if proc.exists():  # Linux only; the leak check lives in shard logs
                rss_kb = int(proc.read_text().split("VmRSS:")[1].split()[0])
                print(f"    rss after cache clear: {rss_kb / 1e6:.1f}G")

    print(f"\nshard done: {done} ok, {errors} errors, "
          f"{time.perf_counter() - t_all:.1f}s total")
    return done, errors
