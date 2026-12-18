# Reproducing Paper Experiments

This guide explains how to run the benchmark sweeps, evaluation scripts, and summary tables for *Simon Says Syntax* using `run_exp.py` and `expkit/`.

The runner saves all sweep outputs under `results_pub/<sweep-name>/<config-slug>/`. Every stage can resume safely, because re-running a command skips items that are already complete.

---

## 1. Quick Plumbing Check (Local, ~2 minutes)

Before launching a 301-item sweep, verify the full `plan -> run -> evaluate -> aggregate` pipeline on `sweeps/smoke.json` (2 items from `depgen20.jsonl`, 5 methods on `gpt2`):

```bash
# Inspect the execution plan (uses only the Python standard library; no ML imports)
.venv/bin/python run_exp.py --sweep sweeps/smoke.json --plan

# Run serially on CPU
.venv/bin/python -W ignore run_exp.py --sweep sweeps/smoke.json --serial

# Evaluate syntax match, F1, novelty, and diversity
.venv/bin/python -W ignore -m expkit.evaluate --sweep sweeps/smoke.json

# Print the summary table
.venv/bin/python -m expkit.aggregate --sweep sweeps/smoke.json
```

---

## 2. Paper Sweeps (`benchmarks/xefteri301.v3.jsonl`)

The main sweeps in the paper evaluate on the 301-item recased ParaNMT benchmark (`benchmarks/xefteri301.v3.jsonl`). They use `lexicon.parsed2.json` and the default recipe defined in `expkit/specs.py`:

| Sweep file | Paper section or table | Configurations |
|---|---|---|
| `sweeps/perrun_32x6_v3.json` | Main benchmark (Table 3) and analysis of selection rules | `unsloth/Llama-3.2-1B`, lenient and strict, `32 × 6` |
| `sweeps/slotmove_v3.json` | Comparison across base models (Table 4) | `Llama-3.2-1B` (strict, lenient, no MH), `gpt2`, `gpt2-large`, `pythia-1b`, `Qwen3-0.6B-Base` |
| `sweeps/slotmove_gpu_v3.json` | Baseline using locally constrained decoding (`gcd`) | `Llama-3.2-1B` lenient, `method="gcd"` |
| `sweeps/ablation_v3.json` | Component ablation ladder (Section 5.1) | Unconstrained (`prompt_only`), GCD/IS without re-parse, IS with re-parse, SMC without MH moves |
| `sweeps/particles_v3.json` | Ablation of the particle budget | `6×1` (lenient and strict), `32×1`, `6×6` |

### Running a sweep in shards (for clusters or multi-GPU machines)

```bash
# 1. Check the total number of shards (16 items per shard)
.venv/bin/python run_exp.py --sweep sweeps/perrun_32x6_v3.json --plan --items-per-shard 16

# 2. Run shard K (0-indexed); you can run shards in parallel across workers
.venv/bin/python -W ignore run_exp.py \
    --sweep sweeps/perrun_32x6_v3.json \
    --shard-index 0 --items-per-shard 16

# 3. After all shards finish, evaluate and aggregate the results
.venv/bin/python -W ignore -m expkit.evaluate --sweep sweeps/perrun_32x6_v3.json
.venv/bin/python -m expkit.aggregate --sweep sweeps/perrun_32x6_v3.json
```

### Offline fluency scoring
To score generated candidates with an external evaluator model (for example, `Qwen/Qwen2.5-3B`):

```bash
.venv/bin/python -W ignore -m expkit.score_fluency \
    --sweep sweeps/perrun_32x6_v3.json \
    --model Qwen/Qwen2.5-3B
.venv/bin/python -m expkit.aggregate_fluency --sweep sweeps/perrun_32x6_v3.json
```

### Offline analysis of per-run vs. pooled selection
`expkit.per_run` compares mode-seeking selection (picking the candidate with the highest exact LM log-probability) against posterior sampling directly from the saved particle logs:

```bash
.venv/bin/python -m expkit.per_run --sweep sweeps/perrun_32x6_v3.json
```
