# AGENTS.md — Guide for AI Coding Agents

This file gives concise, operational instructions for an AI coding agent working in this repository. Follow these rules before editing code or running generation scripts.

---

## 1. Purpose & Entry Points

This repository implements **Simon Says Syntax**, a method for off-the-shelf syntactic control of autoregressive LMs using compiled skeleton grammars and Sequential Monte Carlo (SMC).

Use the right entry point for the task:
- **Building a Python script, app, or batch workflow:** import **`simon_says.py`** (`SyntacticGenerator`, `inspect_skeleton`, `filter_lexicon`, `generate`). Do **not** duplicate the 30-line low-level setup from `mimic_neural.py`.
- **One-off CLI generation or debugging grammars:** run **`mimic_neural.py`** with `-W ignore`.
- **Running paper sweeps or benchmarks:** run **`run_exp.py`**, followed by `expkit.evaluate` and `expkit.aggregate` (see `REPRODUCING.md`).

---

## 2. Architectural Invariants (Do Not Break)

1. **Flat root layout:** Keep the core modules flat at the repository root, because they import one another by bare module name: `simon_says.py`, `mimic_neural.py`, `mimic.py`, `slot_legality.py`, `resample_move.py`, `smc_moves.py`, `canonicality.py`, `reparse_check.py`, `structural_score.py`, `genlm_compat.py`, and `trie_fsa.py`. Do **not** move them into a `src/` subdirectory unless you also update every import and test.
2. **Single source of recipe defaults:** Default hyperparameters are defined in `expkit/specs.py` via `resolve_config({})`, and both `mimic_neural.py` and `simon_says.py` read their defaults from that function.
3. **Guard for parser-derived lexicons:** `mimic_neural.py` raises a `RuntimeError` if a lexicon JSON lacks `meta.builder == "lexicon_parsed"`. Whenever you build a lexicon for a custom vocabulary, call `simon_says.filter_lexicon(...)` instead of writing a dictionary of categories by hand.
4. **Memory hygiene in loops:** The `genlm` backend keeps a KV cache that grows monotonically for each `PromptedLLM` instance. `SyntacticGenerator.agenerate()` resets both `llm.model.clear_cache()` and `llm._canonical._cache.clear()` automatically after each item. If you call `mimic._run_seeds(...)` directly in a loop, reset both caches between items so that memory usage does not grow without bound.

---

## 3. Exact Non-Interactive Commands

Always use the repository's `.venv/bin/python` (Python 3.12) and pass `-W ignore` to suppress benign deprecation warnings from `transformers` and `benepar`. When models are already cached locally, set `HF_HUB_OFFLINE=1` so that the client skips network checks against the Hugging Face Hub.

### Check environment and parser (fast, no LLM)
```bash
.venv/bin/python -c "import benepar, simon_says; print(simon_says.inspect_skeleton('The cat sleeps.').slots)"
```

### Run the full unit test suite (~20–30 s, no LLM required)
```bash
.venv/bin/python -m pytest tests/ -q
```

### Fast CLI smoke test (~3–5 s on CPU with `gpt2`)
```bash
HF_HUB_OFFLINE=1 .venv/bin/python -W ignore mimic_neural.py \
    --model gpt2 \
    --reference "After the long meeting, she quietly left the room." \
    --prompt "Topic: cooking." \
    --particles 4 --best-of 2
```

### Interactive-quality CLI generation (~10–25 s CPU / ~3 s GPU with Llama-3.2-1B)
```bash
HF_HUB_OFFLINE=1 .venv/bin/python -W ignore mimic_neural.py \
    --reference "[As far as] I know, the store closes early." \
    --prompt "Topic: weather." \
    --particles 8 --best-of 3
```

### Full paper recipe (`32` particles × `6` runs)
Omit `--particles` and `--best-of` to use the defaults from `expkit/specs.py`. Expect about 2–4 minutes per item on CPU or about 20 seconds per item on an A100 GPU. Peak memory is around 8.6 GB of RAM on CPU in FP32, or around 4.3 GB of RAM plus 5.7 GB of VRAM on GPU.

---

## 4. Recommended Python Pattern

When writing scripts for the user, reuse a single `SyntacticGenerator` instance:

```python
from simon_says import SyntacticGenerator

gen = SyntacticGenerator(model="unsloth/Llama-3.2-1B")
for ref, topic in items:
    res = gen.generate(
        reference=ref,
        prompt=f"Topic: {topic}.",
        particles=8,       # use 32 for paper quality
        best_of=3,         # use 6 for paper quality
        strict=False,      # True freezes function words
    )
    pick = res.best_novel or res.best
```

Notes on `GenerationResult`:
- `res.candidates` is sorted by exact LM log-probability (`cand.logp`, where higher values closer to 0 are better).
- `res.best_novel` filters out exact case-insensitive echoes of `reference`.
- `res.candidates` can be empty (`[]`) if no particle completed within the sampling budget, so always handle the case where `pick is None`.
- Inside an active `asyncio` event loop, call `await gen.agenerate(...)` instead of `gen.generate(...)`.

---

## 5. Common Pitfalls & Fixes

| Symptom | Cause | Fix |
|---|---|---|
| `LookupError: Resource benepar_en3 not found` | Parser weights are not downloaded | Run `.venv/bin/python -c "import benepar; benepar.download('benepar_en3')"` |
| `RuntimeError: ... must be built by lexicon_parsed` | Custom JSON is missing `meta.builder` | Build custom lexicons with `simon_says.filter_lexicon(...)` |
| `no particle finished` or empty `candidates` | Tight budget, rare syntax, or overly narrow custom lexicon | Raise `particles` and `best_of`, set `strict=False`, or set `keep_closed_classes=True` in `filter_lexicon` |
| Very low yield or empty outputs with an `-Instruct` model | Instruction-tuned models assign very low probability to unformatted sentence openings | Use a **base** model (`unsloth/Llama-3.2-1B`, `gpt2`, `gpt2-large`, `EleutherAI/pythia-1b`, `Qwen/Qwen3-0.6B-Base`) with `prompt_style="plain"` |
| `RuntimeError` when calling `gen.generate()` inside Jupyter or async code | An event loop is already running | Call `await gen.agenerate(...)` instead |
| Slow startup or hang before generation | Network metadata check against the Hugging Face Hub | Export `HF_HUB_OFFLINE=1` once weights are cached in `~/.cache/huggingface` |
| A pinned phrase is not locked | Missing brackets in `reference` | Wrap the exact words that you want to lock in `[...]`, e.g. `"[Hardly] had he arrived..."` |

---

## 6. Verification Checklist After Making Changes

1. Run `.venv/bin/python -m pytest tests/ -q` and confirm that all tests pass.
2. If you changed `simon_says.py`, `mimic_neural.py`, `mimic.py`, or any constraint or sampler module, run a live smoke test:
   ```bash
   HF_HUB_OFFLINE=1 .venv/bin/python -W ignore examples/01_quickstart.py --model gpt2 --particles 4 --best-of 2
   ```
3. Check `git status` and avoid committing generated outputs (`results_pub/`, `outputs/`, `*.csv`).
