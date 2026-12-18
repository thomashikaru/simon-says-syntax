# Simon Says Syntax

**Off-the-shelf syntactic control for any autoregressive language model, with no fine-tuning required.**

Give the generator a **reference sentence** and a **topic prompt**. First, it parses the reference with a neural constituency parser (`benepar_en3`) and compiles that parse tree into a token-level grammar backed by a lexicon of words extracted from a parsed corpus. It then samples fluent sentences from an off-the-shelf base LLM using Sequential Monte Carlo (SMC), combining exact token legality at each slot, canonical tokenization, block Metropolis–Hastings moves, and a re-parse filter that verifies the final structure.

For example, given:
- **Reference:** `After the long meeting, she quietly left the room.`
- **Prompt:** `Topic: cooking.`

The generator produces fluent, novel sentences about cooking that match the constituency parse of the reference. This makes it useful for building language-teaching worksheets, designing psycholinguistic stimuli, and controlling text generation.

> **Pointing an AI coding agent at this repo?** See [`AGENTS.md`](AGENTS.md) for concise instructions written for coding agents, including exact CLI and Python commands and common pitfalls.

---

## 1. Setup

Requires **Python 3.12** and `git`. This repository already includes the pre-built lexicon in `lexicon.parsed2.json`, which covers 16,105 word forms across 55 syntactic slot types, so you do not need to build a lexicon from a corpus.

**Step 1 — Create a virtual environment and install dependencies:**
```bash
python3.12 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
```

**Step 2 — Download the `benepar_en3` constituency parser (once):**
```bash
.venv/bin/python -c "import benepar; benepar.download('benepar_en3')"
```

**Step 3 — Pick a base language model:**
The default model is `unsloth/Llama-3.2-1B`. Because it is public and ungated, it requires no Hugging Face login and downloads about 2.5 GB on the first run. Any other **base** (non-instruct) model from Hugging Face also works, including `gpt2`, `gpt2-large`, `EleutherAI/pythia-1b`, and `Qwen/Qwen3-0.6B-Base`.

To download weights ahead of time before an offline run:
```bash
.venv/bin/hf download unsloth/Llama-3.2-1B
```

---

## 2. Quickstart

### Command line (`mimic_neural.py`)

Run a quick generation with a light interactive budget (`8` particles × `3` independent runs):
```bash
.venv/bin/python -W ignore mimic_neural.py \
    --reference "After the long meeting, she quietly left the room." \
    --prompt "Topic: cooking." \
    --particles 8 --best-of 3
```

To use the full paper recipe (`32` particles × `6` runs), simply omit `--particles` and `--best-of`.

### Python API (`simon_says.py`)

For scripts, notebooks, or batch generation, use `SyntacticGenerator` so that the model and the parser stay loaded across calls:

```python
from simon_says import SyntacticGenerator

gen = SyntacticGenerator(model="unsloth/Llama-3.2-1B")

result = gen.generate(
    reference="After the long meeting, she quietly left the room.",
    prompt="Topic: cooking.",
    particles=8,
    best_of=3,
)

print("Top candidate:", result.best.text)
for cand in result.candidates[:5]:
    print(f"  {cand.logp:7.2f}  {cand.text}")
```

---

## 3. Practical Workflows

### Pinning specific words or idioms
Wrap any word or multi-word phrase in square brackets `[...]` inside the reference sentence to force that exact phrase to appear in every output:

```bash
.venv/bin/python -W ignore mimic_neural.py \
    --reference "[As far as] I know, the store closes early." \
    --prompt "Topic: weather." \
    --particles 8 --best-of 3
```

### Strict vs. lenient syntactic control
- **Lenient mode (default):** Both content words and closed-class function words can vary within their validated substitution classes while preserving the exact shape of the parse tree. Closed-class words include determiners, pronouns, prepositions, auxiliaries, and conjunctions.
- **Strict mode (`--no-subst-classes` on CLI, `strict=True` in Python):** Keeps function words frozen to the reference sentence and replaces only content slots.

### Inspecting a skeleton without loading an LLM
Check how a reference sentence parses—and see which slots are open or frozen—before running generation:

```python
from simon_says import inspect_skeleton

info = inspect_skeleton("[As far as] I know, the store closes early.")
print(info.tree_str)
for slot in info.slots:
    print(slot)
```

On the CLI, pass `--show-tree` and `--show-grammar` to `mimic_neural.py`.

### Restricting generation to a custom vocabulary
Use `filter_lexicon(...)` to restrict `lexicon.parsed2.json` to a custom word list while preserving the metadata that the generator requires. For example, you can limit output to a vocabulary for beginners or to a domain-specific glossary:

```python
from simon_says import SyntacticGenerator, filter_lexicon

filter_lexicon(
    allowed_words={"cat", "dog", "garden", "runs", "sleeps", "quietly", "warm"},
    output_path="my_lexicon.json",
    keep_closed_classes=True,  # keeps determiners, pronouns, prepositions, etc.
)

gen = SyntacticGenerator(lexicon="my_lexicon.json")
```

### Runnable examples
You can find four self-contained scripts in [`examples/`](examples/):

| Script | What it demonstrates |
|---|---|
| [`examples/01_quickstart.py`](examples/01_quickstart.py) | Inspect a compiled skeleton and generate ranked candidates on a topic |
| [`examples/02_pinning_and_topics.py`](examples/02_pinning_and_topics.py) | Pin a target idiom (`[As far as]`) across multiple topics |
| [`examples/03_batch_stimuli.py`](examples/03_batch_stimuli.py) | Batch-generate novel matched stimuli from JSONL and export to CSV |
| [`examples/04_custom_lexicon.py`](examples/04_custom_lexicon.py) | Filter `lexicon.parsed2.json` to a vocabulary for beginners and generate within it |

Run any example directly from the repository root:
```bash
.venv/bin/python -W ignore examples/01_quickstart.py
```

---

## 4. Choosing a Budget and Hardware

Each generation call compiles the grammar once (~0.7–1.2 s) and then runs `best_of` independent SMC sweeps, with `particles` particles in each sweep.

| Preset | Flags | Typical speed (Llama-3.2-1B) | Peak memory | Recommended use |
|---|---|---|---|---|
| **Quick test** | `--model gpt2 --particles 4 --best-of 2` | ~2–5 s (CPU) | ~1.5 GB RAM | Smoke tests and debugging |
| **Interactive** | `--particles 8 --best-of 3` | ~10–25 s (CPU) / ~2–4 s (GPU) | ~6–8 GB RAM | Prototyping, teaching demos, interactive scripts |
| **Paper default** | `--particles 32 --best-of 6` | ~2–4 min (CPU) / ~20 s (A100 GPU) | ~8.6 GB RAM on CPU (FP32), or 4.3 GB RAM + 5.7 GB VRAM on GPU | Highest fluency, yield, and comparability with the paper |

**Tips for reliable outputs:**
- **Use base (non-instruct) models.** Base models work best with the default completion prompt (`<prompt>\nOne sentence:`), including `unsloth/Llama-3.2-1B`, `gpt2`, `EleutherAI/pythia-1b`, and `Qwen/Qwen3-0.6B-Base`. Under strict canonical tokenization, instruction-tuned models often assign near-zero probability to unusual sentence openings.
- **If no particle completes** (`no particle finished`), increase `--particles` and `--best-of`, or switch from strict mode to lenient mode.
- **For faster offline startup**, set `HF_HUB_OFFLINE=1` once your model is cached so that the library skips network checks against the Hugging Face Hub.

---

## 5. Repository Layout

Core modules stay flat at the repository root because they import one another directly:

```text
simon_says.py          High-level Python API (SyntacticGenerator, inspect_skeleton, filter_lexicon)
mimic_neural.py        Main CLI and compiler from a neural parse to a skeleton grammar
mimic.py               SMC driver, prompt formatting, posterior pooling, and exact rescoring
slot_legality.py       Token legality at each slot and exact restricted token sampler
resample_move.py       Block Metropolis-Hastings moves at completion
smc_moves.py           SMC loop with support for completion moves
canonicality.py        Canonical tokenization constraint (prevents BPE spelling drift)
reparse_check.py       Hard benepar re-parse filter at end-of-sentence
structural_score.py    PTB tokenizer for clitics and optional soft structural critic
genlm_compat.py        Tokenizer compatibility shim for genlm-backend
trie_fsa.py            Patch that compiles word-list terminals in linear time
lexicon_parsed.py      Tool for building a lexicon from parsed corpus trees
corpus_parse.py        Filter for well-formed sentences and corpus parsing helper
lexicon.parsed2.json   Default lexicon built from parsed corpora (55 slot types, 16,105 word forms)
blocklist_en.txt       Safety blocklist applied when building a lexicon
examples/              Four runnable getting-started scripts
expkit/ & run_exp.py   Harness for paper experiments (plan -> run -> evaluate -> aggregate)
benchmarks/ & sweeps/  Benchmark datasets and sweep definitions for the paper (see REPRODUCING.md)
tests/                 Unit test suite (`pytest tests/ -q`)
AGENTS.md              Guide for AI coding agents working with this repository
REPRODUCING.md         Instructions for reproducing sweeps and tables from the paper
```

---

## 6. Testing and Paper Reproduction

Run the unit test suite (~20–30 s; no LLM download needed):
```bash
.venv/bin/python -m pytest tests/ -q
```

To reproduce the benchmark sweeps from the paper (`xefteri301.v3.jsonl`, the multi-model comparison, and the component ablations), see [`REPRODUCING.md`](REPRODUCING.md).

---

## 7. License and Acknowledgments

This repository is released under the [MIT License](LICENSE). It builds on [genlm-control](https://github.com/genlm/genlm-control) (Apache 2.0) and [benepar](https://github.com/nikitakit/self-attentive-parser) (MIT).

### Citation

```bibtex
@inproceedings{simonsayssyntax2026,
  title     = {Simon Says Syntax: Off-the-Shelf Syntactic Control via Compiled Grammars and Sequential Monte Carlo},
  author    = {Anonymous},
  year      = {2026},
  note      = {Under review}
}
```
