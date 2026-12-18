"""High-level Python API for Simon Says Syntax.

Provides a clean interface over `mimic_neural.py` and `mimic.py` for generating
novel sentences that match the constituency parse of a reference sentence while
following a topic prompt.

Quick example:
    from simon_says import SyntacticGenerator

    gen = SyntacticGenerator(model="unsloth/Llama-3.2-1B")
    res = gen.generate(
        reference="After the long meeting, she quietly left the room.",
        prompt="Topic: cooking.",
        particles=8,
        best_of=3,
    )
    print(res.best.text)
"""

from __future__ import annotations

import asyncio
import contextlib
import gc
import io
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

from genlm.control import BoolCFG

import mimic
import mimic_neural as mn
from canonicality import chunk_strings
from expkit.specs import resolve_config
from reparse_check import StructureFiltered

REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_LEXICON = REPO_ROOT / "lexicon.parsed2.json"
DEFAULT_RECIPE = resolve_config({})


@dataclass(frozen=True)
class Candidate:
    """One completed, structure-matching sentence returned by the generator."""

    text: str
    logp: float
    pooled_weight: float
    is_reference: bool


@dataclass(frozen=True)
class SkeletonInfo:
    """Inspection summary of the grammar compiled from a reference sentence."""

    reference: str
    normalized: str
    tree_str: str
    grammar_text: str
    slots: list[dict]
    frozen_words: list[str]


@dataclass(frozen=True)
class GenerationResult:
    """Full result from one syntactic generation call."""

    reference: str
    prompt: str
    candidates: list[Candidate]
    tree_str: str
    grammar_text: str
    frozen_words: list[str]
    n_verified_parses: int
    elapsed_s: float

    @property
    def best(self) -> Candidate | None:
        """Top-ranked candidate by exact LM log-probability, or None if empty."""
        return self.candidates[0] if self.candidates else None

    @property
    def novel_candidates(self) -> list[Candidate]:
        """Candidates that differ from the reference sentence (case-insensitive)."""
        return [c for c in self.candidates if not c.is_reference]

    @property
    def best_novel(self) -> Candidate | None:
        """Top-ranked candidate that is not an exact echo of the reference."""
        novel = self.novel_candidates
        return novel[0] if novel else None


def resolve_lexicon_path(path: str | Path) -> Path:
    """Resolve a lexicon path relative to CWD first, then relative to the repo root."""
    p = Path(path)
    if p.exists():
        return p
    candidate = REPO_ROOT / p
    if candidate.exists():
        return candidate
    raise FileNotFoundError(f"Lexicon file not found: {path}")


def filter_lexicon(
    allowed_words: Iterable[str],
    *,
    base_lexicon: str | Path = DEFAULT_LEXICON,
    output_path: str | Path | None = None,
    keep_closed_classes: bool = True,
) -> dict:
    """Filter a parser-derived lexicon to a custom vocabulary while preserving
    the metadata schema required by `mimic_neural.py`.

    Args:
        allowed_words: Iterable of allowed word forms (matched case-insensitively).
        base_lexicon: Path to the source parser-derived lexicon (default:
            `lexicon.parsed2.json`).
        output_path: Optional file path to write the filtered JSON lexicon.
        keep_closed_classes: If True (default), keep closed-class function
            words intact (determiners, pronouns, prepositions, conjunctions,
            modals, wh-words, and numbers) so that the grammatical scaffolding
            stays intact while content words are restricted to `allowed_words`.

    Returns:
        The filtered lexicon dict (`{"meta": ..., "categories": ...}`).
    """
    src = resolve_lexicon_path(base_lexicon)
    data = json.loads(src.read_text(encoding="utf-8"))
    if (data.get("meta") or {}).get("builder") != "lexicon_parsed":
        raise ValueError(
            f"{src} is not a parser-derived lexicon (missing meta.builder == 'lexicon_parsed')"
        )

    vocab = {w.strip().lower() for w in allowed_words if w and w.strip()}
    closed = set(mn.CLOSED_SLOT_TYPES)
    filtered_categories: dict[str, list[str]] = {}
    for slot_type, words in data["categories"].items():
        if keep_closed_classes and slot_type in closed:
            filtered_categories[slot_type] = list(words)
        else:
            filtered_categories[slot_type] = [w for w in words if w.lower() in vocab]

    meta = dict(data["meta"])
    meta["filtered_vocab_size"] = len(vocab)
    meta["keep_closed_classes"] = keep_closed_classes
    out = {"meta": meta, "categories": filtered_categories}

    if output_path is not None:
        out_path = Path(output_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    return out


def inspect_skeleton(
    reference: str,
    *,
    strict: bool = False,
    lexicon: str | Path = DEFAULT_LEXICON,
    slot_audit: bool = True,
    verbose: bool = False,
) -> SkeletonInfo:
    """Parse a reference sentence and compile its skeleton grammar without
    loading an LLM.

    Supports square-bracket pinning inside `reference`, e.g.:
    `"[As far as] I know, the store closes early."`
    """
    lex_path = resolve_lexicon_path(lexicon)
    mimic.load_lexicon(str(lex_path))

    clean_ref, frozen_leaves = mn.parse_freeze_markers(reference)
    tree, normalized = mn.parse_reference_neural(
        clean_ref, keep_first_case=0 in frozen_leaves
    )
    leaves = tree.leaves()
    tags = [t for _, t in tree.pos()]
    stypes = mn.slot_types(
        tree,
        subst_classes=not strict,
        freeze_closed=True,
        frozen_leaves=frozen_leaves,
    )
    leaf_fills: dict[int, list[str]] = {}
    ctx = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
    with ctx:
        grammar_text = mn.skeleton_from_tree(
            tree,
            freeze_closed=True,
            unfreeze_verbs=False,
            subst_classes=not strict,
            audit=mn.audit_closed_slots if slot_audit else None,
            frozen_leaves=frozen_leaves,
            leaf_fills=leaf_fills,
        )

    slots = []
    for idx, (word, tag, stype) in enumerate(zip(leaves, tags, stypes)):
        fills = leaf_fills.get(idx)
        slots.append(
            {
                "index": idx,
                "word": word,
                "pos": tag,
                "slot_type": stype or "FROZEN",
                "pinned": idx in frozen_leaves,
                "n_candidates": len(fills) if fills is not None else 1,
            }
        )

    return SkeletonInfo(
        reference=clean_ref,
        normalized=normalized,
        tree_str=tree.pformat(margin=100),
        grammar_text=grammar_text,
        slots=slots,
        frozen_words=[leaves[i] for i in sorted(frozen_leaves)],
    )


class SyntacticGenerator:
    """Reusable generator for syntax-constrained sentences.

    Instantiate once and call `.generate(...)` (or `await .agenerate(...)`)
    repeatedly to reuse the loaded LLM and benepar parser across items.
    Clears the LLM KV cache between calls automatically so that batch runs
    stay within constant memory.
    """

    def __init__(
        self,
        model: str = DEFAULT_RECIPE["model"],
        lexicon: str | Path = DEFAULT_LEXICON,
        temperature: float = DEFAULT_RECIPE["temperature"],
    ) -> None:
        self.model = model
        self.lexicon_path = resolve_lexicon_path(lexicon)
        self.temperature = temperature
        self._llm = None
        self._llm_temperature: float | None = None

    def load(self, temperature: float | None = None) -> None:
        """Eagerly load the lexicon and language model."""
        mimic.load_lexicon(str(self.lexicon_path))
        temp = self.temperature if temperature is None else temperature
        if self._llm is None or self._llm_temperature != temp:
            self._llm = mimic.make_llm(self.model, temperature=temp)
            self._llm_temperature = temp

    def set_lexicon(self, lexicon: str | Path) -> None:
        """Switch the active lexicon (e.g., to a filtered custom vocabulary)."""
        self.lexicon_path = resolve_lexicon_path(lexicon)
        mimic.load_lexicon(str(self.lexicon_path))

    def clear_cache(self) -> None:
        """Release per-item LLM KV cache and canonicalization caches."""
        if self._llm is not None:
            self._llm.model.clear_cache()
            if hasattr(self._llm, "_canonical"):
                self._llm._canonical._cache.clear()
        gc.collect()

    async def agenerate(
        self,
        reference: str,
        prompt: str = "Write a sentence.",
        *,
        particles: int = DEFAULT_RECIPE["particles"],
        best_of: int = DEFAULT_RECIPE["best_of"],
        strict: bool = False,
        verify_structure: bool = DEFAULT_RECIPE["benepar_check"],
        slot_audit: bool = DEFAULT_RECIPE["slot_audit"],
        max_tokens: int = DEFAULT_RECIPE["max_tokens"],
        move_sweeps: int = DEFAULT_RECIPE["move_sweeps"],
        ess_threshold: float = DEFAULT_RECIPE["ess_threshold"],
        prompt_style: str = "plain",
        temperature: float | None = None,
        clear_cache: bool = True,
        verbose: bool = False,
    ) -> GenerationResult:
        """Generate structure-matching sentences asynchronously.

        Args:
            reference: Exemplar sentence whose constituency parse defines the
                target syntax. Wrap words in `[...]` to pin exact phrases.
            prompt: Semantic or topic prompt (for base models, topic prompts
                like `"Topic: cooking."` work well).
            particles: SMC particle count per run (default 32; use 8 for fast
                interactive runs).
            best_of: Number of independent SMC runs pooled together (default 6;
                use 3 for fast interactive runs).
            strict: If True, freeze closed-class function words (determiners,
                pronouns, prepositions, auxiliaries) to the reference. Default
                False (lenient substitution classes).
            verify_structure: If True (default), re-parse completed candidates
                with benepar and keep only candidates whose parse matches the
                reference.
            slot_audit: If True (default), validate candidates for closed-class
                and adverb slots in context with benepar before compilation.
            max_tokens: Maximum BPE tokens per particle (default 60).
            move_sweeps: Block Metropolis-Hastings move sweeps at completion
                (default 1; 0 disables moves).
            ess_threshold: Relative ESS threshold for SMC resampling (default 0.25).
            prompt_style: `"plain"` (default, `<prompt>\\nOne sentence:`),
                `"contextual"`, or `"chat"`.
            temperature: Optional sampling temperature override (default 1.0).
            clear_cache: If True (default), clear LLM KV caches after the call
                to prevent memory growth across batches.
            verbose: If True, stream internal SMC diagnostics to stdout.
        """
        t0 = time.perf_counter()
        temp = self.temperature if temperature is None else temperature
        self.load(temperature=temp)

        clean_ref, frozen_leaves = mn.parse_freeze_markers(reference)
        tree, normalized = mn.parse_reference_neural(
            clean_ref, keep_first_case=0 in frozen_leaves
        )
        leaves = tree.leaves()
        frozen_words = [leaves[i] for i in sorted(frozen_leaves)]
        canon_words = mn.closed_class_words() | {leaves[i] for i in frozen_leaves}
        leaf_fills: dict[int, list[str]] = {}

        ctx = contextlib.nullcontext() if verbose else contextlib.redirect_stdout(io.StringIO())
        with ctx:
            grammar_text = mn.skeleton_from_tree(
                tree,
                freeze_closed=True,
                unfreeze_verbs=False,
                subst_classes=not strict,
                audit=mn.audit_closed_slots if slot_audit else None,
                frozen_leaves=frozen_leaves,
                leaf_fills=leaf_fills,
            )

        exemplar = mn.as_written(normalized, clean_ref)
        cfg = BoolCFG.from_lark(grammar_text)
        if await cfg.complete(list(exemplar.encode())) != 0:
            raise RuntimeError(
                f"Compiled skeleton grammar rejected its own reference sentence: {clean_ref!r}"
            )

        benepar_filter = None
        if verify_structure:
            benepar_filter = StructureFiltered(cfg, tree)
            cfg = benepar_filter

        settings = resolve_config(
            {
                "model": self.model,
                "particles": particles,
                "best_of": best_of,
                "max_tokens": max_tokens,
                "temperature": temp,
                "ess_threshold": ess_threshold,
                "canonical": True,
                "slot_legality": True,
                "move_sweeps": move_sweeps,
                "prompt_style": prompt_style,
                "subst_classes": not strict,
                "benepar_check": verify_structure,
                "slot_audit": slot_audit,
            }
        )

        with ctx:
            runs = await mimic._run_seeds(
                cfg,
                prompt,
                settings,
                llm=self._llm,
                canonical_words=canon_words,
                canonical_chunks=chunk_strings(normalized),
                leaf_fills=leaf_fills,
            )

        posterior = mimic.pool_posterior(runs)
        candidates: list[Candidate] = []
        ref_norm = clean_ref.strip().lower()
        if posterior:
            scores = await mimic.rescore_exact(
                self._llm, list(posterior), temperature=temp
            )
            for raw_text in sorted(posterior, key=lambda t: -scores[t]):
                cleaned = mimic.sentence_text(raw_text)
                candidates.append(
                    Candidate(
                        text=cleaned,
                        logp=float(scores[raw_text]),
                        pooled_weight=float(posterior[raw_text]),
                        is_reference=cleaned.strip().lower() == ref_norm,
                    )
                )

        if clear_cache:
            self.clear_cache()

        return GenerationResult(
            reference=clean_ref,
            prompt=prompt,
            candidates=candidates,
            tree_str=tree.pformat(margin=100),
            grammar_text=grammar_text,
            frozen_words=frozen_words,
            n_verified_parses=benepar_filter.parses if benepar_filter is not None else 0,
            elapsed_s=time.perf_counter() - t0,
        )

    def generate(self, reference: str, prompt: str = "Write a sentence.", **kwargs) -> GenerationResult:
        """Synchronous wrapper around `agenerate(...)`."""
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self.agenerate(reference, prompt, **kwargs))
        raise RuntimeError(
            "SyntacticGenerator.generate() cannot run inside an active event loop; "
            "call `await gen.agenerate(...)` instead."
        )


def generate(
    reference: str,
    prompt: str = "Write a sentence.",
    *,
    model: str = DEFAULT_RECIPE["model"],
    lexicon: str | Path = DEFAULT_LEXICON,
    **kwargs,
) -> GenerationResult:
    """One-shot convenience helper for generating sentences from a single
    reference and prompt.

    For multiple calls, instantiate `SyntacticGenerator(model=...)` once so that
    the LLM stays loaded in memory.
    """
    gen = SyntacticGenerator(model=model, lexicon=lexicon)
    return gen.generate(reference, prompt, **kwargs)
