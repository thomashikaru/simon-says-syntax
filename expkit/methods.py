"""Execute one run spec (config x benchmark item) -> a raw result record.

Method rungs (docs/PLAN-publication.md E2; presets in specs.py):

- prompt_only: unconstrained ancestral sampling from the prompted LM
  (genlm direct_token_sampler; same Sequences interface as AWRS runs).
- gcd:         locally-constrained decoding — the same AWRS importance-
               sampling run as `is`, but the report IGNORES the weights:
               completions count by frequency, nothing is rescored. This is
               the Outlines/SynCode-equivalent rung.
- is:          importance sampling (ess=0), ranked by pooled posterior mass.
- smc:         + ESS-triggered resampling, ranked by pooled posterior mass.
- full:        + canonical-spelling trie, ranked by exact LM rescore of the
               pooled support (the shipped mimic_neural pathway).

The record keeps raw per-seed data so evaluation/aggregation never needs to
re-run generation, and every selection variant can be recomputed offline
(pooled probs, frequencies, and rescores are all stored when available).
"""

import hashlib
import time
from collections import Counter

from genlm.control import direct_token_sampler

from mimic import (_run_seeds, _set_prompt, sentence_text, pool_posterior,
                   rescore_exact, top_sentence)

from .pipeline import build_pipeline
from .specs import assert_runnable


def resolve_prompt(cfg, item):
    """The semantic channel: config-level topic override (E3 factorial) >
    item topic > neutral prompt. Records which mode actually applied."""
    topic = cfg["topic"] if cfg["topic"] is not None else item.get("topic")
    if cfg["prompt_mode"] == "topic" and topic:
        return cfg["prompt_template"].format(topic=topic), "topic", topic
    return cfg["neutral_prompt"], "neutral", None


def completion_counts(sequences):
    """Frequency of completed particles, ignoring weights (the GCD view).
    A particle is complete iff its context ends with the EOS sentinel
    (a non-bytes token); truncated and mid-word-killed particles don't count.
    AWRS kills also terminate the context with the sentinel, so weight=-inf
    particles must be excluded — on a fully dead run they otherwise surface
    as phantom empty-string "completions"."""
    counts = Counter()
    for ctx, lw in zip(sequences.contexts, sequences.log_weights):
        if lw == float("-inf"):
            continue
        if ctx and not isinstance(ctx[-1], (bytes, bytearray)):
            text = b"".join(t for t in ctx if isinstance(t, bytes)).decode(
                errors="replace")
            counts[text] += 1
    return counts


def particle_state(sequences):
    """Every particle of one run's final state, JSON-ready and lossless:
    `tokens` are the particle's byte tokens, each decoded as latin-1 (encode
    as latin-1 to get the bytes back); `eos` says whether the context ends
    with the EOS sentinel; `log_weight` is the raw log importance weight
    (-inf for a killed particle). `sentence` is set for exactly the particles
    genlm's decoded_posterior counts with positive mass (EOS-terminated,
    UTF-8 decodable, finite weight) and is the key the record's `support`
    uses, so a run's posterior over sentences is the exp(log_weight) of these
    particles, summed per sentence and normalized."""
    out = []
    for ctx, lw in zip(sequences.contexts, sequences.log_weights):
        eos = bool(ctx) and not isinstance(ctx[-1], (bytes, bytearray))
        raw = b"".join(t for t in ctx if isinstance(t, (bytes, bytearray)))
        sentence = None
        if eos and lw != float("-inf"):
            try:
                sentence = sentence_text(raw.decode("utf-8"))
            except UnicodeDecodeError:
                pass
        out.append({"tokens": [bytes(t).decode("latin-1") for t in ctx
                               if isinstance(t, (bytes, bytearray))],
                    "eos": eos,
                    "log_weight": float(lw),
                    "sentence": sentence})
    return out


def _merge_by_text(entries):
    """Key the support by the generated sentence (sentence_text: surrounding
    whitespace trimmed, never recased), merging only raw strings that differ
    in that whitespace: pooled mass and frequency add; rescore logp takes the
    max. Casing variants of a sentence stay separate entries."""
    merged = {}
    for raw, fields in entries.items():
        key = sentence_text(raw)
        rec = merged.setdefault(key, {"sentence": key, "pooled_prob": 0.0,
                                      "frequency": 0, "logp_rescore": None})
        rec["pooled_prob"] += fields.get("pooled_prob", 0.0)
        rec["frequency"] += fields.get("frequency", 0)
        lp = fields.get("logp_rescore")
        if lp is not None:
            rec["logp_rescore"] = (lp if rec["logp_rescore"] is None
                                   else max(rec["logp_rescore"], lp))
    return merged


async def _rank_support(cfg, runs, llm):
    """Pool the runs and rank the support by the config's selection rule.
    Returns (support_list, selection_used)."""
    pooled = pool_posterior(runs)
    freqs = Counter()
    for _, seqs, _ in runs:
        freqs.update(completion_counts(seqs))

    entries = {}
    for raw in set(pooled) | set(freqs):
        entries[raw] = {"pooled_prob": float(pooled.get(raw, 0.0)),
                        "frequency": int(freqs.get(raw, 0))}

    selection = cfg["selection"]
    if selection == "rescore" and pooled:
        scores = await rescore_exact(llm, list(pooled),
                                     temperature=cfg["temperature"])
        for raw, lp in scores.items():
            entries[raw]["logp_rescore"] = float(lp)

    merged = _merge_by_text(entries)
    keyfns = {
        "rescore": lambda r: (r["logp_rescore"] is None,
                              -(r["logp_rescore"] or 0.0), -r["pooled_prob"]),
        "pooled": lambda r: -r["pooled_prob"],
        "frequency": lambda r: -r["frequency"],
    }
    support = sorted(merged.values(), key=keyfns[selection])
    for rec in support:
        rec["pooled_prob"] = round(rec["pooled_prob"], 6)
        if rec["logp_rescore"] is not None:
            rec["logp_rescore"] = round(rec["logp_rescore"], 3)
    return support, selection


async def _run_unconstrained(cfg, prompt, llm):
    """prompt_only rung: best_of independent ancestral-sampling runs."""
    _set_prompt(llm, prompt, cfg["prompt_style"])
    sampler = direct_token_sampler(llm)
    runs = []
    for seed in range(cfg["best_of"]):
        start = time.perf_counter()
        sequences = await sampler.smc(
            n_particles=cfg["particles"],
            ess_threshold=0.0,
            max_tokens=cfg["max_tokens"],
        )
        runs.append((seed, sequences, time.perf_counter() - start))
    return runs


async def execute_run(cfg, item, llm):
    """One (config, item) -> raw record dict (JSON-ready). Never raises for
    per-item content problems — those become record["error"]."""
    assert_runnable(cfg)
    prompt, prompt_mode_used, topic_used = resolve_prompt(cfg, item)
    record = {
        "item_id": item["id"],
        "source": item["source"],
        "reference": item["reference"],
        "config": dict(cfg),
        "prompt": prompt,
        "prompt_mode_used": prompt_mode_used,
        "topic_used": topic_used,
    }
    t0 = time.perf_counter()

    pipe = None
    if not cfg["grammar"]:
        runs = await _run_unconstrained(cfg, prompt, llm)
    else:
        pipe = await build_pipeline(item, cfg)
        record.update({
            "skeleton_source": pipe["skeleton_source"],
            "reference_tree": pipe["tree_str"],
            "normalized_reference": pipe["normalized"],
            # The full grammar text is ~100KB per item and rebuildable from
            # reference_tree + config; store a fingerprint to detect drift.
            "skeleton_grammar_sha256": hashlib.sha256(
                pipe["skeleton_text"].encode()).hexdigest()[:16],
            "skeleton_grammar_rules": pipe["skeleton_text"].count("\n") + 1,
            "accepts_reference": pipe["accepts_reference"],
            "trie_expressible": pipe["trie_expressible"],
        })
        if pipe["benepar_filter"] is not None:
            record["reference_selfparse_ok"] = pipe["reference_selfparse_ok"]
        if not pipe["accepts_reference"]:
            record["error"] = "skeleton_rejects_reference"
            record["total_elapsed_s"] = round(time.perf_counter() - t0, 2)
            return record
        runs = await _run_seeds(
            pipe["bool_cfg"], prompt, cfg, llm=llm, critic=pipe["critic"],
            canonical_words=pipe["canonical_words"],
            canonical_chunks=pipe["canonical_chunks"],
            leaf_fills=pipe["leaf_fills"])

    support, selection_used = await _rank_support(cfg, runs, llm)
    if pipe is not None and pipe["benepar_filter"] is not None:
        # parses/rejected count DISTINCT completed strings (cached), the
        # self-check parse included.
        record["benepar_parses"] = pipe["benepar_filter"].parses
        record["benepar_rejected"] = pipe["benepar_filter"].rejected
    record.update({
        "runs": [{
            "seed": seed,
            "log_ml": float(seqs.log_ml),
            "elapsed_s": round(elapsed, 2),
            "n_particles": len(seqs.contexts),
            "n_completed": int(sum(completion_counts(seqs).values())),
            "top_sentence": top_sentence(seqs),
            # the run's full final state, and that of every attempt it
            # discarded: per-run selections (expkit.per_run) are recomputed
            # from these, never from the pooled support
            "attempt": len(getattr(seqs, "dead_attempts", ())),
            "particles": particle_state(seqs),
            "dead_attempts": [{
                "seed": dseed,
                "log_ml": float(dseqs.log_ml),
                "elapsed_s": round(delapsed, 2),
                "n_particles": len(dseqs.contexts),
                "particles": particle_state(dseqs),
            } for dseed, dseqs, delapsed in getattr(seqs, "dead_attempts", ())],
            **({"move_stats": seqs.move_stats}
               if getattr(seqs, "move_stats", None) else {}),
            **({"slot_disagreements": seqs.slot_disagreements}
               if hasattr(seqs, "slot_disagreements") else {}),
        } for seed, seqs, elapsed in runs],
        "selection_used": selection_used,
        "support": support,
        "top1": support[0]["sentence"] if support else None,
        # support/top1 hold exactly the generated text; evaluate.py reports
        # the count of each form so older, recased records stay visible.
        "sentence_form": "generated",
        "any_completed": bool(support),
        "total_elapsed_s": round(time.perf_counter() - t0, 2),
    })
    return record
