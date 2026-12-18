"""Run specs, method presets, sweep expansion, and the sharding plan.

STDLIB ONLY — `run_exp.py --plan` calls into this before any ML environment
is active, emitting KEY=VALUE lines suitable for batch/array job schedulers.

A *sweep* (JSON file, see sweeps/) names a benchmark and a set of configs;
expansion crosses configs with benchmark items into *runs*. Each run writes
one JSON file; existing files are skipped (resume-safe). Shards are contiguous
chunks of the full deterministic run list that never cross a config boundary,
so one shard = one (model, lexicon) pair = one model load, and shard
membership is stable across resubmits (only the remaining-work filter moves).
"""

import hashlib
import itertools
import json
import re
from pathlib import Path

# ---------------------------------------------------------------------------
# Config schema. Every knob a run can vary, with its default. Sweeps override
# these; unknown keys are rejected so typos fail at plan time, not on the
# cluster. Keep values JSON-representable (they are hashed canonically).
# ---------------------------------------------------------------------------
DEFAULTS = {
    # --- method preset (applied first; explicit keys always win) ---
    "method": "full",          # prompt_only | gcd | is | smc | full
    # --- model / lexicon (shard grouping keys: never mixed within a shard) ---
    "model": "unsloth/Llama-3.2-1B",  # HF name or local path
    "lexicon": "lexicon.parsed2.json",  # built by lexicon_parsed.py (Rule 2
    #                            with the 1% share condition, 2026-09-26)
    # --- inference budget ---
    "particles": 32,
    "best_of": 6,
    "max_tokens": 60,
    "dead_run_retries": 2,     # fresh-seed retries of a run in which no
    #                            particle finished (mimic._run_seeds); 0 =
    #                            every run is exactly `particles` rollouts
    # --- SMC knobs (mimic._run_seeds passthrough) ---
    "temperature": 1.0,
    "propose_temp": None,      # temper the proposal only (DetemperCritic corrects)
    "ess_threshold": 0.0,      # 0.0 = importance sampling; >0 = SMC resampling
    #                            (every method preset overrides this; the
    #                            flagship value 0.25 lives in the full preset)
    "canonical": True,         # canonical-BPE-spelling trie + completion critic
    "lookahead_twist": False,  # Z1 prefix twist (needs canonical + ess>0).
    #                            Pre-slot-legality recipe only: redundant
    #                            under slot_legality (docs/BUG-frozen-first-
    #                            word-bait.md §9.8)
    "forced_step": False,      # exact bypass at enumerable crushed steps
    #                            (needs canonical). Pre-slot-legality recipe
    #                            only: slot_legality draws exactly at every step
    "grammar": True,           # False -> unconstrained LM sampling (prompt_only)
    "soft_structure": None,    # lambda_c for the StructuralCritic complete-twist
    "benepar_check": False,    # hard completion filter: benepar re-parse must
    #                            match the skeleton-source tree's shape
    #                            (docs/PLAN-benepar-complete-check.md;
    #                            ON via the full preset)
    "slot_legality": False,    # per-slot token legality + exact restricted
    #                            sampler (slot_legality.py; docs/BUG-frozen-
    #                            first-word-bait.md); needs canonical;
    #                            subsumes forced_step. ON via the full preset
    "move_sweeps": 0,          # block-MH moves (docs/PLAN-resample-move.md);
    #                            0 = off. 1 via the full preset (arm C of
    #                            docs/REPORT-resample-move.md)
    "move_selection": "surprisal",  # surprisal | uniform block selection
    "move_barriers": False,    # True = also move at frozen-word barriers
    #                            (arm D; did not pay for its cost)
    # --- final ranking over the pooled support ---
    "selection": "rescore",    # rescore | pooled | frequency
    # --- prompt channel (the semantic side of the decomposition) ---
    "prompt_style": "plain",   # plain | contextual | chat (mimic._set_prompt)
    "prompt_mode": "topic",    # topic | neutral  (topic falls back to neutral
    #                            when neither config nor item carries a topic)
    "topic": None,             # config-level topic override (E3 factorial)
    "prompt_template": "Write a sentence about {topic}.",
    "neutral_prompt": "Write a sentence.",
    # --- skeleton construction (the structure side) ---
    "skeleton_source": "gold_tree",  # LEGACY, ignored: there is one skeleton
    #                                  pathway (the reference's pinned/live
    #                                  parse — expkit/pipeline.py). The key
    #                                  predates every result archive, so it
    #                                  is baked into on-disk config hashes
    #                                  and must keep hashing at its stored
    #                                  value; sweeps at "gold_tree" (the
    #                                  default) may drop it freely, sweeps
    #                                  at "reparse" keep it for their hash.
    "relax_closed": False,
    "unfreeze_all": False,
    "subst_classes": True,     # corpus-evidenced substitution classes for
    #                            frozen slot types (V_SCOMP/PRON/BE_FIN/DET;
    #                            docs/PLAN-substitution-class-expansion.md).
    #                            A constraint-side key, so it applies to every
    #                            grammar rung, not just full; the V_* verb
    #                            classes need an s-tier lexicon (the default)
    #                            and silently stay frozen on plain tiers.
    "slot_audit": True,
    # --- bookkeeping ---
    "replicate": 0,            # recorded + hashed only: distinct output files
    #                            for repeat runs (torch RNG is the actual
    #                            source of cross-replicate variation)
}

# The E2 ladder (docs/PLAN-publication.md §5/E2). Presets are *defaults*: any
# key set explicitly in a sweep's base/grid/configs overrides them.
#
# gcd = locally-constrained decoding, the Outlines/SynCode-equivalent rung:
# the very same AWRS run as `is` (each IS particle is an independent sample
# from the locally-normalized constrained token distribution), but the final
# report IGNORES the importance weights — completions count by frequency and
# nothing is rescored. Killed particles (AWRS tolerance) simply never
# complete, matching GCD dead ends.
#
# full = the method (2026-09-26 recipe: slot legality + completion moves,
# no twist/forced step). It is THE single definition of the recipe: the
# mimic_neural CLI and run_depgen.py read their defaults from
# resolve_config({}). Method-side gates ride here, NOT in DEFAULTS, because
# the baseline rungs set canonical=False and mimic._run_seeds refuses
# slot_legality/moves without canonicality — and because the ladder's point
# is that the baselines lack this machinery. Sweeps written before this
# recipe declare "defaults_as_of": "2026-07-15" (see FROZEN_DEFAULTS).
# Constraint-side keys (lexicon, subst_classes) live in DEFAULTS instead so
# all grammar rungs share one constraint set and only inference varies.
METHOD_PRESETS = {
    "prompt_only": {"grammar": False, "canonical": False,
                    "selection": "frequency"},
    "gcd":         {"grammar": True, "canonical": False,
                    "ess_threshold": 0.0, "selection": "frequency"},
    "is":          {"grammar": True, "canonical": False,
                    "ess_threshold": 0.0, "selection": "pooled"},
    "smc":         {"grammar": True, "canonical": False,
                    "ess_threshold": 0.5, "selection": "pooled"},
    "full":        {"grammar": True, "canonical": True,
                    "ess_threshold": 0.25, "selection": "rescore",
                    "slot_legality": True, "move_sweeps": 1,
                    "benepar_check": True},
}

# Keys a shard may not mix (one model load / one global-LEXICON mutation per
# shard; mimic.load_lexicon mutates module state).
SHARD_GROUP_KEYS = ("model", "lexicon")

RESULTS_ROOT = "results_pub"


# Frozen snapshots of what DEFAULTS and the presets used to be, keyed by the
# date they took effect: (DEFAULTS changes, per-method preset changes). A sweep
# names one with a top-level "defaults_as_of" so its resolved configs, hashes
# and slugs never move when the live recipe changes. Never change what an
# entry resolves to: when a live default changes, add its old value to every
# entry that relied on it.
FROZEN_DEFAULTS = {
    # The twist + forced-step recipe (commit 1a27093), live until 2026-09-26.
    "2026-07-15": (
        {"model": "gpt2", "lexicon": "lexicon.T3s.json", "particles": 64,
         "best_of": 3, "move_barriers": True},
        {"full": {"lookahead_twist": True, "forced_step": True,
                  "slot_legality": False, "move_sweeps": 0,
                  "benepar_check_gap": 1.0}},
    ),
    # The 2026-09-26 recipe as run by sweeps/slotmove*.json, before the
    # re-parse check became exact (2026-09-28).
    "2026-09-26": ({}, {"full": {"benepar_check_gap": 1.0}}),
}

# Keys removed from the recipe that archived configs still carry, so their
# on-disk hashes resolve. Sweeps may set them; assert_runnable refuses any
# value other than the listed no-op ones.
# benepar_check_gap: a near-tie tolerance on the re-parse check, removed
# 2026-09-28 (the check is exact).
LEGACY_KEYS = {"benepar_check_gap": (None, 0)}


def assert_runnable(cfg):
    for key, noop in LEGACY_KEYS.items():
        if cfg.get(key) not in noop:
            raise ValueError(f"{key}={cfg[key]!r}: this option was removed; "
                             f"archived configs carrying it cannot be re-run")


def resolve_config(overrides, defaults_as_of=None):
    """DEFAULTS <- method preset <- explicit overrides; reject unknown keys.
    `defaults_as_of` resolves against a FROZEN_DEFAULTS snapshot instead of
    the live recipe."""
    unknown = set(overrides) - set(DEFAULTS) - set(LEGACY_KEYS)
    if unknown:
        raise ValueError(f"unknown config keys: {sorted(unknown)}")
    method = overrides.get("method", DEFAULTS["method"])
    if method not in METHOD_PRESETS:
        raise ValueError(f"unknown method {method!r} "
                         f"(have {sorted(METHOD_PRESETS)})")
    frozen_defaults, frozen_presets = (
        FROZEN_DEFAULTS[defaults_as_of] if defaults_as_of else ({}, {}))
    cfg = {**DEFAULTS, **frozen_defaults}
    cfg.update(METHOD_PRESETS[method])
    cfg.update(frozen_presets.get(method, {}))
    cfg.update(overrides)
    cfg["method"] = method
    return cfg


def canonical_json(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"))


# Keys that postdate the first result archives, mapped to the default each
# had WHEN INTRODUCED (frozen — do not track later default flips): a key is
# dropped from the hash while at that value, so every pre-existing config
# keeps its on-disk hash/slug. Now that the live defaults are ON (full
# preset / DEFAULTS), new configs hash these keys in; only archived-era OFF
# configs stay elided.
_HASH_ELIDE_AT_DEFAULT = {"lookahead_twist": False, "subst_classes": False,
                          "forced_step": False, "benepar_check": False,
                          "benepar_check_gap": None, "move_sweeps": 0,
                          "move_selection": "surprisal",
                          "move_barriers": True, "slot_legality": False,
                          "dead_run_retries": 2}
_MISSING = object()


# Move knobs are inert without moves; elide them then, so the move_barriers
# default flip (True -> False, 2026-09-26) leaves every moves-off hash alone.
_INERT_WITHOUT_MOVES = ("move_selection", "move_barriers")


def _at_elided_default(key, value):
    # Same type AND equal: False must not match 0, and a string parsed from
    # JSON must match the literal here (an `is` test fails on equal strings).
    ref = _HASH_ELIDE_AT_DEFAULT.get(key, _MISSING)
    return type(value) is type(ref) and value == ref


def config_hash(cfg, n=8):
    inert = _INERT_WITHOUT_MOVES if not cfg.get("move_sweeps") else ()
    cfg = {k: v for k, v in cfg.items()
           if k not in inert and not _at_elided_default(k, v)}
    return hashlib.sha1(canonical_json(cfg).encode()).hexdigest()[:n]


def _slug_part(key, value):
    if value is None:
        value = "none"
    if isinstance(value, str):
        # a path like lexicon.T3.json -> T3; a model path -> its basename
        value = Path(value).name.replace("lexicon.", "").replace(".json", "")
    text = re.sub(r"[^A-Za-z0-9.+-]+", "-", str(value)).strip("-")
    return f"{key}-{text}"


def config_slug(cfg, varying_keys):
    """Human-readable prefix from the sweep's varying dims + a hash of the
    full config, so two configs can never collide however the sweep is cut."""
    parts = [_slug_part(k, cfg[k]) for k in sorted(varying_keys) if k in cfg]
    prefix = "__".join(parts) if parts else cfg["method"]
    return f"{prefix}__{config_hash(cfg)}"


# ---------------------------------------------------------------------------
# Sweep expansion
# ---------------------------------------------------------------------------

def load_sweep(path):
    sweep = json.loads(Path(path).read_text())
    for key in ("name", "benchmark"):
        if key not in sweep:
            raise ValueError(f"sweep {path} missing required key {key!r}")
    return sweep


def sweep_configs(sweep):
    """Expand a sweep's `base` + (`grid` | `configs`) into resolved configs.

    Returns a list of (slug, config) with slugs unique. `grid` is a cartesian
    product over lists; `configs` is an explicit list of override dicts (each
    merged over `base`). Exactly one of the two may be present (grid may be
    empty/absent with configs absent too -> the single `base` config).
    """
    base = sweep.get("base", {})
    grid = sweep.get("grid", {})
    explicit = sweep.get("configs")
    if grid and explicit:
        raise ValueError("sweep has both 'grid' and 'configs'; pick one")

    entries = []
    if explicit:
        varying = set().union(*(set(c) for c in explicit)) if explicit else set()
        for over in explicit:
            entries.append(({**base, **over}, varying))
    else:
        keys = sorted(grid)
        varying = set(keys)
        for values in itertools.product(*(grid[k] for k in keys)) if keys else [()]:
            over = dict(zip(keys, values))
            entries.append(({**base, **over}, varying))

    out, seen = [], set()
    for over, varying in entries:
        cfg = resolve_config(over, sweep.get("defaults_as_of"))
        slug = config_slug(cfg, varying)
        if slug in seen:
            raise ValueError(f"duplicate config in sweep (slug {slug})")
        seen.add(slug)
        out.append((slug, cfg))
    return out


def select_items(items, spec):
    """Apply a sweep's `items` filter: null (all), {"limit": N},
    {"ids": [...]}, or {"stride": K} (every Kth — cheap diverse subsets)."""
    if not spec:
        return items
    if "ids" in spec:
        wanted = set(spec["ids"])
        return [it for it in items if it["id"] in wanted]
    out = items
    if "stride" in spec:
        out = out[:: spec["stride"]]
    if "limit" in spec:
        out = out[: spec["limit"]]
    return out


# ---------------------------------------------------------------------------
# The plan: runs -> shards -> remaining work
# ---------------------------------------------------------------------------

def run_path(results_root, sweep_name, slug, item_id):
    return Path(results_root) / sweep_name / slug / "items" / f"{item_id}.json"


def expand_runs(sweep, items):
    """The full deterministic run list: configs (sweep order) x items
    (benchmark order). Each run: (slug, cfg, item)."""
    items = select_items(items, sweep.get("items"))
    return [(slug, cfg, item)
            for slug, cfg in sweep_configs(sweep)
            for item in items]


def make_shards(runs, items_per_shard):
    """Chunk the run list into shards that never cross a config boundary
    (=> constant (model, lexicon) within a shard). Returns a list of lists
    of run-list indices."""
    shards, current, current_slug = [], [], None
    for idx, (slug, _cfg, _item) in enumerate(runs):
        if slug != current_slug or len(current) >= items_per_shard:
            if current:
                shards.append(current)
            current, current_slug = [], slug
        current.append(idx)
    if current:
        shards.append(current)
    return shards


def plan(sweep, items, results_root=RESULTS_ROOT, items_per_shard=8):
    """Everything the submit script and the shard runner need, derived
    deterministically from (sweep, benchmark, items_per_shard). The
    remaining-work filter consults the filesystem at call time."""
    runs = expand_runs(sweep, items)
    shards = make_shards(runs, items_per_shard)
    remaining_by_shard = []
    for shard in shards:
        rem = [i for i in shard
               if not run_path(results_root, sweep["name"], runs[i][0],
                               runs[i][2]["id"]).exists()]
        remaining_by_shard.append(rem)
    return {
        "sweep_name": sweep["name"],
        "output_root": str(Path(results_root) / sweep["name"]),
        "runs": runs,
        "shards": shards,
        "remaining_by_shard": remaining_by_shard,
        "num_shards": len(shards),
        "remaining_items": sum(len(r) for r in remaining_by_shard),
        "shards_with_work": [i for i, r in enumerate(remaining_by_shard) if r],
        "configs": sorted({slug for slug, _, _ in runs}),
    }
