"""Structure-mimicking sentence generation for language learners.

Given a reference sentence and a prompt, generate a novel sentence that
answers the prompt while reusing the reference's internal parse structure
(everything above the leaves).

Pipeline:
  1. Parse the reference with a hand-written English grammar (lark's Earley
     parser, ambiguity='explicit', so we get the full parse forest).
  2. Walk the forest and emit a "skeleton" grammar: one fresh nonterminal per
     forest node, each with exactly the rule expansion the reference used.
     Lexical categories (N_SG, TV_PAST, ...) at the leaves are left as-is, so
     any word of the right category fits; function words baked into rules
     ("that", "to", commas) stay fixed — they are part of the structure.
     This is the Billot-Lang "parse forest as grammar" construction with
     relaxed leaves. Ambiguous references keep all their skeletons.
  3. Run the skeleton through the usual genlm-control pipeline: BoolCFG +
     AWRS + prompt-seeded GPT-2. The LLM supplies plausibility (and topical
     fit to the prompt); the skeleton supplies the syntax.

The skeleton grammar generates a structurally finite language (its derivation
shape is exactly the reference's), so generation always terminates.

Run:  .venv/bin/python mimic.py
      .venv/bin/python mimic.py --reference "..." --prompt "..." --show-grammar
"""

import argparse
import asyncio
import json
import os
import re
import time
import warnings
from pathlib import Path

# llamppl's resample check computes np.log(ess_threshold); at our default of
# 0.0 (resampling disabled) that is log(0) by construction, not an error.
warnings.filterwarnings(
    "ignore", message="divide by zero encountered in log",
    category=RuntimeWarning, module=r"llamppl\.inference\.smc_standard")

# transformers emits several benign WARNING-level notices while loading the
# model and its tokenizer: the torch_dtype->dtype deprecation, the legacy
# past_key_values cache, and the T5 slow/fast-tokenizer advisories benepar
# triggers. These are logging records, not `warnings`, so filterwarnings can't
# touch them — raise the transformers logger to ERROR instead. Done here, next
# to make_llm (the one point every entry path loads a model through), so plain
# mimic.py, run_depgen and expkit stay quiet too.
from transformers.utils import logging as _transformers_logging
_transformers_logging.set_verbosity_error()

import lark
from genlm.control import AWRS, BoolCFG, PromptedLLM
from genlm.control.potential.base import Potential
from genlm.control.sampler.sequence import Sequences

import genlm_compat  # noqa: F401  (fixes loading models with fast-only tokenizers)
import trie_fsa  # noqa: F401  (linear-time compile for word-list terminals)
from canonicality import (CanonicalChunkTrie, CanonicalComplete,
                          ForcedStepAWRS, LookaheadTwist, chunk_strings)
from expkit.specs import resolve_config

LEXICON_PATH = Path(__file__).parent / "lexicon.json"

# --------------------------------------------------------------------------
# Lexicon. Verb tuples are (base, third_sg, past, gerund); the base form
# doubles as the plural/non-3sg present and the infinitive after modals.
# --------------------------------------------------------------------------

NOUNS = [  # (singular, plural)
    ("cat", "cats"), ("dog", "dogs"), ("bird", "birds"), ("wizard", "wizards"),
    ("child", "children"), ("robot", "robots"), ("dragon", "dragons"),
    ("teacher", "teachers"), ("garden", "gardens"), ("river", "rivers"),
    ("book", "books"), ("song", "songs"), ("house", "houses"), ("door", "doors"),
    ("wave", "waves"), ("beach", "beaches"), ("boat", "boats"), ("shell", "shells"),
    ("cloud", "clouds"), ("star", "stars"), ("sun", "suns"), ("moon", "moons"),
    ("tree", "trees"), ("flower", "flowers"), ("mountain", "mountains"),
    ("road", "roads"), ("city", "cities"), ("friend", "friends"),
    ("student", "students"), ("artist", "artists"), ("sailor", "sailors"),
    ("kite", "kites"), ("castle", "castles"), ("storm", "storms"),
    ("lantern", "lanterns"), ("window", "windows"), ("table", "tables"),
    ("roof", "roofs"), ("ocean", "oceans"), ("island", "islands"),
    ("horse", "horses"), ("fox", "foxes"), ("rabbit", "rabbits"),
    ("whale", "whales"), ("seagull", "seagulls"), ("umbrella", "umbrellas"),
    ("towel", "towels"), ("picnic", "picnics"), ("breeze", "breezes"),
]

BARE_NOUNS = [  # mass/event nouns usable without a determiner ("after work")
    "work", "school", "summer", "winter", "spring", "autumn", "dinner",
    "lunch", "breakfast", "sunset", "sunrise", "midnight", "noon", "dawn",
    "dusk", "rain", "music", "class", "practice",
]

PROPER = ["Alice", "Bob", "Kai", "Luna", "Maria", "Sam"]

ADJECTIVES = [
    "big", "small", "happy", "sleepy", "curious", "old", "young", "quiet",
    "clever", "brave", "golden", "strange", "warm", "cold", "bright", "dark",
    "gentle", "wild", "tiny", "lazy", "cheerful", "salty", "sandy", "blue",
    "green", "red", "soft", "loud",
]

ADVERBS = [
    "quietly", "quickly", "slowly", "today", "often", "again", "gently",
    "happily", "together", "everywhere",
]

PREPOSITIONS = [
    "near", "behind", "with", "in", "on", "under", "beside", "above",
    "across", "along", "around", "toward",
]

INTRO_PREPOSITIONS = ["after", "during", "before", "at", "in"]

VERBS_INTRANS = [
    ("sleep", "sleeps", "slept", "sleeping"),
    ("run", "runs", "ran", "running"),
    ("sing", "sings", "sang", "singing"),
    ("wait", "waits", "waited", "waiting"),
    ("smile", "smiles", "smiled", "smiling"),
    ("jump", "jumps", "jumped", "jumping"),
    ("dance", "dances", "danced", "dancing"),
    ("laugh", "laughs", "laughed", "laughing"),
    ("swim", "swims", "swam", "swimming"),
    ("play", "plays", "played", "playing"),
    ("shine", "shines", "shone", "shining"),
    ("fall", "falls", "fell", "falling"),
    ("drift", "drifts", "drifted", "drifting"),
    ("sparkle", "sparkles", "sparkled", "sparkling"),
    ("crash", "crashes", "crashed", "crashing"),
    ("rest", "rests", "rested", "resting"),
    ("fly", "flies", "flew", "flying"),
    ("float", "floats", "floated", "floating"),
    ("splash", "splashes", "splashed", "splashing"),
    ("wander", "wanders", "wandered", "wandering"),
]

VERBS_TRANS = [
    ("see", "sees", "saw", "seeing"),
    ("chase", "chases", "chased", "chasing"),
    ("like", "likes", "liked", "liking"),
    ("follow", "follows", "followed", "following"),
    ("find", "finds", "found", "finding"),
    ("watch", "watches", "watched", "watching"),
    ("help", "helps", "helped", "helping"),
    ("love", "loves", "loved", "loving"),
    ("carry", "carries", "carried", "carrying"),
    ("build", "builds", "built", "building"),
    ("hold", "holds", "held", "holding"),
    ("visit", "visits", "visited", "visiting"),
    ("draw", "draws", "drew", "drawing"),
    ("paint", "paints", "painted", "painting"),
    ("read", "reads", "read", "reading"),
    ("climb", "climbs", "climbed", "climbing"),
]

VERBS_DITRANS = [  # (base, third_sg, past)
    ("give", "gives", "gave"),
    ("show", "shows", "showed"),
    ("send", "sends", "sent"),
    ("bring", "brings", "brought"),
]

VERBS_PERCEPTION = [  # take NP + gerund complements: "saw a cat sleeping"
    ("see", "sees", "saw"),
    ("watch", "watches", "watched"),
    ("hear", "hears", "heard"),
    ("notice", "notices", "noticed"),
    ("find", "finds", "found"),
]


def build_lexicon():
    lex = {
        # "a"/"an" are both allowed everywhere the grammar can't do
        # phonological selection; the LLM reweighting picks the right one.
        "DET_SG": ["the", "a", "an", "every", "each", "any", "no", "another",
                   "this", "that"],
        "DET_PL": ["the", "some", "these", "those", "many", "two", "three"],
        "POSS_DET": ["my", "your", "his", "her", "its", "our", "their"],
        "N_SG": [sg for sg, _ in NOUNS],
        "N_PL": [pl for _, pl in NOUNS],
        "N_BARE": BARE_NOUNS,
        "PROP": PROPER,
        "PRON_SG": ["she", "he", "it"],
        # Non-third-singular subject pronouns share plural verb forms ("you
        # sleep", "you are"). "I" slightly overgenerates with the copula
        # ("I are"), but GPT-2's reweighting makes that essentially never win.
        "PRON_N3SG": ["they", "we", "I", "you"],
        "PRON_OBJ": ["me", "you", "her", "him", "it", "them", "us"],
        "ADJ": ADJECTIVES,
        "ADV": ADVERBS,
        "P": PREPOSITIONS,
        "P_INTRO": INTRO_PREPOSITIONS,
        "IV_PL": [v[0] for v in VERBS_INTRANS],
        "IV_SG": [v[1] for v in VERBS_INTRANS],
        "IV_PAST": [v[2] for v in VERBS_INTRANS],
        "TV_PL": [v[0] for v in VERBS_TRANS],
        "TV_SG": [v[1] for v in VERBS_TRANS],
        "TV_PAST": [v[2] for v in VERBS_TRANS],
        "DV_PL": [v[0] for v in VERBS_DITRANS],
        "DV_SG": [v[1] for v in VERBS_DITRANS],
        "DV_PAST": [v[2] for v in VERBS_DITRANS],
        "PV_PL": [v[0] for v in VERBS_PERCEPTION],
        "PV_SG": [v[1] for v in VERBS_PERCEPTION],
        "PV_PAST": [v[2] for v in VERBS_PERCEPTION],
        "GERUND": sorted({v[3] for v in VERBS_INTRANS + VERBS_TRANS}),
        "MODAL": ["can", "will", "might", "must"],
        "COP_SG": ["is", "was"],
        "COP_PL": ["are", "were"],
        "DEG": ["very", "too", "so", "quite", "rather", "extremely"],
        "NEG": ["not", "never"],
        "WH": ["who", "what", "where", "when", "why", "how"],
        # do-support split by subject agreement; "did" works with both.
        "AUX_DO_SG": ["does", "did"],
        "AUX_DO_PL": ["do", "did"],
    }
    return lex


# Prefer the corpus-derived lexicon (see lexicon_parsed.py) when it exists;
# the hand lexicon above stays as a self-contained fallback. Other lexicons
# load via load_lexicon() / --lexicon / the MIMIC_LEXICON environment
# variable.
#
# LEXICON_META is the loaded file's `meta` block and LEXICON_SOURCE its path.
# mimic_neural.category_words refuses to resolve a word list unless the meta
# says the file was built by lexicon_parsed.py, so the parse-tree slot rules
# can never be paired with a pre-2026-09 hand/spaCy lexicon (the old rules and
# their lexicons stay reproducible at git tag `pre-parsed-lexicon`). This
# import-time load is harmless for that reason: nothing resolves a list from
# it until something calls category_words.
LEXICON_META = {}
LEXICON_SOURCE = None

if LEXICON_PATH.exists():
    _default_lexicon = json.loads(LEXICON_PATH.read_text())
    LEXICON = _default_lexicon["categories"]
    LEXICON_META = _default_lexicon.get("meta") or {}
    LEXICON_SOURCE = str(LEXICON_PATH)
else:
    LEXICON = build_lexicon()


def load_lexicon(path):
    """Switch to another lexicon. Mutates LEXICON in place so modules holding
    a reference (mimic_neural) see the change, records the file's `meta` and
    path, and recomputes the hand grammar that embeds the terminal lists.

    The hand grammar (STRUCTURE + lexicon_lark) is rebuilt only when the
    loaded file carries every category STRUCTURE's terminals name (DET_SG,
    N_SG, IV_SG, ...). A parsed-corpus lexicon carries none of them — it is
    built for the parse-tree slot types — so FULL_GRAMMAR is left at whatever
    the default lexicon produced; only mimic.py's own hand-grammar mode uses
    it."""
    global FULL_GRAMMAR, LEXICON_META, LEXICON_SOURCE
    data = json.loads(Path(path).read_text())
    LEXICON.clear()
    LEXICON.update(data["categories"])
    LEXICON_META = data.get("meta") or {}
    LEXICON_SOURCE = str(path)
    if STRUCTURE_CATEGORIES <= set(LEXICON):
        FULL_GRAMMAR = STRUCTURE + "\n" + lexicon_lark()

# --------------------------------------------------------------------------
# Grammar structure. Same conventions as before: every word terminal carries
# a leading space; recursion is stratified (PPs and relative clauses bottom
# out at unmodified "core" NPs). New for this script: optional sentence-
# initial PP ("after work,"), perception verbs with gerund complements
# ("saw a cat sleeping on the roof"), and first-person pronouns.
# --------------------------------------------------------------------------

STRUCTURE = r"""
start: intro? sent "."
     | intro? imperative "."

intro: P_INTRO (N_BARE | obj_c) ","

imperative: " please"? imp_vp
imp_vp: vbase | PV_PL obj vg | " be" pred

sent: clause
    | clause ", and" clause
    | clause ", but" clause

clause: subj_sg vp_sg
      | subj_pl vp_pl
      | subj vp_past

subj: subj_sg | subj_pl
subj_sg: np_sg | PRON_SG
subj_pl: np_pl | PRON_N3SG

np_sg: np_sg_core (pp | rel_sg)?
     | PROP
np_pl: np_pl_core (pp | rel_pl)?
np_sg_core: (DET_SG | POSS_DET) nom_sg
np_pl_core: (DET_PL | POSS_DET) nom_pl
nom_sg: amod* N_SG
nom_pl: amod* N_PL
amod: DEG? ADJ

obj: np_sg | np_pl | PRON_OBJ
obj_c: np_sg_core | np_pl_core | PROP | PRON_OBJ

pp: P obj_c

rel_sg: " that" vp_sg_i
      | " that" rel_gap
rel_pl: " that" vp_pl_i
      | " that" rel_gap
rel_gap: subj_c_sg TV_SG | subj_c_pl TV_PL | subj_c TV_PAST
subj_c: subj_c_sg | subj_c_pl
subj_c_sg: np_sg_core | PROP | PRON_SG
subj_c_pl: np_pl_core | PRON_N3SG

vp_sg: IV_SG advp? pp?
     | TV_SG obj advp?
     | DV_SG obj " to" obj
     | DV_SG obj obj
     | PV_SG obj vg
     | COP_SG pred
     | COP_SG NEG pred
     | AUX_DO_SG NEG vbase
     | vp_modal
vp_pl: IV_PL advp? pp?
     | TV_PL obj advp?
     | DV_PL obj " to" obj
     | DV_PL obj obj
     | PV_PL obj vg
     | COP_PL pred
     | COP_PL NEG pred
     | AUX_DO_PL NEG vbase
     | vp_modal
vp_past: IV_PAST advp? pp?
       | TV_PAST obj advp?
       | DV_PAST obj " to" obj
       | DV_PAST obj obj
       | PV_PAST obj vg

vp_modal: MODAL vb | MODAL NEG vb
vb: vbase | " be" pred

vbase: IV_PL advp? pp?
     | TV_PL obj advp?
     | DV_PL obj " to" obj
     | DV_PL obj obj

vp_sg_i: IV_SG advp? pp? | TV_SG obj_c advp? | COP_SG pred | MODAL vb_i
vp_pl_i: IV_PL advp? pp? | TV_PL obj_c advp? | COP_PL pred | MODAL vb_i
vb_i: IV_PL advp? pp? | TV_PL obj_c advp? | " be" pred

vg: GERUND (pp | obj_c)?

advp: DEG? ADV

pred: adjp | pp
adjp: apred (" and" apred)?
apred: DEG? ADJ
"""


def lexicon_lark(categories=None):
    """Render lexical categories as lark terminal definitions."""
    lines = []
    for cat, words in LEXICON.items():
        if categories is not None and cat not in categories:
            continue
        alts = " | ".join(json.dumps(" " + w) for w in words)
        lines.append(f"{cat}: {alts}")
    return "\n".join(lines)


# Terminal names STRUCTURE references — the categories the hand grammar needs
# a lexicon to supply (load_lexicon rebuilds FULL_GRAMMAR only when they are
# all present).
STRUCTURE_CATEGORIES = set(re.findall(r"\b[A-Z][A-Z0-9_]*\b", STRUCTURE))

FULL_GRAMMAR = STRUCTURE + "\n" + lexicon_lark()

if os.environ.get("MIMIC_LEXICON"):
    load_lexicon(os.environ["MIMIC_LEXICON"])

# --------------------------------------------------------------------------
# Reference parsing
# --------------------------------------------------------------------------


def parse_reference(text):
    """Parse the reference sentence; returns (forest, normalized_text)."""
    parser = lark.Lark(
        FULL_GRAMMAR,
        start="start",
        parser="earley",
        ambiguity="explicit",  # return the full parse forest
        keep_all_tokens=True,  # keep function words like " that" and ","
        lexer="dynamic_complete",  # try all tokenizations (terminals overlap)
    )
    text = text.strip()
    if not text.endswith("."):
        text += "."
    candidates = [" " + text]
    if text[0].isupper():  # sentence-initial capital -> grammar is lowercase
        candidates.append(" " + text[0].lower() + text[1:])
    for candidate in candidates:
        try:
            return parser.parse(candidate), candidate
        except lark.exceptions.LarkError:
            continue

    known = {w.lower() for words in LEXICON.values() for w in words}
    known |= {"that", "to", "and", "but", "be", "i", "please"}
    oov = sorted(
        {w for w in re.findall(r"[A-Za-z]+", text) if w.lower() not in known}
    )
    msg = f"Could not parse reference: {text!r}\n"
    if oov:
        msg += f"Words not in the lexicon: {', '.join(oov)}"
    else:
        msg += "All words are known, so the sentence's structure is not covered by the grammar."
    raise SystemExit(msg)


# --------------------------------------------------------------------------
# Skeleton grammar extraction (parse forest -> new lark grammar)
# --------------------------------------------------------------------------


def build_skeleton_grammar(forest):
    """Turn a lark parse forest into a lark grammar over the same skeleton.

    Each forest node becomes a fresh nonterminal with exactly the expansion
    the reference used. Tokens of a lexical category become a reference to
    that category's terminal (leaf left unconstrained); other tokens (function
    words, punctuation) are frozen as literals. `_ambig` nodes become
    alternatives of one nonterminal — the shared-forest choice point.
    """
    rules = {}  # name -> list of alternative RHS strings
    used_categories = set()

    def emit(name, rhs):
        alts = rules.setdefault(name, [])
        if rhs not in alts:
            alts.append(rhs)

    def visit(node, path):
        """Emit rules for `node`; return the symbol that stands for it."""
        if isinstance(node, lark.Token):
            if node.type in LEXICON:
                used_categories.add(node.type)
                return node.type
            return json.dumps(node.value)  # frozen function word / punctuation
        if node.data == "_ambig":
            name = f"{node.children[0].data}__{path}"
            for j, alt in enumerate(node.children):
                rhs = " ".join(
                    visit(c, f"{path}_a{j}_{i}") for i, c in enumerate(alt.children)
                )
                emit(name, rhs)
            return name
        name = f"{node.data}__{path}"
        rhs = " ".join(visit(c, f"{path}_{i}") for i, c in enumerate(node.children))
        emit(name, rhs)
        return name

    # The root may itself be an _ambig over complete parses.
    root_alts = forest.children if forest.data == "_ambig" else [forest]
    for j, alt in enumerate(root_alts):
        rhs = " ".join(visit(c, f"{j}_{i}") for i, c in enumerate(alt.children))
        emit("start", rhs)

    # LarkStuff requires the `start` rule to be the first definition.
    lines = []
    for name in sorted(rules, key=lambda n: n != "start"):
        lines.append(f"{name}: " + "\n    | ".join(rules[name]))
    return "\n".join(lines) + "\n" + lexicon_lark(used_categories), len(root_alts)


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------

PROMPT_TEMPLATE = "{prompt}\nOne sentence:"

# --contextual: frame the prompt as text to continue rather than an instruction
# to answer. The model sees "Continue the following text:" then the prompt
# verbatim and generates the continuation directly (the skeleton still forces a
# single reference-shaped sentence). Useful when the prompt is itself the
# opening of the passage rather than a task description.
CONTEXT_TEMPLATE = "Continue the following text:\n{prompt}"

# For instruct models (--chat): wrap the request in the model's own chat
# template so it sees the format it was tuned on. The grammar still forces a
# single sentence; this system line only steers style and topicality.
CHAT_SYSTEM = "You reply with a single vivid, descriptive sentence and nothing else."


def _set_prompt(llm, prompt, style="plain"):
    """Install the fixed prompt on `llm`.

    style="plain" uses the completion template ("<prompt>\\nOne sentence:").
    style="contextual" frames the prompt as text to continue
    ("Continue the following text:\\n<prompt>"). Both are plain completion
    prompts. style="chat" formats the request with the model's own chat template
    and sets prompt_ids straight from apply_chat_template(tokenize=True): that
    carries the correct special tokens (a single BOS, the role headers, the
    opened assistant turn) and avoids the double BOS that set_prompt_from_str ->
    tokenizer.encode would stack on top of the template's own <|begin_of_text|>.
    """
    prompt = prompt.strip()
    if style == "plain":
        llm.set_prompt_from_str(PROMPT_TEMPLATE.format(prompt=prompt))
        return
    if style == "contextual":
        llm.set_prompt_from_str(CONTEXT_TEMPLATE.format(prompt=prompt))
        return
    if style != "chat":
        raise ValueError(f"unknown prompt style {style!r}")
    tok = llm.model.tokenizer
    if not getattr(tok, "chat_template", None):
        raise SystemExit(
            "--chat was given but this model's tokenizer has no chat template; "
            "rerun without --chat to use the plain completion prompt."
        )
    messages = [
        {"role": "system", "content": CHAT_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    llm.prompt_ids = tok.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True
    )


class DetemperCritic(Potential):
    """Twisted-SMC critic that moves the run's target from the proposal temperature
    back to `target_temperature`:

      complete(x) -> log p_T_target(x + eos) - log p_T_proposal(x + eos)
      prefix(x)   -> 0.0

    Why it exists: the LLM enters AWRS as the *proposal*, so a particle's weight
    never contains the probability of the tokens it happened to pick (that ratio
    cancels in target/proposal); sampling at T > 1 therefore flattens the target
    itself, not just exploration. This critic puts the target-temperature LM back
    into the final weights while leaving exploration tempered: `prefix` stays 0 so
    mid-run resampling doesn't re-collapse the tempered diversity, and the full
    correction lands at EOS, flowing into log_ml and pooling. Proposal-only
    tempering can add weight variance but cannot bias the posterior.

    Token-level (same vocab as `llm`): it scores the sampler's actual token ids,
    so the correction cancels the proposal's tempering exactly — no retokenization.
    Corrections are cached per token sequence (resampled clones share entries).
    """

    def __init__(self, llm, target_temperature=1.0):
        self.hot = llm  # the sampler's proposal-tempered view; shares the backend
        self.cold = llm.spawn(temperature=target_temperature)
        self._cache = {}
        super().__init__(list(llm.vocab), token_type=llm.token_type, eos=llm.eos)

    async def complete(self, context):
        key = tuple(context)
        if key not in self._cache:
            self._cache[key] = (await self.cold.complete(context)
                                - await self.hot.complete(context))
        return self._cache[key]

    async def prefix(self, context):
        return 0.0


def make_llm(model, prompt=None, style="plain", temperature=1.0):
    """Build the PromptedLLM once so callers can share it across cases and
    reuse it for exact rescoring (`rescore_exact`) without a second model load."""
    llm = PromptedLLM.from_name(model, backend="hf", eos_byte_strings=[b"\n"],
                                temperature=temperature)
    if prompt is not None:
        _set_prompt(llm, prompt, style)
    return llm


def _canonical_critic(llm):
    """The canonicality critic for `llm`, built once and cached on the
    instance (its check cache then persists across cases in a batch)."""
    if not hasattr(llm, "_canonical"):
        llm._canonical = CanonicalComplete(llm)
    return llm._canonical


# Extra attempts (fresh sampler seed each) granted to a run in which every
# particle died before completing a sentence; see the dead-ends note in
# _run_seeds. 2 retries drive P(slot stays dead) from p to p^3. The default
# of the `dead_run_retries` config key (expkit.specs), kept here for callers
# whose settings predate it.
_DEAD_RUN_RETRIES = 2


async def _run_seeds(cfg, prompt, settings, *, llm=None, critic=None,
                     canonical_words=(), canonical_chunks=(), leaf_fills=None):
    """Run SMC settings["best_of"] times (fresh sampler seed each); return
    the runs as a list of (seed, sequences, elapsed_seconds).

    `settings` is a resolved expkit config (expkit.specs.resolve_config): the
    one definition of the inference recipe, shared by the harness, the
    mimic_neural CLI and run_depgen. Keys read here: model, particles,
    max_tokens, best_of, prompt_style, temperature, propose_temp,
    ess_threshold, canonical, slot_legality, lookahead_twist, forced_step,
    move_sweeps, move_selection, move_barriers, dead_run_retries.

    The LLM and the coerced grammar `cfg` are built once and reused across
    seeds; only the sampler is fresh per run. Every run targets the same
    LLM x grammar product with the same particle count, so the runs are
    i.i.d. replicates, which is what makes them poolable (POOLING.md).

    ess_threshold: 0 = pure importance sampling. Resampling clones lineages
    on weight noise and costs diversity (the 2026-07-09 depgen probes: at 0.5,
    64-particle runs collapsed to 1-2 distinct sentences), but wide open
    slots need it to recycle particles trapped on bait paths; the recipe
    uses 0.25.

    canonical=True restricts the run to canonical BPE spellings, the
    distribution rescore_exact scores (canonicality.py). Without
    slot_legality it composes a CanonicalChunkTrie into the AWRS condition,
    built over the lexicon plus `canonical_words` and `canonical_chunks`
    (canonicality.chunk_strings of the reference; REQUIRED so frozen
    out-of-lexicon words stay spellable). Either way a CanonicalComplete
    critic is the exact completion-time backstop.

    slot_legality=True (slot_legality.py; docs/BUG-frozen-first-word-bait.md)
    replaces the global chunk trie with per-slot tries built from
    `leaf_fills` (skeleton_from_tree's side output; required), and AWRS with
    SlotSampler: every token is drawn from the LM restricted to the exact
    legal set of the current slot, weight = that set's mass. No bait token
    can be drawn. It subsumes forced_step and makes lookahead_twist
    redundant (both are the pre-slot-legality recipe).

    lookahead_twist=True: a prefix twist by the next step's legal mass, so
    ESS resampling prunes bait lineages one token early. It only steers
    resampling (completed weights, log_ml, pooling and rescoring are
    untouched) and is inert at ess_threshold=0. forced_step=True: exact
    draw at small, crushed legal sets (canonicality.ForcedStepAWRS).

    move_sweeps > 0 (docs/PLAN-resample-move.md) adds block
    Metropolis-Hastings moves at completion (and at frozen-word barriers if
    move_barriers). The run goes through smc_moves; weights are unchanged,
    so pooling and rescoring are untouched. Each run's Sequences carries
    `move_stats`. Needs canonical=True, `leaf_fills` and temperature 1.

    Dead runs (every particle died) are retried with a fresh seed up to
    settings["dead_run_retries"] times; retries use seed slot + attempt*best_of,
    disjoint from every first-attempt seed. The discarded attempts ride on
    the kept run's Sequences as `dead_attempts`, a list of
    (seed, sequences, elapsed).

    `llm`, if given, is reused (the prompt is re-installed); the caller then
    owns its temperature. `critic`, if given, is a byte-level Potential
    (e.g. structural_score.StructuralCritic) passed to smc as a twisted-SMC
    critic. propose_temp tempers only the proposal; a DetemperCritic keeps
    the target at `temperature`.
    """
    model = settings["model"]
    n_particles = settings["particles"]
    max_tokens = settings["max_tokens"]
    best_of = settings["best_of"]
    dead_run_retries = settings.get("dead_run_retries", _DEAD_RUN_RETRIES)
    style = settings["prompt_style"]
    temperature = settings["temperature"]
    propose_temp = settings["propose_temp"]
    ess_threshold = settings["ess_threshold"]
    canonical = settings["canonical"]
    slot_legality = settings["slot_legality"]
    lookahead_twist = settings["lookahead_twist"]
    forced_step = settings["forced_step"]
    moves = ({"sweeps": settings["move_sweeps"],
              "selection": settings["move_selection"],
              "barriers": settings["move_barriers"]}
             if settings["move_sweeps"] > 0 else None)
    if (slot_legality or moves) and (not canonical or leaf_fills is None):
        raise ValueError("slot_legality and moves require canonical=True and "
                         "leaf_fills (skeleton_from_tree's side output)")
    if (lookahead_twist or forced_step) and not canonical:
        raise ValueError("lookahead_twist/forced_step require canonical=True "
                         "(they enumerate the canonical chunk trie)")
    if moves is not None and (
            (propose_temp is not None and propose_temp != 1.0)
            or temperature != 1.0):
        raise ValueError("moves need temperature 1 (the move target is the "
                         "sampler's own LM x condition x critic)")
    if llm is None:
        llm = make_llm(model, temperature=temperature if propose_temp is None
                       else propose_temp)
    _set_prompt(llm, prompt, style)
    coerced = cfg.coerce(llm, f=b"".join)
    critic_c = critic.coerce(llm, f=b"".join) if critic is not None else None
    slot_tries = None
    if moves is not None or slot_legality:
        from resample_move import SlotTries
        slot_tries = SlotTries.build(leaf_fills, llm.model.tokenizer)
    if canonical and slot_legality:
        from slot_legality import SlotLegality, SlotTwist
        legality = SlotLegality(llm, slot_tries)
        coerced = coerced * legality
        cc = _canonical_critic(llm)
        critic_c = cc if critic_c is None else critic_c * cc
        twist = SlotTwist(llm, legality)
        if lookahead_twist:
            if ess_threshold == 0:
                print("warning: lookahead_twist is inert at ess_threshold=0 "
                      "(genlm applies critics only at completion there)")
            critic_c = critic_c * twist
    elif canonical:
        words = {w for ws in LEXICON.values() for w in ws} | set(canonical_words)
        tries = getattr(llm, "_canonical_tries", None)
        if tries is None:
            tries = llm._canonical_tries = {}
        key = (id(cfg), frozenset(words), frozenset(canonical_chunks))
        if key not in tries:
            # A new key means a new case: stale entries can never hit again
            # (the key embeds id(cfg)) yet pin their whole byte-CFG + trie,
            # which grows multi-GB per case in batch loops (E1 shard OOMs).
            # The cache only exists for cross-seed reuse within one case.
            tries.clear()
            # The trie's chunk-legality probes call byte_cfg.complete()/
            # prefix() in a loop; hand it the PLAIN grammar. A completion
            # wrapper (reparse_check.StructureFiltered `.inner`) must gate
            # only the sampler's condition — inside the trie its benepar
            # verdict would corrupt the legal sets and run a parser per
            # probe string.
            tries[key] = CanonicalChunkTrie(llm, words, canonical_chunks,
                                            byte_cfg=getattr(cfg, "inner",
                                                             cfg))
        coerced = coerced * tries[key]
        cc = _canonical_critic(llm)
        critic_c = cc if critic_c is None else critic_c * cc
        # One LookaheadTwist instance serves both roles: the resampling
        # critic (lookahead_twist) and the forced-step sampler's legal-set
        # enumerator — sharing its per-context cache so a step both touch
        # costs one enumeration. forced_step works at ess_threshold=0 too
        # (it acts in the sampler, not through resampling).
        twist = (LookaheadTwist(llm, tries[key])
                 if (lookahead_twist or forced_step) else None)
        if lookahead_twist:
            if ess_threshold == 0:
                print("warning: lookahead_twist is inert at ess_threshold=0 "
                      "(genlm applies critics only at completion there)")
            critic_c = critic_c * twist
    if propose_temp is not None and propose_temp != temperature:
        detemper = DetemperCritic(llm, target_temperature=temperature)
        critic_c = detemper if critic_c is None else critic_c * detemper

    if moves is not None:
        from resample_move import HFScorer
        if getattr(llm, "_hf_scorer", None) is None:
            llm._hf_scorer = HFScorer(llm)

    runs = []
    if best_of > 1:
        print(f"\nbest-of-{best_of} runs (seed: log_ml  elapsed  top sentence):")
    for slot in range(best_of):
        dead_attempts = []
        for attempt in range(dead_run_retries + 1):
            seed = slot + attempt * best_of
            if slot_legality:
                from slot_legality import SlotSampler
                sampler = SlotSampler(llm, coerced, twist, seed=seed)
            elif forced_step:
                sampler = ForcedStepAWRS(llm, coerced, twist, seed=seed)
            else:
                sampler = AWRS(llm, coerced, seed=seed)
            start = time.perf_counter()
            dis0 = twist.disagreements if slot_legality else 0
            if moves is None:
                sequences = await sampler.smc(
                    n_particles=n_particles,
                    ess_threshold=ess_threshold,
                    max_tokens=max_tokens,
                    critic=critic_c,
                )
            else:
                sequences = await _smc_with_moves(
                    llm, sampler, coerced, critic_c, slot_tries, moves,
                    n_particles, ess_threshold, max_tokens, seed)
            elapsed = time.perf_counter() - start
            if slot_legality:
                # tokens the slot tries admitted but the full condition
                # rejected (redrawn); expected 0 — recorded per run so the
                # sweep's error census can see it
                sequences.slot_disagreements = twist.disagreements - dis0
            if any(p > 0 for p in sequences.decoded_posterior.values()):
                break
            if attempt < dead_run_retries:
                dead_attempts.append((seed, sequences, elapsed))
                print(f"  seed {seed}: dead run (no particle completed, "
                      f"{elapsed:.1f}s) — retrying with seed "
                      f"{slot + (attempt + 1) * best_of}")
        # the attempts this slot discarded, in order; the kept run is attempt
        # number len(dead_attempts). Records store them (expkit.methods) so
        # an evaluation can count only first attempts.
        sequences.dead_attempts = dead_attempts
        runs.append((seed, sequences, elapsed))
        if best_of > 1:
            print(f"  {seed}: {sequences.log_ml:8.3f}  {elapsed:5.1f}s  "
                  f"{top_sentence(sequences)!r}")
    return runs


async def _smc_with_moves(llm, sampler, condition, critic, slot_tries, moves,
                          n_particles, ess_threshold, max_tokens, seed):
    """One SMC run through smc_moves with a fresh BlockMH kernel (its rng is
    seeded from the run seed). Mirrors genlm's SMC.__call__: same
    SequenceModel, same twist rule (critic twists iff ess_threshold > 0)."""
    import numpy as np
    from genlm.control.sampler.sequence import SequenceModel
    from resample_move import BlockMH
    from smc_moves import Moves, smc_moves, unpack_particles

    twist = ess_threshold > 0
    kernel = BlockMH(llm, slot_tries, llm._hf_scorer, condition, critic=critic,
                     twist_with_critic=twist,
                     selection=moves["selection"],
                     rng=np.random.default_rng(10_000 + seed))
    model = SequenceModel(unit_sampler=sampler, critic=critic,
                          max_tokens=max_tokens, twist_with_critic=twist)
    particles = await smc_moves(
        model, n_particles, ess_threshold=ess_threshold,
        moves=Moves(kernel, sweeps=moves["sweeps"],
                    barriers=moves["barriers"]))
    sequences = Sequences(*unpack_particles(particles))
    sequences.move_stats = kernel.stats.summary()
    return sequences


def select_winner(runs):
    """The run with the strongest evidence (highest log_ml) that completed at
    least one sentence; falls back to the highest-log_ml run so the caller can
    still show its raw particles."""
    completed = [r for r in runs if r[1].decoded_posterior]
    _, winner, _ = max(completed or runs, key=lambda r: r[1].log_ml)
    return winner


def pool_posterior(runs):
    """Merge every run's completed particles into a single posterior.

    Concatenating the runs' weighted particles and renormalizing is *exactly*
    self-normalized importance sampling over their union: since all runs share
    the same particle count N, particle i of run r carries global unnormalized
    mass Z_hat_r * W_r_i = exp(log_weight_i) / N (because log_ml = logsumexp(
    log_weights) - log N), and the common 1/N cancels under normalization. So
    pooling the raw importance weights already weights each run by its marginal
    likelihood — no explicit log_ml factor. This is a consistent estimator of
    the target posterior; derivation and caveats in POOLING.md.

    Requires equal N across runs (guaranteed here — every run uses --particles).
    """
    contexts, log_weights = [], []
    for _, seqs, _ in runs:
        contexts.extend(seqs.contexts)
        log_weights.extend(list(seqs.log_weights))
    pooled = Sequences(contexts, log_weights).decoded_posterior
    # decoded_posterior instantiates a key even for weight-0 completions
    # (e.g. particles zeroed by a boolean critic like CanonicalComplete);
    # drop them so they never reach storage or exact rescoring.
    return {t: p for t, p in pooled.items() if p > 0}


async def rescore_exact(llm, texts, temperature=1.0):
    """Exact log-score of each completed sentence under the SMC target's LM
    factor: log p_T(text + eos | prompt) via one `complete` call on the text's
    canonical tokenization. Returns {text: logp}.

    This exists because the SMC weights are heavy-tailed estimates (cross-seed
    log_ml spreads of 20-60 nats in the depgen batch) — Z_hat-weighted pooling
    is a lottery among runs, and the 2026-07-09 probe showed it inverting the
    true ranking (0.966 pooled mass on a candidate 5 nats *worse* than the ones
    it buried). Rescoring the pooled support removes all estimator noise from
    the final ranking at ~one forward pass per distinct candidate; SMC's job
    reduces to proposing grammatical candidates. Grammaticality needs no
    re-check — every pooled text already passed the skeleton at EOS.

    `llm` must carry the prompt to score against; a cold view is spawned so a
    tempered proposal (--propose-temp) never leaks into the scores.
    """
    cold = llm.spawn(temperature=temperature)
    tok = llm.model.tokenizer
    scores = {}
    for text in texts:
        ids = tok.encode(text, add_special_tokens=False)
        tokens = cold.decode_tokens(ids)  # Token objects (a bytes subclass)
        assert b"".join(tokens).decode() == text, f"retokenization mismatch: {text!r}"
        scores[text] = float(await cold.complete(tokens))
    return scores


def sentence_text(text):
    """A generated sentence as stored, printed, ranked and evaluated: the
    decoded text with surrounding whitespace (the token boundary with the
    prompt) trimmed. Never recased -- casing is part of what the system
    produced, and the re-parse check certified exactly this string."""
    return text.strip()


def top_sentence(sequences):
    """Best single sentence from a run: the top of the completed posterior, or
    the highest-weight raw particle when nothing finished. Zero-mass posterior
    entries are dropped (same reason as in pool_posterior — a fully dead run
    can instantiate a phantom "" completion)."""
    posterior = {t: p for t, p in sequences.decoded_posterior.items() if p > 0}
    if posterior:
        return sentence_text(max(posterior.items(), key=lambda kv: kv[1])[0])
    pairs = list(zip(sequences.contexts, sequences.normalized_weights))
    if not pairs:
        return ""
    ctx, _ = max(pairs, key=lambda cw: cw[1])
    text = b"".join(t for t in ctx if isinstance(t, bytes)).decode(errors="replace")
    return sentence_text(text)


async def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "--reference",
        default="After work, I saw a cat sleeping on the roof.",
        help="Sentence whose internal structure to mimic",
    )
    ap.add_argument(
        "--prompt",
        default="Describe a day at the beach.",
        help="Prompt the generated sentence should answer",
    )
    ap.add_argument("--model", default="gpt2", help="HuggingFace causal LM name")
    ap.add_argument("--particles", type=int, default=15)
    ap.add_argument("--max-tokens", type=int, default=40)
    ap.add_argument(
        "--best-of",
        type=int,
        default=1,
        help="Run generation this many times (fresh seed each) and keep the "
        "run with the highest evidence (log_ml)",
    )
    ap.add_argument(
        "--pool",
        action="store_true",
        help="With --best-of > 1, merge all runs into one evidence-weighted "
        "posterior (restores variety lost to per-run collapse) instead of "
        "keeping only the winner; see POOLING.md",
    )
    ap.add_argument(
        "--chat",
        action="store_true",
        help="Format the prompt with the model's chat template (for instruct "
        "models such as Llama-3.2-*-Instruct); default is a plain completion prompt",
    )
    ap.add_argument("--show-tree", action="store_true", help="Print the reference parse")
    ap.add_argument("--show-grammar", action="store_true", help="Print the skeleton grammar")
    ap.add_argument("--lexicon", help="Alternate lexicon tier (e.g. lexicon.T2.json); "
                    "default is lexicon.json")
    ap.add_argument("--no-canonical", action="store_true",
                    help="Drop the canonical-tokenization critic (non-canonical "
                    "token spellings then keep their weight; reintroduces the "
                    "mid-sentence 'wearing themes' BPE-trap sentences — see "
                    "canonicality.py)")
    args = ap.parse_args()

    if args.lexicon:
        load_lexicon(args.lexicon)
    forest, normalized = parse_reference(args.reference)
    skeleton_text, n_parses = build_skeleton_grammar(forest)
    print(f"reference: {args.reference!r}")
    print(f"parsed with {n_parses} skeleton(s)")
    if args.show_tree:
        print("\n" + forest.pretty())
    if args.show_grammar:
        print("\n--- skeleton grammar ---\n" + skeleton_text + "\n")

    # Sanity check: the reference itself must satisfy the skeleton constraint.
    cfg = BoolCFG.from_lark(skeleton_text)
    assert await cfg.complete(list(normalized.encode())) == 0, (
        "skeleton grammar rejects the reference sentence — extraction bug"
    )

    print(f"\nprompt: {args.prompt!r}")
    style = "chat" if args.chat else "plain"

    # This hand-written-grammar CLI predates the recipe: plain importance
    # sampling with the chunk trie (its skeletons can be ambiguous, so slot
    # legality and moves do not apply).
    settings = resolve_config({
        "method": "is", "canonical": not args.no_canonical,
        "model": args.model, "particles": args.particles,
        "max_tokens": args.max_tokens, "best_of": args.best_of,
        "prompt_style": style})
    runs = await _run_seeds(cfg, args.prompt, settings,
                            canonical_chunks=chunk_strings(normalized))
    if args.pool and args.best_of > 1:
        posterior = pool_posterior(runs)
        if posterior:
            print("\ngenerated (pooled posterior over all runs' completed sentences):")
            for text, p in posterior.items():
                print(f"  {p:.3f} {sentence_text(text)!r}")
            return
        print("\nno particle finished in any run; falling back to the best run:")
    elif args.pool:
        print("\n(--pool needs --best-of > 1; showing the single run)")
    sequences = select_winner(runs)

    posterior = sequences.decoded_posterior
    if posterior:
        print("\ngenerated (posterior over completed sentences):")
        for text, p in posterior.items():
            print(f"  {p:.3f} {sentence_text(text)!r}")
    else:
        print("\nno particle finished; raw particles:")
        for ctx, w in zip(sequences.contexts, sequences.normalized_weights):
            text = b"".join(t for t in ctx if isinstance(t, bytes)).decode(errors="replace")
            print(f"  {w:.3f} {sentence_text(text)!r}")


if __name__ == "__main__":
    asyncio.run(main())
