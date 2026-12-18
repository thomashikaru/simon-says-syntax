"""Neural-parser front end for structure mimicry (the pipeline default:
run_depgen.py and expkit/pipeline.py build all skeletons through this module).

Instead of parsing the reference with the hand-written CFG (mimic.py, which
stays intact as the curated pathway), parse it with benepar — a neural
constituency parser with whole-of-English coverage — and skeletonize its
1-best PTB-style tree with the same construction mimic uses: every phrase
node becomes a fresh nonterminal with exactly the reference's expansion;
open-class leaves (nouns, verbs, adjectives, adverbs) relax to the shared
lexicon's word list for their tag; everything else (determiners, pronouns,
prepositions, auxiliaries, punctuation) freezes as literals, sidestepping
PTB's coarse closed-class tags (DT mixes this/these, PRP mixes he/him).
The observed word is always unioned into its slot's terminal so the skeleton
accepts the reference by construction. Downstream (BoolCFG + SMC) is
unchanged; inference defaults are the expkit `full` recipe.

Slot typing and grammar emission are separate (docs/PLAN-parser-derived-
lexicon.md): `slot_types` implements Rule 1 — a slot's type is its POS tag
plus its position in the tree, consulting no word lists and no lexicon — and
`skeleton_from_tree` resolves each type's word list and emits the grammar.
The same `slot_types` runs over the parsed corpus to BUILD those lists
(lexicon_parsed.py, Rule 2), so counts and production cannot drift apart.

Verb slots are refined by local subcategorization: the number of NP siblings
to the verb's right picks the IV/TV/DV list; verbs before S/SBAR/ADJP
complements and all auxiliaries freeze. When closed classes relax
(--relax-closed / --unfreeze-all), IN is split by context (SUBORD before a
clause, PREP otherwise) and every closed-class slot is filtered by a
parse-preserving substitutability audit (audit_closed_slots): a candidate
word stays only if substituting it into the reference keeps the reference
bracketing co-optimal under a fresh benepar chart — the grammar then licenses
exactly the fills that keep the reference parse. Known
limitations: extracted objects look intransitive locally ("What does the cat
see?" relaxes "see" to the IV list), and only the 1-best tree is used (no
forest). (Contractions/clitics ARE handled: the shared PTB clitic-splitting
tokenizer in structural_score.py splits them and they freeze as literals.)

Run:  .venv/bin/python mimic_neural.py --check
      .venv/bin/python mimic_neural.py --reference "Does the cat sleep?" \
          --prompt "Ask about an animal at the zoo."
"""

import argparse
import asyncio
import json
import re
import time
from collections import defaultdict

import warnings

import benepar
import nltk
from genlm.control import BoolCFG

import mimic
from canonicality import chunk_strings
from expkit.specs import resolve_config
from mimic import (LEXICON, _run_seeds, sentence_text, load_lexicon, make_llm,
                   pool_posterior, rescore_exact, select_winner)
from reparse_check import StructureFiltered
from structural_score import _WORD_RE, tokenize

NO_SPACE_BEFORE = {".", ",", "!", "?", ";", ":"}

AUX = {"is", "was", "are", "were", "am", "be", "been", "being",
       "do", "does", "did", "done", "have", "has", "had", "having"}

VERB_SUFFIX = {"VB": "PL", "VBP": "PL", "VBZ": "SG", "VBD": "PAST"}
VERB_TAGS = ("VB", "VBD", "VBG", "VBN", "VBP", "VBZ")
NOUN_TAGS = ("NN", "NNS", "NNP", "NNPS")
ADJ_DEGREE = {"JJ": "ADJ", "JJR": "ADJ_ER", "JJS": "ADJ_EST"}
# Right sisters that make an RB a degree modifier rather than a clausal one.
DEGREE_HOSTS = ("JJ", "JJR", "JJS", "RB", "RBR", "RBS", "ADJP", "ADVP")
CLAUSE_LABELS = ("S", "SINV", "SQ", "SBARQ")

# --------------------------------------------------------------------------
# The slot-type inventory (docs/PLAN-parser-derived-lexicon.md, "Code names").
# Rule 1 (slot_types) assigns exactly one of these names to every leaf it does
# not freeze; Rule 2 (lexicon_parsed.py) fills each one from the parsed corpus.
# Classes ALWAYS EXIST — no rule asks whether a class is in the lexicon, so the
# same function gives the same answer on a corpus tree and on an exemplar, and
# counting can run before any lexicon exists. An empty class is legitimate.
# --------------------------------------------------------------------------
NOUN_SLOT_TYPES = ("N_DET", "N_BARE", "N_MOD", "N_PL")
ADJ_SLOT_TYPES = tuple(f"{base}_{pos}" for base in ("ADJ", "ADJ_ER", "ADJ_EST")
                       for pos in ("ATTR", "PRED"))
ADV_SLOT_TYPES = ("ADV_DEG", "ADV_PRE", "ADV_POST")
VERB_SLOT_TYPES = tuple(
    f"{base}_{infl}" for base in ("IV", "TV", "DV")
    for infl in ("PL", "SG", "PAST", "PROG", "GER", "PPART"))
FRAME_SLOT_TYPES = tuple(
    f"V_{frame}_{infl}" for frame in ("SCOMP", "XCOMP", "ECM", "LINK")
    for infl in ("PL", "SG", "PAST"))
# Closed classes. Rule 2 builds these from the corpus like any other class —
# "one rule for every slot type, open and closed".
CLOSED_SLOT_TYPES = ("MODAL", "DET", "POSS", "PRON_NOM", "PRON_ACC", "PREP",
                     "SUBORD", "CONJ", "WHPRON", "WHDET", "WHADV", "NUM")
# The three finite auxiliary paradigms are the exception: fixed forms of
# be/do/have, stated in code (below), never counted from the corpus.
AUX_SLOT_TYPES = ("BE_FIN", "DO_FIN", "HAVE_FIN")
# The negative contractions (see NEG_FORMS below), in code for the same reason.
NEG_SLOT_TYPES = ("BE_NEG", "DO_NEG", "HAVE_NEG", "MODAL_NEG")

SLOT_TYPES = (NOUN_SLOT_TYPES + ADJ_SLOT_TYPES + ADV_SLOT_TYPES
              + VERB_SLOT_TYPES + FRAME_SLOT_TYPES + CLOSED_SLOT_TYPES
              + AUX_SLOT_TYPES + NEG_SLOT_TYPES)
# What a lexicon file must carry: everything except the in-code paradigms.
LEXICON_SLOT_TYPES = tuple(t for t in SLOT_TYPES
                           if t not in AUX_SLOT_TYPES + NEG_SLOT_TYPES)

# The only word lists left in code: the finite paradigms of be, do and have.
# One class per lemma spanning tense+number, never across lemmas (do/have/be
# select different complements, so a DO<->HAVE swap is a frame error, not an
# agreement one). Spanning agreement is deliberate — the LM, conditioning left
# to right, picks the agreeing form.
CLOSED = {
    "BE_FIN":   ["am", "is", "are", "was", "were"],
    "DO_FIN":   ["do", "does", "did"],
    "HAVE_FIN": ["have", "has", "had"],
}

# Negative contractions: the word before a PTB "n't" leaf. They are closed,
# fixed forms, stated as whole words, one class per kind of host (a
# do/have/be/modal swap would change the complement the next word needs).
# The tree splits "can't" into "ca" + "n't", so the host slot holds the
# first half; the rendered sentence always shows a whole listed form, and
# the frozen "n't" leaf follows. Rare forms (mightn't, needn't, shan't)
# are left out. slot_types assigns these types (NEG_OF).
NEG_FORMS = {
    "DO_NEG":    ["don't", "doesn't", "didn't"],
    "HAVE_NEG":  ["haven't", "hasn't", "hadn't"],
    "BE_NEG":    ["isn't", "aren't", "wasn't", "weren't"],
    "MODAL_NEG": ["can't", "couldn't", "won't", "wouldn't", "shouldn't",
                  "mustn't"],
}
NEG_OF = {"DO_FIN": "DO_NEG", "HAVE_FIN": "HAVE_NEG", "BE_FIN": "BE_NEG",
          "MODAL": "MODAL_NEG"}


def _neg_host(form):
    """'won't' -> 'wo': the first half of the PTB split, via the pipeline's
    own tokenizer, so the host fills match what the parser produces."""
    parts = tokenize(form)
    assert len(parts) == 2 and parts[1] == "n't", (form, parts)
    return parts[0]


CLOSED.update({cat: [_neg_host(f) for f in forms]
               for cat, forms in NEG_FORMS.items()})
CLOSED_TAG = {"DT": "DET", "PRP": "PRON", "PRP$": "POSS", "IN": "PREP",
              "CC": "CONJ", "WP": "WHPRON", "WDT": "WHDET", "WRB": "WHADV"}

# Slot types that get their own PER-SLOT terminal so audit_closed_slots can
# filter each one in its own context (the other open-class leaves share one
# terminal per class). Two groups, both named explicitly per the plan:
#  - the closed classes, whose members carry the structure;
#  - the position-typed open classes — the three adverb classes and the
#    comparative/superlative adjectives — whose membership is defined by
#    tree position and whose corpus lists therefore contain words the parser
#    also reads as particles or prepositions (down, out, by, so, there) or as
#    quantity words (more, less). Unaudited, such a fill re-brackets the
#    output ("screamed again" -> "sat down" with a PRT): the 2026-09-16 pilot
#    lost 18 points of structure match on items with an adverb slot and none
#    elsewhere. The audit drops exactly the fills that break the reference
#    bracketing in context, with no word list.
# MODAL is deliberately absent: it is a closed class but not a structural one
# (a modal swap cannot re-bracket the sentence), so it shares a terminal like
# the plain open classes, as it always has. PRON and AUX_ANY are the coarse
# names only the experimental --relax-closed / --unfreeze-all paths produce.
AUDITED_SLOT_TYPES = frozenset({
    "DET", "POSS", "PRON_NOM", "PRON_ACC", "PREP", "SUBORD", "CONJ",
    "WHPRON", "WHDET", "WHADV", "NUM", "BE_FIN", "DO_FIN", "HAVE_FIN",
    "BE_NEG", "DO_NEG", "HAVE_NEG",
    "PRON", "AUX_ANY",
    "ADV_DEG", "ADV_PRE", "ADV_POST",
    "ADJ_ER_ATTR", "ADJ_ER_PRED", "ADJ_EST_ATTR", "ADJ_EST_PRED",
})

# Genuine subordinating conjunctions. An SBAR they head is an ADJUNCT, so it
# must not be read as a verb complement: "i like it [because it looks great]"
# was freezing "like" (and "it might work [if ...]" was freezing "work") purely
# because an SBAR sat to the verb's right — the verb is plainly TV/IV there.
# "that" and "whether" are deliberately absent: they head true complements.
# "if" is ambiguous (conditional adjunct vs interrogative complement of
# wonder/ask) and is resolved to the far commoner adjunct reading; the cost is
# that "wonder" relaxes by NP count, which the LM and rescore rank down.
ADJUNCT_SUBORD = {"because", "if", "when", "unless", "although", "while",
                  "once", "since", "until", "before", "after", "though",
                  "whenever", "wherever", "whereas", "as", "so"}

# Participles relax only where the auxiliary identifies the construction.
# VBG: a be-form means progressive (*_PROG), anything else a gerund (*_GER).
# VBN: a be-form means passive (the object is promoted, so any transitive
# participle fits) and a have-form active perfect (surface NP count gives the
# frame). get-passives ("got hit") pattern with be for VBN but are not
# progressive auxiliaries, so they sit in their own set. The auxiliary is the
# nearest preceding leaf, skipping adverb-TAGGED leaves (no word list).
BE_PROG_FORMS = {"is", "are", "was", "were", "am", "be", "been", "being"}
GET_FORMS = {"get", "gets", "got", "getting"}
BE_FORMS = BE_PROG_FORMS | GET_FORMS
HAVE_FORMS = {"has", "have", "had", "having"}

# Experimental (--unfreeze-all): also unfreeze the verbs --relax-closed left
# frozen — clause-embedding verbs (wants/thinks) and auxiliaries. Finite
# auxiliaries, both agreements (be/do/have). Crude — non-finite be/been and
# have/has as main verbs are lumped in; no reference in the harness exercises
# an auxiliary slot, so this is the least-tested corner of the module.
AUX_ANY = ["is", "are", "was", "were", "am", "do", "does", "did",
           "have", "has", "had"]

_LEXICON_GUARD = (
    "cannot resolve the word list for slot type {cat!r}: the loaded lexicon "
    "({path}) was not built by lexicon_parsed.py (meta.builder is {builder!r}, "
    "not 'lexicon_parsed'). The parse-tree slot rules require a parsed-corpus "
    "lexicon; old-rule runs are reproducible at git tag `pre-parsed-lexicon`."
)


def _lexicon_list(cat):
    """A slot type's words from the loaded lexicon file.

    Guard: the parse-tree slot rules (Rule 1) and the parsed-corpus word lists
    (Rule 2) are one system. Pairing the new rules with an old hand/spaCy
    lexicon would silently mix them — the class names barely overlap — so
    resolving any list refuses unless the loaded file says it was built by
    lexicon_parsed.py."""
    meta = getattr(mimic, "LEXICON_META", None) or {}
    if meta.get("builder") != "lexicon_parsed":
        raise RuntimeError(_LEXICON_GUARD.format(
            cat=cat, path=getattr(mimic, "LEXICON_SOURCE", None) or "?",
            builder=meta.get("builder")))
    return mimic.LEXICON.get(cat, [])


def closed_class_words():
    """Every closed-class / auxiliary word a relaxed slot could emit — the
    canonical-spelling trie must know them, or they can never be generated
    (lexicon words are added by _run_seeds; frozen reference words arrive as
    chunks). The closed classes now live in the lexicon file like every other
    slot type; only the be/do/have paradigms are in code."""
    words = set(AUX_ANY)
    for ws in CLOSED.values():
        words.update(ws)
    for cat in CLOSED_SLOT_TYPES:
        words.update(_lexicon_list(cat))
    return words


def category_words(cat):
    """Resolve a slot-type name to its word list.

    `<type>_SFINAL` is <type> restricted to words ending in "s" (the host
    of a bare-apostrophe possessive). Otherwise three sources: the in-code
    paradigms (CLOSED, AUX_ANY), the
    agreement-spanning union of a `_SG`/`_PL` pair (`TV_ANY` = TV_SG + TV_PL,
    emitted for finite present verbs), and — for everything else — the loaded
    lexicon file, behind the lexicon_parsed guard."""
    if cat in CLOSED:
        return CLOSED[cat]
    if cat.endswith(SFINAL):
        # host of a bare-apostrophe possessive ("dogs' bones"): English spells
        # that possessive only after a final s ("children's", not "children'")
        return [w for w in category_words(cat[: -len(SFINAL)])
                if w.endswith("s")]
    if cat == "AUX_ANY":
        return AUX_ANY
    if cat == "PRON":  # --relax-closed's coarse PRP class: both cases
        return _lexicon_list("PRON_NOM") + _lexicon_list("PRON_ACC")
    if cat.endswith("_ANY"):
        base = cat[: -len("_ANY")]
        return _lexicon_list(base + "_SG") + _lexicon_list(base + "_PL")
    return _lexicon_list(cat)


def _agreement_span(cat):
    """`TV_SG`/`TV_PL` -> `TV_ANY`: one terminal spanning both agreement
    forms, so a model generating left to right picks the form that agrees with
    the subject it has already committed to instead of being locked to the
    reference's. Applied by skeleton_from_tree to VBZ/VBP leaves only (the
    tags that carry number); slot_types always returns the concrete class."""
    for suffix in ("_SG", "_PL"):
        if cat.endswith(suffix):
            return cat[: -len(suffix)] + "_ANY"
    return cat


def slot_candidates(cat, observed):
    """Word list for a per-slot terminal. Every list is lowercase by
    construction (the corpus counts are over lowercased forms); the observed
    word is always included, so the skeleton accepts its own reference."""
    return sorted(set(category_words(cat)) | {observed})


_PARSER = None


def is_clitic(word):
    """PTB clitic tokens ('s, 'll, ', n't, ...) attach to the previous word
    with no space; everything downstream (spacing, freezing) keys off this."""
    return word.startswith("'") or word == "n't"


def leaf_str(word):
    return word if word in NO_SPACE_BEFORE or is_clitic(word) else " " + word


# Leaves whose FOLLOWING leaf attaches with no space (and freezes: relaxing
# the middle of a contraction or compound is incoherent — see render_leaves).
# For "-" the PRECEDING leaf freezes too (skeleton_from_tree): a hyphenated
# compound is one frozen unit until a corpus-evidenced compound class exists.
JUNCTION_LEAVES = {"'", "-", "`", "``"}
SFINAL = "_SFINAL"


def _is_junction(leaves, tags, i):
    """Leaf i glues the next leaf on with no space. A bare apostrophe is a
    junction only as a split-contraction artifact (`i ' m`, tagged VBP), not
    as the plural possessive ("dogs' bones", tagged POS); `tags=None` keeps
    the tag-blind behaviour for callers without a tree."""
    if leaves[i] not in JUNCTION_LEAVES:
        return False
    return not (leaves[i] == "'" and tags is not None and tags[i] == "POS")


def render_leaves(leaves, tags=None):
    """Sequence-aware leaf rendering: one string per leaf; ''.join(...) is
    the surface. Extends leaf_str with the orthography-normalization map of
    docs/PLAN-empty-results-mitigation.md §1.3-R3: corpus tokenization
    artifacts (detached clitics `i ' m`, spaced ellipses/hyphens, PTB
    backtick quotes) otherwise freeze surfaces the canonicality chunk trie
    cannot express — the trie x byte-CFG legal set at the chunk is EMPTY and
    every particle dies deterministically (R1 probe). Trees and leaf<->slot
    alignment are untouched; only the rendered surface changes, and only on
    leaves matching the map (leaf_str behavior everywhere else). The second
    backtick of a split `` ` ` `` open quote renders as the empty string
    (skeleton_from_tree drops empty literals from the rule RHS). Pass the
    tree's POS `tags` so a possessive apostrophe keeps the next word spaced."""
    out = []
    for i, w in enumerate(leaves):
        prev = leaves[i - 1] if i else None
        if w in ("`", "``"):  # PTB open quote (possibly split over 2 leaves)
            out.append("" if prev in ("`", "``") else ' "')
        elif w == "''":       # PTB close quote; attaches like a clitic
            out.append('"')
        elif w == "...":      # spaced ellipsis attaches left
            out.append("...")
        elif w == "-" and 0 < i < len(leaves) - 1:
            out.append("-")   # compound hyphen attaches left
        elif w in NO_SPACE_BEFORE or is_clitic(w):
            out.append(w)
        elif i and _is_junction(leaves, tags, i - 1):
            out.append(w)     # continue the contraction/compound/quote
        else:
            out.append(" " + w)
    return out


def _pronoun_case(tree, pre):
    """NOM/ACC from the pronoun's NP position, or None (freeze) when unclear.
    PTB PRP conflates I/me; the NP's attachment disambiguates: subject of a
    clause (VP or finite verb to its right, or right of an inversion aux in
    SQ/SINV) is nominative, inside VP or PP is accusative."""
    np_pos = pre[:-1]
    if not np_pos or tree[np_pos].label() != "NP":
        return None
    gp, idx = tree[np_pos[:-1]], np_pos[-1]
    if gp.label() in ("PP", "VP"):
        return "ACC"
    if gp.label() in ("S", "SBAR", "SQ", "SINV"):
        finite = ("VBZ", "VBP", "VBD", "MD")
        right = [c.label() for c in gp[idx + 1:]]
        if any(l == "VP" or l in finite for l in right):
            return "NOM"
        if gp.label() in ("SQ", "SINV") and any(
                c.label() in finite for c in gp[:idx]):
            return "NOM"
    return None


_SKIPPABLE = (",", ".", ":", "``", "''", "ADVP", "RB", "PRN")


def is_adjunct_sbar(node):
    """An SBAR headed by a subordinating conjunction modifies the clause; it
    is not a complement of the verb to its left (see ADJUNCT_SUBORD)."""
    if node.label() != "SBAR" or not len(node):
        return False
    head = node[0]
    return (head.label() == "IN" and len(head) == 1
            and isinstance(head[0], str)
            and head[0].lower() in ADJUNCT_SUBORD)


def _verb_frame(tree, pre):
    """Complement frame of the verb at preterminal `pre` -> (frame, pinned).

    `frame` names the substitution class its complement licenses, one of:
      SCOMP  finite clausal complement, that- or bare-S headed ("hope [it rains]")
      XCOMP  to-infinitive complement ("want [to go]", "want [him to go]")
      ECM    bare-infinitive small clause ("let [him go]", "make [me beg]")
      LINK   predicative adjective, subject-oriented ("looks [great]")
    or None when no substitution class covers the shape.

    `pinned` is True when a complement constrains the verb's lexis at all —
    i.e. the verb must NOT fall through to the plain IV/TV/DV classification
    by NP count. Wh-complements ("know [what it was]"), particles ("get [up]")
    and object predicates ("make him [aware]") are pinned with frame=None:
    no class covers them, so they stay frozen. Adjunct clauses are neither
    ("i like it [because ...]" leaves "like" a plain transitive).
    """
    vp_pos = pre[:-1]
    if not vp_pos or tree[vp_pos].label() != "VP":
        return None, False
    rights = [c for c in tree[vp_pos][pre[-1] + 1:]
              if c.label() not in _SKIPPABLE and not is_adjunct_sbar(c)]
    labels = [c.label() for c in rights]
    if not any(l in ("S", "SBAR", "ADJP", "PRT") for l in labels):
        return None, False  # no complement pins the verb
    if len(rights) != 1:
        return None, True  # NP + ADJP object predicate, PRT + NP, ... : frozen
    comp = rights[0]
    if comp.label() == "ADJP":
        return "LINK", True
    if comp.label() == "PRT":
        return None, True  # particle is lexically selected: freeze
    if comp.label() == "SBAR":
        head = comp[0]
        if head.label() == "S":
            return "SCOMP", True  # bare complement: "hope [S it wasn't ...]"
        if (head.label() == "IN" and isinstance(head[0], str)
                and head[0].lower() == "that"):
            return "SCOMP", True
        return None, True  # wh-complement: not interchangeable with that-clauses
    # S: to-infinitive (with or without its own subject) vs bare small clause
    vps = [c for c in comp if c.label() == "VP"]
    if not vps:
        return None, True  # verbless small clause ("consider [him a fool]")
    vp = vps[0]
    if len(vp) and vp[0].label() == "TO":
        return "XCOMP", True
    if len(vp) and vp[0].label() == "VB":
        # ECM needs an overt subject in the small clause ("let [HIM go]").
        # A SUBJECTLESS bare-VP complement is the semi-modal frame ("dare not
        # look", "help carry"), which the ECM verbs do not share: opening it
        # produced "the students MAKE NOT FEEL for the words" (v2 A/B).
        if any(c.label() == "NP" for c in comp):
            return "ECM", True
        return None, True
    return None, True


def _head_verb_leaf(clause, clause_pos, leaf_index):
    """Leaf index of the clause's head verb, or None.

    Descend from the clause's first VP child through direct VP children
    (VP -> VP -> ..., the deepest one) and take that VP's first verb-tagged
    leaf. The descent is what makes "has always been" come out right: the
    adverb sits after the outer auxiliary but before the verb the clause is
    actually about."""
    vps = [i for i, c in enumerate(clause)
           if isinstance(c, nltk.Tree) and c.label() == "VP"]
    if not vps:
        return None
    vp_pos = clause_pos + (vps[0],)
    vp = clause[vps[0]]
    while True:
        inner = [i for i, c in enumerate(vp)
                 if isinstance(c, nltk.Tree) and c.label() == "VP"]
        if not inner:
            break
        vp_pos += (inner[0],)
        vp = vp[inner[0]]
    for pos in vp.treepositions("leaves"):
        if vp[pos[:-1]].label() in VERB_TAGS:
            return leaf_index[vp_pos + pos]
    return None


def _adv_position(tree, pre, right_labels, leaf, leaf_index):
    """DEG / PRE / POST for an RB leaf (Rule 1's adverb row).

    DEG when the RB's immediate right sister is an adjective, adverb or one of
    their phrases ("very good"). Otherwise the smallest enclosing clause's head
    verb decides: before it -> PRE ("just want", "has always been"), after it
    or no verb at all -> POST ("ran quickly", "here")."""
    if right_labels[:1] and right_labels[0] in DEGREE_HOSTS:
        return "DEG"
    clause, clause_pos = tree, ()
    for k in range(len(pre) - 1, -1, -1):
        anc = tree[pre[:k]]
        if anc.label() in CLAUSE_LABELS:
            clause, clause_pos = anc, pre[:k]
            break
    verb = _head_verb_leaf(clause, clause_pos, leaf_index)
    if verb is None:
        return "POST"
    return "PRE" if leaf < verb else "POST"


def leaf_facts(tree):
    """Every positional fact Rule 1 needs, one dict per leaf, in
    tree.treepositions("leaves") order.

    Computed in a single pass over the whole tree — the way the old subst_extras
    already was — because the rules need ancestor and cross-phrase structure
    the emission recursion does not thread: the clause an adverb sits in, the
    NP an adjective modifies, the auxiliary before a participle. Nothing here
    depends on a flag or on the lexicon, so a leaf's facts are the same on a
    corpus tree and on an exemplar.

    Keys: tag, word, left_labels, right_labels, right_sister_tag, determined
    (a determiner/possessive/numeral sits to this noun's left), adj_attr (this
    adjective is inside an NP), adv_pos (DEG/PRE/POST, RB only), prev_aux (the
    nearest preceding leaf, skipping adverb-TAGGED leaves), prp_case (NOM/ACC
    or None) and frame/pinned (the verb's complement frame, _verb_frame)."""
    positions = tree.treepositions("leaves")
    leaf_index = {pos: i for i, pos in enumerate(positions)}
    tags = [tree[pos[:-1]].label() for pos in positions]

    # nearest preceding leaf that is not adverb-tagged: the auxiliary a
    # participle is typed by ("was not going", "has quickly run").
    prev_aux, running = [], None
    for i, pos in enumerate(positions):
        prev_aux.append(running)
        if tags[i] != "RB":
            running = tree[pos].lower()

    facts = []
    for i, pos in enumerate(positions):
        pre = pos[:-1]
        tag, word = tags[i], tree[pos]
        parent = tree[pre[:-1]]
        idx = pre[-1]
        left_labels = tuple(c.label() for c in parent[:idx])
        right_labels = tuple(c.label() for c in parent[idx + 1:])
        f = {
            "tag": tag,
            "word": word,
            "left_labels": left_labels,
            "right_labels": right_labels,
            "right_sister_tag": right_labels[0] if right_labels else None,
            "determined": any(l in ("DT", "PRP$", "POS", "CD", "QP")
                              for l in left_labels),
            "adj_attr": (parent.label() == "NP"
                         or (parent.label() == "ADJP" and len(pre) >= 2
                             and tree[pre[:-2]].label() == "NP")),
            "adv_pos": None,
            "prev_aux": prev_aux[i],
            "prp_case": None,
            "frame": None,
            "pinned": False,
        }
        if tag == "RB":
            f["adv_pos"] = _adv_position(tree, pre, right_labels, i, leaf_index)
        elif tag == "PRP":
            f["prp_case"] = _pronoun_case(tree, pre)
        elif tag in ("VB", "VBP", "VBZ", "VBD"):
            f["frame"], f["pinned"] = _verb_frame(tree, pre)
        elif tag in ("VBG", "VBN"):
            f["pinned"] = _verb_frame(tree, pre)[1]
        facts.append(f)
    return facts


def leaf_category(tag, word, facts, freeze_closed=True, unfreeze_verbs=False,
                  subst_classes=False, relax_p_head=False):
    """Slot type a leaf relaxes to, or None to freeze it as a literal.

    Rule 1 of docs/PLAN-parser-derived-lexicon.md: a slot's type is its
    part-of-speech tag plus its position in the tree, and nothing else. No word
    lists are consulted (the only words named are the function words that
    define structure: forms of be/do/have, *not*, the complementizer *that*,
    *please*, and the adverbial subordinators), and no class is gated on
    existing in the lexicon. `facts` is this leaf's leaf_facts() entry.

    `relax_p_head` marks an IN heading a PP that follows a relaxed verb slot,
    where a frozen preposition is a garden path: the LM commits to a verb blind
    to the forced P ("the temperatures began onto the rise"), so verb and
    preposition must be choosable jointly, left to right.
    `subst_classes` additionally opens the closed-class slot types and the
    complement-frame verb classes; `freeze_closed=False` / `unfreeze_verbs`
    are the experimental --relax-closed / --unfreeze-all paths."""
    if is_clitic(word):
        return None  # possessive 's / contracted aux/neg: spacing-fused structure
    if not any(c.isalnum() for c in word):
        # Pure punctuation under an open-class tag (corpus noise: the
        # abbreviation period in "ms ." is tagged NN) — a relaxed slot's
        # space-prefixed fills would contradict the attached rendering, so
        # the grammar could never accept its own reference. Freeze.
        return None
    w = word.lower()
    right_labels = facts["right_labels"]

    if tag in ("NN", "NNS"):
        # A noun directly before another noun is a modifier, whatever its
        # number: "car" in "car keys" must not be counted as a bare noun, or
        # the class licenses "I drank car". Any other noun is a head.
        if facts["right_sister_tag"] in NOUN_TAGS:
            return "N_MOD"
        if tag == "NNS":
            return "N_PL"
        return "N_DET" if facts["determined"] else "N_BARE"
    if tag in ("NNP", "NNPS"):
        return None  # which names can swap is world knowledge the tree lacks
    if tag in ADJ_DEGREE:
        # attributive = inside the NP it modifies, directly or under an ADJP
        return ADJ_DEGREE[tag] + ("_ATTR" if facts["adj_attr"] else "_PRED")
    if tag == "RB":
        if w == "not":
            return None  # negation is structure (n't already froze as a clitic)
        return "ADV_" + facts["adv_pos"]
    if tag == "MD":
        return "MODAL"
    if tag in ("VBG", "VBN"):
        if w in AUX:
            return None  # been/being/done/having heading a nested VP
        pinned = (bool(facts["pinned"]) if subst_classes else
                  any(l in ("S", "SBAR", "ADJP", "PRT") for l in right_labels))
        if pinned:
            return None  # clausal complement or particle ("picked up") stays frozen
        nps = sum(l == "NP" for l in right_labels)
        base = "DV" if nps >= 2 else "TV" if nps else "IV"
        if tag == "VBG":
            # typed by its auxiliary, exactly as -en forms already are
            prog = facts["prev_aux"] in BE_PROG_FORMS
            return f"{base}_{'PROG' if prog else 'GER'}"
        if facts["prev_aux"] in BE_FORMS:  # passive: a surface NP is a retained object
            return "DV_PPART" if nps else "TV_PPART"
        if facts["prev_aux"] in HAVE_FORMS:  # active perfect: surface frame as usual
            return f"{base}_PPART"
        return None  # reduced relative / adjectival participle: freeze
    if tag in VERB_SUFFIX:
        if w == "please":
            return None  # politeness marker; benepar tags it VB ("Please do not...")
        num = VERB_SUFFIX[tag]
        finite_present = tag in ("VBZ", "VBP")  # the tags that carry agreement
        if w in AUX:
            # each finite auxiliary paradigm spans its own tense+number; never
            # across paradigms (do/have/be select different complements).
            if subst_classes and tag in ("VBZ", "VBP", "VBD"):
                for aux_cat in AUX_SLOT_TYPES:
                    if w in CLOSED[aux_cat]:
                        return aux_cat
            if not unfreeze_verbs:
                return None
            return "AUX_ANY" if finite_present else None  # relax finite aux only
        if subst_classes:
            # the complement frame comes from the tree (leaf_facts): it names
            # the class, and an ADJUNCT clause no longer pins the verb at all
            frame = facts["frame"]
            if frame:
                return f"V_{frame}_{num}"
            clausal = bool(facts["pinned"])
        else:
            clausal = any(l in ("S", "SBAR", "ADJP", "PRT")
                          for l in right_labels)
        if clausal and not unfreeze_verbs:
            return None  # complement shapes our verb classes don't cover
        nps = sum(l == "NP" for l in right_labels)
        # clausal-complement verbs (want/think) behave transitively for our lists
        base = "TV" if clausal else ("DV" if nps >= 2 else "TV" if nps else "IV")
        return f"{base}_{num}"
    if subst_classes and tag == "PRP" and facts["prp_case"]:
        return f"PRON_{facts['prp_case']}"  # unclear positions stay frozen
    if subst_classes and tag == "DT":
        return "DET"  # incl. a/an: the noun conditions on the sampled article
    if subst_classes and tag == "IN":
        if any(l in ("S", "SBAR") for l in right_labels):
            # "that" is a complementizer, not a subordinator: swapping it
            # changes the clause type ("said that ..." -> "said because ...").
            return None if w == "that" else "SUBORD"
        if right_labels[:1] == ("PP",):
            # First half of a complex preposition ("out of", "because of",
            # "up to"): it takes a PP complement, not an NP, and is lexically
            # bound to the second half. Opening it produced "apartheid refers
            # TO OF the countries" (v2 A/B). A plain preposition heads an NP.
            return None
        return "PREP"
    if subst_classes and tag in ("PRP$", "CC", "WP", "WDT", "WRB"):
        return CLOSED_TAG[tag]  # POSS / CONJ / WH*, each audited per slot
    if subst_classes and tag == "CD":
        return "NUM"
    if tag == "IN" and relax_p_head:
        if not any(l in ("S", "SBAR") for l in right_labels):
            return "PREP"  # audited per slot like any relaxed closed class
    if not freeze_closed and tag in CLOSED_TAG:
        # PTB IN conflates prepositions with subordinating conjunctions; the
        # right-sibling label disambiguates (same trick as verb subcat above).
        # Only ~if/when/before can head a finite clause — PREP there generates
        # ungrammatical strings no reweighting can rescue ("From they meet...").
        if tag == "IN" and any(l in ("S", "SBAR") for l in right_labels):
            return "SUBORD"
        return CLOSED_TAG[tag]  # relax closed class; trust the LM prior
    return None  # TO, CD, EX, PDT, RP, POS, punctuation (+ closed class when frozen)


def junction_frozen(leaves, leaf, tags=None):
    """True when a leaf is frozen by the leaf SEQUENCE rather than by its own
    tag and position: the attached continuation of a contraction/compound
    ("m" in `i ' m`), or the head of a hyphenated compound (whose tail the
    first case already froze — the compound freezes whole, since swapping the
    head under a frozen tail gives "gullible-conscious" and demands a '-'
    commit the canonicality trie would have to special-case)."""
    if leaf > 0 and _is_junction(leaves, tags, leaf - 1):
        return True
    return leaf + 2 < len(leaves) and leaves[leaf + 1] == "-"


def slot_types(tree, subst_classes=False, freeze_closed=True,
               unfreeze_verbs=False, frozen_leaves=()):
    """Slot type per leaf (None = frozen), in tree.treepositions("leaves")
    order — the whole of Rule 1, and the ONLY place slot typing happens.

    Split out of skeleton_from_tree so that counting (lexicon_parsed.py) runs
    the very same function generation does, before any lexicon exists: nothing
    here consults the lexicon, so a leaf's type is the same on a corpus tree
    and on a benchmark exemplar and the counts cannot drift from production.
    skeleton_from_tree calls this and then resolves word lists from the names.

    Besides leaf_category's per-leaf rules this owns the freezes that need the
    leaf SEQUENCE or the recursion: contraction/compound junctions, hyphenated
    compound heads, user-pinned `frozen_leaves`, and the relax_p_head flag a
    relaxed verb passes to the PP on its right."""
    leaves = tree.leaves()
    tags = [t for _, t in tree.pos()]
    facts = leaf_facts(tree)
    frozen = set(frozen_leaves)
    types = []

    def visit(node, relax_p_head=False):
        """Returns True if this child ended up a RELAXED preterminal slot."""
        if len(node) == 1 and isinstance(node[0], str):  # preterminal
            leaf = len(types)
            if junction_frozen(leaves, leaf, tags):
                cat = None  # contraction/compound: frozen whole
            elif leaf in frozen:
                cat = None  # user freeze marker ('[word]'): pin to reference
            else:
                cat = leaf_category(node.label(), node[0], facts[leaf],
                                    freeze_closed=freeze_closed,
                                    unfreeze_verbs=unfreeze_verbs,
                                    subst_classes=subst_classes,
                                    relax_p_head=relax_p_head)
            types.append(cat)
            return cat is not None
        verb_seen = False
        for c in node:
            is_pre = len(c) == 1 and isinstance(c[0], str)
            # A PP following a relaxed verb slot passes the flag down to its
            # IN head so verb and preposition co-vary (see leaf_category).
            child_flag = ((relax_p_head and is_pre and c.label() == "IN")
                          or (not is_pre and c.label() == "PP" and verb_seen))
            relaxed = visit(c, child_flag)
            if is_pre and c.label() in VERB_TAGS and relaxed:
                verb_seen = True  # this child is a *relaxed* verb slot
        return False

    for child in tree:  # root is TOP
        visit(child)
    return _clitic_hosts(leaves, tags, types)


def _clitic_hosts(leaves, tags, types):
    """Retype the word before a PTB clitic, by the clitic's tag:
    - "n't": a negative-contraction class (NEG_OF), or frozen if the host
      is not a do/have/be/modal slot;
    - 'm, 're, 've and 's = is/has (VBP/VBZ): frozen, since the host must
      agree with the clitic ("I'm", never "you'm");
    - possessive 's and 'll/'d (POS/MD): unchanged, any host works; a bare
      possessive apostrophe restricts its host to words ending in s."""
    types = list(types)
    for i in range(len(leaves) - 1):
        nxt, tag = leaves[i + 1], tags[i + 1]
        if types[i] is None or not is_clitic(nxt):
            continue
        if nxt == "n't":
            types[i] = NEG_OF.get(types[i])
        elif tag in ("VBP", "VBZ"):
            types[i] = None
        elif tag == "POS" and nxt == "'":
            types[i] += SFINAL
    return types


def skeleton_from_tree(tree, freeze_closed=True, unfreeze_verbs=False,
                       subst_classes=False, audit=None, frozen_leaves=(),
                       leaf_fills=None):
    """PTB tree -> lark skeleton grammar (structure frozen, leaves relaxed).

    slot_types() decides which leaves relax and to what; this function only
    emits the grammar and resolves each slot type's word list.

    Relaxed closed-class leaves each get their own per-slot terminal
    (AUDITED_SLOT_TYPES; open-class leaves keep shared category terminals), so
    `audit` — audit_closed_slots, or None to skip — can filter each slot's
    word list in its specific context.

    `frozen_leaves` (0-based leaf indices, e.g. from parse_freeze_markers) are
    pinned to their reference surface — emitted as literals like any closed
    class, never relaxed to a category — so a user can force specific words
    ('[Hardly] had he ...'). Empty by default, in which case the emitted
    grammar is byte-identical to the unfrozen skeleton.

    `leaf_fills`, if a dict, receives a side output: leaf index -> the list
    of rendered strings the grammar admits at that leaf, in grammar order
    (casing variants included; a merged empty leaf maps to [""]). The
    skeleton is one terminal per leaf in leaf order, so the language is the
    product of these lists (resample_move.py builds its slot tries from
    them). Never changes the emitted grammar text.

    The sentence-initial leaf admits both casings (frozen literals as an
    inline alternation, relaxed leaves via a dedicated _L0 terminal): forcing
    the lowercase normalized form made every particle open the sentence with
    an out-of-distribution uncapitalized token. Exception: a user-bracketed
    first word (in `frozen_leaves`) keeps its single written spelling.
    """
    rules = {}
    cat_words = defaultdict(set)  # open-class category -> observed words unioned in
    slots = []                    # relaxed per-slot leaves, one terminal each
    first_open = []               # leaf-0 open-class slot (dual-cased at emission)
    leaf_no = [0]
    leaf_src = {}                 # leaf -> where its alternatives come from
    leaves = tree.leaves()
    rendered = render_leaves(leaves, [t for _, t in tree.pos()])
    types = slot_types(tree, subst_classes=subst_classes,
                       freeze_closed=freeze_closed,
                       unfreeze_verbs=unfreeze_verbs,
                       frozen_leaves=frozen_leaves)
    span_agreement = subst_classes or unfreeze_verbs

    def emit(name, rhs):
        alts = rules.setdefault(name, [])
        if rhs not in alts:
            alts.append(rhs)

    def visit(node, path):
        if len(node) == 1 and isinstance(node[0], str):  # preterminal
            leaf, leaf_no[0] = leaf_no[0], leaf_no[0] + 1
            tag, word = node.label(), node[0]
            cat = types[leaf]
            if cat is not None and span_agreement and tag in ("VBZ", "VBP"):
                # Only VBZ/VBP carry number, so only they have something to
                # span. Load-bearing under subst_classes: PRON_NOM opens the
                # SUBJECT across number, so a verb pinned to the reference's
                # number would be a frozen agreement-bearing token whose
                # chain-mate is open ("they eats").
                cat = _agreement_span(cat)
            # A bracketed (frozen) first word keeps its one spelling: no
            # second casing (user ruling 2026-09-22).
            first = (leaf == 0 and word[:1].isalpha() and word[:1].islower()
                     and leaf not in frozen_leaves)
            if cat is None:
                r = rendered[leaf]
                if not r:
                    leaf_src[leaf] = ("lit", [""])
                    return ""  # merged leaf (2nd of a split open quote)
                lit = json.dumps(r)
                if first:  # leaf 0 renders " word"; admit the cased variant
                    cap_s = " " + word[0].upper() + word[1:]
                    leaf_src[leaf] = ("lit", [r, cap_s])
                    cap = json.dumps(cap_s)
                    return f"({lit} | {cap})"
                leaf_src[leaf] = ("lit", [r])
                return lit
            # The observed word is unioned in AS OBSERVED, so the skeleton
            # accepts its own reference whatever the lexicon's orthographic
            # register. Every list is lowercase now that the words come from
            # lowercased corpus counts, and a cased reference can carry a
            # mid-sentence capital its class no longer spells ("I"): the
            # reference's own surface is the only spelling guaranteed right.
            # (Leaf 0 is a special case handled by the _L0 dual-casing below.
            # The cased benchmark (v3) relies on this for mid-sentence
            # capitals, e.g. a name the parser tags as a common noun.)
            if cat in AUDITED_SLOT_TYPES:
                slots.append({"name": f"{cat}_{path}", "cat": cat, "leaf": leaf,
                              "word": word, "first": first})
                leaf_src[leaf] = ("slot", slots[-1]["name"])
                return slots[-1]["name"]
            if first:
                first_open.append({"name": f"{cat}_L0", "cat": cat,
                                   "word": word.lower()})
                leaf_src[leaf] = ("first", first_open[-1]["name"])
                return first_open[-1]["name"]
            cat_words[cat].add(word)
            leaf_src[leaf] = ("cat", cat)
            return cat
        name = re.sub(r"[^a-z0-9]", "", node.label().lower()) + f"__{path}"
        parts = [visit(c, f"{path}_{i}") for i, c in enumerate(node)]
        emit(name, " ".join(p for p in parts if p))
        return name

    emit("start", " ".join(
        p for p in (visit(c, str(i)) for i, c in enumerate(tree))  # root is TOP
        if p))

    slot_words = {s["name"]: slot_candidates(s["cat"], s["word"]) for s in slots}
    if audit is not None and slots:
        slot_words.update(audit(tree, slots))
    slot_first = {s["name"]: s["first"] for s in slots}

    def dual_cased(words, dual):
        alts = []
        for w in words:
            alts.append(" " + w)
            if dual and w[:1].isalpha() and w[:1].islower():
                alts.append(" " + w[0].upper() + w[1:])
        return alts

    lines, term_fills = [], {}
    for name in sorted(rules, key=lambda n: n != "start"):  # start stays first
        lines.append(f"{name}: " + "\n    | ".join(rules[name]))
    for cat in sorted(cat_words):
        words = sorted(set(category_words(cat)) | cat_words[cat])
        term_fills[cat] = alts = dual_cased(words, dual=False)
        lines.append(f"{cat}: " + " | ".join(json.dumps(a) for a in alts))
    for fo in first_open:
        words = sorted(set(category_words(fo["cat"])) | {fo["word"]})
        term_fills[fo["name"]] = alts = dual_cased(words, dual=True)
        lines.append(f"{fo['name']}: "
                     + " | ".join(json.dumps(a) for a in alts))
    for name in sorted(slot_words):
        term_fills[name] = alts = dual_cased(slot_words[name],
                                             dual=slot_first[name])
        lines.append(f"{name}: " + " | ".join(json.dumps(a) for a in alts))
    if leaf_fills is not None:
        for leaf, (kind, src) in sorted(leaf_src.items()):
            leaf_fills[leaf] = list(src) if kind == "lit" else list(
                term_fills[src])
    return "\n".join(lines)


def audit_closed_slots(tree, slots, tol=1e-6):
    """Parse-preserving substitutability filter for relaxed closed-class slots.

    A candidate belongs in a slot iff substituting it into the reference leaves
    the reference bracketing co-optimal under the substituted sentence's own
    benepar chart (score gap <= tol) — the same signal --soft-structure
    penalizes, so the grammar licenses exactly the fills the critic would not
    punish. One batched benepar pass over all (slot, candidate) substitutions;
    the observed word always stays; candidates that fail to parse are dropped.
    """
    from structural_score import gap, parse_words_batch

    words = list(tree.leaves())
    jobs, sents = [], []
    for k, s in enumerate(slots):
        for cand in slot_candidates(s["cat"], s["word"]):
            if cand != s["word"]:
                subst = list(words)
                subst[s["leaf"]] = cand
                jobs.append((k, cand))
                sents.append(subst)
    try:
        parses = parse_words_batch(sents) if sents else []
    except Exception as e:  # noqa: BLE001 — best-effort: fall back to full lists
        print(f"slot audit FAILED ({e!r}); keeping unfiltered slot lists")
        return {}
    kept = [{s["word"]} for s in slots]
    for (k, cand), (out_tree, nscores) in zip(jobs, parses):
        try:
            if gap(out_tree, tree, nscores) <= tol:
                kept[k].add(cand)
        except Exception:  # noqa: BLE001 — unverifiable candidate stays out
            pass
    out = {}
    for s, keep in zip(slots, kept):
        out[s["name"]] = sorted(keep)
        dropped = sorted(set(slot_candidates(s["cat"], s["word"])) - keep)
        note = f"  dropped: {', '.join(dropped)}" if dropped else ""
        print(f"slot audit: {s['name']} ({s['word']!r}) kept "
              f"{len(keep)}/{len(keep) + len(dropped)}{note}")
    return out


def parse_freeze_markers(text):
    """Strip user freeze markers ('[word]') from a reference and report which
    leaf indices they cover.

    Returns (clean_text, frozen_leaves): clean_text is `text` with all bracket
    characters removed; frozen_leaves is a set of 0-based indices into
    tokenize(clean_text) — equivalently into the parsed tree's leaves, since
    parse_reference_neural feeds benepar exactly these tokens (words=). Every
    word token whose match falls inside a '[ ... ]' pair is frozen to its
    reference surface by skeleton_from_tree; a bracket may span several words.
    Unbalanced brackets degrade gracefully: an unclosed '[' freezes to the end
    of the string, and a stray ']' is dropped. With no brackets the frozen set
    is empty and clean_text == text, so the whole feature is inert by default."""
    clean, spans, depth, start = [], [], 0, 0
    for ch in text:
        if ch == "[":
            if depth == 0:
                start = len(clean)
            depth += 1
        elif ch == "]":
            if depth > 0:
                depth -= 1
                if depth == 0:
                    spans.append((start, len(clean)))
        else:
            clean.append(ch)
    if depth > 0:  # unclosed '[': freeze through the end of the string
        spans.append((start, len(clean)))
    clean_text = "".join(clean)
    frozen = {i for i, m in enumerate(_WORD_RE.finditer(clean_text))
              if any(s <= m.start() < e for s, e in spans)}
    return clean_text, frozen


def _silence_benepar_import_noise():
    """Suppress the two benign third-party warnings benepar's first use emits:
    the SWIG DeprecationWarnings from importing sentencepiece (transformers
    loads it via the T5 tokenizer) and torch_struct's missing-`arg_constraints`
    UserWarning during chart parsing.

    Applied here — right before the parser loads — rather than at module import:
    torch (pulled in transitively by our other imports) prepends a catch-all
    ``("once", DeprecationWarning)`` filter, and `warnings` obeys the FIRST
    matching filter, so an ignore set at import time is shadowed by it.
    Re-applying once every import is complete puts ours back at the front.
    Each filter is scoped to its message so our own warnings still surface.
    (transformers' tokenizer/model-load notices are quieted separately in
    mimic.py — those are logging records, not `warnings`.)
    """
    warnings.filterwarnings(
        "ignore", category=DeprecationWarning,
        message=r"builtin type .* has no __module__ attribute")
    warnings.filterwarnings(
        "ignore", category=UserWarning,
        message=r".*does not define `arg_constraints`")


def as_written(normalized, reference):
    """The exemplar as written, in the grammar's rendering. `normalized`
    renders the tree's leaves, whose first word is lowercased for the
    grammar's dual casing, so on a cased exemplar it is not the exemplar;
    self-checks run on this instead. Falls back to `normalized` when the two
    differ by more than letter case."""
    lead = normalized[:len(normalized) - len(normalized.lstrip())]
    cased = lead + reference.strip()
    return cased if cased.lower() == normalized.lower() else normalized


def parse_reference_neural(text, keep_first_case=False):
    """Parse with benepar; returns (tree, normalized_text).

    The first word is lowercased (unless a proper noun or "I"): the grammar
    admits both casings of a lowercase first word (skeleton_from_tree), so
    the tree stores it lowercase. `keep_first_case=True` skips that: a
    user-bracketed first word ('[As far as] ...') is reproduced exactly as
    written (user ruling 2026-09-22, docs/BUG-frozen-first-word-bait.md §5).
    The parse itself always sees the original casing."""
    global _PARSER
    if _PARSER is None:
        _silence_benepar_import_noise()
        _PARSER = benepar.Parser("benepar_en3")
    words = tokenize(text)  # structural_score._WORD_RE: PTB clitic splitting
    tree = _PARSER.parse(benepar.InputSentence(words=words))
    pos0 = tree.leaf_treeposition(0)
    if (not keep_first_case
            and tree[pos0[:-1]].label() not in ("NNP", "NNPS")
            and tree[pos0] != "I"):
        tree[pos0] = tree[pos0].lower()
    return tree, "".join(render_leaves(tree.leaves(),
                                       [t for _, t in tree.pos()]))


async def check(subst_classes=False):
    """Run every coverage_harness.py case through the neural pathway's gate."""
    from coverage_harness import CASES

    failures = 0
    for case in CASES:
        t0 = time.perf_counter()
        tree, normalized = parse_reference_neural(case.sentence)
        parse_s = time.perf_counter() - t0
        try:
            cfg = BoolCFG.from_lark(
                skeleton_from_tree(tree, subst_classes=subst_classes))
            ok = await cfg.complete(list(normalized.encode())) == 0
        except Exception as e:  # noqa: BLE001
            ok, detail = False, repr(e)
        else:
            detail = "" if ok else "skeleton CFG rejects the reference"
        failures += not ok
        status = "PASS" if ok else "FAIL"
        print(f"  {status:5} {parse_s:5.2f}s  {case.sentence!r}")
        if not ok:
            print(f"      {detail}")
    print(f"\n{len(CASES) - failures}/{len(CASES)} sentences pass the neural pathway")
    return 1 if failures else 0


async def main():
    # Every inference default is the recipe (expkit.specs `full` preset), the
    # same config the harness runs; flags only override it.
    R = resolve_config({})
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--reference", default="Does the cat sleep?")
    ap.add_argument("--prompt", default="Ask about an animal at the zoo.")
    ap.add_argument("--model", default=R["model"])
    ap.add_argument("--particles", type=int, default=R["particles"])
    ap.add_argument("--max-tokens", type=int, default=R["max_tokens"])
    ap.add_argument("--best-of", type=int, default=R["best_of"])
    ap.add_argument("--temperature", type=float, default=None,
                    help="temper the LM logits (T>1 flattens): applied to the "
                    "potential itself, so the SMC posterior samples from "
                    "p_LM^(1/T) x grammar. Default 1.0, or 1.5 under "
                    "--unfreeze-all (whose wide slots otherwise collapse). "
                    "Moves need T=1")
    ap.add_argument("--propose-temp", type=float, default=None, metavar="T",
                    help="temper only the *proposal*: sample at T while a "
                    "detempering critic keeps the SMC target at --temperature "
                    "(which then defaults to 1.0 even under --unfreeze-all)")
    ap.add_argument("--ess-threshold", type=float, default=R["ess_threshold"],
                    metavar="F",
                    help="ESS fraction below which SMC resamples mid-run; 0 = "
                    "pure importance sampling (see mimic._run_seeds)")
    ap.add_argument("--slot-legality", action=argparse.BooleanOptionalAction,
                    default=R["slot_legality"],
                    help="per-slot token legality with exact restricted draws "
                    "(slot_legality.py; docs/BUG-frozen-first-word-bait.md). "
                    "--no-slot-legality falls back to AWRS over the global "
                    "chunk trie")
    ap.add_argument("--move-sweeps", type=int, default=R["move_sweeps"],
                    metavar="S",
                    help="block Metropolis-Hastings move sweeps at completion "
                    "(docs/PLAN-resample-move.md); exact, weights unchanged; "
                    "0 = off")
    ap.add_argument("--move-selection", choices=("surprisal", "uniform"),
                    default=R["move_selection"],
                    help="how moves pick blocks: by legal-set surprisal with "
                    "a uniform floor, or uniformly")
    ap.add_argument("--move-barriers", action=argparse.BooleanOptionalAction,
                    default=R["move_barriers"],
                    help="also move at frozen-word barriers mid-run (arm D of "
                    "docs/REPORT-resample-move.md; did not pay for its cost)")
    ap.add_argument("--pool", action=argparse.BooleanOptionalAction,
                    default=True,
                    help="merge all --best-of runs into one posterior and rank "
                    "it by exact rescore, as the harness does (POOLING.md); "
                    "--no-pool shows only the highest-evidence run")
    ap.add_argument("--chat", action="store_true")
    ap.add_argument("--contextual", action="store_true",
                    help="frame the prompt as text to continue rather than an "
                    "instruction to answer: the model sees 'Continue the "
                    "following text:' then the prompt verbatim and generates the "
                    "continuation directly (mutually exclusive with --chat)")
    ap.add_argument("--verify-structure", action=argparse.BooleanOptionalAction,
                    default=R["benepar_check"],
                    help="hard filter: re-parse each completed sentence with "
                    "benepar and reject it (at EOS) unless its structure "
                    "matches the reference's (unary-normalized)")
    ap.add_argument("--relax-closed", action="store_true",
                    help="experimental: relax closed-class leaves (determiners, "
                    "pronouns, prepositions, conjunctions, wh-words) to their "
                    "POS lists instead of freezing them, trusting the LM prior "
                    "to reject case/agreement violations")
    ap.add_argument("--unfreeze-all", action="store_true",
                    help="experimental: like --relax-closed, but also unfreeze "
                    "clause-embedding verbs and auxiliaries, with finite verbs "
                    "spanning both agreement forms so the model — not the "
                    "reference — picks agreement (no leaf frozen except "
                    "single-realization ones: to, there, punctuation)")
    ap.add_argument("--subst-classes", action=argparse.BooleanOptionalAction,
                    default=R["subst_classes"],
                    help="open the closed-class and complement-frame slot "
                    "types to their substitution classes (the lenient "
                    "system); --no-subst-classes is the strict system")
    ap.add_argument("--no-slot-audit", action="store_true",
                    help="skip the substitutability audit that filters each "
                    "relaxed closed-class slot to its parse-preserving "
                    "candidates")
    ap.add_argument("--show-tree", action="store_true")
    ap.add_argument("--show-grammar", action="store_true")
    ap.add_argument("--check", action="store_true",
                    help="run every coverage_harness.py sentence through the gate and exit")
    ap.add_argument("--lexicon", default=R["lexicon"],
                    help="word lists for the slot types; must be built by "
                    "lexicon_parsed.py")
    ap.add_argument("--no-canonical", action="store_true",
                    help="drop the canonical-tokenization critic (needs "
                    "--no-slot-legality --move-sweeps 0; reintroduces the "
                    "'wearing themes' BPE-trap sentences — see canonicality.py)")
    args = ap.parse_args()

    # Frozen-word markers ('[Hardly] had he ...'): strip the brackets so the
    # clean reference flows to the parser and the structural check, and keep
    # the covered leaf indices to pin in the skeleton. Inert with no brackets.
    args.reference, frozen_leaves = parse_freeze_markers(args.reference)

    load_lexicon(args.lexicon)
    if args.check:
        raise SystemExit(await check(subst_classes=args.subst_classes))

    if args.chat and args.contextual:
        raise SystemExit("--chat and --contextual are mutually exclusive")
    prompt_style = "chat" if args.chat else "contextual" if args.contextual else "plain"

    tree, normalized = parse_reference_neural(
        args.reference, keep_first_case=0 in frozen_leaves)
    print(f"reference: {args.reference!r}")
    if frozen_leaves:
        lv = tree.leaves()
        print(f"frozen words: {[lv[i] for i in sorted(frozen_leaves)]}")
    # A frozen leaf is emitted as a literal, so — unlike a relaxed slot — its
    # word never reaches the canonical trie via the lexicon. Register its bare
    # form so the trie knows both casings (' hardly'/' Hardly'); without the
    # capitalized variant the grammar-legal sentence-initial opener is trie-
    # illegal and every particle starves.
    canon_words = closed_class_words() | {tree.leaves()[i] for i in frozen_leaves}
    leaf_fills = {}
    skeleton_text = skeleton_from_tree(
        tree,
        freeze_closed=not (args.relax_closed or args.unfreeze_all),
        unfreeze_verbs=args.unfreeze_all,
        subst_classes=args.subst_classes,
        audit=None if args.no_slot_audit else audit_closed_slots,
        frozen_leaves=frozen_leaves,
        leaf_fills=leaf_fills,
    )
    # --unfreeze-all widens every slot; without tempering the posterior collapses
    # onto one high-frequency filler (the T-sweep sweet spot was ~1.5). With
    # --propose-temp the flattening moves into the proposal, so the target stays
    # untempered unless --temperature says otherwise.
    if args.temperature is None:
        args.temperature = (1.0 if args.propose_temp is not None
                            else 1.5 if args.unfreeze_all else 1.0)
    if args.propose_temp is not None:
        print(f"detempering critic: proposal T={args.propose_temp} -> "
              f"target T={args.temperature}")
    if args.show_tree:
        print("\n" + tree.pformat(margin=100))
    if args.show_grammar:
        print("\n--- skeleton grammar ---\n" + skeleton_text + "\n")

    exemplar = as_written(normalized, args.reference)
    cfg = BoolCFG.from_lark(skeleton_text)
    assert await cfg.complete(list(exemplar.encode())) == 0, (
        "skeleton grammar rejects the reference sentence — extraction bug"
    )
    if args.verify_structure:
        # Anchor on the skeleton-source tree (the expkit convention): the
        # target is the parse of the exemplar as written, which the grammar was
        # built from. benepar's analysis of the first word is case-sensitive
        # (capital "Please" -> VB; lowercase "please" -> RB), so the exemplar
        # self-check also runs on the exemplar as written.
        cfg = StructureFiltered(cfg, tree)
        assert await cfg.complete(list(exemplar.encode())) == 0, (
            "reference fails its own structural check — re-parse/tokenization mismatch"
        )
        print("structural filter: on (benepar round-trip at completion)")

    settings = resolve_config({
        "model": args.model, "particles": args.particles,
        "max_tokens": args.max_tokens, "best_of": args.best_of,
        "temperature": args.temperature, "propose_temp": args.propose_temp,
        "ess_threshold": args.ess_threshold,
        "canonical": not args.no_canonical,
        "slot_legality": args.slot_legality,
        "move_sweeps": args.move_sweeps,
        "move_selection": args.move_selection,
        "move_barriers": args.move_barriers,
        "prompt_style": prompt_style,
    })
    print(f"\nprompt: {args.prompt!r} (style: {prompt_style})")
    llm = make_llm(args.model, temperature=(args.propose_temp
                                            if args.propose_temp is not None
                                            else args.temperature))
    runs = await _run_seeds(cfg, args.prompt, settings, llm=llm,
                            canonical_words=canon_words,
                            canonical_chunks=chunk_strings(normalized),
                            leaf_fills=leaf_fills)
    if args.verify_structure:
        print(f"structural filter: {cfg.parses} distinct completions checked")
    for seed, seqs, _ in runs:
        if getattr(seqs, "move_stats", None):
            print(f"moves seed {seed}: {json.dumps(seqs.move_stats)}")

    if args.pool and args.best_of > 1:
        posterior = pool_posterior(runs)
        if posterior:
            scores = await rescore_exact(llm, list(posterior),
                                         temperature=args.temperature)
            print("\ngenerated (ranked by exact rescore; pooled mass shown "
                  "for reference):")
            for text in sorted(posterior, key=lambda t: -scores[t]):
                print(f"  {scores[text]:8.2f}  pooled={posterior[text]:.3f} "
                      f"{sentence_text(text)!r}")
            return
        print("\nno particle finished in any run; falling back to the best run:")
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
