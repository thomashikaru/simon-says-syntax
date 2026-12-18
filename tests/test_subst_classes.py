"""Unit tests for Rule 1 — a slot's type is its POS tag plus its position in
the parse tree (docs/PLAN-parser-derived-lexicon.md).

    .venv/bin/python -m pytest tests/test_subst_classes.py -q

No model, no network, no lexicon: `slot_types` consults no word lists at all,
which is exactly what lets the same function type a corpus tree (to BUILD the
lists) and an exemplar (to USE them). One test per row of the Rule 1 table,
plus the complement-frame classifier, the closed-class wave, the auxiliary
paradigms, and the strict/lenient split the two config families rest on.
"""

import sys
from pathlib import Path

import nltk
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mimic  # noqa: E402
import mimic_neural as mn  # noqa: E402


def types(tree_str, **kw):
    """PTB string -> [(word, slot-type-or-None)] under the given flags."""
    tree = nltk.Tree.fromstring(tree_str)
    return list(zip(tree.leaves(), mn.slot_types(tree, **kw)))


def type_of(tree_str, word, **kw):
    return next(c for w, c in types(tree_str, **kw) if w == word)


# --- Rule 1, nouns ----------------------------------------------------------

NOUNS = ("(TOP (S (NP (DT the) (NN car) (NNS keys)) (VP (VBD sat) "
         "(PP (IN on) (NP (NN wood)))) (. .)))")


def test_noun_positions():
    got = dict(types(NOUNS, subst_classes=True))
    assert got["car"] == "N_MOD"    # directly before another noun
    assert got["keys"] == "N_PL"    # plural head
    assert got["wood"] == "N_BARE"  # singular head, no determiner
    determined = "(TOP (NP (DT a) (NN cat)))"
    assert type_of(determined, "cat", subst_classes=True) == "N_DET"


@pytest.mark.parametrize("left,want", [
    ("(DT the)", "N_DET"), ("(PRP$ my)", "N_DET"), ("(CD two)", "N_DET"),
])
def test_determiner_test_covers_the_whole_left_context(left, want):
    assert type_of(f"(TOP (NP {left} (NN cat)))", "cat",
                   subst_classes=True) == want


def test_plural_modifier_is_still_a_modifier():
    """N_MOD is about position, not number: "sales" in "sales figures"."""
    t = "(TOP (NP (DT the) (NNS sales) (NNS figures)))"
    assert type_of(t, "sales", subst_classes=True) == "N_MOD"
    assert type_of(t, "figures", subst_classes=True) == "N_PL"


def test_noun_before_a_proper_noun_is_a_modifier():
    t = "(TOP (NP (NN president) (NNP lincoln)))"
    assert type_of(t, "president", subst_classes=True) == "N_MOD"


# --- Rule 1, adjectives -----------------------------------------------------

ATTR_PLAIN = "(TOP (NP (DT a) (JJ big) (NN cat)))"
ATTR_ADJP = "(TOP (NP (DT a) (ADJP (JJ big)) (NN cat)))"
PRED = "(TOP (S (NP (PRP it)) (VP (VBZ is) (ADJP (JJ big)))))"


@pytest.mark.parametrize("tag,attr,pred", [
    ("JJ", "ADJ_ATTR", "ADJ_PRED"),
    ("JJR", "ADJ_ER_ATTR", "ADJ_ER_PRED"),
    ("JJS", "ADJ_EST_ATTR", "ADJ_EST_PRED"),
])
def test_adjective_position_by_degree(tag, attr, pred):
    # parent is NP
    assert type_of(f"(TOP (NP (DT a) ({tag} x) (NN cat)))", "x",
                   subst_classes=True) == attr
    # parent is ADJP whose parent is NP
    assert type_of(f"(TOP (NP (DT a) (ADJP ({tag} x)) (NN cat)))", "x",
                   subst_classes=True) == attr
    # predicative: ADJP under a VP
    assert type_of(f"(TOP (S (NP (PRP it)) (VP (VBZ is) (ADJP ({tag} x)))))",
                   "x", subst_classes=True) == pred


def test_adjective_position_is_the_same_on_both_paths():
    for t, want in ((ATTR_PLAIN, "ADJ_ATTR"), (ATTR_ADJP, "ADJ_ATTR"),
                    (PRED, "ADJ_PRED")):
        assert type_of(t, "big", subst_classes=True) == want
        assert type_of(t, "big", subst_classes=False) == want


# --- Rule 1, adverbs --------------------------------------------------------

DEG = "(TOP (S (NP (PRP it)) (VP (VBZ is) (ADJP (RB very) (JJ good)))))"
PRE_AUX = ("(TOP (S (NP (PRP he)) (VP (VBZ has) (ADVP (RB always)) "
           "(VP (VBN been) (ADJP (JJ happy))))))")
PRE_MODAL = ("(TOP (S (NP (PRP i)) (VP (ADVP (RB just)) (VP (VBP want) "
             "(S (VP (TO to) (VP (VB go))))))))")
POST = "(TOP (S (NP (PRP he)) (VP (VBD ran) (ADVP (RB quickly)))))"
NO_VERB = "(TOP (FRAG (ADVP (RB here)) (NP (DT the) (NN cat))))"
NEG = ("(TOP (S (NP (PRP he)) (VP (VBZ does) (RB not) "
       "(VP (VB sleep)))))")


@pytest.mark.parametrize("tree_str,word,want", [
    (DEG, "very", "ADV_DEG"),        # right sister is a JJ
    (PRE_AUX, "always", "ADV_PRE"),  # before the clause's head verb ("been")
    (PRE_MODAL, "just", "ADV_PRE"),
    (POST, "quickly", "ADV_POST"),   # after the clause's head verb
    (NO_VERB, "here", "ADV_POST"),   # no verb in the clause at all
])
def test_adverb_position(tree_str, word, want):
    assert type_of(tree_str, word, subst_classes=True) == want
    assert type_of(tree_str, word, subst_classes=False) == want


def test_degree_adverb_before_another_adverb():
    t = "(TOP (S (NP (PRP he)) (VP (VBD ran) (ADVP (RB very) (RB quickly)))))"
    assert type_of(t, "very", subst_classes=True) == "ADV_DEG"
    assert type_of(t, "quickly", subst_classes=True) == "ADV_POST"


def test_not_stays_frozen():
    assert type_of(NEG, "not", subst_classes=True) is None
    assert type_of(NEG, "not", subst_classes=False) is None


def test_comparative_adverbs_stay_frozen():
    """RBR/RBS are left where they were: no position rule opens them."""
    t = "(TOP (S (NP (PRP he)) (VP (VBD ran) (ADVP (RBR faster)))))"
    assert type_of(t, "faster", subst_classes=True) is None


def test_the_ly_rule_is_gone():
    """Position, not spelling: a non-ly adverb after the verb opens, and an
    -ly adverb gets no special treatment."""
    t = "(TOP (S (NP (PRP he)) (VP (VBD went) (ADVP (RB home)))))"
    assert type_of(t, "home", subst_classes=True) == "ADV_POST"


# --- Rule 1, -ing forms -----------------------------------------------------

PROG = ("(TOP (S (NP (PRP he)) (VP (VBZ is) (VP (VBG going) "
        "(PP (IN to) (NP (NN town)))))))")
PROG_RB = ("(TOP (S (NP (PRP he)) (VP (VBZ is) (RB not) (VP (VBG going) "
           "(PP (IN to) (NP (NN town)))))))")
PROG_RB2 = ("(TOP (S (NP (PRP he)) (VP (VBD was) (ADVP (RB quickly)) "
            "(VP (VBG running)))))")
GER = ("(TOP (S (NP (NN swimming)) (VP (VBZ is) (ADJP (JJ fun)))))")
GER_PREP = ("(TOP (S (NP (PRP he)) (VP (VBD left) (PP (IN after) "
            "(S (VP (VBG eating) (NP (DT the) (NN cake))))))))")


def test_ing_after_be_is_progressive():
    assert type_of(PROG, "going", subst_classes=True) == "IV_PROG"


def test_ing_auxiliary_search_skips_adverb_tagged_leaves():
    """The search skips leaves TAGGED RB — not a word list. "is not going"
    and "was quickly running" are both progressive."""
    assert type_of(PROG_RB, "going", subst_classes=True) == "IV_PROG"
    assert type_of(PROG_RB2, "running", subst_classes=True) == "IV_PROG"


def test_ing_without_a_be_auxiliary_is_a_gerund():
    assert type_of(GER_PREP, "eating", subst_classes=True) == "TV_GER"


def test_participle_typing_is_the_same_on_both_paths():
    for t, word, want in ((PROG, "going", "IV_PROG"),
                          (PROG_RB2, "running", "IV_PROG"),
                          (GER_PREP, "eating", "TV_GER")):
        assert type_of(t, word, subst_classes=False) == want


PASSIVE = ("(TOP (S (NP (DT the) (NN cat)) (VP (VBD was) "
           "(VP (VBN chased)))))")
PERFECT = ("(TOP (S (NP (PRP he)) (VP (VBZ has) (VP (VBN seen) "
           "(NP (DT the) (NN cat))))))")


def test_en_forms_keep_their_auxiliary_typing():
    assert type_of(PASSIVE, "chased", subst_classes=True) == "TV_PPART"
    assert type_of(PERFECT, "seen", subst_classes=True) == "TV_PPART"


# --- Rule 1, proper nouns ---------------------------------------------------

@pytest.mark.parametrize("tag,word", [
    ("NNP", "europe"), ("NNP", "Europe"), ("NNP", "alice"), ("NNP", "mr"),
    ("NNPS", "alps"),
])
def test_proper_nouns_always_freeze(tag, word):
    t = f"(TOP (NP ({tag} {word})))"
    assert type_of(t, word, subst_classes=True) is None
    assert type_of(t, word, subst_classes=False) is None


# --- complement frames ------------------------------------------------------

SCOMP = "(TOP (S (NP (PRP i)) (VP (VBP hope) (SBAR (S (NP (PRP it)) (VP (VBZ rains)))))))"
XCOMP = "(TOP (S (NP (PRP i)) (VP (VBP want) (S (VP (TO to) (VP (VB go)))))))"
ECM = "(TOP (S (VP (VB let) (S (NP (PRP him)) (VP (VB go))))))"
LINK = "(TOP (S (NP (PRP it)) (VP (VBZ looks) (ADJP (JJ great)))))"
WH = "(TOP (S (NP (PRP i)) (VP (VBP know) (SBAR (WHNP (WP what)) (S (NP (PRP it)) (VP (VBD was)))))))"
PRT = "(TOP (S (NP (PRP i)) (VP (VBP get) (PRT (RP up)))))"
OPRD = "(TOP (S (VP (VB make) (NP (PRP him)) (ADJP (JJ aware)))))"


@pytest.mark.parametrize("tree_str,verb,want", [
    (SCOMP, "hope", "V_SCOMP_PL"),   # finite that/bare-S complement
    (XCOMP, "want", "V_XCOMP_PL"),   # to-infinitive
    (ECM, "let", "V_ECM_PL"),        # bare small clause
    (LINK, "looks", "V_LINK_SG"),    # predicative adjective
])
def test_frame_opens_its_class(tree_str, verb, want):
    """slot_types returns the CONCRETE agreement class; the terminal that
    spans both (V_LINK_ANY) is skeleton_from_tree's job."""
    assert type_of(tree_str, verb, subst_classes=True) == want


def test_frame_classes_are_never_gated_on_the_lexicon():
    """The old rules asked whether `V_SCOMP_SG` was in the loaded tier and
    silently froze the slot if not. Classes always exist now — that gate is
    what made the same function answer differently on a corpus tree."""
    saved = dict(mimic.LEXICON)
    mimic.LEXICON.clear()
    try:
        assert type_of(SCOMP, "hope", subst_classes=True) == "V_SCOMP_PL"
        assert type_of(LINK, "looks", subst_classes=True) == "V_LINK_SG"
    finally:
        mimic.LEXICON.clear()
        mimic.LEXICON.update(saved)


# "some butchers dare not look ...": an S complement with NO subject. This is
# the semi-modal frame, not ECM -- opening it produced the ungrammatical "the
# students MAKE NOT FEEL for the words" in the v2 A/B.
SEMIMODAL = ("(TOP (S (NP (NNS butchers)) (VP (VBP dare) "
             "(S (RB not) (VP (VB look))))))")


@pytest.mark.parametrize("tree_str,verb", [
    (WH, "know"),      # wh-complements are not interchangeable with that-clauses
    (PRT, "get"),      # the particle selects the verb lexically
    (OPRD, "make"),    # object predicate: a different frame from LINK
    (SEMIMODAL, "dare"),  # subjectless bare complement: not ECM
])
def test_uncovered_frames_stay_frozen(tree_str, verb):
    assert type_of(tree_str, verb, subst_classes=True) is None


def test_ecm_requires_an_overt_subject():
    assert type_of(ECM, "let", subst_classes=True) == "V_ECM_PL"
    assert type_of(SEMIMODAL, "dare", subst_classes=True) is None


# "grass grows out of the tiles": PP(IN out, PP(IN of, NP ...)). "out" takes a
# PP complement, so it is the first half of a complex preposition and is bound
# to "of" -- opening it produced "apartheid refers TO OF the countries".
COMPLEX_PREP = ("(TOP (S (NP (NN grass)) (VP (VBZ grows) "
                "(PP (IN out) (PP (IN of) (NP (DT the) (NNS tiles)))))))")


def test_complex_preposition_head_stays_frozen():
    assert type_of(COMPLEX_PREP, "out", subst_classes=True) is None
    # the inner preposition heads an NP and opens normally
    assert type_of(COMPLEX_PREP, "of", subst_classes=True) == "PREP"


# --- the adjunct fix --------------------------------------------------------

ADJUNCT = ("(TOP (S (NP (PRP i)) (VP (VBP like) (NP (PRP it)) "
           "(SBAR (IN because) (S (NP (PRP it)) (VP (VBZ helps)))))))")
COMPL_THAT = ("(TOP (S (NP (PRP i)) (VP (VBP say) "
              "(SBAR (IN that) (S (NP (PRP it)) (VP (VBZ helps)))))))")


def test_adjunct_clause_does_not_freeze_the_verb():
    assert type_of(ADJUNCT, "like", subst_classes=True) == "TV_PL"
    assert type_of(ADJUNCT, "because", subst_classes=True) == "SUBORD"


def test_complementizer_that_stays_frozen():
    assert type_of(COMPL_THAT, "that", subst_classes=True) is None
    assert type_of(COMPL_THAT, "say", subst_classes=True) == "V_SCOMP_PL"


# --- auxiliary paradigms ----------------------------------------------------

@pytest.mark.parametrize("tag,word,want", [
    ("VBD", "was", "BE_FIN"), ("VBZ", "is", "BE_FIN"),
    ("VBD", "did", "DO_FIN"), ("VBZ", "does", "DO_FIN"),
    ("VBZ", "has", "HAVE_FIN"), ("VBD", "had", "HAVE_FIN"),
])
def test_finite_aux_spans_its_own_paradigm(tag, word, want):
    t = f"(TOP (S (NP (PRP it)) (VP ({tag} {word}))))"
    assert type_of(t, word, subst_classes=True) == want


def test_aux_paradigms_never_merge():
    """do/have/be select different complements, so the classes stay disjoint —
    a DO<->HAVE swap is a frame error, not an agreement one."""
    assert set(mn.CLOSED["DO_FIN"]).isdisjoint(mn.CLOSED["HAVE_FIN"])
    assert set(mn.CLOSED["BE_FIN"]).isdisjoint(mn.CLOSED["DO_FIN"])


def test_bare_aux_stays_frozen():
    """"might HAVE gone": no tense/number to span, the modal fixes the form."""
    t = "(TOP (S (NP (PRP i)) (VP (MD might) (VP (VB have) (VP (VBN gone))))))"
    assert type_of(t, "have", subst_classes=True) is None


# --- closed-class wave ------------------------------------------------------

@pytest.mark.parametrize("tree_str,word,want", [
    ("(TOP (NP (PRP$ my) (NN cat)))", "my", "POSS"),
    ("(TOP (NP (NN cats) (CC and) (NN dogs)))", "and", "CONJ"),
    ("(TOP (SBAR (WHNP (WP who)) (S (VP (VBZ sleeps)))))", "who", "WHPRON"),
    ("(TOP (SBAR (WHADVP (WRB where)) (S (VP (VBZ sleeps)))))", "where",
     "WHADV"),
    ("(TOP (SBAR (WHNP (WDT which)) (S (VP (VBZ sleeps)))))", "which",
     "WHDET"),
    ("(TOP (NP (CD 5) (NNS cats)))", "5", "NUM"),
    ("(TOP (PP (IN of) (NP (DT the) (NN cat))))", "of", "PREP"),
    ("(TOP (NP (DT the) (NN cat)))", "the", "DET"),
])
def test_closed_classes_open(tree_str, word, want):
    assert type_of(tree_str, word, subst_classes=True) == want


def test_in_before_clause_is_a_subordinator_not_a_preposition():
    sub = "(TOP (SBAR (IN if) (S (NP (PRP it)) (VP (VBZ rains)))))"
    prep = "(TOP (PP (IN in) (NP (DT the) (NN rain))))"
    assert type_of(sub, "if", subst_classes=True) == "SUBORD"
    assert type_of(prep, "in", subst_classes=True) == "PREP"


def test_pronoun_case_from_position():
    t = ("(TOP (S (NP (PRP he)) (VP (VBZ sees) (NP (PRP her)))))")
    got = dict(types(t, subst_classes=True))
    assert got["he"] == "PRON_NOM" and got["her"] == "PRON_ACC"


# --- the strict path --------------------------------------------------------

STRICT_FROZEN = [SCOMP, XCOMP, ECM, LINK, WH, PRT, OPRD, ADJUNCT, COMPL_THAT]


@pytest.mark.parametrize("tree_str", STRICT_FROZEN)
def test_strict_path_freezes_the_closed_classes(tree_str):
    """The strict config differs from the lenient one ONLY in the closed
    classes and the complement-frame verbs; the open-class rules are the same
    on both paths (test_adjective_position_is_the_same_on_both_paths, etc.)."""
    for word, cat in types(tree_str, subst_classes=False):
        if word in ("hope", "want", "let", "looks", "know", "get", "make",
                    "because", "that", "i", "it", "him", "the", "to", "up",
                    "what", "was"):
            assert cat is None, f"{word!r} opened on the strict path"


def test_strict_and_lenient_agree_on_open_classes():
    t = ("(TOP (S (NP (DT the) (JJ big) (NN car) (NNS keys)) "
         "(VP (VBD sat) (ADVP (RB there))) (. .)))")
    strict = dict(types(t, subst_classes=False))
    lenient = dict(types(t, subst_classes=True))
    for w in ("big", "car", "keys", "sat", "there"):
        assert strict[w] == lenient[w] and strict[w] is not None
    assert strict["the"] is None and lenient["the"] == "DET"


# --- sequence-level freezes -------------------------------------------------

def test_frozen_leaf_index_pins_that_leaf():
    """User freeze markers ('[big]') pin a leaf before any rule runs; leaves
    of ATTR_PLAIN are the / big / cat, so index 1 is the adjective."""
    assert type_of(ATTR_PLAIN, "big", subst_classes=True) == "ADJ_ATTR"
    got = dict(types(ATTR_PLAIN, subst_classes=True, frozen_leaves={1}))
    assert got["big"] is None and got["cat"] == "N_DET"


# --- agreement spanning (emission, not typing) ------------------------------

AGREE_SG = ("(TOP (S (NP (PRP he)) (VP (VBZ sees) (NP (DT the) (NN cat)))))")
AGREE_PL = ("(TOP (S (NP (PRP they)) (VP (VBP see) (NP (DT the) (NN cat)))))")


@pytest.mark.parametrize("tree_str,word,concrete", [
    (AGREE_SG, "sees", "TV_SG"), (AGREE_PL, "see", "TV_PL"),
])
def test_finite_present_verbs_span_both_agreements(parsed_lexicon, tree_str,
                                                   word, concrete):
    """slot_types returns the concrete class (that is what gets counted);
    skeleton_from_tree emits one terminal spanning both, so a model that has
    already committed to a subject picks the agreeing form itself."""
    assert type_of(tree_str, word, subst_classes=True) == concrete
    grammar = mn.skeleton_from_tree(nltk.Tree.fromstring(tree_str),
                                    subst_classes=True)
    line = next(l for l in grammar.splitlines() if l.startswith("TV_ANY:"))
    assert "TV_SG" not in grammar and "TV_PL" not in grammar
    union = set(mimic.LEXICON["TV_SG"]) | set(mimic.LEXICON["TV_PL"])
    for w in union | {word}:
        assert f'" {w}"' in line


def test_past_and_bare_verbs_do_not_span(parsed_lexicon):
    past = "(TOP (S (NP (PRP he)) (VP (VBD saw) (NP (DT the) (NN cat)))))"
    grammar = mn.skeleton_from_tree(nltk.Tree.fromstring(past),
                                    subst_classes=True)
    assert "TV_PAST:" in grammar and "TV_ANY" not in grammar


def test_strict_path_also_spans_nothing_it_freezes(parsed_lexicon):
    """The strict path keeps its finite verbs at the reference's agreement:
    its subject is frozen, so there is no open chain-mate to agree with."""
    grammar = mn.skeleton_from_tree(nltk.Tree.fromstring(AGREE_SG),
                                    subst_classes=False)
    assert "TV_SG:" in grammar and "TV_ANY" not in grammar


# --- the slot-type inventory ------------------------------------------------

def test_every_returned_type_is_in_the_inventory():
    """Rule 2 writes one list per inventory name; a type slot_types can emit
    but lexicon_parsed.py does not know about would have no word list."""
    seen = set()
    for t in ([NOUNS, ATTR_PLAIN, PRED, DEG, PRE_AUX, POST, PROG, GER_PREP,
               PASSIVE, PERFECT, SCOMP, XCOMP, ECM, LINK, ADJUNCT,
               COMPLEX_PREP]):
        for _, cat in types(t, subst_classes=True):
            if cat is not None:
                seen.add(cat)
    assert seen and seen <= set(mn.SLOT_TYPES)
