"""Clitic hosts (mimic_neural._clitic_hosts, 2026-09-26 ruling):

- the word before "n't" is a whole-word negative-contraction class
  (NEG_FORMS), or frozen when it is not a do/have/be/modal slot;
- the word before 'm/'re/'ve and 's = is/has (tags VBP/VBZ) is frozen;
- possessive 's and 'll/'d (POS/MD) leave the word before open;
- a bare possessive apostrophe ("dogs' bones", tag POS) is not a junction:
  the next word keeps its space and its slot, and the host only takes words
  ending in s.

Trees are written by hand, so no parser is needed.

    .venv/bin/python -m pytest tests/test_contractions.py -q
"""

import asyncio
import sys
from pathlib import Path

import nltk
import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mimic_neural as mn  # noqa: E402
from genlm.control import BoolCFG  # noqa: E402

pytestmark = pytest.mark.usefixtures("parsed_lexicon")


def T(s):
    return nltk.Tree.fromstring(s)


def types_of(tree):
    return dict(zip(tree.leaves(), mn.slot_types(tree, subst_classes=True)))


def fills(tree):
    out = {}
    mn.skeleton_from_tree(tree, subst_classes=True, leaf_fills=out)
    return out


def surface(tree):
    return "".join(mn.render_leaves(tree.leaves(),
                                    [t for _, t in tree.pos()]))


def accepts(tree, text):
    g = mn.skeleton_from_tree(tree, subst_classes=True)
    return asyncio.run(BoolCFG.from_lark(g).complete(list(text.encode()))) == 0


CANT = T("(TOP (S (NP (PRP i)) (VP (MD ca) (RB n't) (VP (VB go))) (. .)))")
DOESNT = T("(TOP (S (NP (PRP she)) (VP (VBZ does) (RB n't) "
           "(VP (VB know))) (. .)))")
ISNT = T("(TOP (S (NP (PRP it)) (VP (VBZ is) (RB n't) (ADJP (JJ red))) "
         "(. .)))")
ITS = T("(TOP (S (NP (PRP it)) (VP (VBZ 's) (ADJP (JJ red))) (. .)))")
THEYRE = T("(TOP (S (NP (PRP they)) (VP (VBP 're) (ADJP (JJ red))) (. .)))")
WELL = T("(TOP (S (NP (PRP we)) (VP (MD 'll) (VP (VB go))) (. .)))")
DOGS = T("(TOP (S (NP (NP (DT the) (NN dog) (POS 's)) (NN bone)) "
         "(VP (VBZ is) (ADJP (JJ red))) (. .)))")
DOGS_PL = T("(TOP (S (NP (NP (DT the) (NNS dogs) (POS ')) (NNS bones)) "
            "(VP (VBP are) (ADJP (JJ red))) (. .)))")


def test_neg_forms_are_whole_words_split_like_the_parser():
    for cat, forms in mn.NEG_FORMS.items():
        for host, form in zip(mn.CLOSED[cat], forms, strict=True):
            assert mn.tokenize(form) == [host, "n't"]


def test_neg_host_gets_its_contraction_class():
    assert types_of(CANT)["ca"] == "MODAL_NEG"
    assert types_of(DOESNT)["does"] == "DO_NEG"
    assert types_of(ISNT)["is"] == "BE_NEG"
    assert types_of(CANT)["n't"] is None


def test_neg_slot_renders_only_listed_whole_forms():
    f = fills(CANT)
    words = {h.strip() + "n't" for h in f[1]}
    assert words == set(mn.NEG_FORMS["MODAL_NEG"])
    assert "willn't" not in words and "cann't" not in words
    assert accepts(CANT, " i couldn't go.")
    assert not accepts(CANT, " i willn't go.")


def test_neg_host_outside_the_classes_freezes():
    aint = T("(TOP (S (NP (PRP it)) (VP (VBP ai) (RB n't) (ADJP (JJ red))) "
             "(. .)))")
    assert types_of(aint)["ai"] is None


def test_agreeing_contraction_hosts_freeze():
    assert types_of(ITS)["it"] is None
    assert types_of(THEYRE)["they"] is None
    assert not accepts(THEYRE, " he're red.")


def test_ll_and_possessive_hosts_stay_open():
    assert types_of(WELL)["we"] is not None
    assert types_of(DOGS)["dog"] is not None
    assert len(fills(DOGS)[1]) > 1


def test_plural_possessive_spacing_and_open_next_word():
    assert surface(DOGS_PL) == " the dogs' bones are red."
    t = types_of(DOGS_PL)
    assert t["bones"] is not None
    assert t["dogs"].endswith(mn.SFINAL)
    assert all(w.strip().endswith("s") for w in fills(DOGS_PL)[1])
    assert accepts(DOGS_PL, " the dogs' bones are red.")


def test_split_contraction_artifact_still_glues():
    # `i ' m` (corpus artifact, apostrophe tagged VBP) keeps the old junction
    art = T("(TOP (S (NP (PRP i)) (VP (VBP ') (VBP m) (ADJP (JJ red))) "
            "(. .)))")
    assert surface(art) == " i'm red."
    assert types_of(art)["m"] is None


def test_tagless_rendering_unchanged():
    # callers without a tree (benchmark builders) keep the old behaviour
    assert "".join(mn.render_leaves(["the", "dogs", "'", "bones"])) == \
        " the dogs'bones"
