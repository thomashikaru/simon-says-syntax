"""Shared test fixtures.

The parse-tree slot rules refuse to resolve a word list from anything but a
lexicon built by `lexicon_parsed.py` (docs/PLAN-parser-derived-lexicon.md:
Rule 1 and Rule 2 are one system, and the pre-2026-09 rules and tiers stay
reproducible at git tag `pre-parsed-lexicon`). So every test that BUILDS a
skeleton needs such a file — but no test may depend on the real
`lexicon.parsed.json` existing, since it is a cluster artifact built from the
parsed corpus. `parsed_lexicon` writes a tiny stand-in with a handful of words
per slot type and loads it, so the tests assert the RULES, not a vocabulary.

    pytestmark = pytest.mark.usefixtures("parsed_lexicon")   # whole module
    def test_x(parsed_lexicon): ...                          # one test
"""

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import mimic  # noqa: E402
import mimic_neural as mn  # noqa: E402

_VERBS = {  # base: (PL, SG, PAST, PROG, GER, PPART)
    "IV": (["sleep", "run"], ["sleeps", "runs"], ["slept", "ran"],
           ["sleeping", "running"], ["sleeping", "running"], ["slept", "run"]),
    "TV": (["see", "like"], ["sees", "likes"], ["saw", "liked"],
           ["seeing", "liking"], ["seeing", "liking"], ["seen", "liked"]),
    "DV": (["give", "send"], ["gives", "sends"], ["gave", "sent"],
           ["giving", "sending"], ["giving", "sending"], ["given", "sent"]),
}
_FRAMES = {  # frame: (PL, SG, PAST)
    "SCOMP": (["hope", "think"], ["hopes", "thinks"], ["hoped", "thought"]),
    "XCOMP": (["want", "try"], ["wants", "tries"], ["wanted", "tried"]),
    "ECM": (["let", "make"], ["lets", "makes"], ["let", "made"]),
    "LINK": (["look", "seem"], ["looks", "seems"], ["looked", "seemed"]),
}

MINIMAL_CATEGORIES = {
    "N_DET": ["cat", "dog", "house"],
    "N_BARE": ["work", "music", "rain"],
    "N_MOD": ["car", "school", "city"],
    "N_PL": ["cats", "dogs", "houses"],
    "ADJ_ATTR": ["big", "red", "sleepy"],
    "ADJ_PRED": ["big", "great", "happy", "nice", "conscious"],
    "ADJ_ER_ATTR": ["bigger", "better"],
    "ADJ_ER_PRED": ["bigger", "better"],
    "ADJ_EST_ATTR": ["biggest", "best"],
    "ADJ_EST_PRED": ["biggest", "best"],
    "ADV_DEG": ["very", "so"],
    "ADV_PRE": ["always", "just", "quickly"],
    "ADV_POST": ["quickly", "here", "deeply"],
    "MODAL": ["can", "will", "might", "must"],
    "DET": ["the", "a", "an", "this", "that", "some"],
    "POSS": ["my", "your", "his", "her", "its", "our", "their"],
    "PRON_NOM": ["i", "you", "he", "she", "it", "we", "they"],
    "PRON_ACC": ["me", "you", "him", "her", "it", "us", "them"],
    "PREP": ["of", "in", "on", "with", "at", "by", "for", "from"],
    "SUBORD": ["if", "when", "because", "while"],
    "CONJ": ["and", "or", "but"],
    "WHPRON": ["who", "what", "which"],
    "WHDET": ["which", "what", "that"],
    "WHADV": ["where", "when", "why", "how"],
    "NUM": ["one", "two", "three"],
}
for _base, _forms in _VERBS.items():
    for _infl, _words in zip(("PL", "SG", "PAST", "PROG", "GER", "PPART"),
                             _forms):
        MINIMAL_CATEGORIES[f"{_base}_{_infl}"] = _words
for _frame, _forms in _FRAMES.items():
    for _infl, _words in zip(("PL", "SG", "PAST"), _forms):
        MINIMAL_CATEGORIES[f"V_{_frame}_{_infl}"] = _words

# Every slot type a lexicon file must carry exists, even if empty — the rules
# never test for a class's existence.
for _cat in mn.LEXICON_SLOT_TYPES:
    MINIMAL_CATEGORIES.setdefault(_cat, [])


def write_parsed_lexicon(path, categories=None, meta=None):
    """Write a parsed-style lexicon file and return its path."""
    body = {"meta": {"builder": "lexicon_parsed", "k": 1, "n_words": 1000,
                     "note": "test stand-in", **(meta or {})},
            "categories": dict(categories or MINIMAL_CATEGORIES)}
    Path(path).write_text(json.dumps(body))
    return str(path)


@pytest.fixture
def parsed_lexicon(tmp_path):
    """Load a minimal `lexicon_parsed`-built lexicon for the duration of a
    test, then restore whatever was loaded before."""
    saved = (dict(mimic.LEXICON), mimic.LEXICON_META, mimic.LEXICON_SOURCE)
    path = write_parsed_lexicon(tmp_path / "lexicon.parsed.json")
    mimic.load_lexicon(path)
    yield path
    mimic.LEXICON.clear()
    mimic.LEXICON.update(saved[0])
    mimic.LEXICON_META, mimic.LEXICON_SOURCE = saved[1], saved[2]
