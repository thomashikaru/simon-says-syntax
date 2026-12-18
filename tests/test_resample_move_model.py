"""Real-model coupling test for resample_move.HFScorer (plan M2 part 3).

HFScorer runs one padded forward on the backend's HF module
(`llm.model.model`), the only undocumented genlm surface the moves use. This
pins it: its sentence log-probs must agree with PromptedLLM.prefix, and with
PromptedLLM.complete once the EOS position is included, within 0.5 nats
(Mac GPU computation-order noise is up to ~0.3 nats). Loads Llama-3.2-1B
from the local HF cache, so it runs only with RUN_MODEL=1:

    RUN_MODEL=1 HF_HUB_OFFLINE=1 .venv/bin/python -m pytest \\
        tests/test_resample_move_model.py -q -s
"""

import asyncio
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

pytestmark = pytest.mark.skipif(not os.environ.get("RUN_MODEL"),
                                reason="loads Llama-3.2-1B: set RUN_MODEL=1")

MODEL = "unsloth/Llama-3.2-1B"
SENTENCES = [
    " As far as I can tell, this year's oranges are so much sweeter than "
    "the others because of the summer heat wave.",
    " Colorless green ideas sleep furiously.",
    " If you want to be my lover, you've got to get with my friends.",
    " The ocean heat content rose again this year.",
    " you're not planning on staying long, are you?",
    " let's get some coffee.",
    " The greenhouse gas effect is so much stronger than the others.",
    " I didn't see him at the market.",
]


def test_hf_scorer_matches_prompted_llm():
    import mimic
    from resample_move import EOS_ID, HFScorer

    llm = mimic.make_llm(MODEL, prompt="Write a sentence.")
    tok = llm.model.tokenizer
    scorer = HFScorer(llm)
    reqs, toks = [], []
    for s in SENTENCES:
        ids = tok.encode(s, add_special_tokens=False)
        toks.append(llm.decode_tokens(ids))
        legal = [np.array([i]) for i in ids] + [np.array([EOS_ID])]
        reqs.append((ids, legal))
    res = asyncio.run(scorer.score(reqs))
    worst = 0.0
    for (tl, lz), t in zip(res, toks):
        ref_prefix = asyncio.run(llm.prefix(t))
        ref_complete = asyncio.run(llm.complete(t))
        d1 = abs(float(tl[:-1].sum()) - ref_prefix)
        d2 = abs(float(tl.sum()) - ref_complete)
        # singleton legal sets: legal mass == the token's own log-prob
        assert np.allclose(lz, tl, atol=1e-4)
        worst = max(worst, d1, d2)
        print(f"  prefix {ref_prefix:9.3f} Δ={d1:.3f}   complete "
              f"{ref_complete:9.3f} Δ={d2:.3f}")
    print(f"  worst |Δ| = {worst:.3f} nats")
    assert worst < 0.5
