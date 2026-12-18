"""LM-based evaluation scores: fluency and PMI topicality.

Both are exact `llm.complete` rescores of finished sentences (one forward
pass per text; the mimic.rescore_exact machinery), so they carry none of the
SMC estimator noise.

- fluency_logp: log p(text + eos | scoring prompt) under a scorer LM. The
  scorer defaults to the generator but should be a HELD-OUT larger model for
  the paper (pass --fluency-model to expkit.evaluate). Scored under the
  neutral prompt by default: an empty prompt is out-of-distribution for
  chat-tuned models and the neutral prompt is shared by every config.
- pmi_topicality: log p(text | topic prompt) - log p(text | neutral prompt).
  The planned depgen "topicality column": positive = the topic prompt makes
  the sentence more likely, i.e. the sentence is on-topic. Independent of
  the sentence's own base rate, so it doesn't reward generic sentences.
"""

from mimic import _set_prompt, rescore_exact


async def rescore_under_prompt(llm, texts, prompt, style="plain",
                               temperature=1.0):
    """{text: log p_T(text + eos | prompt)} — llm's prompt is (re)installed.

    Empty/whitespace-only texts (an unconstrained run can complete on its
    first token) are skipped — genlm's complete() crashes on an empty token
    list — so they simply have no score in the returned dict."""
    _set_prompt(llm, prompt, style)
    scorable = [t for t in texts if t and t.strip()]
    if not scorable:
        return {}
    return await rescore_exact(llm, scorable, temperature=temperature)


async def fluency_logp(llm, texts, neutral_prompt="Write a sentence.",
                       style="plain", temperature=1.0):
    return await rescore_under_prompt(llm, texts, neutral_prompt,
                                      style=style, temperature=temperature)


async def pmi_topicality(llm, texts, topic_prompt,
                         neutral_prompt="Write a sentence.",
                         style="plain", temperature=1.0):
    on = await rescore_under_prompt(llm, texts, topic_prompt, style=style,
                                    temperature=temperature)
    off = await rescore_under_prompt(llm, texts, neutral_prompt, style=style,
                                     temperature=temperature)
    return {t: on[t] - off[t] for t in texts if t in on and t in off}
