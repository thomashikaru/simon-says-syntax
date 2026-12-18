"""Workaround for a genlm-backend bug (present through 0.2.2 and upstream main).

`decode_vocab` force-loads a slow tokenizer whenever the model's tokenizer is
fast, but some models — GPT-NeoX/Pythia among them — ship only a fast
tokenizer, so `AutoTokenizer.from_pretrained(..., use_fast=False)` raises
ValueError before decode_vocab's own fallback logic can run. The byte-vocab
decoder itself handles fast byte-level-BPE tokenizers fine (it falls back to
the GPT-2 byte decoder, which is GPT-NeoX's scheme).

Importing this module patches the AutoTokenizer reference *inside
genlm.backend.tokenization.vocab only*: if the slow load fails because no
slow tokenizer class exists, keep the fast one.
"""

import genlm.backend.tokenization.vocab as _vocab

_real_from_pretrained = _vocab.AutoTokenizer.from_pretrained


class _ForgivingAutoTokenizer:
    @staticmethod
    def from_pretrained(name_or_path, *args, **kwargs):
        try:
            tok = _real_from_pretrained(name_or_path, *args, **kwargs)
        except ValueError:
            if kwargs.get("use_fast", True):
                raise  # not the missing-slow-tokenizer case
            kwargs["use_fast"] = True
            return _real_from_pretrained(name_or_path, *args, **kwargs)
        if not hasattr(tok, "get_vocab") and not kwargs.get("use_fast", True):
            # Same missing-slow-tokenizer case, different symptom: on some
            # repos (e.g. unsloth/Llama-3.2-1B) the slow load returns a bare
            # bool instead of raising.
            kwargs["use_fast"] = True
            return _real_from_pretrained(name_or_path, *args, **kwargs)
        return tok


_vocab.AutoTokenizer = _ForgivingAutoTokenizer
