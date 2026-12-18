"""Corpus sentence dump + benepar constituency parse (PLAN-parser-derived-lexicon).

Two stages, deliberately split so the network-bound half runs where there is
internet (a laptop) and the compute-bound half runs as a CPU SLURM array:

  dump   stream the two corpus sources, split into sentences, tokenize, filter,
         and write one sentence per line to corpus_text/*.txt.gz + manifest.json
  parse  parse one contiguous shard of those lines with benepar_en3 and write
         one bracketed tree per line to corpus_trees/shard_XXXX.trees.gz

The sources and word budgets are exactly corpus_stats.py's (20M whitespace
words of simplewiki + 10M of OpenSubtitles); this module reuses its generators
so the two passes see the same text.  Sentence splitting happens in `dump`, so
compute nodes need no NLTK data -- only the benepar model.

  .venv/bin/python corpus_parse.py dump
  .venv/bin/python corpus_parse.py parse --shard 0 --n-shards 200
"""

import argparse
import datetime
import gzip
import hashlib
import json
import math
import os
import sys
import time
import warnings

TEXT_FILES = [("simplewiki", "simplewiki.txt.gz"),
              ("opensubtitles", "opensubtitles.txt.gz")]
MIN_TOKENS, MAX_TOKENS = 3, 40

# Well-formedness: a kept line must look like a sentence. Wiki dumps carry
# table rows ("2000 - 01 rowspan 5 Plymouth Argyle ...") and reference lines,
# and subtitles carry OCR debris ("can l ?", "I d like"); after tokenizing,
# neither starts with a capitalized word and ends with terminal punctuation,
# and the debris shows up as stray one-letter tokens (English has exactly two
# one-letter words, a and I). A rule over the token sequence, no word list;
# lexicon_parsed.count applies the same test to each tree's leaves, so
# parses made before the rule existed need not be redone.
TERMINALS = (".", "!", "?")
WELLFORMED_RULE = ("first token capitalized, last token one of . ! ?, "
                   "no one-letter alphabetic token other than a/A/i/I, "
                   "and no bare clitic remnant (ll, re, ve)")

# What is left of 'll/'re/'ve when the source text lost the apostrophe
# ("I ll go"); the one-letter rule already catches m/s/d/t. Such debris
# otherwise enters the counts as words ("ll" as a modal).
CLITIC_REMNANTS = {"ll", "re", "ve"}


def is_wellformed(tokens):
    tokens = list(tokens)
    if len(tokens) < 2 or not tokens[0][:1].isupper():
        return False
    if tokens[-1] not in TERMINALS:
        return False
    return not any((len(t) == 1 and t.isalpha() and t.lower() not in ("a", "i"))
                   or t.lower() in CLITIC_REMNANTS for t in tokens)


# --------------------------------------------------------------------------
# dump
# --------------------------------------------------------------------------


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def cmd_dump(args):
    import nltk

    import corpus_stats
    # structural_score.tokenize is the project's shared PTB tokenizer
    # (_WORD_RE: clitic splitting, `...`, hyphens as separate tokens) -- the
    # same one parse_reference_neural feeds to benepar.
    from structural_score import tokenize

    out_dir = args.out
    os.makedirs(out_dir, exist_ok=True)

    sources = [
        ("simplewiki", "simplewiki.txt.gz", int(args.words_wiki),
         lambda n: corpus_stats.simplewiki_docs(n)),
        ("opensubtitles", "opensubtitles.txt.gz", int(args.words_subs),
         lambda n: corpus_stats.opensubtitles_docs(n)),
    ]

    manifest = {
        "built": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
        "budgets_whitespace_words": {"simplewiki": int(args.words_wiki),
                                     "opensubtitles": int(args.words_subs)},
        "filters": {
            "sentence_splitter": "nltk.sent_tokenize (punkt)",
            "tokenizer": "structural_score.tokenize (_WORD_RE, PTB clitic splitting)",
            "min_tokens": MIN_TOKENS,
            "max_tokens": MAX_TOKENS,
            "ascii_rule": "drop any sentence whose raw text contains a "
                          "non-ASCII character (ord > 127)",
            "wellformed_rule": WELLFORMED_RULE,
            "order": "ascii check on the raw sentence, then token-count "
                     "range, then the well-formedness rule on the tokens",
        },
        "versions": {
            "python": sys.version.split()[0],
            "nltk": nltk.__version__,
            "benepar": _benepar_version(),
            "torch": _torch_version(),
        },
        "sources": {},
        "file_order": [name for name, _ in TEXT_FILES],
    }

    t0 = time.time()
    line_start = 0
    for name, fname, budget, make_docs in sources:
        if budget <= 0:
            continue
        path = os.path.join(out_dir, fname)
        tmp = path + ".tmp"
        n_docs = n_sents = kept = n_tokens = 0
        drop_ascii = drop_len = drop_wf = 0
        with gzip.open(tmp, "wt", encoding="utf-8") as f:
            for doc in make_docs(budget):
                n_docs += 1
                for sent in nltk.sent_tokenize(doc):
                    n_sents += 1
                    if not sent.isascii():
                        drop_ascii += 1
                        continue
                    toks = tokenize(sent)
                    if not (MIN_TOKENS <= len(toks) <= MAX_TOKENS):
                        drop_len += 1
                        continue
                    if not is_wellformed(toks):
                        drop_wf += 1
                        continue
                    f.write(" ".join(toks) + "\n")
                    kept += 1
                    n_tokens += len(toks)
                if n_docs % 20000 == 0:
                    print(f"[{time.time()-t0:7.0f}s] {name}: {n_docs:,} docs, "
                          f"{kept:,} sentences kept", flush=True)
        os.replace(tmp, path)
        manifest["sources"][name] = {
            "file": fname,
            "docs": n_docs,
            "sentences_seen": n_sents,
            "sentences_kept": kept,
            "dropped_non_ascii": drop_ascii,
            "dropped_token_range": drop_len,
            "dropped_not_wellformed": drop_wf,
            "tokens_kept": n_tokens,
            "sha256": _sha256(path),
            "line_start": line_start,     # global line index of this file's
            "line_count": kept,           # first line (shards run over both)
        }
        line_start += kept
        print(f"[{time.time()-t0:7.0f}s] {name} done: {n_docs:,} docs, "
              f"{kept:,}/{n_sents:,} sentences kept, {n_tokens:,} tokens "
              f"(dropped {drop_ascii:,} non-ascii, {drop_len:,} out of range, "
              f"{drop_wf:,} not well-formed)",
              flush=True)

    manifest["total_lines"] = line_start
    manifest["total_tokens"] = sum(s["tokens_kept"]
                                   for s in manifest["sources"].values())
    mpath = os.path.join(out_dir, "manifest.json")
    with open(mpath, "w") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    print(f"wrote {mpath}: {manifest['total_lines']:,} sentences, "
          f"{manifest['total_tokens']:,} tokens")


def _benepar_version():
    try:
        import importlib.metadata as md
        return md.version("benepar")
    except Exception:
        return "unknown"


def _torch_version():
    try:
        import torch
        return torch.__version__
    except Exception:
        return "unknown"


# --------------------------------------------------------------------------
# parse
# --------------------------------------------------------------------------


def _silence_benepar_import_noise():
    """Mirrors mimic_neural._silence_benepar_import_noise (kept a copy so this
    script never imports mimic_neural): the sentencepiece SWIG
    DeprecationWarnings and torch_struct's missing-`arg_constraints`
    UserWarning, re-applied after every import so torch's catch-all
    ("once", DeprecationWarning) filter does not shadow them."""
    warnings.filterwarnings(
        "ignore", category=DeprecationWarning,
        message=r"builtin type .* has no __module__ attribute")
    warnings.filterwarnings(
        "ignore", category=UserWarning,
        message=r".*does not define `arg_constraints`")


def load_manifest(text_dir):
    with open(os.path.join(text_dir, "manifest.json")) as f:
        return json.load(f)


def shard_bounds(total, shard, n_shards):
    """Contiguous block of global line indices owned by `shard`.

    The global index runs over simplewiki's lines first, then opensubtitles'
    (manifest `file_order`).  Shard I owns
    [I*ceil(total/N), min(total, (I+1)*ceil(total/N))) -- so every shard but
    the last has exactly ceil(total/N) lines and the mapping depends only on
    (total, N), never on how many shards have already run.
    """
    per = math.ceil(total / n_shards)
    lo = min(shard * per, total)
    hi = min(lo + per, total)
    return lo, hi


def iter_lines(text_dir, manifest, lo, hi):
    """Yield the global lines [lo, hi) in manifest file order."""
    for name in manifest["file_order"]:
        src = manifest["sources"].get(name)
        if not src:
            continue
        start, count = src["line_start"], src["line_count"]
        end = start + count
        if end <= lo or start >= hi:
            continue
        with gzip.open(os.path.join(text_dir, src["file"]), "rt",
                       encoding="utf-8") as f:
            for i, line in enumerate(f, start=start):
                if i < lo:
                    continue
                if i >= hi:
                    break
                yield line.rstrip("\n")


def _recover_part(path):
    """Complete lines of a (possibly truncated) .part file, rewritten clean.

    The .part is a gzip stream flushed once per batch, so a killed or
    timed-out shard can leave an unterminated member.  Read what decompresses,
    drop any partial tail, and rewrite the file so appending is safe.
    """
    lines = []
    try:
        with gzip.open(path, "rt", encoding="utf-8") as f:
            for line in f:
                if not line.endswith("\n"):
                    break            # truncated final line
                lines.append(line)
    except (EOFError, OSError) as exc:
        print(f"  note: {path} is truncated ({exc}); "
              f"keeping {len(lines)} complete lines", flush=True)
    tmp = path + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        f.writelines(lines)
    os.replace(tmp, path)
    return len(lines)


def cmd_parse(args):
    import benepar
    from nltk import Tree

    manifest = load_manifest(args.text)
    total = manifest["total_lines"]
    lo, hi = shard_bounds(total, args.shard, args.n_shards)
    os.makedirs(args.out, exist_ok=True)
    final = os.path.join(args.out, f"shard_{args.shard:04d}.trees.gz")
    part = final + ".part"

    if os.path.exists(final):
        print(f"{final} exists -- nothing to do.")
        return 0
    if hi <= lo:
        print(f"shard {args.shard}/{args.n_shards}: empty range "
              f"[{lo}, {hi}) of {total}; writing empty file.")
        with gzip.open(part, "wt", encoding="utf-8"):
            pass
        os.replace(part, final)
        return 0

    done = 0
    if os.path.exists(part):
        done = _recover_part(part)
        print(f"resuming {part}: {done} of {hi-lo} sentences already parsed",
              flush=True)

    print(f"shard {args.shard}/{args.n_shards}: global lines [{lo}, {hi}) "
          f"of {total} ({hi-lo} sentences), starting at offset {done}",
          flush=True)

    _silence_benepar_import_noise()
    # Mirrors mimic_neural.parse_reference_neural: the same benepar_en3 model,
    # fed pre-tokenized words via benepar.InputSentence(words=...), and the
    # nltk.Tree it returns is used as-is.  (Unlike parse_reference_neural this
    # does NOT lowercase the first leaf: shard lines must round-trip to exactly
    # the input tokens.)
    t_load = time.time()
    parser = benepar.Parser("benepar_en3")
    print(f"parser loaded in {time.time()-t_load:.1f}s", flush=True)

    failures = 0
    n = 0
    t0 = time.time()
    with gzip.open(part, "at", encoding="utf-8") as out:
        batch, batch_words = [], []

        def flush_batch():
            nonlocal failures
            if not batch:
                return
            try:
                trees = list(parser.parse_sents(batch))
            except Exception:
                trees = None
            if trees is None or len(trees) != len(batch):
                trees = []
                for sent in batch:            # isolate the offender
                    try:
                        trees.append(parser.parse(sent))
                    except Exception:
                        trees.append(None)
            for tree, words in zip(trees, batch_words):
                if tree is None:
                    failures += 1
                    out.write("\n")
                    continue
                try:
                    out.write(_render(Tree, tree, words) + "\n")
                except Exception:
                    failures += 1
                    out.write("\n")
            batch.clear()
            batch_words.clear()
            out.flush()      # gzip sync point: a killed shard resumes here

        for line in iter_lines(args.text, manifest, lo + done, hi):
            words = line.split(" ")
            batch.append(benepar.InputSentence(words=words))
            batch_words.append(words)
            if len(batch) >= args.batch:
                flush_batch()
            n += 1
            if n % 1000 == 0:
                el = time.time() - t0
                print(f"  {n:,}/{hi-lo-done:,} sentences  {el:7.0f}s  "
                      f"{n/max(el,1e-9):.1f} sent/s  failures={failures}",
                      flush=True)
        flush_batch()

    el = time.time() - t0
    os.replace(part, final)
    print(f"wrote {final}: {hi-lo} lines "
          f"({n} parsed this run, {failures} failures) in {el:.0f}s "
          f"({n/max(el,1e-9):.1f} sent/s)", flush=True)
    try:
        import resource
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        # Linux reports KiB, macOS bytes
        mb = rss / 1024 if sys.platform.startswith("linux") else rss / 1024**2
        print(f"max RSS: {mb:.0f} MB")
    except Exception:
        pass
    return 0


def _render(Tree, tree, words):
    """One line: `tree.pformat(margin=10**9)`, TOP-rooted, leaves == words."""
    if tree.label() != "TOP":
        tree = Tree("TOP", [tree])
    leaves = tree.leaves()
    if leaves != list(words):
        raise ValueError(f"leaf mismatch: {leaves} != {list(words)}")
    line = tree.pformat(margin=10 ** 9)
    if "\n" in line:
        raise ValueError("tree.pformat produced a newline")
    return line


# --------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("dump", help="stream + sentence-split the corpus")
    d.add_argument("--words-wiki", type=float, default=20e6)
    d.add_argument("--words-subs", type=float, default=10e6)
    d.add_argument("--out", default="corpus_text")
    d.set_defaults(func=cmd_dump)

    p = sub.add_parser("parse", help="benepar-parse one shard of the dump")
    p.add_argument("--shard", type=int, required=True)
    p.add_argument("--n-shards", type=int, required=True)
    p.add_argument("--text", default="corpus_text")
    p.add_argument("--out", default="corpus_trees")
    p.add_argument("--batch", type=int, default=64)
    p.set_defaults(func=cmd_parse)

    args = ap.parse_args()
    sys.exit(args.func(args) or 0)


if __name__ == "__main__":
    main()
