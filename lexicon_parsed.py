"""Word lists from the parsed corpus (Rule 2 of PLAN-parser-derived-lexicon).

Three subcommands, run in this order:

  count --shard I   read corpus_trees/shard_XXXX.trees.gz (one bracketed tree
                    per line, written by corpus_parse.py), type every leaf with
                    mimic_neural.slot_types — the SAME function generation
                    uses, so the counts cannot drift from production — and tally
                    (form, slot type) -> corpus_counts/shard_XXXX.json.gz
  merge             sum the shard files -> lexicon_counts.json.gz
  build             apply Rule 2 -> lexicon.parsed.json

Rule 2: a word form enters a slot type's list if it occupies that slot type at
least once per million words, i.e. at least k = round(total_words / 1e6) times.
That is the only condition. Membership means "can occur here", not "usually
occurs here": slot types are fine-grained and most words have several uses, so
a prototypical member is often a minority use, and a share requirement would
penalize words for having other legitimate uses. Once per million is the
Zipf-3 convention the paper already uses, now per slot type; stating it per
million keeps it independent of corpus size.

Counted leaves are lowercase, purely alphabetic, standalone words: a form fused
to a following clitic ("ca" in "ca n't") is not counted, since it is not the
word it looks like. The public profanity blocklist (blocklist_en.txt, LDNOOBW)
is applied at build time.

  .venv/bin/python lexicon_parsed.py count --shard 0
  .venv/bin/python lexicon_parsed.py merge
  .venv/bin/python lexicon_parsed.py build
"""

import argparse
import collections
import datetime
import glob
import gzip
import hashlib
import json
import os
import re
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from corpus_parse import WELLFORMED_RULE, is_wellformed  # noqa: E402

WORD_RE = re.compile(r"[a-z]+")


# --------------------------------------------------------------------------
# count
# --------------------------------------------------------------------------


def count_trees(lines, slot_types, is_clitic, limit=None, wellformed=None):
    """Tally one shard's lines. Returns the counts dict.

    `lines` yields one bracketed tree per line; an EMPTY line is a parse
    failure (corpus_parse.py writes one per sentence it could not parse).
    `wellformed(leaves)` (corpus_parse.is_wellformed by default) skips trees
    that do not look like sentences — table rows, reference lines, OCR
    debris — so a dump made before that rule existed counts the same as one
    made after it; skipped trees are reported as n_skipped_wellformed.
    """
    import nltk

    if wellformed is None:
        wellformed = is_wellformed

    slot = collections.defaultdict(collections.Counter)
    form = collections.Counter()
    n_trees = n_failed = n_leaves = n_words = n_skipped = 0
    for raw in lines:
        line = raw.strip()
        if not line:
            n_failed += 1
            continue
        if limit is not None and n_trees >= limit:
            break
        tree = nltk.Tree.fromstring(line)
        leaves = tree.leaves()
        if not wellformed(leaves):
            n_skipped += 1
            continue
        n_trees += 1
        types = slot_types(tree, subst_classes=True)
        n_leaves += len(leaves)
        for i, leaf in enumerate(leaves):
            w = leaf.lower()
            form[w] += 1
            if any(c.isalnum() for c in leaf):
                n_words += 1
            cat = types[i]
            if cat is None:
                continue
            if not WORD_RE.fullmatch(w):
                continue
            if i + 1 < len(leaves) and is_clitic(leaves[i + 1]):
                # clitic host ("ca" in "ca n't", "wo" in "wo n't"): the form is
                # an artifact of the split, not a word that can fill the slot
                continue
            slot[cat][w] += 1
    return {"slot": {k: dict(v) for k, v in slot.items()},
            "form": dict(form), "n_trees": n_trees, "n_failed": n_failed,
            "n_skipped_wellformed": n_skipped,
            "n_leaves": n_leaves, "n_words": n_words}


def cmd_count(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from mimic_neural import is_clitic, slot_types

    path = os.path.join(args.trees, f"shard_{args.shard:04d}.trees.gz")
    with gzip.open(path, "rt", encoding="utf-8") as f:
        counts = count_trees(f, slot_types, is_clitic, limit=args.limit)
    counts["shard"] = args.shard
    counts["source"] = os.path.basename(path)

    os.makedirs(args.out, exist_ok=True)
    out = os.path.join(args.out, f"shard_{args.shard:04d}.json.gz")
    tmp = out + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(counts, f)
    os.replace(tmp, out)
    print(f"shard {args.shard}: {counts['n_trees']:,} trees "
          f"({counts['n_failed']:,} failed, "
          f"{counts['n_skipped_wellformed']:,} not well-formed), "
          f"{counts['n_leaves']:,} leaves, "
          f"{counts['n_words']:,} words, {len(counts['form']):,} distinct "
          f"forms, {len(counts['slot'])} slot types -> {out}")
    return 0


# --------------------------------------------------------------------------
# merge
# --------------------------------------------------------------------------


def merge_counts(shards):
    """Sum a list of shard count dicts into one."""
    slot = collections.defaultdict(collections.Counter)
    form = collections.Counter()
    totals = dict.fromkeys(("n_trees", "n_failed", "n_skipped_wellformed",
                            "n_leaves", "n_words"), 0)
    for c in shards:
        for cat, words in c["slot"].items():
            slot[cat].update(words)
        form.update(c["form"])
        for k in totals:
            totals[k] += c[k]
    return {"slot": {k: dict(v) for k, v in slot.items()},
            "form": dict(form), **totals}


def cmd_merge(args):
    paths = sorted(glob.glob(os.path.join(args.counts, "shard_*.json.gz")))
    if not paths:
        raise SystemExit(f"no shard count files in {args.counts}")
    shards = []
    for p in paths:
        with gzip.open(p, "rt", encoding="utf-8") as f:
            shards.append(json.load(f))
    merged = merge_counts(shards)
    merged["shards"] = [os.path.basename(p) for p in paths]
    tmp = args.out + ".tmp"
    with gzip.open(tmp, "wt", encoding="utf-8") as f:
        json.dump(merged, f)
    os.replace(tmp, args.out)
    print(f"merged {len(paths)} shards: {merged['n_trees']:,} trees "
          f"({merged['n_failed']:,} failed), {merged['n_words']:,} words, "
          f"{len(merged['form']):,} distinct forms -> {args.out}")
    return 0


# --------------------------------------------------------------------------
# build
# --------------------------------------------------------------------------


def load_blocklist(path):
    """LDNOOBW profanity blocklist, one entry per line, lowercased."""
    if not path or not os.path.exists(path):
        return set()
    with open(path) as f:
        return {line.strip().lower() for line in f if line.strip()}


def threshold(n_words):
    """Rule 2's k: once per million words."""
    return round(n_words / 1e6)


# Rule 2's second condition: the slot type must be a real use of the word,
# not a rare parser mistag. A word joins a class only if at least MIN_SHARE of
# its corpus occurrences are in that slot type. 1% is the largest value at
# which every closed-class entry it removes from lexicon.parsed.json is a
# mistag (did/need as modals, he/i/we as objects, there/many as determiners,
# then/that/but as prepositions) while open classes keep 98% of their
# entries; at 2% real members start to go ("what" as in "what time").
MIN_SHARE = 0.01


def build_categories(counts, slot_type_names, blocklist=(), k=None):
    """Rule 2 -> {slot type: sorted word list}: count(form, class) >= k and
    count(form, class) >= MIN_SHARE * count(form). Every name gets a list,
    even when it is empty: classes always exist, and an empty class is
    legitimate (a slot type nothing in the corpus occupies k+ times)."""
    if k is None:
        k = threshold(counts["n_words"])
    blocked = set(blocklist)
    form = counts["form"]
    cats = {}
    for name in slot_type_names:
        words = counts["slot"].get(name, {})
        cats[name] = sorted(w for w, n in words.items()
                            if n >= k and n >= MIN_SHARE * form[w]
                            and w not in blocked)
    return cats, k


def _version(pkg):
    try:
        import importlib.metadata as md
        return md.version(pkg)
    except Exception:  # noqa: BLE001 — provenance is best-effort
        return "unknown"


def _git_head():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"],
                              capture_output=True, text=True,
                              cwd=os.path.dirname(os.path.abspath(__file__)),
                              check=True).stdout.strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_lexicon(counts, slot_type_names, blocklist_path=None,
                  manifest_path=None):
    """counts -> the full lexicon file body (meta + categories)."""
    blocklist = load_blocklist(blocklist_path)
    cats, k = build_categories(counts, slot_type_names, blocklist)
    meta = {
        "builder": "lexicon_parsed",
        "k": k,
        "n_words": counts["n_words"],
        "n_trees": counts["n_trees"],
        "n_failed": counts.get("n_failed", 0),
        "n_skipped_wellformed": counts.get("n_skipped_wellformed", 0),
        "wellformed_rule": WELLFORMED_RULE,
        "n_distinct_forms": len(counts.get("form", {})),
        "blocklist": (os.path.basename(blocklist_path)
                      if blocklist_path and os.path.exists(blocklist_path)
                      else None),
        "corpus_manifest_sha256": None,
        "manifest": None,
        "versions": {"benepar": _version("benepar"), "torch": _version("torch"),
                     "nltk": _version("nltk"),
                     "python": sys.version.split()[0]},
        "git_head": _git_head(),
        "built": datetime.datetime.now().astimezone().isoformat(
            timespec="seconds"),
        "min_share": MIN_SHARE,
        "rule": ("form in class iff count(form, class) >= k = "
                 "round(n_words/1e6) and count(form, class) >= min_share * "
                 "count(form); LDNOOBW blocklist applied"),
    }
    if manifest_path and os.path.exists(manifest_path):
        meta["corpus_manifest_sha256"] = _sha256(manifest_path)
        with open(manifest_path) as f:
            manifest = json.load(f)
        meta["manifest"] = {
            key: manifest[key] for key in
            ("budgets_whitespace_words", "sources", "total_lines",
             "total_tokens", "filters", "versions", "built")
            if key in manifest
        }
    return {"meta": meta, "categories": cats}


def cmd_build(args):
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from mimic_neural import LEXICON_SLOT_TYPES

    with gzip.open(args.counts, "rt", encoding="utf-8") as f:
        counts = json.load(f)
    body = build_lexicon(counts, LEXICON_SLOT_TYPES,
                         blocklist_path=args.blocklist,
                         manifest_path=args.manifest)
    if os.path.exists(args.out) and not args.force:
        raise SystemExit(f"{args.out} exists; refusing to overwrite "
                         f"(pass --force if that is really what you want)")
    tmp = args.out + ".tmp"
    with open(tmp, "w") as f:
        json.dump(body, f, indent=1, sort_keys=False)
        f.write("\n")
    os.replace(tmp, args.out)

    cats = body["categories"]
    meta = body["meta"]
    print(f"k = {meta['k']} (once per million over {meta['n_words']:,} words, "
          f"{meta['n_trees']:,} trees)")
    print(f"{sum(len(v) for v in cats.values()):,} memberships, "
          f"{len(set().union(*cats.values()) if cats else set()):,} distinct "
          f"forms, {len(cats)} classes")
    print("\n--- class sizes ---")
    for name in LEXICON_SLOT_TYPES:
        words = cats[name]
        ex = ", ".join(words[:6])
        flag = "  <-- EMPTY" if not words else ("  <-- under 10"
                                                if len(words) < 10 else "")
        print(f"  {len(words):6d}  {name:<14} {ex}{flag}")
    print(f"\nwrote {args.out}")
    return 0


# --------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    c = sub.add_parser("count", help="tally one shard of parsed trees")
    c.add_argument("--shard", type=int, required=True)
    c.add_argument("--trees", default="corpus_trees")
    c.add_argument("--out", default="corpus_counts")
    c.add_argument("--limit", type=int, default=None,
                   help="stop after N trees (smoke tests)")
    c.set_defaults(func=cmd_count)

    m = sub.add_parser("merge", help="sum every shard's counts")
    m.add_argument("--counts", default="corpus_counts")
    m.add_argument("--out", default="lexicon_counts.json.gz")
    m.set_defaults(func=cmd_merge)

    b = sub.add_parser("build", help="apply Rule 2 and write the lexicon")
    b.add_argument("--counts", default="lexicon_counts.json.gz")
    b.add_argument("--manifest", default="corpus_text/manifest.json")
    b.add_argument("--out", default="lexicon.parsed.json")
    b.add_argument("--blocklist", default="blocklist_en.txt")
    b.add_argument("--force", action="store_true",
                   help="overwrite an existing --out file")
    b.set_defaults(func=cmd_build)

    args = ap.parse_args()
    raise SystemExit(args.func(args))


if __name__ == "__main__":
    main()
