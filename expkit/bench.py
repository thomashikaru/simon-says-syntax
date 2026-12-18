"""Unified benchmark-item schema + loader. STDLIB ONLY.

One item per JSONL line:

    {
      "id":         "x301_000",            # unique, filesystem-safe
      "reference":  "let's get some coffee.",     # reference sentence text
      "gold_tree":  "(S (VP ...) (. ?))" | null,  # ?-leaf PINNED parse of
                                                  # `reference` (a cached
                                                  # benepar parse, fixed at
                                                  # benchmark-build time)
      "leaf_words": ["let", "'s", ...] | null,    # words aligned to the tree's
                                                  # leaves (pinned-tree items)
      "topic":      "coffee" | null,       # semantic prompt hook, if any
      "source":     "xefteri301",
      "meta":       {...}                  # free-form (n_leaves, flags,
                                           # gold_tree_xefteri, ...)
    }

`gold_tree` is DEFINED as a pinned parse of `reference` — there is one
skeleton pathway (expkit/pipeline.py); items without a pinned tree simply
live-parse. A file may open with a provenance header line
(`{"_provenance": {...}}`), skipped by the loader and readable via
`load_provenance`.
"""

import json
from pathlib import Path


def load_benchmark(path):
    items, seen = [], set()
    for line_no, line in enumerate(Path(path).read_text().splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        item = json.loads(line)
        if "_provenance" in item:
            continue
        for key in ("id", "reference", "source"):
            if key not in item:
                raise ValueError(f"{path}:{line_no}: item missing {key!r}")
        if item["id"] in seen:
            raise ValueError(f"{path}:{line_no}: duplicate id {item['id']!r}")
        seen.add(item["id"])
        item.setdefault("gold_tree", None)
        item.setdefault("leaf_words", None)
        item.setdefault("topic", None)
        item.setdefault("meta", {})
        items.append(item)
    return items


def load_provenance(path):
    """The file's provenance header dict, or None (v1 files have none)."""
    for line in Path(path).read_text().splitlines():
        line = line.strip()
        if not line:
            continue
        obj = json.loads(line)
        return obj.get("_provenance")
    return None


def write_benchmark(path, items):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for item in items:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
