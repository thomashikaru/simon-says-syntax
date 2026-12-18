"""Skeleton construction for one benchmark item under one config.

Composes the existing public pieces of mimic/mimic_neural (which stay
untouched — the CLIs remain the curated pathway); importing mimic also
installs the trie-FSA lark monkeypatch, so large lexicon tiers compile fast.

ONE skeleton pathway (PLAN-benchmark-v2-selfconsistent §3.2): the skeleton is
always derived from the reference sentence's parse. A benchmark item that
carries a `gold_tree` + `leaf_words` supplies that parse PINNED — a cached
benepar parse of `reference`, fixed at benchmark-build time — and when
benepar is loaded anyway (benepar_check configs) the live parse is verified
against the pin, failing loudly on mismatch, so parser-version drift
surfaces as an error rather than a silent target change. Items without a
pinned tree (E3 exemplars, demo, smoke) live-parse: same semantics, no pin
to check. The legacy `skeleton_source` config key is accepted and ignored
(it stays in the config hash for archive stability; see expkit/specs.py).
"""

import nltk
from genlm.control import BoolCFG

import mimic_neural as mn
from canonicality import chunk_strings
from mimic_neural import (as_written, audit_closed_slots, closed_class_words,
                          parse_reference_neural, render_leaves,
                          skeleton_from_tree)


def tree_for_item(item, cfg=None):
    """Returns (tree_with_words, source_used). `cfg` is accepted for
    backward compatibility and ignored — there is one pathway."""
    if item.get("gold_tree") and item.get("leaf_words"):
        tree = nltk.Tree.fromstring("(TOP " + item["gold_tree"] + ")")
        positions = tree.treepositions("leaves")
        words = item["leaf_words"]
        if len(positions) != len(words):
            raise ValueError(
                f"{item['id']}: {len(positions)} leaves vs {len(words)} words")
        for pos, word in zip(positions, words):
            tree[pos] = word
        return tree, "pinned_parse"
    tree, _normalized = parse_reference_neural(item["reference"])
    return tree, "reparse"


def verify_pinned_tree(item, tree):
    """Loud pinned-parse check: benepar, live, must reproduce the benchmark's
    pinned tree for this reference. Caller decides WHEN (only when benepar is
    loaded anyway); a mismatch is always an error, never a fallback."""
    from expkit.metrics import qstring
    live, _ = parse_reference_neural(item["reference"])
    if qstring(live) != qstring(tree) or list(live.leaves()) != list(
            tree.leaves()):
        raise RuntimeError(
            f"{item['id']}: live benepar parse of the reference does not "
            f"match the benchmark's pinned tree — parser/build drift.\n"
            f"  pinned: {qstring(tree)}\n"
            f"  live:   {qstring(live)}")


async def build_pipeline(item, cfg):
    """Item + config -> everything mimic._run_seeds needs.

    Returns a dict:
      tree, tree_str, skeleton_source, skeleton_text, normalized,
      bool_cfg, accepts_reference (bool — recorded, not asserted: benchmark
      coverage is a reported number, not a crash), critic,
      canonical_words, canonical_chunks
    """
    tree, source = tree_for_item(item)
    if source == "pinned_parse" and cfg["benepar_check"]:
        verify_pinned_tree(item, tree)
    freeze_closed = not (cfg["relax_closed"] or cfg["unfreeze_all"])
    leaf_fills = {}
    skeleton_text = skeleton_from_tree(
        tree,
        freeze_closed=freeze_closed,
        unfreeze_verbs=cfg["unfreeze_all"],
        subst_classes=cfg["subst_classes"],
        audit=audit_closed_slots if cfg["slot_audit"] else None,
        leaf_fills=leaf_fills,
    )
    normalized = "".join(render_leaves(tree.leaves(),
                                       [t for _, t in tree.pos()]))
    # Self-checks run on the exemplar as written (cased on v3); on a
    # lowercase benchmark (v2) it is identical to `normalized`.
    exemplar = as_written(normalized, item["reference"])
    bool_cfg = BoolCFG.from_lark(skeleton_text)
    accepts = await bool_cfg.complete(list(exemplar.encode())) == 0
    # Trie-expressibility gate (PLAN-empty-results §1.3-R1): if the chunk
    # regex drops any byte of the surface, no CanonicalChunkTrie path can
    # emit it and every particle dies deterministically at that chunk.
    chunks = chunk_strings(normalized)
    trie_expressible = "".join(chunks) == normalized

    critic = None
    if cfg["soft_structure"] is not None:
        from structural_score import StructuralCritic
        critic = StructuralCritic(bool_cfg, item["reference"],
                                  lambda_c=cfg["soft_structure"])

    # Hard benepar round-trip filter at completion (PLAN-benepar-complete-
    # check): the sampler's condition becomes the wrapper, anchored to the
    # skeleton-source tree. The reference self-check is recorded, not
    # asserted — a reference can honestly fail its own target shape and its
    # empties must stay attributable. mimic._run_seeds unwraps `.inner` for
    # the chunk trie, so trie legality never consults benepar.
    condition, benepar_filter, selfparse_ok = bool_cfg, None, None
    if cfg["benepar_check"]:
        from reparse_check import StructureFiltered
        benepar_filter = StructureFiltered(bool_cfg, tree)
        selfparse_ok = benepar_filter.check(exemplar)
        condition = benepar_filter

    return {
        "tree": tree,
        "tree_str": tree.pformat(margin=10 ** 9),
        "skeleton_source": source,
        "skeleton_text": skeleton_text,
        "normalized": normalized,
        "bool_cfg": condition,
        "accepts_reference": accepts,
        "trie_expressible": trie_expressible,
        "benepar_filter": benepar_filter,
        "reference_selfparse_ok": selfparse_ok,
        "critic": critic,
        "canonical_words": closed_class_words(),
        "canonical_chunks": chunks,
        "leaf_fills": leaf_fills,
    }


def parser_warmup():
    """Force-load benepar once (shared _PARSER) so per-item timings are
    clean; harmless if the shard never reparses."""
    if mn._PARSER is None:
        parse_reference_neural("The cat sleeps.")
