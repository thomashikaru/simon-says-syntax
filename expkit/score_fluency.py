"""GPU fluency/PMI scoring, decoupled from the benepar structural pass.

Fluency scoring is nothing but held-out-LM forward passes (mimic.rescore_exact:
one `complete` call per candidate), so it belongs on a GPU, while the benepar
structure match is CPU-bound and belongs in expkit.evaluate. This script does
ONLY the LM part and writes a per-config sidecar; expkit.aggregate_fluency then
overlays the sidecar onto the structural metrics_summary.json. Keeping them
apart means a re-score never re-runs benepar (so a finalized SM column can't
drift) and the GPU only ever does what it is good at.

    python -m expkit.score_fluency --sweep sweeps/e4_models.json \
        --fluency-model Qwen/Qwen2.5-3B --fluency-top-n 1

The scorer loads through mimic.make_llm -> genlm hf backend, which uses
device_map="auto": CUDA when a GPU is visible, else CPU. The fluency numbers
match expkit.evaluate --lm-scores exactly on the same device (they call the
same fluency_logp/pmi_topicality), and differ from a CPU pass only by
float/reduction-order noise (<~0.1 nat on a ~20-token summed log-prob).

Per config dir this writes:
- fluency_scores.json   {scorer, top_n, device, items: {item_id: {...}}}
"""

import argparse
import asyncio
import json
import sys
from pathlib import Path

from .evaluate import _mean, _normalize_record
from .scoring import fluency_logp, pmi_topicality
from .specs import RESULTS_ROOT, load_sweep


def _model_device(lm):
    """Best-effort torch device the scorer's weights actually landed on."""
    try:
        import torch
        obj = lm
        for attr in ("model", "_model", "hf_model", "module"):
            nxt = getattr(obj, attr, None)
            if nxt is None:
                break
            obj = nxt
            try:
                return str(next(obj.parameters()).device)
            except (AttributeError, StopIteration, TypeError):
                continue
        return "cuda" if torch.cuda.is_available() else "cpu"
    except Exception:
        return "unknown"


def score_config(cfg_dir, lm, fluency_style="plain", fluency_top_n=1,
                 max_support=64):
    """Compute fluency (+ PMI for topic runs) for every finished item under one
    config dir. Returns {item_id: entry}; entry mirrors the fluency fields
    expkit.evaluate writes per row, so aggregation is a straight overlay."""
    items = {}
    for path in sorted((cfg_dir / "items").glob("*.json")):
        rec = _normalize_record(json.loads(path.read_text()))
        item_id = rec.get("item_id")
        if rec.get("error"):
            continue  # no candidate to score; row stays fluency-less
        support = rec.get("support", [])[:max_support]
        sentences = [e["sentence"] for e in support]
        if not sentences:
            continue
        neutral = rec["config"].get("neutral_prompt", "Write a sentence.")
        top_n = sentences[:fluency_top_n] if fluency_top_n else sentences
        flu = asyncio.run(fluency_logp(lm, top_n, neutral, style=fluency_style))
        entry = {"top1": rec.get("top1"),
                 "top1_fluency_logp": flu.get(rec.get("top1")),
                 # every scored sentence (the whole pool at --fluency-top-n
                 # 0), for selections other than the pooled top-1
                 "fluency_logp": flu,
                 "support_fluency_logp_mean": _mean(list(flu.values()))}
        if rec.get("prompt_mode_used") == "topic":
            pmi = asyncio.run(pmi_topicality(lm, top_n, rec["prompt"], neutral,
                                             style=fluency_style))
            entry["top1_pmi"] = pmi.get(rec.get("top1"))
            entry["support_pmi_mean"] = _mean(list(pmi.values()))
        items[item_id] = entry
    return items


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--sweep", required=True)
    ap.add_argument("--results-root", default=RESULTS_ROOT)
    ap.add_argument("--config", default=None,
                    help="score only the config dir matching this slug or "
                         "slug/hash suffix (default: all)")
    ap.add_argument("--fluency-model", default="Qwen/Qwen2.5-3B",
                    help="held-out scorer model")
    ap.add_argument("--fluency-top-n", type=int, default=1,
                    help="score fluency/PMI for the top-N pool sentences "
                         "(0 = whole pool)")
    ap.add_argument("--max-support", type=int, default=64)
    args = ap.parse_args()

    sweep = load_sweep(args.sweep)
    root = Path(args.results_root) / sweep["name"]
    cfg_dirs = sorted(d for d in root.iterdir()
                      if (d / "items").is_dir()) if root.is_dir() else []
    if args.config:
        cfg_dirs = [d for d in cfg_dirs
                    if d.name == args.config or d.name.endswith(args.config)
                    or args.config in d.name]
        if not cfg_dirs:
            sys.exit(f"no config dir matching {args.config!r} under {root}")
    if not cfg_dirs:
        sys.exit(f"no config dirs with items under {root}")

    from mimic import make_llm
    lm = make_llm(args.fluency_model, temperature=1.0)
    device = _model_device(lm)
    for cfg_dir in cfg_dirs:
        items = score_config(cfg_dir, lm, fluency_top_n=args.fluency_top_n,
                             max_support=args.max_support)
        out = {"fluency_scorer": args.fluency_model,
               "fluency_top_n": args.fluency_top_n,
               "fluency_device": device,
               "items": items}
        (cfg_dir / "fluency_scores.json").write_text(json.dumps(out, indent=2))
        scored = [e for e in items.values()
                  if e.get("top1_fluency_logp") is not None]
        print(f"{cfg_dir.name}: {len(scored)}/{len(items)} scored "
              f"(device={device}, "
              f"mean top1={_mean([e['top1_fluency_logp'] for e in scored])})")


if __name__ == "__main__":
    main()
