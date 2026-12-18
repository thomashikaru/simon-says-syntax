"""Publication experiment harness (docs/PLAN-publication.md).

Layout — import cost matters because `--plan` mode must run without ML deps
(cluster login nodes, pre-activation preflight):

- specs.py     RunSpec defaults, method presets, sweep expansion, sharding
               plan. STDLIB ONLY.
- bench.py     Unified benchmark-item schema + loaders. STDLIB ONLY.
- metrics.py   Tree/bracket metrics + diversity. nltk only (no torch).
- pipeline.py  Skeleton construction (gold tree or benepar reparse) on top of
               mimic/mimic_neural. Heavy (torch/benepar via those modules).
- methods.py   Execute one run spec (prompt_only/gcd/is/smc/full). Heavy.
- runner.py    Shard executor: model/lexicon lifecycle, resume-safe writes.
- parsing.py   benepar round-trip parsing of generated sentences. Heavy.
- scoring.py   LM-based eval scores (fluency, PMI topicality). Heavy.
- evaluate.py  Metric pass over finished runs (python -m expkit.evaluate).
- aggregate.py Tidy CSV/markdown across configs (python -m expkit.aggregate).

Keep this __init__ empty of imports so `import expkit.specs` stays light.
"""
