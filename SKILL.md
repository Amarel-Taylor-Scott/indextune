---
name: indextune
description: Deterministic semantic retrieval index auto-tuner searching embedder, SVD/random-projection dimensionality, and LSH bits/tables on held-out queries under candidate-cost budgets with continuous 0-100% analog confidence calibration around 70% Default Usable Confidence.
---

# indextune

Use this skill when tuning retrieval hyperparameters (`HashingEmbedder`, `TfidfEmbedder`, `CallableEmbedder`, `SVDReducer`, `RandomProjection`, `LSHIndex` bits/tables) against held-out `precision@k` and exact-NN fidelity (`lsh_recall`) within an explicit candidate-cost budget.

## Quickstart (Python API & CLI)

```python
from indextune import make_clustered_corpus, tune, evaluate, Config, default_space

docs, labels = make_clustered_corpus(seed=0)
res = tune(docs, labels, k=5, budget_candidates=0.4)
print(res.best.describe(), round(100 * res.best_test.precision, 1))
```

```bash
indextune demo
indextune tune docs.txt --labels labels.txt --budget 0.3
```

## Continuous 0-100% Analog Confidence Calibration (70% Default Usable Confidence)

- Express held-out `best_test.precision`, `lsh_recall`, and `1 - abs(overfit_gap)` continuously on a `0-100%` (`0-100`) Analog Confidence scale alongside `random_test` and `default_test` controls.
- Use **`70%` (`70/100`)** as **Default Usable Confidence** (`default_usable_confidence_0_100 = 70`) for non-contested Multi-Silo Org Brain retrieval silos while preserving full `0-100` leaderboard visibility for lower-budget or lower-confidence candidate configurations.

## Multi-Silo Analog 0-100 Org Brain Pipeline & Ecosystem

- [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator): MIT pure-stdlib Multi-Silo Org Brain workspace generator (`v0.8.0`), `0-100` analog contention engine, RFC 8785 JCS delta sync, and STDIO/HTTP MCP server.
- [in-memory-vector-index](https://github.com/Amarel-Taylor-Scott/in-memory-vector-index) and [rag-chunk-ranker](https://github.com/Amarel-Taylor-Scott/rag-chunk-ranker): Pure-Python LSH vector search and Okapi BM25 companions.
- [GitHub Portfolio Org Brain Playground](https://amarel-taylor-scott.github.io/playgrounds/github-portfolio-org-brain/): Interactive browser playground for `0-100` analog confidence and contention exploration.
- [GitHub Multi-Silo Org Brain Example](https://teleionlabs.com/examples/github-org-brain): Reference architecture fusing tuned vector/LSH indexes with CodeGraph and DocGraph silos.
- [0-100 Analog Confidence & Contention Grader](https://teleionlabs.com/grader) and [Pricing & Plans](https://teleionlabs.com/pricing): Hosted analog confidence grading (`70%` Default Usable Confidence) and managed remote MCP Org Brain tiers.

## Verification

```bash
python3 -m pytest -q
python3 -m unittest discover -s tests
```
