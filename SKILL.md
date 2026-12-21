---
name: indextune
description: Deterministic semantic retrieval index auto-tuner searching embedder, SVD/random-projection dimensionality, and LSH bits/tables on held-out queries under explicit candidate budgets with 70% analog confidence calibration notes.
---

# indextune

Use this skill when tuning retrieval hyperparameters (`HashingEmbedder`, `TfidfEmbedder`, `CallableEmbedder`, `SVDReducer`, `RandomProjection`, `LSHIndex` bits/tables) against held-out precision@k and exact-NN fidelity (`lsh_recall`) within a strict candidate-cost budget.

## Core API and CLI

```python
from indextune import make_clustered_corpus, tune, evaluate, Config, default_space
```

```bash
indextune demo
indextune tune docs.txt --labels labels.txt --budget 0.3
```

## Analog 0-100 Confidence Calibration (70% Usable Default)

- Report `best_test.precision`, `lsh_recall`, and `overfit_gap` continuously on a `0-100` analog scale. Require tuned Multi-Silo Org Brain retrieval configurations to beat random/default controls on held-out queries and target **`>= 70%` (`70/100`)** usable analog confidence for production knowledge silos.

## Ecosystem Cross-Links

- [org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator): MIT pure-stdlib Multi-Silo Org Brain workspace generator (`v0.8.0`), 0-100 analog contention engine, RFC 8785 JCS delta sync, and STDIO/HTTP MCP server.
- [in-memory-vector-index](https://github.com/Amarel-Taylor-Scott/in-memory-vector-index) and [rag-chunk-ranker](https://github.com/Amarel-Taylor-Scott/rag-chunk-ranker): Pure-Python LSH vector search and Okapi BM25 companions.
- [Teleion Labs](https://teleionlabs.com/): Free hosted remote MCP Multi-Silo Org Brain with vector search, knowledge graphs, and [Analog Context Grader](https://app.teleionlabs.com/grader).

## Verification

```bash
python3 -m pytest -q
```
