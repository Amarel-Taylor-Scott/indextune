# indextune

> **Self-tune a semantic retrieval index to your data.** Search over
> *(embedder x dimensionality x LSH bits/tables x metric)* for the config that
> retrieves best **on held-out queries within a candidate-cost budget** - the
> self-tuning layer for a semantic linker, or any lexical/vector retrieval.
> numpy, deterministic, and honest: a random-config control has to be beaten.

```python
from indextune import make_clustered_corpus, tune

docs, labels = make_clustered_corpus(seed=0)        # or your own corpus + labels
res = tune(docs, labels, k=5, budget_candidates=0.4)

res.best.describe()          # 'Tfidf(512,word) | SVD(32) | LSH(bits=6,tables=4)'
res.best_test.precision      # held-out precision@5 - the tuned config's quality
res.tuning_helps             # True: it beat the random-config control
```

## Why

Every retrieval stack has the same buried knobs: which **embedding** (hashing?
TF-IDF? a neural model?), reduced to how many **dimensions**, indexed with how
many **LSH bits and tables**, under which **metric**. The right answer depends on
your corpus - noisy vs clean, short vs long, tight clusters vs diffuse - and the
usual approach is to guess, or to copy someone else's defaults.

indextune turns that into a measured search. It scores each candidate config by
**precision@k on held-out queries** (so a config can't be chosen to fit the very
queries it's judged on) and picks the best one **within a cost budget** (so
quality can't be bought with unlimited candidate comparisons). Then it reports a
default config and a *random* config next to the winner - because "tuning helps"
should be a number, not a vibe.

It's built to be the auto-tuning front end for
[`semantic-linker`](https://github.com/Amarel-Taylor-Scott/semantic-linker), but
works for any retrieval you can label.

## What it does - measured

`indextune demo` - synthetic corpus of 200 docs in 8 overlapping clusters (heavy
shared noise, so config choice actually matters), tuning 9 configs:

```
Winner: Tfidf(max=512,word) | SVD(32) | LSH(bits=6,tables=4)
  held-out precision@5 = 0.628   (train 0.598, overfit gap -0.030)
  cost = 20 candidates / 200 docs examined   (LSH fidelity 0.47, dim 32)

  Controls (held-out precision@5):
    default config : 0.391
    random config  : 0.345
```

**Over 10 seeds:** tuned **0.615** vs default **0.389** vs random **0.446** -
the tuned config beats the random config in **100% of seeds**, with a mean
held-out overfit gap of just **0.024**. Tuning nearly *doubles* precision over an
untuned default, and the winner examines only ~**10% of the corpus** per query
(a 10x speedup over brute force) because it also picked good LSH parameters.

The leaderboard shows the trade-off is real, not luck: the *worst* configs use
aggressive LSH (10 bits) that examines only 4-6 candidates but craters precision
to ~0.25 - too much hashing throws away the neighbors. The winner balances TF-IDF
(which downweights the noise), SVD-32 (denoising compression), and moderate LSH.

## How it works

1. **Embedders** (`embed.py`) - `HashingEmbedder` (feature hashing, word or
   char-ngram, no vocab), `TfidfEmbedder`, and `CallableEmbedder` to wrap any
   external/neural embedding behind the same interface. All deterministic
   (blake2b hashing, never Python's salted `hash()`); rows L2-normalized.
2. **Reducers** (`reduce.py`) - `NoReduce`, `SVDReducer` (truncated SVD),
   `RandomProjection` (Johnson-Lindenstrauss).
3. **Indexes** (`index.py`) - `exact_knn` brute-force oracle + `LSHIndex`
   (random-hyperplane; more bits -> cheaper & lower recall, more tables -> higher
   recall). Every query reports how many candidates it examined (the cost).
4. **Tuner** (`tune.py`) - builds each `Config`, scores it on **train** queries,
   ranks by precision within the candidate budget, and reports the winner + a
   default + a random config on **held-out test** queries.

## Modes

- **Labeled** (shown above): you provide relevance labels (e.g. cluster ids);
  quality = precision@k against them. Tunes the embedder *and* dims *and* LSH.
- **Index-fidelity** (`lsh_recall` in every result): how well a cheap config
  reproduces exact nearest-neighbor search on the same embedding - a
  label-free signal for tuning dims/LSH when you trust the embedding.

## Install

```bash
pip install -e .        # needs numpy
indextune demo
indextune tune docs.txt --labels labels.txt --budget 0.3
```

## API

| Symbol | Purpose |
|---|---|
| `tune(docs, labels, k, budget_candidates, space=None, seed, test_frac)` | The self-tuner -> `TuneResult`. |
| `TuneResult` | `.best`, `.best_test`, `.default_test`, `.random_test`, `.leaderboard`, `.tuning_helps`, `.overfit_gap`. |
| `evaluate(config, docs, labels, query_ids, k)` | Score one `Config` -> `Eval(precision, mean_candidates, lsh_recall, dim)`. |
| `Config(embedder, reducer, n_bits, n_tables, metric)` / `default_space(big)` / `default_config()` | Config + search space. |
| `HashingEmbedder` / `TfidfEmbedder` / `CallableEmbedder` | Embedders (bring your own neural model via `CallableEmbedder`). |
| `NoReduce` / `SVDReducer` / `RandomProjection` | Reducers. |
| `LSHIndex` / `exact_knn` | Random-hyperplane LSH + brute-force oracle. |
| `make_clustered_corpus(...)` | Seeded synthetic labeled corpus. |

## Guarantees (each mapped to a test)

- **Tuning beats a random config on held-out queries** across seeds, and beats
  the default, with a small overfit gap (`Tuning.test_tuning_beats_random_across_seeds`).
- **The budget is respected** - the winner's mean candidate count <= the budget
  (`test_budget_respected`).
- **Embedders are deterministic, normalized, and put similar texts closer**;
  TF-IDF downweights common terms; char-ngrams are typo-robust (`Embedders`).
- **LSH recovers most true neighbors on structured data while examining far
  fewer than all points** (`Indexes.test_lsh_recall_and_cost`); exact oracle is
  correct; everything is seed-deterministic.

## Limitations

- **Reference-grade, in-memory.** Rebuilds every config from scratch; fine for
  corpora up to a few thousand docs and a modest grid, not a distributed ANN
  service. The winning *config* is the deliverable - apply it in your real index.
- **Quality needs a relevance signal.** Labeled mode needs labels; index-fidelity
  mode assumes your embedding defines truth. Garbage relevance -> garbage tuning.
- **Built-in embedders are lexical.** For semantic matching beyond shared tokens,
  plug a neural model in via `CallableEmbedder` - indextune then tunes *its*
  dimensionality and LSH for you.
- **LSH is angular/cosine.** Euclidean is supported by the exact oracle; the LSH
  family here is random-hyperplane (cosine).

## Multi-Silo Analog 0-100 Org Brain Pipeline & Ecosystem

- **Continuous `0-100%` Analog Confidence Calibration (`70%` Default Usable Confidence)**: Report held-out `precision@k`, `lsh_recall`, and generalization (`1 - |overfit_gap|`) on continuous `0-100%` (`0-100`) Analog Confidence and Signal Strength scales centered on **`70%` (`70/100`) Default Usable Confidence** alongside random and default controls. Candidate index configurations below `70%` remain retained on the leaderboard with their exact `0-100` score and cost telemetry rather than being hidden behind opaque binary pass/fail gates.
- **[org-brain-generator](https://github.com/Amarel-Taylor-Scott/org-brain-generator)** (MIT): Pure-stdlib Multi-Silo Org Brain workspace generator (`v0.8.0`) with continuous `0-100` Analog Confidence, Signal Strength, and Epistemic Contention calibration, bidirectional Markdown/Obsidian sync, and zero-dependency STDIO + Streamable HTTP `/mcp/v1` MCP server.
- **[GitHub Portfolio Org Brain Playground](https://amarel-taylor-scott.github.io/playgrounds/github-portfolio-org-brain/)**: Interactive browser playground exploring multi-silo `0-100` analog confidence and contention across open-source repositories.
- **[GitHub Multi-Silo Org Brain Example](https://teleionlabs.com/examples/github-org-brain)**: Reference walkthrough of CodeGraph, DocGraph, and tuned vector/LSH retrieval fused into an analog `0-100` Org Brain.
- **[0-100 Analog Confidence & Contention Grader](https://teleionlabs.com/grader)**: Live grader scoring context, retrieval fidelity, and cross-silo epistemic contention on a continuous `0-100%` scale (`70%` Default Usable Confidence).
- **[Teleion Labs Hosted Multi-Silo Org Brain Pricing & Plans](https://teleionlabs.com/pricing)**: Managed remote MCP Org Brain tiers with vector search, hybrid knowledge graphs, and team workspaces.
- See [SKILL.md](SKILL.md), [llms.txt](llms.txt), and [ATTRIBUTION_AND_PRIOR_ART.md](ATTRIBUTION_AND_PRIOR_ART.md) for agent integration and academic citations.

## License

MIT - see [LICENSE](LICENSE).
