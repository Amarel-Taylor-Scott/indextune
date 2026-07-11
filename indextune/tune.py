"""The self-tuner: search (embedder x reducer x LSH x metric) for the config
that retrieves best on HELD-OUT queries within a candidate-cost budget.

Quality is measured against relevance labels (precision@k: fraction of the
retrieved top-k that are truly relevant). The search is done on *train* queries
and the winner is reported on *held-out test* queries, so a config cannot be
chosen to fit the very queries it is judged on. A default config and a random
config are reported alongside as controls — tuning has to beat them to matter.
"""

from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from .embed import HashingEmbedder, TfidfEmbedder
from .index import LSHIndex, exact_knn
from .reduce import NoReduce, RandomProjection, SVDReducer


# --------------------------------------------------------------------------- #
# a concrete pipeline built from a config                                     #
# --------------------------------------------------------------------------- #

@dataclass
class Config:
    embedder: object
    reducer: object
    n_bits: int = 8
    n_tables: int = 4
    metric: str = "cosine"

    def describe(self):
        return "%r | %r | LSH(bits=%d,tables=%d)" % (
            self.embedder, self.reducer, self.n_bits, self.n_tables)


class _Pipeline:
    def __init__(self, config, seed=0):
        self.c = config
        self.seed = seed

    def fit(self, docs):
        self.c.embedder.fit(docs)
        E = self.c.embedder.transform(docs)
        self.c.reducer.fit(E)
        self.R = self.c.reducer.transform(E)
        self.index = LSHIndex(self.c.n_bits, self.c.n_tables, self.seed,
                              self.c.metric).fit(self.R)
        return self

    def _embed(self, texts):
        return self.c.reducer.transform(self.c.embedder.transform(texts))

    def query(self, texts, k):
        Q = self._embed(texts)
        return self.index.query_many(Q, k)          # (neighbors, mean_candidates)

    def exact(self, texts, k):
        return exact_knn(self._embed(texts), self.R, k, self.c.metric)

    @property
    def dim(self):
        return self.R.shape[1]


# --------------------------------------------------------------------------- #
# metrics                                                                      #
# --------------------------------------------------------------------------- #

def precision_at_k(neighbors, query_labels, doc_labels, exclude_self_idx=None):
    """Mean fraction of retrieved neighbors sharing the query's label."""
    doc_labels = np.asarray(doc_labels)
    hits, total = 0.0, 0
    for qi, nbrs in enumerate(neighbors):
        nbrs = [j for j in nbrs if exclude_self_idx is None
                or j != exclude_self_idx[qi]]
        if not nbrs:
            total += 1  # empty retrieval counts as precision 0 for this query
            continue
        same = np.mean(doc_labels[nbrs] == query_labels[qi])
        hits += same
        total += 1
    return hits / max(1, total)


def lsh_recall_vs_exact(approx, exact):
    """Fraction of the exact top-k recovered by the LSH retrieval (index fidelity)."""
    rec = []
    for a, e in zip(approx, exact):
        e = set(int(x) for x in e)
        if not e:
            continue
        rec.append(len(e & set(int(x) for x in a)) / len(e))
    return float(np.mean(rec)) if rec else 0.0


# --------------------------------------------------------------------------- #
# search space                                                                 #
# --------------------------------------------------------------------------- #

def default_space(big=False):
    """A grid of candidate configs. ``big=True`` widens it."""
    embedders = [
        lambda: HashingEmbedder(256, "word", 1),
        lambda: TfidfEmbedder(512, "word", 1),
        lambda: HashingEmbedder(256, "char", 3),
    ]
    reducers = [lambda: NoReduce(), lambda: SVDReducer(32), lambda: SVDReducer(64)]
    lsh = [(6, 4), (8, 4), (10, 6)]
    if big:
        embedders.append(lambda: HashingEmbedder(512, "word", 2))
        reducers.append(lambda: RandomProjection(64))
        lsh += [(12, 8), (8, 8)]
    configs = []
    for e in embedders:
        for r in reducers:
            for (b, t) in lsh:
                configs.append(Config(e(), r(), b, t))
    return configs


def default_config():
    return Config(HashingEmbedder(256, "word", 1), NoReduce(), 8, 4)


# --------------------------------------------------------------------------- #
# evaluation + tuning                                                          #
# --------------------------------------------------------------------------- #

@dataclass
class Eval:
    precision: float
    mean_candidates: float
    lsh_recall: float
    dim: int


def evaluate(config, docs, doc_labels, query_ids, k, seed=0):
    """Build ``config`` on the corpus and score it on ``query_ids``."""
    pipe = _Pipeline(config, seed).fit(docs)
    qtexts = [docs[i] for i in query_ids]
    qlabels = np.asarray([doc_labels[i] for i in query_ids])
    # retrieve k+1 then drop self so precision reflects true neighbors
    nbrs, mc = pipe.query(qtexts, k + 1)
    nbrs = [np.array([j for j in row if j != qi][:k])
            for qi, row in zip(query_ids, nbrs)]
    exact = pipe.exact(qtexts, k + 1)
    exact = [np.array([j for j in row if j != qi][:k])
             for qi, row in zip(query_ids, exact)]
    prec = precision_at_k(nbrs, qlabels, doc_labels)
    return Eval(prec, mc, lsh_recall_vs_exact(nbrs, exact), pipe.dim)


@dataclass
class TuneResult:
    best: Config
    best_test: Eval
    default_test: Eval
    random_test: Eval
    leaderboard: List[tuple] = field(default_factory=list)  # (config, train Eval)
    train_precision: float = 0.0

    @property
    def tuning_helps(self):
        return (self.best_test.precision > self.random_test.precision + 0.02
                and self.best_test.precision >= self.default_test.precision - 1e-9)

    @property
    def overfit_gap(self):
        return self.train_precision - self.best_test.precision


def tune(docs, doc_labels, query_ids=None, k=5, budget_candidates=None,
         space=None, seed=0, test_frac=0.5):
    """Tune a retrieval config on held-out queries.

    Splits ``query_ids`` into train/test, scores every config in ``space`` on
    the train queries, picks the highest train precision whose mean candidate
    count is within ``budget_candidates`` (a fraction of corpus size, or an int),
    then reports that winner — plus a default and a random config — on the test
    queries. Deterministic given ``seed``.
    """
    n = len(docs)
    if query_ids is None:
        query_ids = list(range(n))
    rng = np.random.default_rng(seed)
    qids = list(query_ids)
    perm = rng.permutation(len(qids))
    n_test = max(1, int(round(len(qids) * test_frac)))
    test_ids = [qids[i] for i in perm[:n_test]]
    train_ids = [qids[i] for i in perm[n_test:]] or test_ids
    if space is None:
        space = default_space()
    if isinstance(budget_candidates, float):
        budget_candidates = budget_candidates * n

    leaderboard = []
    for cfg in space:
        ev = evaluate(cfg, docs, doc_labels, train_ids, k, seed)
        leaderboard.append((cfg, ev))
    # rank: within budget by precision (desc), then fewer candidates
    def ok(ev):
        return budget_candidates is None or ev.mean_candidates <= budget_candidates
    ranked = sorted(
        leaderboard,
        key=lambda ce: (not ok(ce[1]), -ce[1].precision, ce[1].mean_candidates))
    best_cfg, best_train = ranked[0]

    best_test = evaluate(best_cfg, docs, doc_labels, test_ids, k, seed)
    default_test = evaluate(default_config(), docs, doc_labels, test_ids, k, seed)
    rnd_cfg = space[int(rng.integers(len(space)))]
    random_test = evaluate(rnd_cfg, docs, doc_labels, test_ids, k, seed)

    return TuneResult(best_cfg, best_test, default_test, random_test,
                      leaderboard=[(c, e) for c, e in ranked],
                      train_precision=best_train.precision)


# --------------------------------------------------------------------------- #
# synthetic labeled corpus (for demo / tests)                                  #
# --------------------------------------------------------------------------- #

def make_clustered_corpus(seed=0, n_docs=200, n_clusters=8, pool=22,
                          words_per_cluster=5, doc_len=10, noise_frac=0.55,
                          vocab_noise=140):
    """Docs drawn from *overlapping* cluster vocabularies plus heavy shared noise.

    Each cluster's topic words are a random subset of a shared pool, so clusters
    overlap and retrieval quality genuinely depends on the embedder /
    dimensionality / LSH choice (raise ``noise_frac`` or shrink ``pool`` to make
    it harder). Same-cluster docs are the 'relevant' set. Returns ``(docs, labels)``.
    """
    rng = np.random.default_rng(seed)
    pool_words = ["w%d" % i for i in range(pool)]
    cluster_words = [
        [pool_words[j] for j in rng.choice(pool, size=words_per_cluster,
                                           replace=False)]
        for _ in range(n_clusters)]
    noise = ["n%d" % i for i in range(vocab_noise)]
    docs, labels = [], []
    for _ in range(n_docs):
        c = int(rng.integers(n_clusters))
        toks = []
        for _ in range(doc_len):
            if rng.random() < noise_frac:
                toks.append(noise[int(rng.integers(len(noise)))])
            else:
                toks.append(cluster_words[c][int(rng.integers(words_per_cluster))])
        docs.append(" ".join(toks))
        labels.append(c)
    return docs, labels
