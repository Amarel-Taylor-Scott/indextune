"""Nearest-neighbor indexes: a brute-force oracle and a random-hyperplane LSH.

Both operate on row vectors. ``cosine`` is the primary metric (vectors are
L2-normalized upstream, so cosine == dot); ``euclidean`` is also supported for
the exact oracle.
"""

import numpy as np


def exact_knn(Q, D, k, metric="cosine"):
    """Exact top-k neighbor indices for each query row of Q against D → (nq, k)."""
    Q = np.asarray(Q, dtype=float)
    D = np.asarray(D, dtype=float)
    if metric in ("cosine", "dot"):
        sims = Q @ D.T
        order = np.argsort(-sims, axis=1)
    elif metric == "euclidean":
        d2 = (np.sum(Q ** 2, axis=1, keepdims=True)
              - 2 * Q @ D.T + np.sum(D ** 2, axis=1)[None, :])
        order = np.argsort(d2, axis=1)
    else:
        raise ValueError("unknown metric %r" % metric)
    return order[:, :k]


class LSHIndex:
    """Random-hyperplane LSH for cosine/angular similarity.

    ``n_tables`` independent hash tables, each with ``n_bits`` random
    hyperplanes. A query's candidates are all points sharing its bucket in any
    table; candidates are then re-ranked by the exact metric. More bits → fewer
    collisions (cheaper, lower recall); more tables → more recall (costlier).
    """

    def __init__(self, n_bits=8, n_tables=4, seed=0, metric="cosine"):
        self.n_bits = int(n_bits)
        self.n_tables = int(n_tables)
        self.seed = int(seed)
        self.metric = metric
        self.planes_ = None
        self.tables_ = None
        self.D_ = None

    def fit(self, D):
        D = np.asarray(D, dtype=float)
        self.D_ = D
        n, d = D.shape
        rng = np.random.default_rng(self.seed)
        self.planes_ = rng.standard_normal((self.n_tables, d, self.n_bits))
        self.tables_ = []
        pow2 = (1 << np.arange(self.n_bits))
        for t in range(self.n_tables):
            bits = (D @ self.planes_[t]) > 0            # (n, n_bits)
            codes = bits.astype(int) @ pow2             # (n,) bucket id
            buckets = {}
            for i, c in enumerate(codes):
                buckets.setdefault(int(c), []).append(i)
            self.tables_.append(buckets)
        return self

    def _candidates(self, q):
        pow2 = (1 << np.arange(self.n_bits))
        cand = set()
        for t in range(self.n_tables):
            c = int(((q @ self.planes_[t]) > 0).astype(int) @ pow2)
            cand.update(self.tables_[t].get(c, ()))
        return cand

    def query(self, q, k):
        """Return (neighbor_indices[<=k], n_candidates_examined)."""
        cand = self._candidates(np.asarray(q, dtype=float))
        if not cand:
            return np.array([], dtype=int), 0
        idx = np.fromiter(cand, dtype=int, count=len(cand))
        sub = self.D_[idx]
        if self.metric in ("cosine", "dot"):
            sims = sub @ q
            order = np.argsort(-sims)
        else:
            d2 = np.sum((sub - q) ** 2, axis=1)
            order = np.argsort(d2)
        return idx[order[:k]], len(cand)

    def query_many(self, Q, k):
        """Return (neighbors list, mean_candidates)."""
        Q = np.asarray(Q, dtype=float)
        out = []
        total = 0
        for i in range(Q.shape[0]):
            nbrs, nc = self.query(Q[i], k)
            out.append(nbrs)
            total += nc
        return out, total / max(1, Q.shape[0])
