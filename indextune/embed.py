"""Deterministic text embedders (stdlib + numpy).

Every embedder shares one interface so the tuner can swap them freely:

    e.fit(texts)                 # learn any vocabulary / statistics
    X = e.transform(texts)       # -> (n, dim) float array, L2-normalized rows
    e.dim                        # output dimensionality

All hashing uses ``blake2b`` (stable across processes), never Python's salted
``hash()`` — so results are reproducible run to run. A ``CallableEmbedder`` wraps
any external embedding function (e.g. a neural model) behind the same interface.
"""

import hashlib
import re

import numpy as np

_WORD = re.compile(r"[a-z0-9]+")


def _tokens(text, analyzer="word", ngram=1):
    text = text.lower()
    if analyzer == "char":
        s = re.sub(r"\s+", " ", text)
        return [s[i:i + ngram] for i in range(max(0, len(s) - ngram + 1))]
    words = _WORD.findall(text)
    if ngram == 1:
        return words
    return [" ".join(words[i:i + ngram]) for i in range(len(words) - ngram + 1)]


def _h(token, salt=0):
    d = hashlib.blake2b(("%d:%s" % (salt, token)).encode(), digest_size=8).digest()
    return int.from_bytes(d, "little")


def _l2(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return X / n


class HashingEmbedder:
    """Feature hashing (the hashing trick): no vocabulary, fixed dimension,
    signed to reduce collisions. Works at word or char-ngram granularity."""

    def __init__(self, n_features=256, analyzer="word", ngram=1):
        self.n_features = int(n_features)
        self.analyzer = analyzer
        self.ngram = int(ngram)

    @property
    def dim(self):
        return self.n_features

    def fit(self, texts):
        return self

    def transform(self, texts):
        X = np.zeros((len(texts), self.n_features), dtype=float)
        for i, t in enumerate(texts):
            for tok in _tokens(t, self.analyzer, self.ngram):
                h = _h(tok)
                idx = h % self.n_features
                sign = 1.0 if (h >> 63) & 1 else -1.0
                X[i, idx] += sign
        return _l2(X)

    def __repr__(self):
        return "Hashing(d=%d,%s,ng=%d)" % (self.n_features, self.analyzer, self.ngram)


class TfidfEmbedder:
    """Classic TF-IDF over a fitted vocabulary (top ``max_features`` by document
    frequency). Dimension = vocabulary size (<= max_features)."""

    def __init__(self, max_features=512, analyzer="word", ngram=1):
        self.max_features = int(max_features)
        self.analyzer = analyzer
        self.ngram = int(ngram)
        self.vocab_ = {}
        self.idf_ = None

    @property
    def dim(self):
        return len(self.vocab_)

    def fit(self, texts):
        df = {}
        for t in texts:
            for tok in set(_tokens(t, self.analyzer, self.ngram)):
                df[tok] = df.get(tok, 0) + 1
        # most frequent terms first, then lexicographic for determinism
        terms = sorted(df.items(), key=lambda kv: (-kv[1], kv[0]))[:self.max_features]
        self.vocab_ = {tok: j for j, (tok, _) in enumerate(terms)}
        n = len(texts)
        self.idf_ = np.zeros(len(self.vocab_))
        for tok, j in self.vocab_.items():
            self.idf_[j] = np.log((1.0 + n) / (1.0 + df[tok])) + 1.0
        return self

    def transform(self, texts):
        X = np.zeros((len(texts), len(self.vocab_)), dtype=float)
        for i, t in enumerate(texts):
            for tok in _tokens(t, self.analyzer, self.ngram):
                j = self.vocab_.get(tok)
                if j is not None:
                    X[i, j] += 1.0
        X *= self.idf_
        return _l2(X)

    def __repr__(self):
        return "Tfidf(max=%d,%s,ng=%d)" % (self.max_features, self.analyzer, self.ngram)


class CallableEmbedder:
    """Wrap any function ``fn(list[str]) -> (n, d) array`` (e.g. a neural
    embedding backend) behind the standard interface. Rows are L2-normalized."""

    def __init__(self, fn, dim, name="callable"):
        self.fn = fn
        self._dim = int(dim)
        self.name = name

    @property
    def dim(self):
        return self._dim

    def fit(self, texts):
        return self

    def transform(self, texts):
        X = np.asarray(self.fn(list(texts)), dtype=float)
        if X.shape[1] != self._dim:
            raise ValueError("embedder returned dim %d, expected %d"
                             % (X.shape[1], self._dim))
        return _l2(X)

    def __repr__(self):
        return "Callable(%s,d=%d)" % (self.name, self._dim)
