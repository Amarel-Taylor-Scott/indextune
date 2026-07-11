"""Dimensionality reducers (numpy). Same fit/transform interface as embedders."""

import numpy as np


class NoReduce:
    def __init__(self):
        self.dim = None

    def fit(self, X):
        self.dim = X.shape[1]
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float)

    def __repr__(self):
        return "NoReduce"


class RandomProjection:
    """Gaussian random projection to ``n_components`` (Johnson-Lindenstrauss)."""

    def __init__(self, n_components=64, seed=0):
        self.n_components = int(n_components)
        self.seed = int(seed)
        self.R_ = None

    @property
    def dim(self):
        return self.n_components

    def fit(self, X):
        d = X.shape[1]
        rng = np.random.default_rng(self.seed)
        self.R_ = rng.standard_normal((d, self.n_components)) / np.sqrt(self.n_components)
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float) @ self.R_

    def __repr__(self):
        return "RandProj(%d)" % self.n_components


class SVDReducer:
    """Truncated SVD (PCA without centering) to ``n_components``."""

    def __init__(self, n_components=64):
        self.n_components = int(n_components)
        self.components_ = None

    @property
    def dim(self):
        return self.n_components

    def fit(self, X):
        X = np.asarray(X, dtype=float)
        k = min(self.n_components, X.shape[1], X.shape[0])
        # economy SVD; take the top-k right singular vectors
        _, _, Vt = np.linalg.svd(X, full_matrices=False)
        self.components_ = Vt[:k]
        self.n_components = k
        return self

    def transform(self, X):
        return np.asarray(X, dtype=float) @ self.components_.T

    def __repr__(self):
        return "SVD(%d)" % self.n_components
