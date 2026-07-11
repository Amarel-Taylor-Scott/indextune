"""indextune — self-tune a semantic retrieval index to your data.

Search over (embedder x dimensionality x LSH bits/tables x metric) for the
config that retrieves best on held-out queries within a candidate-cost budget.
The self-tuning layer for a semantic linker — and any lexical/vector retrieval.

    >>> from indextune import make_clustered_corpus, tune
    >>> docs, labels = make_clustered_corpus(seed=0)
    >>> res = tune(docs, labels, k=5, budget_candidates=0.4, seed=0)
    >>> res.tuning_helps
    True
"""

from .embed import (
    CallableEmbedder,
    HashingEmbedder,
    TfidfEmbedder,
)
from .reduce import NoReduce, RandomProjection, SVDReducer
from .index import LSHIndex, exact_knn
from .tune import (
    Config,
    Eval,
    TuneResult,
    default_config,
    default_space,
    evaluate,
    make_clustered_corpus,
    precision_at_k,
    tune,
)

__version__ = "0.1.0"

__all__ = [
    "HashingEmbedder", "TfidfEmbedder", "CallableEmbedder",
    "NoReduce", "RandomProjection", "SVDReducer",
    "LSHIndex", "exact_knn",
    "Config", "Eval", "TuneResult", "tune", "evaluate",
    "default_config", "default_space", "precision_at_k",
    "make_clustered_corpus", "__version__",
]
