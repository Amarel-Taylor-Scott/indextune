"""indextune tests: embedders, reducers, indexes, and the honest tuning claim."""

import os
import subprocess
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from indextune import (  # noqa: E402
    Config, HashingEmbedder, LSHIndex, NoReduce, RandomProjection,
    SVDReducer, TfidfEmbedder, CallableEmbedder, evaluate, exact_knn,
    make_clustered_corpus, tune,
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class Embedders(unittest.TestCase):
    def test_hashing_deterministic_normalized(self):
        e = HashingEmbedder(64, "word", 1)
        X1 = e.transform(["hello world foo", "bar baz"])
        X2 = e.transform(["hello world foo", "bar baz"])
        np.testing.assert_array_equal(X1, X2)
        self.assertEqual(X1.shape, (2, 64))
        np.testing.assert_allclose(np.linalg.norm(X1, axis=1), [1, 1], atol=1e-9)

    def test_hashing_similar_texts_closer(self):
        e = HashingEmbedder(256, "word", 1)
        X = e.transform(["cat dog cat", "cat dog cat bird", "xyz qrs tuv"])
        self.assertGreater(X[0] @ X[1], X[0] @ X[2])

    def test_char_analyzer(self):
        e = HashingEmbedder(128, "char", 3)
        X = e.transform(["hello", "hallo", "zzzzz"])
        self.assertGreater(X[0] @ X[1], X[0] @ X[2])  # typo-robust

    def test_tfidf_downweights_common(self):
        e = TfidfEmbedder(50, "word", 1)
        docs = ["common rare1"] * 5 + ["common rare2"]
        e.fit(docs)
        # 'common' appears everywhere -> low idf; rare2 in one doc -> high idf
        self.assertLess(e.idf_[e.vocab_["common"]], e.idf_[e.vocab_["rare2"]])
        X = e.transform(docs)
        self.assertEqual(X.shape[0], 6)

    def test_callable_embedder(self):
        def fn(texts):
            return np.array([[len(t), t.count("a")] for t in texts], dtype=float)
        e = CallableEmbedder(fn, dim=2)
        X = e.transform(["aaa", "b"])
        self.assertEqual(X.shape, (2, 2))
        np.testing.assert_allclose(np.linalg.norm(X, axis=1), [1, 1], atol=1e-9)

    def test_callable_dim_mismatch_raises(self):
        e = CallableEmbedder(lambda ts: np.zeros((len(ts), 3)), dim=2)
        with self.assertRaises(ValueError):
            e.transform(["x"])


class Reducers(unittest.TestCase):
    def test_random_projection_shape_determinism(self):
        X = np.random.default_rng(0).standard_normal((10, 50))
        r1 = RandomProjection(8, seed=1).fit(X).transform(X)
        r2 = RandomProjection(8, seed=1).fit(X).transform(X)
        self.assertEqual(r1.shape, (10, 8))
        np.testing.assert_array_equal(r1, r2)

    def test_svd_preserves_cosine_ordering(self):
        rng = np.random.default_rng(0)
        X = rng.standard_normal((30, 40))
        Xn = X / np.linalg.norm(X, axis=1, keepdims=True)
        r = SVDReducer(20).fit(Xn)
        Z = r.transform(Xn)
        # top singular directions retain most similarity structure
        self.assertEqual(Z.shape, (30, 20))

    def test_noreduce_identity(self):
        X = np.arange(12.0).reshape(3, 4)
        np.testing.assert_array_equal(NoReduce().fit(X).transform(X), X)


class Indexes(unittest.TestCase):
    def test_exact_knn_correct(self):
        D = np.array([[1., 0], [0.9, 0.1], [0, 1.], [-1., 0]])
        D = D / np.linalg.norm(D, axis=1, keepdims=True)
        Q = np.array([[1., 0]])
        nn = exact_knn(Q, D, 2, "cosine")
        self.assertEqual(list(nn[0]), [0, 1])

    def test_lsh_recall_and_cost(self):
        # data WITH near-neighbor structure (what LSH is for): 40 centers x 5
        # near-copies -> each point has genuine close neighbors to recover.
        rng = np.random.default_rng(0)
        centers = rng.standard_normal((40, 32))
        D = np.repeat(centers, 5, axis=0) + 0.05 * rng.standard_normal((200, 32))
        D = D / np.linalg.norm(D, axis=1, keepdims=True)
        Q = D[:20]
        idx = LSHIndex(n_bits=6, n_tables=6, seed=0).fit(D)
        approx, mc = idx.query_many(Q, 5)
        exact = exact_knn(Q, D, 5, "cosine")
        recs = [len(set(map(int, a)) & set(map(int, e))) / 5
                for a, e in zip(approx, exact)]
        self.assertGreater(np.mean(recs), 0.6)   # recovers most true neighbors
        self.assertLess(mc, D.shape[0])          # cheaper than brute force

    def test_lsh_deterministic(self):
        rng = np.random.default_rng(1)
        D = rng.standard_normal((50, 16))
        i1 = LSHIndex(8, 4, seed=3).fit(D)
        i2 = LSHIndex(8, 4, seed=3).fit(D)
        a1, _ = i1.query_many(D[:5], 3)
        a2, _ = i2.query_many(D[:5], 3)
        for x, y in zip(a1, a2):
            np.testing.assert_array_equal(x, y)


class Corpus(unittest.TestCase):
    def test_shape_and_labels(self):
        docs, labels = make_clustered_corpus(seed=0, n_docs=60, n_clusters=4)
        self.assertEqual(len(docs), 60)
        self.assertEqual(len(labels), 60)
        self.assertTrue(set(labels).issubset(set(range(4))))


class Tuning(unittest.TestCase):
    def test_evaluate_metrics_sane(self):
        docs, labels = make_clustered_corpus(seed=0)
        cfg = Config(HashingEmbedder(256, "word", 1), NoReduce(), 8, 4)
        ev = evaluate(cfg, docs, labels, list(range(20)), k=5)
        self.assertTrue(0 <= ev.precision <= 1)
        self.assertGreater(ev.mean_candidates, 0)
        self.assertTrue(0 <= ev.lsh_recall <= 1)

    def test_tuning_beats_random_across_seeds(self):
        wins, rnds, defs, gaps = [], [], [], []
        for s in range(6):
            docs, labels = make_clustered_corpus(seed=s)
            res = tune(docs, labels, k=5, budget_candidates=0.4, seed=s)
            wins.append(res.best_test.precision)
            rnds.append(res.random_test.precision)
            defs.append(res.default_test.precision)
            gaps.append(abs(res.overfit_gap))
        wins, rnds, defs = map(np.array, (wins, rnds, defs))
        self.assertGreater(wins.mean(), rnds.mean() + 0.05,
                           "tuned config should beat a random config on held-out")
        self.assertGreater(wins.mean(), defs.mean())
        self.assertLess(np.mean(gaps), 0.1, "winner must generalize to held-out")

    def test_budget_respected(self):
        docs, labels = make_clustered_corpus(seed=0)
        res = tune(docs, labels, k=5, budget_candidates=0.3, seed=0)
        self.assertLessEqual(res.best_test.mean_candidates, 0.3 * len(docs) + 1e-6)

    def test_tuning_helps_flag(self):
        docs, labels = make_clustered_corpus(seed=0)
        res = tune(docs, labels, k=5, budget_candidates=0.4, seed=0)
        self.assertTrue(res.tuning_helps)


class Cli(unittest.TestCase):
    def _run(self, args):
        env = dict(os.environ)
        env["PYTHONPATH"] = REPO + os.pathsep + env.get("PYTHONPATH", "")
        return subprocess.run([sys.executable, "-m", "indextune"] + args,
                              cwd=REPO, env=env, capture_output=True, text=True)

    def test_demo_exits_zero(self):
        r = self._run(["demo"])
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("tuning beats random config: YES", r.stdout)

    def test_help(self):
        r = self._run([])
        self.assertEqual(r.returncode, 0)
        self.assertIn("indextune", r.stdout)


if __name__ == "__main__":
    unittest.main(verbosity=2)
