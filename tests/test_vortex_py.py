"""
Python unit tests for VORTEX and FLANN KD-Tree wrappers.
"""

import sys
import unittest
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root / "python"))

import vortex
from vortex.data import generate_uniform_data, generate_toy_2d


class TestVortexPython(unittest.TestCase):

    def setUp(self):
        self.pts = [
            [0.1, 0.1],
            [0.9, 0.1],
            [0.1, 0.9],
            [0.9, 0.9]
        ]
        self.queries = [
            [0.15, 0.15],
            [0.85, 0.15],
            [0.15, 0.85],
            [0.85, 0.85]
        ]

    def test_vortex_basic_fit_and_query(self):
        tree = vortex.Vortex(epsilon=0.01, max_depth=16, k_pool=3, max_degree=3, min_degree=3)
        tree.fit(self.pts)
        stats = tree.get_stats()

        self.assertIn("total_nodes", stats)
        self.assertIn("leaf_nodes", stats)
        self.assertGreater(stats["leaf_nodes"], 0)

        preds = tree.predict(self.queries)
        self.assertEqual(preds, [0, 1, 2, 3])

        # Test single query
        for i, q in enumerate(self.queries):
            self.assertEqual(tree.query(q), i)

    def test_vortex_uniform_accuracy(self):
        train = generate_uniform_data(100, 4, seed=42)
        test = generate_uniform_data(20, 4, seed=123)

        tree = vortex.Vortex(epsilon=0.05, max_depth=14, k_pool=32, max_degree=16)
        tree.fit(train)
        preds = tree.predict(test)
        self.assertEqual(len(preds), len(test))

    def test_vortex_empty_box_exact_and_bucket_decoupling(self):
        pts = [[0.05, 0.05], [0.15, 0.05]]
        t_no = vortex.Vortex(
            epsilon=0.05, max_depth=10, k_pool=1, max_degree=1, min_degree=1,
            enable_coalescing=False, enable_buckets=False
        )
        t_no.fit(pts)
        s_no = t_no.get_stats()
        self.assertEqual(s_no["total_bucket_entries"], 0)
        self.assertGreaterEqual(s_no["exact_leaves"], 2)
        self.assertEqual(t_no.query([0.95, 0.95]), 1)

        t_yes = vortex.Vortex(
            epsilon=0.05, max_depth=10, k_pool=1, max_degree=1, min_degree=1,
            enable_coalescing=False, enable_buckets=True
        )
        t_yes.fit(pts)
        s_yes = t_yes.get_stats()
        self.assertEqual(s_yes["exact_leaves"], s_no["exact_leaves"])
        self.assertEqual(s_yes["approx_leaves"], s_no["approx_leaves"])
        self.assertEqual(t_yes.query([0.95, 0.95]), 1)

    def test_vortex_auto_r_max_and_validation(self):
        pts = [
            [0.10, 0.10], [0.12, 0.10], [0.10, 0.12], [0.12, 0.12],
            [0.88, 0.88], [0.90, 0.88], [0.88, 0.90], [0.90, 0.90],
        ]
        tree_auto = vortex.Vortex(
            epsilon=0.05, r_max="auto", max_depth=12, k_pool=4, max_degree=4, min_degree=2
        )
        tree_auto.fit(pts)
        st = tree_auto.get_stats()
        self.assertGreater(st["effective_r_max"], 0.0)
        self.assertLess(st["effective_r_max"], 0.1)
        self.assertGreater(st["out_of_bounds_leaves"], 0)
        self.assertEqual(tree_auto.query([0.101, 0.101]), 0)
        self.assertEqual(tree_auto.query([0.899, 0.899]), 7)

        tree_none = vortex.Vortex(epsilon=0.05, r_max=None, max_depth=8, k_pool=4, max_degree=4)
        tree_none.fit(pts)
        self.assertEqual(tree_none.get_stats()["effective_r_max"], 0.0)

        with self.assertRaises(ValueError):
            vortex.Vortex(r_max=-0.5)
        with self.assertRaises(ValueError):
            vortex.Vortex(r_max="invalid")

    def test_shared_dataset_numpy_buffer_and_hcnng_seeders(self):
        import numpy as np
        rng = np.random.default_rng(7)
        X = rng.uniform(0.0, 1.0, size=(80, 16)).astype(np.float32)
        Q = X[:10].copy()

        shared = vortex.SharedDataset(X)

        hcnng = vortex.HcnngGraph(min_cluster_size=20, num_trees=6, seed=42).fit(shared)
        h_stats = hcnng.get_stats()
        self.assertEqual(h_stats["num_points"], 80)
        self.assertEqual(h_stats["dim"], 16)
        self.assertGreater(h_stats["num_edges"], 0)

        kdt = vortex.FlannKDTree(num_trees=4).fit(shared)
        vtx_shared = vortex.Vortex(
            max_depth=8, epsilon=0.1, r_max="auto", enable_buckets=False, enable_anchor_pstar=False
        ).fit_from_hcnng(shared, hcnng)
        vtx_nnd = vortex.Vortex(
            max_depth=8, epsilon=0.1, r_max="auto", enable_buckets=False, enable_anchor_pstar=False,
            k_pool=16, max_degree=12
        ).fit(X)

        self.assertEqual(vtx_shared.get_stats()["total_bucket_entries"], 0)
        self.assertGreater(vtx_shared.get_stats()["effective_r_max"], 0.0)

        preds_rng, evals_rng, _, _ = hcnng.predict_rng(Q, k=5, T=40)
        preds_kdt, evals_kdt, _, _ = hcnng.predict_kdt(Q, kdt, checks=4, k=5, T=40)
        preds_vtx1, evals_vtx1, _, _ = hcnng.predict_vtx(Q, vtx_shared, k=5, T=40)
        preds_vtx2, evals_vtx2, _, _ = hcnng.predict_vtx(Q, vtx_nnd, k=5, T=40)

        for idx, (pr, pk, pv1, pv2) in enumerate(zip(preds_rng, preds_kdt, preds_vtx1, preds_vtx2)):
            self.assertEqual(len(pr), 5)
            self.assertEqual(len(pk), 5)
            self.assertEqual(pv1[0], idx)
            self.assertEqual(pv2[0], idx)
        self.assertGreater(evals_rng, 0)
        self.assertGreater(evals_kdt, 0)
        self.assertGreater(evals_vtx1, 0)
        self.assertGreater(evals_vtx2, 0)

        # Verify save & load graph cache preserves stats and search predictions
        import tempfile
        with tempfile.TemporaryDirectory() as tmpdir:
            gpath = Path(tmpdir) / "test_hcnng.ivecs"
            hcnng.save(gpath)
            hcnng_loaded = vortex.HcnngGraph().load(shared, gpath)
            self.assertEqual(hcnng_loaded.get_stats()["num_edges"], h_stats["num_edges"])
            preds_loaded, _, _, _ = hcnng_loaded.predict_vtx(Q, vtx_shared, k=5, T=40)
            self.assertEqual(preds_loaded, preds_vtx1)

    def test_vortex_variance_split(self):
        stretched = [
            [0.1, 0.5],
            [0.3, 0.51],
            [0.7, 0.49],
            [0.9, 0.5]
        ]
        # Test with variance split enabled (Extension 4)
        tree_var = vortex.Vortex(epsilon=0.01, max_depth=8, k_pool=3, max_degree=3, min_degree=3, enable_variance_split=True)
        tree_var.fit(stretched)
        self.assertEqual(tree_var.query([0.12, 0.5]), 0)
        self.assertEqual(tree_var.query([0.88, 0.5]), 3)

        # Test with variance split disabled
        tree_no_var = vortex.Vortex(epsilon=0.01, max_depth=8, k_pool=3, max_degree=3, min_degree=3, enable_variance_split=False)
        tree_no_var.fit(stretched)
        self.assertEqual(tree_no_var.query([0.12, 0.5]), 0)
        self.assertEqual(tree_no_var.query([0.88, 0.5]), 3)

    def test_flann_kd_tree(self):
        flann = vortex.FlannKDTree(num_trees=1)
        flann.fit(self.pts)
        preds = flann.predict(self.queries, checks=32)
        self.assertEqual(preds, [0, 1, 2, 3])

    def test_flann_kmeans_tree(self):
        flann = vortex.FlannKMeansTree(branching=2, iterations=5, cb_index=0.2)
        flann.fit(self.pts)
        preds = flann.predict(self.queries, checks=32)
        self.assertEqual(preds, [0, 1, 2, 3])
        stats = flann.get_stats()
        self.assertIn("build_time_ms", stats)
        self.assertEqual(stats["branching"], 2)

    def test_toy_2d_generation(self):
        toy = generate_toy_2d(n=25, seed=42)
        self.assertEqual(len(toy), 25)
        for p in toy:
            self.assertEqual(len(p), 2)
            self.assertTrue(0.0 <= p[0] <= 1.0)
            self.assertTrue(0.0 <= p[1] <= 1.0)

    def test_vortex_anchor_pstar_option(self):
        import numpy as np
        pts = np.array([
            [0.05, 0.05],
            [0.15, 0.15],
            [0.48, 0.48],
            [0.90, 0.90],
            [0.92, 0.10],
        ], dtype=np.float32)

        t_default = vortex.Vortex(
            epsilon=1e-4, max_depth=4, k_pool=4, max_degree=4, min_degree=2,
            enable_coalescing=False, enable_buckets=False
        )
        self.assertTrue(t_default.enable_anchor_pstar)
        t_default.fit(pts)

        t_off = vortex.Vortex(
            epsilon=1e-4, max_depth=4, k_pool=4, max_degree=4, min_degree=2,
            enable_coalescing=False, enable_buckets=False, enable_anchor_pstar=False
        )
        t_off.fit(pts)
        self.assertEqual(t_off.get_stats()["total_bucket_entries"], 0)
        self.assertGreaterEqual(t_default.get_stats()["total_bucket_entries"], 0)
        self.assertEqual(t_default.query([0.06, 0.06]), 0)
        self.assertEqual(t_default.query([0.91, 0.91]), 3)

        t_both = vortex.Vortex(
            epsilon=1e-4, max_depth=4, k_pool=4, max_degree=4, min_degree=2,
            enable_coalescing=False, enable_buckets=True, enable_anchor_pstar=True
        )
        t_both.fit(pts)
        self.assertEqual(t_both.query([0.06, 0.06]), 0)
        self.assertEqual(t_both.query([0.91, 0.91]), 3)


if __name__ == "__main__":
    unittest.main()

