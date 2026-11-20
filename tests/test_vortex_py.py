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


if __name__ == "__main__":
    unittest.main()

