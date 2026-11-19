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

        tree = vortex.Vortex(epsilon=0.05, max_depth=32, k_pool=32, max_degree=16)
        tree.fit(train)
        preds = tree.predict(test)
        self.assertEqual(len(preds), len(test))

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

