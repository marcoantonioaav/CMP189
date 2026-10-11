#!/usr/bin/env python3
"""
Python unit tests for vbtree package.
"""

import sys
import unittest
from pathlib import Path

# Add python directory to path
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root / "python"))

import vbtree
from vbtree.data import generate_uniform_data


class TestVBTreePythonBindings(unittest.TestCase):

    def setUp(self):
        self.pts = [
            [0.1, 0.1],
            [0.2, 0.8],
            [0.8, 0.2],
            [0.9, 0.9]
        ]

    def test_canonical_vbtree(self):
        tree = vbtree.VBTree(epsilon=0.05, tau_factor=0.01)
        tree.fit(self.pts)
        stats = tree.get_stats()
        self.assertGreater(stats["total_nodes"], 0)
        self.assertGreater(stats["leaf_nodes"], 0)

        # Single query
        idx0 = tree.query([0.11, 0.12])
        self.assertEqual(idx0, 0)

        # Batched predict
        queries = [[0.11, 0.12], [0.19, 0.81], [0.82, 0.18], [0.91, 0.89]]
        preds = tree.predict(queries)
        self.assertEqual(preds, [0, 1, 2, 3])

    def test_vbtree_graph(self):
        graph_pts = [
            [0.1, 0.1, 0.1],
            [0.2, 0.8, 0.2],
            [0.8, 0.2, 0.8],
            [0.9, 0.9, 0.9],
            [0.5, 0.5, 0.5]
        ]
        vbg = vbtree.VBTreeGraph(epsilon=0.2, k_pool=4, max_degree=4)
        vbg.fit(graph_pts)
        stats = vbg.get_stats()
        self.assertGreater(stats["total_nodes"], 0)

        # Pure query
        self.assertEqual(vbg.query([0.11, 0.12, 0.11]), 0)
        self.assertEqual(vbg.query([0.89, 0.91, 0.88]), 3)

        # Walk query
        preds = vbg.predict([[0.11, 0.12, 0.11], [0.89, 0.91, 0.88]], max_hops=2)
        self.assertEqual(preds, [0, 3])

    def test_flann_kdtree(self):
        flann = vbtree.FlannKDTree(num_trees=1)
        flann.fit(self.pts)
        self.assertGreater(flann.build_time_ms, 0.0)

        self.assertEqual(flann.query([0.11, 0.12], checks=32), 0)
        preds = flann.predict([[0.11, 0.12], [0.91, 0.89]], checks=32)
        self.assertEqual(preds, [0, 3])

    def test_reference_kdtree(self):
        ref_kd = vbtree.ReferenceKDTree()
        ref_kd.fit(self.pts)
        self.assertGreater(ref_kd.build_time_ms, 0.0)

        self.assertEqual(ref_kd.query([0.11, 0.12]), 0)
        preds = ref_kd.predict([[0.11, 0.12], [0.91, 0.89]], max_checks=10)
        self.assertEqual(preds, [0, 3])

    def test_data_generation(self):
        data = generate_uniform_data(100, 8, seed=42)
        self.assertEqual(len(data), 100)
        self.assertEqual(len(data[0]), 8)


if __name__ == "__main__":
    unittest.main()

