"""
High-level Python wrappers for VB-Tree and KD-Tree implementations.
"""

import sys
from pathlib import Path

try:
    import _vbtree
except ImportError:
    # Attempt to load from current directory or build directory
    pkg_dir = Path(__file__).parent.resolve()
    sys.path.insert(0, str(pkg_dir))
    import _vbtree


class VBTree:
    """Canonical Voronoi-Bounded Partition Tree."""

    def __init__(self, epsilon=0.1, tau_factor=0.01, max_depth=64):
        self.epsilon = float(epsilon)
        self.tau_factor = float(tau_factor)
        self.max_depth = int(max_depth)
        self._handle = _vbtree.vbtree_create()
        self.stats = {}

    def fit(self, X):
        """Build the VB-Tree on dataset X (list of lists of floats)."""
        self.stats = _vbtree.vbtree_fit(self._handle, X, self.epsilon, self.tau_factor, self.max_depth)
        return self

    def query(self, q):
        """Find the nearest neighbor for a single query point q."""
        return _vbtree.vbtree_query(self._handle, q)

    def predict(self, queries):
        """Batch query nearest neighbors for a list of query points."""
        return _vbtree.vbtree_predict(self._handle, queries)

    def get_stats(self):
        return self.stats


class VBTreeGraph:
    """Proximity-graph accelerated VB-Tree."""

    def __init__(self, epsilon=0.2, tau_factor=0.05, max_depth=24, k_pool=48, max_degree=24, iters=6):
        self.epsilon = float(epsilon)
        self.tau_factor = float(tau_factor)
        self.max_depth = int(max_depth)
        self.k_pool = int(k_pool)
        self.max_degree = int(max_degree)
        self.iters = int(iters)
        self._handle = _vbtree.vbtree_graph_create()
        self.stats = {}

    def fit(self, X):
        """Build the VB-Tree-Graph on dataset X."""
        self.stats = _vbtree.vbtree_graph_fit(
            self._handle, X, self.epsilon, self.tau_factor,
            self.max_depth, self.k_pool, self.max_degree, self.iters
        )
        return self

    def query(self, q, max_hops=0):
        """Find nearest neighbor for point q using strict O(h) descending tree traversal (Algorithm 2)."""
        return _vbtree.vbtree_graph_query(self._handle, q, max_hops)

    def predict(self, queries, max_hops=0):
        """Batch query nearest neighbors using strict O(h) zero-backtracking descent (Algorithm 2)."""
        return _vbtree.vbtree_graph_predict(self._handle, queries, max_hops)

    def get_stats(self):
        return self.stats


class FlannKDTree:
    """FLANN KD-Tree supporting exact and approximate Best-Bin-First searches."""

    def __init__(self, num_trees=1):
        self.num_trees = int(num_trees)
        self._handle = _vbtree.flann_create()
        self.build_time_ms = 0.0

    def fit(self, X):
        """Build FLANN KD-Tree index on dataset X."""
        self.build_time_ms = _vbtree.flann_fit(self._handle, X, self.num_trees)
        return self

    def query(self, q, checks=32, eps=0.0):
        """Find nearest neighbor for point q."""
        return _vbtree.flann_query(self._handle, q, checks, float(eps))

    def predict(self, queries, checks=32, eps=0.0):
        """Batch query for a list of points."""
        return _vbtree.flann_predict(self._handle, queries, checks, float(eps))


class ReferenceKDTree:
    """Reference pure C++ KD-tree with customizable checks and eps."""

    def __init__(self):
        self._handle = _vbtree.ref_kdtree_create()
        self.build_time_ms = 0.0

    def fit(self, X):
        """Build reference KD-Tree index on dataset X."""
        self.build_time_ms = _vbtree.ref_kdtree_fit(self._handle, X)
        return self

    def query(self, q, max_checks=-1, eps=0.0):
        """Find nearest neighbor for point q."""
        return _vbtree.ref_kdtree_query(self._handle, q, max_checks, float(eps))

    def predict(self, queries, max_checks=-1, eps=0.0):
        """Batch query for a list of points."""
        return _vbtree.ref_kdtree_predict(self._handle, queries, max_checks, float(eps))

