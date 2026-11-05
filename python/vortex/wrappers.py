"""
Object-oriented wrappers for VORTEX and FLANN KD-Tree.
"""

import sys
from pathlib import Path

try:
    import _vortex
except ImportError:
    # Look in the same directory as this file
    pkg_dir = Path(__file__).resolve().parent
    sys.path.insert(0, str(pkg_dir))
    import _vortex


class Vortex:
    """
    VORTEX (Voronoi Tree Index) for Exact and (1+eps)-Approximate Nearest Neighbor Search.
    
    Parameters
    ----------
    epsilon : float, default=0.1
        Multiplicative approximation tolerance factor (Theorem 2).
    tau_factor : float, default=0.01
        Additive error tolerance factor relative to domain diameter Delta_0 (Theorem 2).
    tau_min : float, default=0.0
        Absolute additive floor. If <= 0, tau_min = tau_factor * Delta_0.
    r_max : float, default=0.0
        Maximum relevance radius (Extension 3). 0.0 disables r_max truncation.
    max_depth : int, default=64
        Maximum tree depth safeguard.
    k_pool : int, default=64
        Candidate pool size for preliminary NN-Descent graph construction.
    max_degree : int, default=24
        Maximum degree M after RNG angular occlusion pruning.
    min_degree : int, default=0
        Minimum direct nearest neighbors guaranteed per point in proximity graph.
    iters : int, default=6
        NN-Descent iterations.
    enable_coalescing : bool, default=True
        Bottom-up post-order leaf coalescing of isomorphic subtrees (Extension 2).
    enable_oblique : bool, default=False
        Hybrid oblique boundary bisector cuts (Extension 5).
    enable_buckets : bool, default=True
        RNG-enriched multi-representative candidate buckets at approximate leaves (Extension 6).
    use_graph : bool, default=True
        Whether to use the Proximity Graph Oracle (Extension 1) or Baseline Canonical Algorithm 1.
    domain_min : list of float, optional
        Predefined compact domain lower bounds Omega (Definition 1).
    domain_max : list of float, optional
        Predefined compact domain upper bounds Omega (Definition 1).
    """

    def __init__(self,
                 epsilon=0.1,
                 tau_factor=0.01,
                 tau_min=0.0,
                 r_max=0.0,
                 max_depth=64,
                 k_pool=64,
                 max_degree=24,
                 min_degree=0,
                 iters=6,
                 enable_coalescing=True,
                 enable_oblique=False,
                 enable_buckets=True,
                 use_graph=True,
                 domain_min=None,
                 domain_max=None):
        self.epsilon = float(epsilon)
        self.tau_factor = float(tau_factor)
        self.tau_min = float(tau_min)
        self.r_max = float(r_max)
        self.max_depth = int(max_depth)
        self.k_pool = int(k_pool)
        self.max_degree = int(max_degree)
        self.min_degree = int(min_degree)
        self.iters = int(iters)
        self.enable_coalescing = bool(enable_coalescing)
        self.enable_oblique = bool(enable_oblique)
        self.enable_buckets = bool(enable_buckets)
        self.use_graph = bool(use_graph)
        self.domain_min = domain_min
        self.domain_max = domain_max

        self._handle = _vortex.vortex_create()
        self.stats = {}

    def fit(self, X):
        """
        Build the VORTEX index on dataset X.

        Parameters
        ----------
        X : list of lists of floats or 2D array
            Dataset of training points.
        """
        self.stats = _vortex.vortex_fit(
            self._handle, X,
            self.epsilon, self.tau_factor, self.tau_min, self.r_max,
            self.max_depth, self.k_pool, self.max_degree, self.min_degree,
            self.iters,
            int(self.enable_coalescing),
            int(self.enable_oblique),
            int(self.enable_buckets),
            int(self.use_graph),
            self.domain_min,
            self.domain_max
        )
        return self

    def query(self, q):
        """
        Find the nearest neighbor for a single query point q in O(h) time (Algorithm 2).
        """
        return _vortex.vortex_query(self._handle, q)

    def predict(self, queries):
        """
        Batch query nearest neighbors for a list of query points.
        """
        return _vortex.vortex_predict(self._handle, queries)

    def get_stats(self):
        """
        Return index compilation and structural statistics.
        """
        return self.stats


class FlannKDTree:
    """
    FLANN KD-Tree supporting exact and approximate Best-Bin-First searches.
    
    Parameters
    ----------
    num_trees : int, default=1
        Number of parallel randomized trees (1 for standard KD-tree).
    """

    def __init__(self, num_trees=1):
        self.num_trees = int(num_trees)
        self._handle = _vortex.flann_create()
        self.build_time_ms = 0.0

    def fit(self, X):
        """Build FLANN KD-Tree index on dataset X."""
        self.build_time_ms = _vortex.flann_fit(self._handle, X, self.num_trees)
        return self

    def query(self, q, checks=32, eps=0.0):
        """Find nearest neighbor for single query point q."""
        return _vortex.flann_query(self._handle, q, int(checks), float(eps))

    def predict(self, queries, checks=32, eps=0.0):
        """Batch query for a list of points."""
        return _vortex.flann_predict(self._handle, queries, int(checks), float(eps))

    def get_stats(self):
        return {
            "build_time_ms": self.build_time_ms,
            "num_trees": self.num_trees
        }

