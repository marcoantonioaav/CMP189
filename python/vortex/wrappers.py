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
    r_max : float, "auto", or None, default=0.0
        Maximum relevance radius (Extension 3).
        - 0.0 or None disables r_max void truncation.
        - "auto" sets r_max = nn_mean + 3 * nn_std from 1-NN graph statistics.
        - A positive float sets an explicit Euclidean truncation radius.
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
    enable_buckets : bool, default=True
        RNG-enriched multi-representative candidate buckets at approximate leaves (Extension 6).
    enable_variance_split : bool, default=True
        Subspace coordinate variance split selection to maximize information gain (Extension 4).
    enable_anchor_pstar : bool, default=True
        Preserve the deepest non-empty ancestor representative (anchor p*) alongside the refined
        empty-box p* when they differ.
    """

    @staticmethod
    def _parse_r_max(r_max):
        if r_max is None:
            return 0.0
        if isinstance(r_max, str):
            if r_max.lower() == "auto":
                return -1.0
            raise ValueError(f"Invalid r_max string '{r_max}'. Expected 'auto', None, or a non-negative float.")
        val = float(r_max)
        if val < 0.0:
            raise ValueError(f"Invalid r_max={val}. Use 'auto' or a non-negative float (>= 0.0).")
        return val

    def __init__(self,
                 epsilon=0.1,
                 r_max=0.0,
                 max_depth=64,
                 k_pool=64,
                 max_degree=24,
                 min_degree=0,
                 iters=6,
                 enable_coalescing=True,
                 enable_buckets=True,
                 enable_variance_split=True,
                 enable_anchor_pstar=True):
        self.epsilon = float(epsilon)
        self.r_max = r_max
        self._r_max_cpp = self._parse_r_max(r_max)
        self.max_depth = int(max_depth)
        self.k_pool = int(k_pool)
        self.max_degree = int(max_degree)
        self.min_degree = int(min_degree)
        self.iters = int(iters)
        self.enable_coalescing = bool(enable_coalescing)
        self.enable_buckets = bool(enable_buckets)
        self.enable_variance_split = bool(enable_variance_split)
        self.enable_anchor_pstar = bool(enable_anchor_pstar)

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
        src = X._handle if isinstance(X, SharedDataset) else X
        self.stats = _vortex.vortex_fit(
            self._handle, src,
            self.epsilon, self._r_max_cpp,
            self.max_depth, self.k_pool, self.max_degree, self.min_degree,
            self.iters,
            int(self.enable_coalescing),
            int(self.enable_buckets),
            int(self.enable_variance_split),
            int(self.enable_anchor_pstar)
        )
        return self

    def fit_from_hcnng(self, X, hcnng_graph):
        """
        Build the VORTEX index reusing an already-built HcnngGraph adjacency list
        (skipping NN-Descent graph construction).
        """
        src = X._handle if isinstance(X, SharedDataset) else X
        self.stats = _vortex.vortex_fit_from_hcnng(
            self._handle, src, hcnng_graph._handle,
            self.epsilon, self._r_max_cpp,
            self.max_depth,
            int(self.enable_coalescing),
            int(self.enable_buckets),
            int(self.enable_variance_split),
            int(self.enable_anchor_pstar)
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
        src = X._handle if isinstance(X, SharedDataset) else X
        self.build_time_ms = _vortex.flann_fit(self._handle, src, self.num_trees)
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


class FlannKMeansTree:
    """
    FLANN Hierarchical KMeans-Tree supporting hierarchical cluster searches.
    
    Parameters
    ----------
    branching : int, default=32
        Branching factor for hierarchical k-means tree.
    iterations : int, default=11
        Maximum iterations per k-means clustering stage.
    cb_index : float, default=0.2
        Cluster boundary index used during priority search.
    """

    def __init__(self, branching=32, iterations=11, cb_index=0.2):
        self.branching = int(branching)
        self.iterations = int(iterations)
        self.cb_index = float(cb_index)
        self._handle = _vortex.flann_kmeans_create()
        self.build_time_ms = 0.0

    def fit(self, X):
        """Build FLANN KMeans-Tree index on dataset X."""
        src = X._handle if isinstance(X, SharedDataset) else X
        self.build_time_ms = _vortex.flann_kmeans_fit(
            self._handle, src, self.branching, self.iterations, self.cb_index
        )
        return self

    def query(self, q, checks=32, eps=0.0):
        """Find nearest neighbor for single query point q."""
        return _vortex.flann_kmeans_query(self._handle, q, int(checks), float(eps))

    def predict(self, queries, checks=32, eps=0.0):
        """Batch query for a list of points."""
        return _vortex.flann_kmeans_predict(self._handle, queries, int(checks), float(eps))

    def get_stats(self):
        return {
            "build_time_ms": self.build_time_ms,
            "branching": self.branching,
            "iterations": self.iterations,
            "cb_index": self.cb_index
        }


class SharedDataset:
    """
    C++-owned shared dataset capsule (std::shared_ptr<const Dataset>) allowing
    HcnngGraph, Vortex, and FlannKDTree to share one copy of large datasets in RAM.
    """

    def __init__(self, X):
        self._handle = _vortex.dataset_create(X)


class HcnngGraph:
    """
    Faithful C++ wrapper for HCNNG (Hierarchical Clustering-based Nearest Neighbor Graphs)
    supporting interchangeable entry-point seeders:
    - HCNNG_RNG: random initial vertex
    - HCNNG_KDT: FlannKDTree initial vertex
    - HCNNG_VTX: Vortex shallow tree initial vertex
    """

    def __init__(self, min_cluster_size=1000, num_trees=20, max_mst_degree=3, seed=42):
        self.min_cluster_size = int(min_cluster_size)
        self.num_trees = int(num_trees)
        self.max_mst_degree = int(max_mst_degree)
        self.seed = int(seed)
        self._handle = _vortex.hcnng_create()
        self.stats = {}

    def fit(self, X):
        """Build HCNNG graph on dataset X (list, NumPy array, or SharedDataset)."""
        src = X._handle if isinstance(X, SharedDataset) else X
        self.stats = _vortex.hcnng_fit(
            self._handle,
            src,
            self.min_cluster_size,
            self.num_trees,
            self.max_mst_degree,
            self.seed,
        )
        return self

    def predict_rng(self, queries, k=100, T=300, seed=1337):
        """Run HCNNG search with random seed (HCNNG_RNG). Returns (preds, avg_dist_comps, seed_ms, total_ms)."""
        return _vortex.hcnng_predict_rng(self._handle, queries, int(k), int(T), int(seed))

    def predict_kdt(self, queries, kdt_index, checks=10, k=100, T=300):
        """Run HCNNG search with FlannKDTree seed (HCNNG_KDT). Returns (preds, avg_dist_comps, seed_ms, total_ms)."""
        return _vortex.hcnng_predict_kdt(self._handle, queries, kdt_index._handle, int(checks), int(k), int(T))

    def predict_vtx(self, queries, vortex_index, k=100, T=300):
        """Run HCNNG search with Vortex seed (HCNNG_VTX). Returns (preds, avg_dist_comps, seed_ms, total_ms)."""
        return _vortex.hcnng_predict_vtx(self._handle, queries, vortex_index._handle, int(k), int(T))

    def save(self, path):
        """Persist HCNNG adjacency graph in upstream binary .ivecs format."""
        _vortex.hcnng_save(self._handle, str(path))

    def load(self, X, path):
        """Load prebuilt HCNNG adjacency graph from binary .ivecs file."""
        src = X._handle if isinstance(X, SharedDataset) else X
        self.stats = _vortex.hcnng_load(self._handle, src, str(path))
        return self

    def get_stats(self):
        return self.stats



