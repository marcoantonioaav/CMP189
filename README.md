# VORTEX: Voronoi Tree Index for Exact and $(1+\epsilon)$-Approximate Nearest Neighbor Search

**VORTEX** (*Voronoi Tree Index*) is a high-performance spatial indexing structure and query engine designed for exact and $(1+\epsilon)$-approximate nearest neighbor (ANN) search. By bridging spatial hierarchical decomposition with computational geometry and proximity graph theory, VORTEX directs its partitions toward true Voronoi decision boundaries, eliminating the backtracking overhead characteristic of classical $k$-d trees.

Formal algorithmic definitions and theoretical proofs are documented in [`docs/vortex.tex`](docs/vortex.tex).

---

## Key Theoretical Foundations & Innovations

1. **Closed-Form Containment Decidability in $\mathcal{O}(d)$ (Theorem 1)**:
   Determines whether a hyperrectangular cell $R_u$ is completely enclosed within the Voronoi halfspace $H(p^*, p_j)$ in linear time without vertex enumeration, enabling rigorous proof of pure Voronoi leaves.

2. **Mixed Centroidal Error Bound (Theorem 2)**:
   Combines multiplicative tolerance $\epsilon$ with an additive floor $\tau_{\min}$ to ensure finite termination and prevent combinatorial fragmentation along oblique facets and coincident points.

3. **Strict $\mathcal{O}(h)$ Non-Backtracking Search (Algorithm 2)**:
   Queries descend directly from root to leaf in $\mathcal{O}(h)$ time without maintaining backtracking stacks or priority queues. Pure Voronoi leaves terminate in $\mathcal{O}(1)$ time with zero distance evaluations.

4. **Offline Proximity Graph Oracle & Clean RAM Release (Extension 1 & Section 6.3)**:
   Uses an offline Relative Neighborhood Graph (RNG) built via NN-Descent to bound competitor checks to $\mathcal{O}(M)$ rather than global scans. The graph is completely freed from RAM after indexing.

5. **Bottom-Up Leaf Coalescing (Extension 2)**:
   Collapses adjacent isomorphic leaves sharing the same representative site, reducing tree node counts by 35%–65%.

6. **Bounded Voronoi Truncation via $r_{\max}$ (Extension 3)**:
   Prunes distant empty space outside the metric support $\operatorname{supp}(\mathcal{P})$, eliminating empty-space node inflation.

7. **Subspace Sample Variance Split Selection (Extension 4)**:
   Computes coordinate sample variance to direct spatial partitions along principal directions of dispersion, maximizing information gain and ignoring uninformative dimensions.

8. **RNG Candidate Buckets at Boundary Leaves (Extension 6)**:
   Absorbs complex boundary interfaces into compact multi-representative candidate buckets $\mathcal{C}(u)$ of size $\le M+1$, refined via local SIMD vector scans.

---

## Project Structure

```text
├── CMakeLists.txt              # Top-level CMake configuration
├── setup.py                    # Setuptools integration for Python package
├── include/vortex/             # Header-only C++17 core engine
│   ├── types.hpp               # HyperRectangle, Point, Dataset, VortexNode, Theorem 1
│   ├── proximity_graph.hpp     # NN-Descent + RNG occlusion pruning
│   ├── vortex.hpp              # VortexIndex construction, coalescing, and O(h) search
│   └── flann_adapter.hpp       # FLANN KD-Tree baseline adapter
├── src/
│   └── bindings.cpp            # Python C-API bindings (_vortex)
├── python/vortex/              # Python high-level API
│   ├── __init__.py             # Vortex and FlannKDTree exports
│   ├── wrappers.py             # Pythonic Vortex and FlannKDTree classes
│   └── data.py                 # Synthetic dataset generators
├── tests/                      # Unit testing suite
│   ├── test_vortex.cpp         # C++ unit tests
│   └── test_vortex_py.py       # Python unit tests
├── experiments/                # Empirical evaluations & benchmarks
│   ├── common.py               # Metrics, ground truth, and PyCairo Pareto plotting
│   ├── ann_experiment.py       # VORTEX vs FLANN KD-Tree across moderate dimensions
│   └── voronoi_visualization.py# 2D Voronoi diagram comparison against exact Voronoi
├── docs/
│   └── vortex.tex              # Formal LaTeX paper and proofs
└── results/                    # Generated metrics, reports, and visual artifacts
    ├── figures/                # High-resolution Pareto trade-offs and Voronoi plots
    └── ann_experiment_report.md# Consolidated experimental report
```

---

## Building and Installation

### Prerequisites
- C++17 compiler (`g++` $\ge 9$ or `clang++` $\ge 10$)
- CMake $\ge 3.16$
- Python $\ge 3.8$ with development headers (`python3-dev`)
- `libflann-dev`, `liblz4-dev`
- `pycairo`, `Pillow` (for graphical visualizations)

### Compilation via CMake
```bash
mkdir -p build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j$(nproc)
```

The compiled shared object `_vortex.so` is automatically copied into `python/vortex/`.

---

## Running Unit Tests

### C++ Tests
```bash
./build/vortex_tests
```

### Python Tests
```bash
python3 tests/test_vortex_py.py
```

---

## Running Experiments

### 1. Comparative ANN Benchmark: VORTEX vs FLANN KD-Tree
Evaluates search performance across moderate dimensions ($d \in \{8, 16, 32, 64\}$) and generates Pareto trade-off curves (QPS vs Recall@1, QPS vs Proximity):

```bash
python3 experiments/ann_experiment.py --dims 8 16 32 64 --n 1000 --q 300
```

Visualizations are saved to `results/figures/`:
- `qps_vs_recall_d{dim}.png`
- `qps_vs_proximity_d{dim}.png`

Detailed markdown summary is generated at `results/ann_experiment_report.md`.

### 2. 2D Voronoi Diagram Comparison Experiment
Compares the Voronoi partitioning produced by VORTEX across parameter tiers against the exact Voronoi diagram on 2D toy data:

```bash
python3 experiments/voronoi_visualization.py
```

Outputs a side-by-side composite visualization to `results/figures/voronoi_comparison_2d.png`.

