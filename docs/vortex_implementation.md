# VORTEX: Implementation Architecture and Architectural Choices

This document registers the design choices, adaptations, and concrete implementations of the **VORTEX** (*Voronoi Tree Index*) engine in comparison to the theoretical specification formalized in [`docs/vortex.tex`](vortex.tex).

---

## 1. Executive Summary & Design Philosophy

The primary objective of the implementation is to preserve the theoretical invariants of VORTEX—specifically **strict $\mathcal{O}(h)$ non-backtracking search**, **closed-form Voronoi containment in $\mathcal{O}(d)$**, and **deterministic $(1+\epsilon)$-ANN accuracy**—while eliminating asymptotic bottlenecks, simplifying the user-facing hyperparameter space, and minimizing peak memory consumption.

To achieve this, the codebase adopts a streamlined architecture where:
1. **The Relative Neighborhood Graph (RNG) Oracle is canonical**: Active Voronoi competitors are accessed in $\mathcal{O}(1)$ time directly from the graph adjacency, removing top-down conservative candidate filtering lists.
2. **Oblique cuts are superseded by Candidate Buckets**: Multi-representative leaves resolve boundary staircasing directly in $\mathcal{O}(M \cdot d)$ without oblique normal vectors, reducing node memory footprint by 27.3%.
3. **Error parameterization is simplified to pure $\epsilon$**: Additive tolerances $\tau$ are encapsulated as internal numerical safeguards rather than exposed hyperparameters.
4. **Domain boundaries are automatic**: Domain envelopes are inferred directly from data dispersion, eliminating manual coordinate bounding box requirements.

---

## 2. Canonical VORTEX Foundation

### 2.1 Global Bounding Envelope $\Omega$ (Definition 1)

* **Theoretical Formulation (`vortex.tex`, Definition 1):**
  Space is bounded by the minimal axis-aligned hyper-rectangle $\Omega = \prod_{k=1}^d [A_k, B_k]$ containing $\mathcal{P}$. Queries outside $\Omega$ are projected orthogonally onto its boundary in $\mathcal{O}(d)$ time.
* **Implementation Status:** **Adapted for Automatic Domain Handling.**
* **Concrete Implementation:**
  - `HyperRectangle::compute_bounding_box(points)` computes data extrema $[A_k, B_k]$.
  - If all points lie within the unit cube $[0, 1]^d$, $\Omega$ automatically snaps to $[0, 1]^d$.
  - Otherwise, $[A_k, B_k]$ is expanded by a 5% margin ($\delta_k = 0.05 \cdot (B_k - A_k)$) to ensure queries along the peripheral Voronoi rays are cleanly enclosed.
  - **Query Clamping Removed:** The theoretical $\mathcal{O}(d)$ orthogonal projection of queries (`std::clamp`) was removed from `query()`. Because orthogonal split hyperplanes $x_k \le m$ naturally partition all of $\mathbb{R}^d$, unclamped descent routes exterior queries into their true facing exterior Voronoi leaf without artificial boundary flattening.
  - **Parameters `domain_min` and `domain_max`:** Removed from the user API.

---

### 2.2 Analytical Halfspace Containment Decidability (Theorem 1)

* **Theoretical Formulation (`vortex.tex`, Theorem 1):**
  Containment of a hyper-rectangle $R_u = \prod [a_k, b_k]$ within the halfspace $\mathcal{H}_{ij}$ closer to site $p_i$ than to $p_j$ is decidable in $\mathcal{O}(d)$ time:
  $$\sum_{k=1}^d \max\big(2(p_{j,k} - p_{i,k}) a_k, \; 2(p_{j,k} - p_{i,k}) b_k\big) \le \|p_j\|_2^2 - \|p_i\|_2^2$$
* **Implementation Status:** **Fully Implemented as Specified.**
* **Concrete Implementation:**
  - Implemented in `include/vortex/types.hpp` as `is_box_contained_in_halfspace(...)`.
  - Squared L2 norms $\|p_i\|_2^2$ are cached globally in `norms_sq_` during build time to avoid redundant norm recalculations.
  - Used in `build_node()` before `epsilon` and `max_depth` stopping for all boxes with $|\mathcal{P}_{\text{in}}| \le 1$ (including empty boxes $|\mathcal{P}_{\text{in}}| = 0$) to certify pure Voronoi leaves (`LeafType::EXACT`). Boxes with $|\mathcal{P}_{\text{in}}| \ge 2$ contain multiple distinct sites and cannot lie within a single Voronoi cell.

---

### 2.3 Mixed Error Bound and Stopping Criterion (Theorem 2)

* **Theoretical Formulation (`vortex.tex`, Theorem 2):**
  Subdivision terminates when:
  $$\operatorname{diam}(R_u) \le \max\left( \tau_{\min}, \; \left(\frac{2\epsilon}{2+\epsilon}\right)\|c_u - p_u^*\|_2 \right)$$
  guaranteeing that for any query $q \in R_u$:
  $$\|q - p_u^*\|_2 \le (1+\epsilon)\|q - p_{\text{opt}}\|_2 + \tau_{\min}$$
* **Implementation Status:** **Unified to Pure $(1+\epsilon)$-ANN.**
* **Concrete Implementation:**
  - The user specifies solely `epsilon` ($\epsilon$).
  - When $\tau_{\min} = 0$, the mathematical bound is strictly the multiplicative $(1+\epsilon)$-ANN bound $\|q - p_u^*\|_2 \le (1+\epsilon)\|q - p_{\text{opt}}\|_2$.
  - To prevent infinite recursion under pathological edge cases (such as exact duplicate/coincident points where $\|c_u - p_u^*\|_2 \to 0$ cannot be resolved by containment), an internal machine-precision floor $\tau_{\text{safe}} = 10^{-6} \cdot \operatorname{diam}(\Omega)$ is enforced internally:
    $$\operatorname{stop\_thresh} = \max\left(10^{-6} \cdot \operatorname{diam}(\Omega), \; \left(\frac{2\epsilon}{2+\epsilon}\right)\|c_u - p_u^*\|_2\right)$$
  - **Parameters `tau_factor` and `tau_min`:** Removed from user-facing signatures, aligning VORTEX with standard nearest-neighbor library conventions (FLANN, FAISS).

---

### 2.4 Top-Down Conservative Candidate Pruning (Algorithm 1, Line 137)

* **Theoretical Formulation (`vortex.tex`, Algorithm 1):**
  Each node filters its candidate set top-down via:
  $$\mathcal{P}_{\text{cand}} \gets \{p \in \mathcal{P}_{\text{cand}} \mid D_{\min}(R, p) \le D_{\max}(R, p^*)\}$$
* **Implementation Status:** **Omitted & Superseded by Extension 1.**
* **Rationale:**
  Passing and filtering candidate lists top-down requires allocating candidate vectors at every internal tree node and computing $D_{\min}$ and $D_{\max}$ across all remaining points ($\mathcal{O}(|\mathcal{P}_{\text{cand}}| \cdot d)$ per node). Extension 1 (the proximity graph oracle) provides the active competitor set $\mathcal{N}_{\mathcal{G}}(p^*)$ in $\mathcal{O}(1)$ time with $|\mathcal{N}_{\mathcal{G}}| \le M$. Hence, top-down candidate list propagation was completely excluded in favor of the graph oracle.

---

## 3. Structural Extensions (Section 5 of `vortex.tex`)

The table below summarizes the implementation status of all six theoretical extensions:

| Extension | Title in `docs/vortex.tex` | Status | Implementation Mechanism / Rationale |
| :--- | :--- | :---: | :--- |
| **Extension 1** | Competitor Oracle via RNG / NN-Descent | **Implemented** | NN-Descent + RNG angular occlusion pruning; symmetrized; freed after build. |
| **Extension 2** | Bottom-Up Leaf Coalescing | **Implemented** | Simultaneous post-order DFS collapse; immediate heap deallocation of children. |
| **Extension 3** | Truncated Voronoi Cells via $r_{\max}$ | **Implemented** | Creates `OUT_OF_BOUNDS` leaf with boundary hull $\mathcal{C}(u)$ if $D_{\min}^{\text{local}} > r_{\max}$. |
| **Extension 4** | Subspace Cylindrical Partitioning | **Implemented** | Sample coordinate variance split selection (`enable_variance_split`). |
| **Extension 5** | Hybrid Oblique Bisector Cuts | **Excluded** | Superseded by Extension 6 candidate buckets; saves 27.3% node memory. |
| **Extension 6** | RNG Multi-Representative Buckets | **Implemented** | Multi-representative leaves with local SIMD Euclidean distance scan. |

---

### 3.1 Extension 1: Competitor Oracle via RNG / NN-Descent Graphs

* **Implementation (`include/vortex/proximity_graph.hpp`):**
  1. Initializes candidate pools of size $k_{\text{pool}}$ per point.
  2. Executes `nndescent_iters` iterations of NN-Descent local join operations.
  3. Applies Relative Neighborhood Graph (RNG) angular occlusion pruning: candidate $v$ is rejected if there exists an already accepted neighbor $u$ such that $\|u - v\|_2 < \|p - v\|_2$.
  4. Preserves `min_degree` closest neighbors unconditionally before occlusion pruning to guarantee connectivity.
  5. Enforces out-degree cap `max_degree` ($M \in [16, 32]$).
  6. Symmetrizes edges: $u \in \mathcal{N}_{\mathcal{G}}(v) \iff v \in \mathcal{N}_{\mathcal{G}}(u)$.
* **Graph Search with Beam Lookahead:**
  During tree build, when a partition contains no internal points ($|\mathcal{P}_{\text{in}}| = 0$), finding the closest dataset site $p^*$ to centroid $c_R$ via a naive 1-greedy walk can stall in local minima due to RNG angular pruning. The implementation employs a bounded priority-queue beam search (`ef = 16`, visited set) in `find_closest_graph_site()`, guaranteeing that $p^*$ reaches the true closest Voronoi site across empty boundary regions.
* **RAM Cleanup (Section 6.3):**
  Once `root_ = build_node(...)` completes, `graph_.clear()` and `norms_sq_.clear()` are called immediately. The proximity graph exists in RAM strictly during offline index construction; query time operates solely on the compiled decision tree.

---

### 3.2 Extension 2: Bottom-Up Leaf Coalescing (Leaf Collapse)

* **Architecture:** **Simultaneous Post-Order On-the-Fly Pruning.**
* **How It Works:**
  Leaf coalescing is executed **during the recursive construction pass** as a post-order step:
  ```cpp
  node->left = build_node(left_box, pin_left, p_star, depth + 1);
  node->right = build_node(right_box, pin_right, p_star, depth + 1);

  if (params_.enable_coalescing && node->left->is_leaf() && node->right->is_leaf()) {
      if (node->left->representative_idx == node->right->representative_idx) {
          node->representative_idx = node->left->representative_idx;
          node->leaf_type = (both exact) ? LeafType::EXACT : LeafType::APPROXIMATE;
          
          // Merge candidate buckets
          ...
          // Immediately free children from memory
          node->left.reset();
          node->right.reset();
          return node;
      }
  }
  ```
* **Memory Efficiency Analysis:**
  - **Not a second pass:** A two-pass design (building the uncoalesced tree and pruning afterward) would require storing millions of redundant nodes simultaneously, causing high peak memory.
  - **Minimal peak memory:** In Depth-First Search (DFS), only the active recursion stack ($O(h)$ frames) and completed collapsed subtrees reside in RAM. Sibling leaves that share the same representative are deallocated before the parent frame returns.
  - Cascades upward: If 4, 8, or 16 sibling leaves share $p^*$, each level collapses bottom-up into a single leaf.
* **Controlled via:** `enable_coalescing` (`bool`, default: `true`).

---

### 3.3 Extension 3: Bounded Voronoi Truncation via $r_{\max}$

* **Implementation (`include/vortex/vortex.hpp`):**
  - Supports three modes via `r_max`: `0.0` / `None` (disabled, default), `"auto"` (`-1.0f` in C++, resolving `effective_r_max = nn_mean + 4 * nn_std` from 1-NN distances already sorted in `ProximityGraph`), or an explicit positive `float`.
  - If `effective_r_max > 0.0f`, each node computes $D_{\min}^{\text{local}} = \min_{p \in \{p^*\} \cup \mathcal{N}_{\mathcal{G}}(p^*)} D_{\min}(R_u, p)$.
  - If $D_{\min}^{\text{local}} > \text{effective\_r\_max}$, subdivision terminates immediately as `LeafType::OUT_OF_BOUNDS`.
  - The leaf stores the boundary hull candidates $\mathcal{C}(u) = \{p^*\} \cup \mathcal{N}_{\mathcal{G}}(p^*)$.
  - Any query falling into these regions is answered via best-effort local scan over $\mathcal{C}(u)$ without throwing runtime exceptions.
* **Controlled via:** `r_max` (`float | "auto" | None`, default: `0.0` = disabled).

---

### 3.4 Extension 4: Cylindrical Partitioning / Subspace Variance Split Selection

* **Theoretical Formulation (`vortex.tex`, Section 5.4):**
  Identifies $d_{\text{int}}$ principal directions using coordinate variance or local PCA projections, avoiding orthogonal splits along invariant dimensions.
* **Implementation Status:** **Implemented via Maximum Coordinate Sample Variance.**
* **Concrete Implementation:**
  - For nodes with $|\mathcal{P}_{\text{in}}| \ge 2$:
    Computes the sample mean and variance along each dimension $j \in \{0, \dots, d-1\}$:
    $$\mu_j = \frac{1}{|\mathcal{P}_{\text{in}}|} \sum_{i \in \mathcal{P}_{\text{in}}} p_{i,j}, \quad \operatorname{Var}(j) = \frac{1}{|\mathcal{P}_{\text{in}}|} \sum_{i \in \mathcal{P}_{\text{in}}} (p_{i,j} - \mu_j)^2$$
    The split dimension is chosen as $j^* = \arg\max_j \operatorname{Var}(j)$ (maximizing information gain / dispersion).
  - **Aspect-Ratio Safeguard:** If the maximum geometric box extent exceeds $4\times$ the extent along $j^*$, the widest box dimension is split instead, keeping partitions geometrically bounded.
  - When $|\mathcal{P}_{\text{in}}| \le 1$: Splits along the separation axis between $p^*$ and its closest competitor in $\mathcal{N}_{\mathcal{G}}(p^*)$, or the widest box dimension.
* **Controlled via:** `enable_variance_split` (`bool`, default: `true`).

---

### 3.5 Extension 5: Hybrid Oblique Bisector Cuts (Why It Was Excluded)

* **Theoretical Formulation (`vortex.tex`, Section 5.5):**
  When $|\mathcal{P}_{\text{in}}| \le 1$, partitions at the interface of two dominant competitors allocate an oblique hyperplane node $\langle w, q \rangle \le \theta$, where $w = \frac{p_2 - p_1}{\|p_2 - p_1\|_2}$ and $\theta = \frac{\|p_2\|_2^2 - \|p_1\|_2^2}{2\|p_2 - p_1\|_2}$.
* **Implementation Status:** **Explicitly Excluded / Superseded by Extension 6.**
* **Technical Rationale for Exclusion:**
  1. **Functional Redundancy with Candidate Buckets (Extension 6):**
     Extension 6 stores both competing sites $\{p_1, p_2\}$ in the candidate bucket of an approximate leaf and computes their exact Euclidean distance at query time. This resolves the boundary interface **with exact metric accuracy (100% fidelity)**, rendering the oblique cut node functionally redundant.
  2. **Substantial Memory Savings (27.3% Node Footprint Reduction):**
     Supporting oblique cuts required each `VortexNode` to carry:
     - `bool is_oblique` (plus struct padding)
     - `Point oblique_normal` (`std::vector<float>`, 24 bytes)
     - `float oblique_offset` (4 bytes)
     Removing these fields reduced `sizeof(VortexNode)` from **88 bytes down to 64 bytes**. Across millions of tree nodes, this achieves an immediate **27.3% reduction in total tree memory usage**.
  3. **Faster Query Traversal:**
     Every internal step in `query()` evaluates a single scalar comparison (`q[axis] <= split_val`). The inner-product dot product $\langle w, q \rangle$ is completely eliminated from the traversal loop.

---

### 3.6 Extension 6: RNG-Enriched Candidate Buckets

* **Theoretical Formulation (`vortex.tex`, Section 5.6):**
  Approximate leaves store competing candidates:
  $$\mathcal{C}(u) = \{p^*\} \cup \big\{ v \in \mathcal{N}_{\mathcal{G}}(p^*) \mid D_{\min}(R_u, v) \le D_{\max}(R_u, p^*) \big\}$$
* **Implementation Status:** **Fully Implemented.**
* **Concrete Implementation:**
  - Implemented in `build_candidate_bucket()` using the RNG neighbor list.
  - `enable_buckets` strictly determines leaf representation (whether an `APPROXIMATE` leaf stores a candidate bucket $\mathcal{C}(u)$ or falls back to a single `representative_idx` with an empty bucket); it does **not** alter tree termination criteria (which remain governed solely by `EXACT` containment, `r_max`, `epsilon`, and `max_depth`).
  - At query time, if `curr->leaf_type != LeafType::EXACT` and `candidate_bucket` is non-empty, evaluates exact distances against candidates in $\mathcal{C}(u)$ and returns $\arg\min_{p \in \mathcal{C}(u)} \|q - p\|_2$.
* **Controlled via:** `enable_buckets` (`bool`, default: `true`).

---

## 4. Query Engine (Algorithm 2)

* **Traversal Invariant:** Strict $\mathcal{O}(h)$ non-backtracking top-down traversal:
  ```cpp
  const VortexNode* curr = root_.get();
  while (!curr->is_leaf()) {
      if (q[curr->split_axis] <= curr->split_val) {
          curr = curr->left.get();
      } else {
          curr = curr->right.get();
      }
  }
  ```
* **Leaf Resolution:**
  - If `curr->leaf_type == LeafType::EXACT` or `candidate_bucket.empty()`: Returns `curr->representative_idx` immediately in **$\mathcal{O}(1)$ time with zero distance evaluations**.
  - If `curr->leaf_type == LeafType::APPROXIMATE` or `OUT_OF_BOUNDS`: Scans candidates in `candidate_bucket` ($\le M+1$) in contiguous cache memory and returns the minimum distance site.

---

## 5. Hyperparameter Reference & Mapping

### 5.1 Active Hyperparameters

The following parameters are exposed in `VortexParams` (C++) and `Vortex` (Python):

| Parameter | Type | Default | Description |
| :--- | :---: | :---: | :--- |
| `epsilon` | `float` | `0.1` | Multiplicative error tolerance factor for $(1+\epsilon)$-ANN (Theorem 2). |
| `max_depth` | `int` | `64` | Maximum tree depth limit safeguard. |
| `r_max` | `float \| "auto" \| None` | `0.0` | Extension 3 relevance radius (`0.0`/`None` = disabled; `"auto"` = `nn_mean + 3*nn_std`; `> 0.0` = void truncation). |
| `k_pool` | `int` | `64` | Candidate pool size for NN-Descent graph construction. |
| `max_degree` | `int` | `24` | Maximum out-degree $M$ after RNG angular occlusion pruning. |
| `min_degree` | `int` | `0` | Minimum direct nearest neighbors preserved before pruning. |
| `iters` | `int` | `6` | Refinement iterations for NN-Descent. |
| `enable_coalescing` | `bool` | `True` | Bottom-up post-order leaf coalescing (Extension 2). |
| `enable_buckets` | `bool` | `True` | Multi-representative candidate buckets at approximate leaves (Extension 6). |
| `enable_variance_split` | `bool` | `True` | Subspace coordinate variance split selection (Extension 4). |

---

### 5.2 Removed Parameters and Rationale

| Removed Parameter | Previous Role | Rationale for Removal |
| :--- | :--- | :--- |
| `use_graph` | Toggled graph oracle vs Canonical Algorithm 1 | VORTEX now canonicalizes the RNG graph oracle; Canonical Algorithm 1 required redundant $\mathcal{O}(n \cdot d)$ top-down list filtering. |
| `enable_oblique` | Enabled hybrid oblique bisector cuts | Superseded by candidate buckets (Extension 6); eliminates normal vector storage and reduces node size by 27.3%. |
| `tau_factor` / `tau_min` | Configured additive error floor | Encapsulated as internal numerical safeguard ($\tau_{\text{safe}} = 10^{-6} \cdot \operatorname{diam}(\Omega)$); user tunes solely `epsilon`. |
| `domain_min` / `domain_max` | Manual compact domain specification | Domain $\Omega$ is inferred automatically from data bounding box and unit-cube detection. |

---

## 6. Structural Statistics Reference (`VortexStats`)

The following structural metrics are collected during index compilation and exposed via `tree.get_stats()`:

- `total_nodes`: Total number of nodes allocated in the tree.
- `leaf_nodes`: Number of terminal leaf nodes.
- `exact_leaves`: Leaves certified as pure Voronoi cells via Theorem 1 ($\mathcal{O}(1)$ query time).
- `approx_leaves`: Leaves terminating via $(1+\epsilon)$ diameter thresholding or `max_depth`.
- `out_of_bounds_leaves`: Distant empty space leaves terminated via $r_{\max}$ truncation.
- `effective_r_max`: Resolved relevance radius used during build (`0.0` if disabled; `nn_mean + 3*nn_std` if `"auto"`).
- `coalesced_leaves`: Number of sibling leaf pairs successfully collapsed bottom-up.
- `total_bucket_entries`: Total integer candidate IDs stored across all leaf `candidate_bucket` vectors.
- `max_depth`: Maximum depth observed in the compiled tree.
- `avg_leaf_depth`: Mean depth across all leaf nodes.
- `graph_build_time_ms`: Time spent constructing the offline RNG proximity graph.
- `tree_build_time_ms`: Time spent recursively partitioning the VORTEX tree.
- `total_build_time_ms`: Total end-to-end index compilation time.

