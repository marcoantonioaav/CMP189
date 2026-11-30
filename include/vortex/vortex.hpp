#pragma once

#include "types.hpp"
#include "proximity_graph.hpp"
#include <memory>
#include <numeric>
#include <chrono>
#include <algorithm>
#include <iostream>
#include <queue>

namespace vortex {

struct VortexParams {
    float epsilon = 0.1f;             // Multiplicative tolerance factor for (1+eps)-ANN (Theorem 2)
    float r_max = 0.0f;               // Extension 3: 0.0 = disabled, < 0.0 = auto (nn_mean + 3*nn_std), > 0.0 = explicit radius
    size_t max_depth = 64;            // Maximum recursion depth limit
    size_t k_pool = 64;               // NN-Descent candidate pool size
    size_t max_degree = 24;           // Max out-degree M after RNG angular occlusion pruning
    size_t min_degree = 0;            // Min direct nearest neighbors preserved before pruning
    size_t nndescent_iters = 6;       // NN-Descent iterations
    bool enable_coalescing = true;    // Extension 2: bottom-up on-the-fly leaf coalescing
    bool enable_buckets = true;       // Extension 6: RNG-enriched candidate buckets
    bool enable_variance_split = true;// Extension 4: sample coordinate variance split selection
    bool enable_anchor_pstar = true;  // Preserve last non-empty ancestor p* in empty boxes
};

struct VortexStats {
    size_t total_nodes = 0;
    size_t leaf_nodes = 0;
    size_t exact_leaves = 0;
    size_t approx_leaves = 0;
    size_t out_of_bounds_leaves = 0;
    size_t coalesced_leaves = 0;
    size_t total_bucket_entries = 0;
    size_t max_depth = 0;
    double avg_leaf_depth = 0.0;
    float effective_r_max = 0.0f;
    double graph_build_time_ms = 0.0;
    double tree_build_time_ms = 0.0;
    double total_build_time_ms = 0.0;
};

class VortexIndex {
public:
    VortexIndex() = default;

    void build(const Dataset& points, const VortexParams& params = VortexParams()) {
        auto total_start = std::chrono::high_resolution_clock::now();
        prepare_setup(points, params);

        // 3. Precompute Proximity Graph Oracle via NN-Descent + RNG Pruning (Section 5.1)
        graph_.build(points, params_.k_pool, params_.max_degree, params_.min_degree, params_.nndescent_iters);
        stats_.graph_build_time_ms = graph_.build_time_ms;

        build_tree_from_loaded_graph(total_start);
    }

    void build_from_graph(const Dataset& points,
                          const std::vector<std::vector<int>>& external_adj,
                          const VortexParams& params = VortexParams()) {
        auto total_start = std::chrono::high_resolution_clock::now();
        prepare_setup(points, params);

        // 3. Reuse external proximity graph (e.g. HCNNG) instead of running NN-Descent
        graph_.load_external(points, external_adj, params_.r_max < 0.0f);
        stats_.graph_build_time_ms = graph_.build_time_ms;

        build_tree_from_loaded_graph(total_start);
    }

    // Algorithm 2: Strict O(h) non-backtracking descending search with candidate bucket refinement
    int query(const Point& q) const {
        assert(root_ != nullptr);
        assert(q.size() == dim_);

        const VortexNode* curr = root_.get();
        while (!curr->is_leaf()) {
            size_t axis = curr->split_axis;
            if (q[axis] <= curr->split_val) {
                curr = curr->left.get();
            } else {
                curr = curr->right.get();
            }
        }

        // EXACT leaf: immediate O(1) return with zero distance computations
        if (curr->leaf_type == LeafType::EXACT || curr->candidate_bucket.empty()) {
            return curr->representative_idx;
        }

        // APPROXIMATE or OUT_OF_BOUNDS leaf: local SIMD scan over candidate bucket (|C| <= M + 1)
        int best_idx = curr->representative_idx;
        float best_d2 = dist_sq(q, (*points_)[best_idx]);

        for (int cand_idx : curr->candidate_bucket) {
            if (cand_idx == curr->representative_idx) continue;
            float d2 = dist_sq(q, (*points_)[cand_idx]);
            if (d2 < best_d2) {
                best_d2 = d2;
                best_idx = cand_idx;
            }
        }
        return best_idx;
    }

    const VortexStats& get_stats() const {
        return stats_;
    }

    const HyperRectangle& get_global_box() const {
        return global_box_;
    }

private:
    const Dataset* points_ = nullptr;
    std::vector<float> norms_sq_;
    VortexParams params_;
    VortexStats stats_;
    HyperRectangle global_box_;
    ProximityGraph graph_;
    std::unique_ptr<VortexNode> root_;
    size_t dim_ = 0;
    float tau_safe_ = 1e-6f;
    float effective_r_max_ = 0.0f;

    void prepare_setup(const Dataset& points, const VortexParams& params) {
        points_ = &points;
        params_ = params;
        assert(!points.empty());
        dim_ = points[0].size();

        // 1. Precompute squared L2 norms
        norms_sq_.resize(points.size());
        for (size_t i = 0; i < points.size(); ++i) {
            norms_sq_[i] = norm_sq(points[i]);
        }

        // 2. Global bounding envelope Omega (Definition 1)
        HyperRectangle data_bbox = HyperRectangle::compute_bounding_box(points);
        bool in_unit_cube = true;
        for (size_t j = 0; j < dim_; ++j) {
            if (data_bbox.min_bound[j] < 0.0f || data_bbox.max_bound[j] > 1.0f) {
                in_unit_cube = false;
                break;
            }
        }
        if (in_unit_cube) {
            global_box_ = HyperRectangle(Point(dim_, 0.0f), Point(dim_, 1.0f));
        } else {
            // Expand bounding box by 5% margin to enclose boundary queries
            Point min_b(dim_), max_b(dim_);
            for (size_t j = 0; j < dim_; ++j) {
                float span = data_bbox.max_bound[j] - data_bbox.min_bound[j];
                min_b[j] = data_bbox.min_bound[j] - 0.05f * span;
                max_b[j] = data_bbox.max_bound[j] + 0.05f * span;
            }
            global_box_ = HyperRectangle(std::move(min_b), std::move(max_b));
        }

        float delta_0 = global_box_.diameter();
        tau_safe_ = 1e-6f * delta_0;
    }

    void build_tree_from_loaded_graph(std::chrono::high_resolution_clock::time_point total_start) {
        // Resolve effective r_max (0.0 = disabled, < 0.0 = auto: nn_mean + 4 * nn_std)
        if (params_.r_max < 0.0f) {
            effective_r_max_ = graph_.nn_mean + 4.0f * graph_.nn_std;
        } else {
            effective_r_max_ = params_.r_max;
        }
        stats_.effective_r_max = effective_r_max_;

        // 4. Recursive VORTEX Tree Partitioning
        auto tree_start = std::chrono::high_resolution_clock::now();
        std::vector<int> initial_pin(points_->size());
        std::iota(initial_pin.begin(), initial_pin.end(), 0);

        root_ = build_node(global_box_, initial_pin, 0, 0, 0);

        auto tree_end = std::chrono::high_resolution_clock::now();
        stats_.tree_build_time_ms = std::chrono::duration<double, std::milli>(tree_end - tree_start).count();
        stats_.total_build_time_ms = std::chrono::duration<double, std::milli>(tree_end - total_start).count();

        collect_stats();

        // 5. Free proximity graph and norm cache from RAM (Section 6.3)
        graph_.clear();
        norms_sq_.clear();
        norms_sq_.shrink_to_fit();
    }

    int find_closest_graph_site(const Point& target, int start_idx, size_t ef = 16) const {
        size_t n = points_->size();
        int best_idx = start_idx;
        float best_dist_sq = dist_sq(target, (*points_)[best_idx]);

        using Elem = std::pair<float, int>;
        std::priority_queue<Elem, std::vector<Elem>, std::greater<Elem>> candidate_pool;
        candidate_pool.push({best_dist_sq, start_idx});

        std::vector<bool> visited(n, false);
        visited[start_idx] = true;

        size_t evaluated = 0;
        while (!candidate_pool.empty() && evaluated < ef * 4) {
            auto [d_u, u] = candidate_pool.top();
            candidate_pool.pop();
            ++evaluated;

            if (d_u < best_dist_sq) {
                best_dist_sq = d_u;
                best_idx = u;
            }

            for (int nb : graph_.adj[u]) {
                if (!visited[nb]) {
                    visited[nb] = true;
                    float d_nb = dist_sq(target, (*points_)[nb]);
                    if (d_nb < best_dist_sq) {
                        best_dist_sq = d_nb;
                        best_idx = nb;
                    }
                    candidate_pool.push({d_nb, nb});
                }
            }
        }
        return best_idx;
    }

    std::vector<int> build_candidate_bucket(const HyperRectangle& box,
                                            int p_star,
                                            int anchor_pstar,
                                            bool has_distinct_anchor,
                                            const std::vector<int>& active_cands) const {
        if (!params_.enable_buckets) {
            if (has_distinct_anchor) {
                return {p_star, anchor_pstar};
            }
            return {};
        }
        std::vector<int> bucket = {p_star};
        float d_max_bound = box.dist_max((*points_)[p_star]);
        if (has_distinct_anchor) {
            bucket.push_back(anchor_pstar);
            d_max_bound = std::min(d_max_bound, box.dist_max((*points_)[anchor_pstar]));
        }

        const size_t max_bucket_size = std::max<size_t>(params_.max_degree + 1, bucket.size());
        for (int nb : active_cands) {
            if (nb == p_star || (has_distinct_anchor && nb == anchor_pstar)) continue;
            float d_min_nb = box.dist_min((*points_)[nb]);
            if (d_min_nb <= d_max_bound) {
                bucket.push_back(nb);
                if (bucket.size() > max_bucket_size) break;
            }
        }
        return bucket;
    }

    std::unique_ptr<VortexNode> build_node(const HyperRectangle& box,
                                           const std::vector<int>& pin,
                                           int inherited_pstar,
                                           int anchor_pstar,
                                           size_t depth) {
        auto node = std::make_unique<VortexNode>();
        Point c_R = box.centroid();

        // 1. Identify representative candidate p* and data-anchored ancestor p*
        int p_star = inherited_pstar;
        int next_anchor = anchor_pstar;
        if (!pin.empty()) {
            float min_dist_c = std::numeric_limits<float>::infinity();
            for (int idx : pin) {
                float d2 = dist_sq(c_R, (*points_)[idx]);
                if (d2 < min_dist_c) {
                    min_dist_c = d2;
                    p_star = idx;
                }
            }
            next_anchor = p_star;
        } else {
            // For empty box (|Pin| == 0), refine p* using graph oracle (Section 5.1):
            // greedy local walk on graph to find closest candidate to centroid c_R
            p_star = find_closest_graph_site(c_R, p_star);
        }
        node->representative_idx = p_star;
        const bool has_distinct_anchor =
            params_.enable_anchor_pstar && pin.empty() && (next_anchor >= 0) && (next_anchor != p_star);

        // 2. Active competitor list from proximity graph oracle N_G(p*) (Section 5.1)
        const std::vector<int>& pcand = graph_.adj[p_star];

        // 3. Extension 3: r_max Bounded Voronoi Truncation
        if (effective_r_max_ > 0.0f) {
            float d_min_local = box.dist_min((*points_)[p_star]);
            for (int nb : pcand) {
                d_min_local = std::min(d_min_local, box.dist_min((*points_)[nb]));
            }
            if (d_min_local > effective_r_max_) {
                node->leaf_type = LeafType::OUT_OF_BOUNDS;
                if (params_.enable_buckets) {
                    node->candidate_bucket = {p_star};
                    if (has_distinct_anchor) {
                        node->candidate_bucket.push_back(next_anchor);
                    }
                    for (int nb : pcand) {
                        if (nb != p_star && (!has_distinct_anchor || nb != next_anchor)) {
                            node->candidate_bucket.push_back(nb);
                        }
                    }
                } else if (has_distinct_anchor) {
                    node->candidate_bucket = {p_star, next_anchor};
                }
                stats_.out_of_bounds_leaves++;
                return node;
            }
        }

        // 4. Exact Voronoi Leaf Check (Proposition 2 & Theorem 1)
        // Checked before epsilon/max_depth for all cells with |Pin| <= 1 (including empty cells).
        // Cells with |Pin| >= 2 contain multiple distinct sites and cannot be pure Voronoi leaves.
        if (pin.size() <= 1) {
            float d_max_sq_star = box.dist_sq_max((*points_)[p_star]);
            bool any_competitor_survives = false;
            for (int pj_idx : pcand) {
                if (pj_idx == p_star) continue;
                if (box.dist_sq_min((*points_)[pj_idx]) <= d_max_sq_star) {
                    any_competitor_survives = true;
                    break;
                }
            }
            if (!any_competitor_survives && has_distinct_anchor) {
                if (box.dist_sq_min((*points_)[next_anchor]) <= d_max_sq_star) {
                    any_competitor_survives = true;
                }
            }
            if (!any_competitor_survives) {
                node->leaf_type = LeafType::EXACT;
                stats_.exact_leaves++;
                return node;
            }

            // Analytical halfspace containment check (Theorem 1)
            bool contained = true;
            const Point& pt_star = (*points_)[p_star];
            float norm_sq_star = norms_sq_[p_star];

            for (int pj_idx : pcand) {
                if (pj_idx == p_star) continue;

                if (!is_box_contained_in_halfspace(box, pt_star, (*points_)[pj_idx],
                                                   norm_sq_star, norms_sq_[pj_idx])) {
                    contained = false;
                    break;
                }
            }
            if (contained && has_distinct_anchor) {
                if (!is_box_contained_in_halfspace(box, pt_star, (*points_)[next_anchor],
                                                   norm_sq_star, norms_sq_[next_anchor])) {
                    contained = false;
                }
            }

            if (contained) {
                node->leaf_type = LeafType::EXACT;
                stats_.exact_leaves++;
                return node;
            }
        }

        // 5. Multiplicative (1+eps)-ANN Stopping Check (Theorem 2)
        // enable_buckets only selects leaf representation (candidate bucket vs single representative).
        float diam_box = box.diameter();
        float dist_c_pstar = dist_l2(c_R, (*points_)[p_star]);
        float approx_threshold = (2.0f * params_.epsilon / (2.0f + params_.epsilon)) * dist_c_pstar;
        float stop_thresh = std::max(tau_safe_, approx_threshold);

        if (diam_box <= stop_thresh || depth >= params_.max_depth) {
            node->leaf_type = LeafType::APPROXIMATE;
            node->candidate_bucket = build_candidate_bucket(box, p_star, next_anchor, has_distinct_anchor, pcand);
            stats_.approx_leaves++;
            return node;
        }

        // 6. Adaptive Split Selection (Section 4.1 & Extension 4 Sample Variance Split)
        size_t max_box_axis = 0;
        float max_box_len = box.max_bound[0] - box.min_bound[0];
        for (size_t j = 1; j < dim_; ++j) {
            float len = box.max_bound[j] - box.min_bound[j];
            if (len > max_box_len) {
                max_box_len = len;
                max_box_axis = j;
            }
        }

        size_t split_axis = max_box_axis;

        if (params_.enable_variance_split && pin.size() >= 2) {
            // Extension 4: compute sample coordinate variance across Pin to maximize information gain
            float max_var = -1.0f;
            size_t best_var_axis = max_box_axis;
            float n_pin = static_cast<float>(pin.size());

            for (size_t j = 0; j < dim_; ++j) {
                float sum = 0.0f;
                for (int idx : pin) {
                    sum += (*points_)[idx][j];
                }
                float mean = sum / n_pin;
                float var_sum = 0.0f;
                for (int idx : pin) {
                    float diff = (*points_)[idx][j] - mean;
                    var_sum += diff * diff;
                }
                float var = var_sum / n_pin;
                if (var > max_var) {
                    max_var = var;
                    best_var_axis = j;
                }
            }

            // Aspect ratio safeguard: do not allow any axis to be > 4x wider than the split axis
            float best_axis_len = box.max_bound[best_var_axis] - box.min_bound[best_var_axis];
            if (max_box_len <= 4.0f * best_axis_len) {
                split_axis = best_var_axis;
            } else {
                split_axis = max_box_axis;
            }
        } else if (pin.size() >= 2) {
            // Check coordinate difference between two closest points in Pin
            int p1 = pin[0];
            int p2 = pin[1];
            float d1 = dist_sq(c_R, (*points_)[p1]);
            float d2 = dist_sq(c_R, (*points_)[p2]);
            if (d2 < d1) {
                std::swap(p1, p2);
                std::swap(d1, d2);
            }
            for (size_t i = 2; i < pin.size(); ++i) {
                float d = dist_sq(c_R, (*points_)[pin[i]]);
                if (d < d1) {
                    p2 = p1; d2 = d1;
                    p1 = pin[i]; d1 = d;
                } else if (d < d2) {
                    p2 = pin[i]; d2 = d;
                }
            }

            size_t k_cand = 0;
            float max_diff = -1.0f;
            for (size_t j = 0; j < dim_; ++j) {
                float diff = std::abs((*points_)[p1][j] - (*points_)[p2][j]);
                if (diff > max_diff) {
                    max_diff = diff;
                    k_cand = j;
                }
            }
            float k_cand_len = box.max_bound[k_cand] - box.min_bound[k_cand];
            if (max_box_len <= 2.0f * k_cand_len) {
                split_axis = k_cand;
            }
        } else if (!pcand.empty()) {
            // When Pin <= 1, separate p* from its closest graph competitor
            int p_second = -1;
            float min_d2 = std::numeric_limits<float>::infinity();
            for (int nb : pcand) {
                if (nb == p_star) continue;
                float d2 = dist_sq(c_R, (*points_)[nb]);
                if (d2 < min_d2) {
                    min_d2 = d2;
                    p_second = nb;
                }
            }

            if (p_second != -1) {
                size_t k_cand = 0;
                float max_diff = -1.0f;
                for (size_t j = 0; j < dim_; ++j) {
                    float diff = std::abs((*points_)[p_star][j] - (*points_)[p_second][j]);
                    if (diff > max_diff) {
                        max_diff = diff;
                        k_cand = j;
                    }
                }
                float k_cand_len = box.max_bound[k_cand] - box.min_bound[k_cand];
                if (max_box_len <= 2.0f * k_cand_len) {
                    split_axis = k_cand;
                }
            }
        }

        // Split coordinate calculation (Section 4.1)
        float split_val = 0.5f * (box.min_bound[split_axis] + box.max_bound[split_axis]);

        if (pin.size() >= 2) {
            std::vector<float> coords;
            coords.reserve(pin.size());
            for (int idx : pin) {
                coords.push_back((*points_)[idx][split_axis]);
            }
            std::sort(coords.begin(), coords.end());
            size_t mid = coords.size() / 2;
            float cand_m = 0.5f * (coords[mid - 1] + coords[mid]);
            if (cand_m > box.min_bound[split_axis] && cand_m < box.max_bound[split_axis] &&
                cand_m != coords[0] && cand_m != coords.back()) {
                split_val = cand_m;
            }
        } else if (pin.size() == 1) {
            float pt_coord = (*points_)[pin[0]][split_axis];
            float dist_min_b = pt_coord - box.min_bound[split_axis];
            float dist_max_b = box.max_bound[split_axis] - pt_coord;
            float furthest_bound = (dist_min_b > dist_max_b) ? box.min_bound[split_axis] : box.max_bound[split_axis];
            split_val = 0.5f * (pt_coord + furthest_bound);
        }

        float eps_gap = 1e-6f * (box.max_bound[split_axis] - box.min_bound[split_axis]);
        if (split_val <= box.min_bound[split_axis] + eps_gap ||
            split_val >= box.max_bound[split_axis] - eps_gap) {
            split_val = 0.5f * (box.min_bound[split_axis] + box.max_bound[split_axis]);
        }

        node->split_axis = static_cast<uint16_t>(split_axis);
        node->split_val = split_val;

        auto [left_box, right_box] = box.split(split_axis, split_val);

        std::vector<int> pin_left;
        std::vector<int> pin_right;
        for (int idx : pin) {
            if ((*points_)[idx][split_axis] <= split_val) {
                pin_left.push_back(idx);
            } else {
                pin_right.push_back(idx);
            }
        }

        node->left = build_node(left_box, pin_left, p_star, next_anchor, depth + 1);
        node->right = build_node(right_box, pin_right, p_star, next_anchor, depth + 1);

        // 7. Extension 2: Bottom-Up Leaf Coalescing (Simultaneous Post-Order Collapse)
        if (params_.enable_coalescing && node->left->is_leaf() && node->right->is_leaf()) {
            if (node->left->representative_idx == node->right->representative_idx) {
                node->representative_idx = node->left->representative_idx;
                if (node->left->leaf_type == LeafType::EXACT && node->right->leaf_type == LeafType::EXACT) {
                    node->leaf_type = LeafType::EXACT;
                } else if (node->left->leaf_type == LeafType::OUT_OF_BOUNDS && node->right->leaf_type == LeafType::OUT_OF_BOUNDS) {
                    node->leaf_type = LeafType::OUT_OF_BOUNDS;
                } else {
                    node->leaf_type = LeafType::APPROXIMATE;
                }
                
                // Merge candidate buckets
                std::vector<int> merged = std::move(node->left->candidate_bucket);
                for (int id : node->right->candidate_bucket) {
                    if (std::find(merged.begin(), merged.end(), id) == merged.end()) {
                        merged.push_back(id);
                    }
                }
                if (params_.enable_buckets && merged.size() > params_.max_degree + 1) {
                    merged.resize(params_.max_degree + 1);
                }
                node->candidate_bucket = std::move(merged);

                // Immediately release memory of both child nodes
                node->left.reset();
                node->right.reset();
                stats_.coalesced_leaves++;
                return node;
            }
        }

        return node;
    }

    struct CollectItem {
        const VortexNode* node;
        size_t depth;
    };

    void collect_stats() {
        if (!root_) return;
        std::vector<CollectItem> stack = {{root_.get(), 0}};
        size_t leaf_depth_sum = 0;

        stats_.total_nodes = 0;
        stats_.leaf_nodes = 0;
        stats_.exact_leaves = 0;
        stats_.approx_leaves = 0;
        stats_.out_of_bounds_leaves = 0;
        stats_.total_bucket_entries = 0;
        stats_.max_depth = 0;

        while (!stack.empty()) {
            CollectItem item = stack.back();
            stack.pop_back();
            const VortexNode* curr = item.node;
            size_t depth = item.depth;
            stats_.total_nodes++;

            if (curr->is_leaf()) {
                stats_.leaf_nodes++;
                stats_.total_bucket_entries += curr->candidate_bucket.size();
                leaf_depth_sum += depth;
                if (depth > stats_.max_depth) {
                    stats_.max_depth = depth;
                }
                if (curr->leaf_type == LeafType::EXACT) {
                    stats_.exact_leaves++;
                } else if (curr->leaf_type == LeafType::APPROXIMATE) {
                    stats_.approx_leaves++;
                } else if (curr->leaf_type == LeafType::OUT_OF_BOUNDS) {
                    stats_.out_of_bounds_leaves++;
                }
            } else {
                if (curr->right) stack.push_back({curr->right.get(), depth + 1});
                if (curr->left) stack.push_back({curr->left.get(), depth + 1});
            }
        }

        if (stats_.leaf_nodes > 0) {
            stats_.avg_leaf_depth = static_cast<double>(leaf_depth_sum) / stats_.leaf_nodes;
        }
    }
};

} // namespace vortex
