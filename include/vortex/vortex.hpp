#pragma once

#include "types.hpp"
#include "proximity_graph.hpp"
#include <memory>
#include <numeric>
#include <chrono>
#include <algorithm>
#include <iostream>

namespace vortex {

struct VortexParams {
    float epsilon = 0.1f;
    float tau_factor = 0.01f;
    float tau_min = 0.0f;
    float r_max = 0.0f;               // Extension 3: 0.0 = disabled, > 0.0 = r_max void truncation
    size_t max_depth = 64;
    size_t k_pool = 64;
    size_t max_degree = 24;
    size_t min_degree = 0;
    size_t nndescent_iters = 6;
    bool enable_coalescing = true;    // Extension 2: bottom-up leaf coalescing
    bool enable_oblique = false;      // Extension 5: hybrid oblique bisector cuts
    bool enable_buckets = true;       // Extension 6: RNG-enriched candidate buckets
    bool use_graph = true;            // Extension 1 Proximity Graph Oracle (true) vs Canonical Algorithm 1 (false)
    std::vector<float> domain_min;    // Definition 1: explicit domain envelope bounds (e.g. [0, 1]^d)
    std::vector<float> domain_max;
};

struct VortexStats {
    size_t total_nodes = 0;
    size_t leaf_nodes = 0;
    size_t exact_leaves = 0;
    size_t approx_leaves = 0;
    size_t out_of_bounds_leaves = 0;
    size_t oblique_nodes = 0;
    size_t coalesced_leaves = 0;
    size_t max_depth = 0;
    double avg_leaf_depth = 0.0;
    double graph_build_time_ms = 0.0;
    double tree_build_time_ms = 0.0;
    double total_build_time_ms = 0.0;
};

class VortexIndex {
public:
    VortexIndex() = default;

    void build(const Dataset& points, const VortexParams& params = VortexParams()) {
        auto total_start = std::chrono::high_resolution_clock::now();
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
        if (!params_.domain_min.empty() && !params_.domain_max.empty() &&
            params_.domain_min.size() == dim_ && params_.domain_max.size() == dim_) {
            global_box_ = HyperRectangle(params_.domain_min, params_.domain_max);
        } else {
            global_box_ = HyperRectangle::compute_bounding_box(points);
        }
        float delta_0 = global_box_.diameter();
        if (params_.tau_min <= 0.0f) {
            params_.tau_min = params_.tau_factor * delta_0;
        }

        // 3. Precompute Proximity Graph Oracle via NN-Descent + RNG Pruning (Section 5.1)
        if (params_.use_graph) {
            graph_.build(points, params_.k_pool, params_.max_degree, params_.min_degree, params_.nndescent_iters);
            stats_.graph_build_time_ms = graph_.build_time_ms;
        } else {
            stats_.graph_build_time_ms = 0.0;
        }

        // 4. Recursive VORTEX Tree Partitioning
        auto tree_start = std::chrono::high_resolution_clock::now();
        std::vector<int> initial_pin(points.size());
        std::iota(initial_pin.begin(), initial_pin.end(), 0);

        std::vector<int> initial_pcand;
        if (!params_.use_graph) {
            initial_pcand.resize(points.size());
            std::iota(initial_pcand.begin(), initial_pcand.end(), 0);
        }

        root_ = build_node(global_box_, initial_pin, initial_pcand, 0, 0);

        auto tree_end = std::chrono::high_resolution_clock::now();
        stats_.tree_build_time_ms = std::chrono::duration<double, std::milli>(tree_end - tree_start).count();
        stats_.total_build_time_ms = std::chrono::duration<double, std::milli>(tree_end - total_start).count();

        collect_stats();

        // 5. Free proximity graph and norm cache from RAM (Section 6.3)
        graph_.clear();
        norms_sq_.clear();
        norms_sq_.shrink_to_fit();
    }

    // Algorithm 2: Strict O(h) non-backtracking descending search with candidate bucket refinement
    int query(const Point& q) const {
        assert(root_ != nullptr);
        assert(q.size() == dim_);

        const VortexNode* curr = root_.get();
        while (!curr->is_leaf()) {
            if (curr->is_oblique) {
                float val = dot_product(curr->oblique_normal, q);
                if (val <= curr->oblique_offset) {
                    curr = curr->left.get();
                } else {
                    curr = curr->right.get();
                }
            } else {
                size_t axis = curr->split_axis;
                float q_val = std::clamp(q[axis], global_box_.min_bound[axis], global_box_.max_bound[axis]);
                if (q_val <= curr->split_val) {
                    curr = curr->left.get();
                } else {
                    curr = curr->right.get();
                }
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

    int find_closest_graph_site(const Point& target, int start_idx) const {
        int best_idx = start_idx;
        float min_dist_c = dist_sq(target, (*points_)[best_idx]);
        bool improved = true;
        size_t hops = 0;
        while (improved && hops < 50) {
            improved = false;
            ++hops;
            for (int nb : graph_.adj[best_idx]) {
                float d2 = dist_sq(target, (*points_)[nb]);
                if (d2 < min_dist_c) {
                    min_dist_c = d2;
                    best_idx = nb;
                    improved = true;
                }
            }
        }
        return best_idx;
    }

    std::vector<int> build_candidate_bucket(const HyperRectangle& box, int p_star, const std::vector<int>& active_cands) const {
        if (!params_.enable_buckets) {
            return {p_star};
        }
        std::vector<int> bucket = {p_star};
        float d_max_pstar = box.dist_max((*points_)[p_star]);

        for (int nb : active_cands) {
            if (nb == p_star) continue;
            float d_min_nb = box.dist_min((*points_)[nb]);
            if (d_min_nb <= d_max_pstar) {
                bucket.push_back(nb);
                if (bucket.size() > params_.max_degree + 1) break;
            }
        }
        return bucket;
    }

    std::unique_ptr<VortexNode> build_node(const HyperRectangle& box,
                                           const std::vector<int>& pin,
                                           const std::vector<int>& pcand_in,
                                           int inherited_pstar,
                                           size_t depth) {
        auto node = std::make_unique<VortexNode>();
        Point c_R = box.centroid();

        // 1. Identify representative candidate p*
        int p_star = inherited_pstar;
        if (!params_.use_graph) {
            // Canonical Algorithm 1 (Line 136): p* = argmin_{p in P_cand} ||c_R - p||_2
            float min_d2 = std::numeric_limits<float>::infinity();
            for (int idx : pcand_in) {
                float d2 = dist_sq(c_R, (*points_)[idx]);
                if (d2 < min_d2) {
                    min_d2 = d2;
                    p_star = idx;
                }
            }
        } else {
            // Extension 1 Proximity Graph Oracle
            if (!pin.empty()) {
                float min_dist_c = std::numeric_limits<float>::infinity();
                for (int idx : pin) {
                    float d2 = dist_sq(c_R, (*points_)[idx]);
                    if (d2 < min_dist_c) {
                        min_dist_c = d2;
                        p_star = idx;
                    }
                }
            } else {
                p_star = find_closest_graph_site(c_R, p_star);
            }
        }
        node->representative_idx = p_star;

        // 2. Active candidate filtering
        std::vector<int> pcand;
        if (!params_.use_graph) {
            // Canonical Algorithm 1 (Line 137): P_cand = {p in P_cand | D_min(R, p) <= D_max(R, p*)}
            float d_max_pstar = box.dist_max((*points_)[p_star]);
            pcand.reserve(pcand_in.size());
            for (int idx : pcand_in) {
                if (box.dist_min((*points_)[idx]) <= d_max_pstar) {
                    pcand.push_back(idx);
                }
            }
        } else {
            // Extension 1 (Section 5.1): active competitors from proximity graph oracle N_G(p*)
            pcand = graph_.adj[p_star];
        }

        // 3. Extension 3: r_max Bounded Voronoi Truncation
        if (params_.r_max > 0.0f) {
            float d_min_local = box.dist_min((*points_)[p_star]);
            for (int nb : pcand) {
                d_min_local = std::min(d_min_local, box.dist_min((*points_)[nb]));
            }
            if (d_min_local > params_.r_max) {
                node->leaf_type = LeafType::OUT_OF_BOUNDS;
                node->candidate_bucket = {p_star};
                for (int nb : pcand) {
                    if (nb != p_star) node->candidate_bucket.push_back(nb);
                }
                stats_.out_of_bounds_leaves++;
                return node;
            }
        }

        // 4. Exact Voronoi Leaf Check (Proposition 2 & Theorem 1)
        // In canonical mode: globally conservative P_cand ensures exactness for |P_in| <= 1.
        // In graph oracle mode: only cells containing their representative (|P_in| == 1) check exactness against N_G(p*),
        // preventing empty cells (|P_in| == 0) from falsely claiming exactness against incomplete RNG neighbors.
        bool can_check_exact = (!params_.use_graph) ? (pin.size() <= 1) : (pin.size() == 1);
        if (can_check_exact) {
            // Check Proposition 2: if all competitors have Dmin > Dmax(p*), p* strictly owns the box
            float d_max_sq_star = box.dist_sq_max((*points_)[p_star]);
            bool any_competitor_survives = false;
            for (int pj_idx : pcand) {
                if (pj_idx == p_star) continue;
                if (box.dist_sq_min((*points_)[pj_idx]) <= d_max_sq_star) {
                    any_competitor_survives = true;
                    break;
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

            if (contained) {
                node->leaf_type = LeafType::EXACT;
                stats_.exact_leaves++;
                return node;
            }
        }

        // 5. Mixed Error Bound Stopping Check (Theorem 2) & Extension 6 Bucket Absorption
        float diam_box = box.diameter();
        float dist_c_pstar = dist_l2(c_R, (*points_)[p_star]);
        float approx_threshold = (2.0f * params_.epsilon / (2.0f + params_.epsilon)) * dist_c_pstar;
        float stop_thresh = std::max(params_.tau_min, approx_threshold);

        // If box is empty and multi-representative buckets are enabled (Extension 6),
        // the candidate bucket absorbs all surviving interface competitors directly
        // without combinatorial empty-space orthogonal staircasing (Table 1, Section 7).
        if ((params_.enable_buckets && pin.empty()) || diam_box <= stop_thresh || depth >= params_.max_depth) {
            node->leaf_type = LeafType::APPROXIMATE;
            node->candidate_bucket = build_candidate_bucket(box, p_star, pcand);
            stats_.approx_leaves++;
            return node;
        }

        // 6. Adaptive Split Selection (Section 4.1 & Extension 5)
        size_t split_axis = 0;
        float max_len = box.max_bound[0] - box.min_bound[0];
        for (size_t j = 1; j < dim_; ++j) {
            float len = box.max_bound[j] - box.min_bound[j];
            if (len > max_len) {
                max_len = len;
                split_axis = j;
            }
        }

        int p_second = -1;
        if (pin.size() >= 2) {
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
            p_second = p2;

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
            if (max_len <= 2.0f * k_cand_len) {
                split_axis = k_cand;
            }
        } else if (!pcand.empty()) {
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
                if (max_len <= 2.0f * k_cand_len) {
                    split_axis = k_cand;
                }
            }
        }

        // Extension 5: Oblique boundary bisector cuts when |Pin| <= 1
        if (params_.enable_oblique && pin.size() <= 1 && p_second != -1) {
            float d12 = dist_l2((*points_)[p_star], (*points_)[p_second]);
            if (d12 > 1e-6f) {
                Point w(dim_);
                for (size_t j = 0; j < dim_; ++j) {
                    w[j] = ((*points_)[p_second][j] - (*points_)[p_star][j]) / d12;
                }
                float theta = (norms_sq_[p_second] - norms_sq_[p_star]) / (2.0f * d12);

                node->is_oblique = true;
                node->oblique_normal = std::move(w);
                node->oblique_offset = theta;
                stats_.oblique_nodes++;

                // Build oblique children (left: w^T x <= theta, right: w^T x > theta)
                // Exactly 1 oblique cut resolves the two-site interface (Extension 5, Line 267)
                auto left_leaf = std::make_unique<VortexNode>();
                left_leaf->leaf_type = LeafType::APPROXIMATE;
                left_leaf->representative_idx = p_star;
                left_leaf->candidate_bucket = build_candidate_bucket(box, p_star, pcand);
                stats_.approx_leaves++;

                auto right_leaf = std::make_unique<VortexNode>();
                right_leaf->leaf_type = LeafType::APPROXIMATE;
                right_leaf->representative_idx = p_second;
                right_leaf->candidate_bucket = build_candidate_bucket(box, p_second, pcand);
                stats_.approx_leaves++;

                node->left = std::move(left_leaf);
                node->right = std::move(right_leaf);
                return node;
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

        node->left = build_node(left_box, pin_left, pcand, p_star, depth + 1);
        node->right = build_node(right_box, pin_right, pcand, p_star, depth + 1);

        // 7. Extension 2: Bottom-Up Leaf Coalescing
        if (params_.enable_coalescing && node->left->is_leaf() && node->right->is_leaf()) {
            if (node->left->representative_idx == node->right->representative_idx) {
                node->representative_idx = node->left->representative_idx;
                if (node->left->leaf_type == LeafType::EXACT && node->right->leaf_type == LeafType::EXACT) {
                    node->leaf_type = LeafType::EXACT;
                } else {
                    node->leaf_type = LeafType::APPROXIMATE;
                }
                
                // Merge candidate buckets
                std::vector<int> merged = node->left->candidate_bucket;
                for (int id : node->right->candidate_bucket) {
                    if (std::find(merged.begin(), merged.end(), id) == merged.end()) {
                        merged.push_back(id);
                    }
                }
                if (merged.size() > params_.max_degree + 1) {
                    merged.resize(params_.max_degree + 1);
                }
                node->candidate_bucket = std::move(merged);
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
        stats_.oblique_nodes = 0;
        stats_.max_depth = 0;

        while (!stack.empty()) {
            CollectItem item = stack.back();
            stack.pop_back();
            const VortexNode* curr = item.node;
            size_t depth = item.depth;
            stats_.total_nodes++;

            if (curr->is_oblique) {
                stats_.oblique_nodes++;
            }

            if (curr->is_leaf()) {
                stats_.leaf_nodes++;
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
