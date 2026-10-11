#pragma once

#include "types.hpp"
#include "proximity_graph.hpp"
#include "vbtree.hpp"
#include <memory>
#include <numeric>
#include <chrono>

namespace vbtree {

struct VBTreeGraphParams {
    float epsilon = 0.2f;
    float tau_min = 1e-4f;
    size_t max_depth = 32;
    size_t k_pool = 64;
    size_t max_degree = 24;
    size_t nndescent_iters = 6;
};

struct VBTreeGraphStats {
    size_t total_nodes = 0;
    size_t leaf_nodes = 0;
    size_t exact_leaves = 0;
    size_t approx_leaves = 0;
    size_t max_depth = 0;
    double avg_leaf_depth = 0.0;
    double graph_build_time_ms = 0.0;
    double tree_build_time_ms = 0.0;
    double total_build_time_ms = 0.0;
};

class VBTreeGraph {
public:
    VBTreeGraph() = default;

    void build(const Dataset& points, const VBTreeGraphParams& params = VBTreeGraphParams()) {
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

        // 2. Global bounding box Omega (Definition 1)
        global_box_ = HyperRectangle::compute_bounding_box(points);
        float delta_0 = global_box_.diameter();
        if (params_.tau_min <= 0.0f) {
            params_.tau_min = 1e-4f * delta_0;
        }

        // 3. Build Proximity Graph via NN-Descent + RNG Pruning (Section 6.1)
        graph_.build(points, params_.k_pool, params_.max_degree, params_.nndescent_iters);
        stats_.graph_build_time_ms = graph_.build_time_ms;

        // 4. Build Tree using Adjacency Oracle (Section 6.2)
        auto tree_start = std::chrono::high_resolution_clock::now();
        std::vector<int> initial_pin(points.size());
        std::iota(initial_pin.begin(), initial_pin.end(), 0);

        root_ = build_node(global_box_, initial_pin, 0, 0);

        auto tree_end = std::chrono::high_resolution_clock::now();
        stats_.tree_build_time_ms = std::chrono::duration<double, std::milli>(tree_end - tree_start).count();
        stats_.total_build_time_ms = std::chrono::duration<double, std::milli>(tree_end - total_start).count();

        collect_stats();

        // 5. Free proximity graph and distance caches from memory (Section 6.3)
        // In the VB-Tree-Graph formulation, the proximity graph serves strictly as
        // an offline oracle during tree construction. At query time, search proceeds
        // strictly down the orthogonal decision tree in O(h) with zero backtracking (Algorithm 2).
        graph_.clear();
        norms_sq_.clear();
        norms_sq_.shrink_to_fit();
    }

    // Algorithm 2: strict descending search in O(h) with zero backtracking
    int query(const Point& q) const {
        assert(root_ != nullptr);
        assert(q.size() == dim_);

        const VBNode* curr = root_.get();
        while (!curr->is_leaf()) {
            size_t axis = curr->split_axis;
            float q_val = std::clamp(q[axis], global_box_.min_bound[axis], global_box_.max_bound[axis]);
            if (q_val <= curr->split_val) {
                curr = curr->left.get();
            } else {
                curr = curr->right.get();
            }
        }
        return curr->representative_idx;
    }

    // Legacy compatibility alias: returns query(q) as VB-Tree-Graph does not navigate the graph at query time
    int query_with_graph(const Point& q, int max_hops = 0) const {
        (void)max_hops;
        return query(q);
    }

    const VBTreeGraphStats& get_stats() const {
        return stats_;
    }

    const HyperRectangle& get_global_box() const {
        return global_box_;
    }

    const ProximityGraph& get_graph() const {
        return graph_;
    }

private:
    std::unique_ptr<VBNode> build_node(const HyperRectangle& box,
                                       const std::vector<int>& pin,
                                       int inherited_pstar,
                                       size_t depth,
                                       size_t empty_depth = 0) {
        auto node = std::make_unique<VBNode>();
        Point c_R = box.centroid();

        // 1. Identify representative candidate p*
        int p_star = inherited_pstar;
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
            // For empty box (|Pin| == 0), refine p* using the graph oracle (Section 6.2):
            // choose closest candidate among inherited p* and its graph neighbors NG(p*)
            float min_dist_c = dist_sq(c_R, (*points_)[p_star]);
            for (int nb : graph_.adj[p_star]) {
                float d2 = dist_sq(c_R, (*points_)[nb]);
                if (d2 < min_dist_c) {
                    min_dist_c = d2;
                    p_star = nb;
                }
            }
        }
        node->representative_idx = p_star;

        // 2. Obtain competitor list from graph adjacency oracle (Section 6.2, Eq. 24)
        // Pcand(u) = NG(p*)
        const std::vector<int>& pcand = graph_.adj[p_star];

        // 3. Exact Voronoi Leaf Check (Proposition 2 & Theorem 1)
        if (pin.size() <= 1) {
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
                return node;
            }
        }

        // 4. Mixed Error Bound Stopping Check (Theorem 2 & Eq. 25 log(1/eps) bound)
        float diam_box = box.diameter();
        float dist_c_pstar = dist_l2(c_R, (*points_)[p_star]);
        float approx_threshold = (2.0f * params_.epsilon / (2.0f + params_.epsilon)) * dist_c_pstar;
        float stop_thresh = std::max(params_.tau_min, approx_threshold);

        size_t max_empty_depth = std::min<size_t>(6, std::max<size_t>(2, static_cast<size_t>(std::ceil(std::log2(2.0f / std::max(params_.epsilon, 1e-4f))))));
        if (diam_box <= stop_thresh || depth >= params_.max_depth || (pin.empty() && empty_depth >= max_empty_depth)) {
            node->leaf_type = LeafType::APPROXIMATE;
            return node;
        }

        // 5. Adaptive Split Selection (Section 4.1)
        size_t split_axis = 0;
        float max_len = box.max_bound[0] - box.min_bound[0];
        for (size_t j = 1; j < dim_; ++j) {
            float len = box.max_bound[j] - box.min_bound[j];
            if (len > max_len) {
                max_len = len;
                split_axis = j;
            }
        }

        if (pin.size() >= 2) {
            // Find two closest internal points to centroid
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
            if (max_len <= 2.0f * k_cand_len) {
                split_axis = k_cand;
            }
        } else if (!pcand.empty()) {
            // Find closest competitor p2 in pcand \ {p*} to centroid (Section 4.1)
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
                if (max_len <= 2.0f * k_cand_len) {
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
            // Midpoint between point coordinate and furthest boundary (Section 4.1)
            float pt_coord = (*points_)[pin[0]][split_axis];
            float dist_min = pt_coord - box.min_bound[split_axis];
            float dist_max = box.max_bound[split_axis] - pt_coord;
            float furthest_bound = (dist_min > dist_max) ? box.min_bound[split_axis] : box.max_bound[split_axis];
            split_val = 0.5f * (pt_coord + furthest_bound);
        } else {
            // Geometric axial midpoint for empty box (Section 4.1)
            split_val = 0.5f * (box.min_bound[split_axis] + box.max_bound[split_axis]);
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

        size_t next_empty_left = pin_left.empty() ? (pin.empty() ? empty_depth + 1 : 1) : 0;
        size_t next_empty_right = pin_right.empty() ? (pin.empty() ? empty_depth + 1 : 1) : 0;

        node->left = build_node(left_box, pin_left, p_star, depth + 1, next_empty_left);
        node->right = build_node(right_box, pin_right, p_star, depth + 1, next_empty_right);

        return node;
    }

    struct CollectItem {
        const VBNode* node;
        size_t depth;
    };

    void collect_stats() {
        if (!root_) return;
        std::vector<CollectItem> stack = {{root_.get(), 0}};
        size_t leaf_depth_sum = 0;

        while (!stack.empty()) {
            CollectItem item = stack.back();
            stack.pop_back();
            const VBNode* curr = item.node;
            size_t depth = item.depth;
            stats_.total_nodes++;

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
                }
            } else {
                if (curr->left) stack.push_back({curr->left.get(), depth + 1});
                if (curr->right) stack.push_back({curr->right.get(), depth + 1});
            }
        }

        if (stats_.leaf_nodes > 0) {
            stats_.avg_leaf_depth = static_cast<double>(leaf_depth_sum) / stats_.leaf_nodes;
        }
    }

    const Dataset* points_ = nullptr;
    VBTreeGraphParams params_;
    size_t dim_ = 0;
    std::vector<float> norms_sq_;
    HyperRectangle global_box_;
    ProximityGraph graph_;
    std::unique_ptr<VBNode> root_;
    VBTreeGraphStats stats_;
};

} // namespace vbtree

