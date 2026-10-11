#pragma once

#include "types.hpp"
#include <memory>
#include <numeric>
#include <chrono>

namespace vbtree {

enum class LeafType : uint8_t {
    INTERNAL = 0,
    EXACT = 1,
    APPROXIMATE = 2
};

struct VBNode {
    std::unique_ptr<VBNode> left;
    std::unique_ptr<VBNode> right;
    float split_val = 0.0f;
    int representative_idx = -1;
    uint16_t split_axis = 0;
    LeafType leaf_type = LeafType::INTERNAL;

    bool is_leaf() const {
        return leaf_type != LeafType::INTERNAL;
    }
};

struct VBTreeStats {
    size_t total_nodes = 0;
    size_t leaf_nodes = 0;
    size_t exact_leaves = 0;
    size_t approx_leaves = 0;
    size_t max_depth = 0;
    double avg_leaf_depth = 0.0;
    double build_time_ms = 0.0;
};

struct VBTreeParams {
    float epsilon = 0.1f;
    float tau_min = 1e-4f;
    size_t max_depth = 64;
};

class VBTree {
public:
    VBTree() = default;

    void build(const Dataset& points, const VBTreeParams& params = VBTreeParams()) {
        auto start_time = std::chrono::high_resolution_clock::now();
        points_ = &points;
        params_ = params;
        assert(!points.empty());
        dim_ = points[0].size();
        
        // Precompute squared L2 norms of all points
        norms_sq_.resize(points.size());
        for (size_t i = 0; i < points.size(); ++i) {
            norms_sq_[i] = norm_sq(points[i]);
        }

        // Global bounding box Omega (Definition 1)
        global_box_ = HyperRectangle::compute_bounding_box(points);
        float delta_0 = global_box_.diameter();

        // If tau_min is set as relative scale or default, ensure it has a strictly positive floor
        if (params_.tau_min <= 0.0f) {
            params_.tau_min = 1e-4f * delta_0;
        }

        std::vector<int> initial_pin(points.size());
        std::iota(initial_pin.begin(), initial_pin.end(), 0);

        std::vector<int> initial_pcand = initial_pin;

        root_ = build_node(global_box_, initial_pin, initial_pcand, 0);

        auto end_time = std::chrono::high_resolution_clock::now();
        stats_ = collect_stats();
        stats_.build_time_ms = std::chrono::duration<double, std::milli>(end_time - start_time).count();
    }

    int query(const Point& q) const {
        assert(root_ != nullptr);
        assert(q.size() == dim_);

        const VBNode* curr = root_.get();
        // Strict descending search in O(h) with zero backtracking (Algorithm 2)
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

    const VBTreeStats& get_stats() const {
        return stats_;
    }

    const HyperRectangle& get_global_box() const {
        return global_box_;
    }

private:
    std::unique_ptr<VBNode> build_node(const HyperRectangle& box,
                                       const std::vector<int>& pin,
                                       std::vector<int>& pcand,
                                       size_t depth) {
        auto node = std::make_unique<VBNode>();

        assert(!pcand.empty());

        // 1. Centroid calculation
        Point c_R = box.centroid();

        // 2. Identify representative candidate p* = argmin_{p in Pcand} ||c_R - p||_2
        int p_star = -1;
        float min_dist_c = std::numeric_limits<float>::infinity();

        for (int idx : pcand) {
            float d2 = dist_sq(c_R, (*points_)[idx]);
            if (d2 < min_dist_c) {
                min_dist_c = d2;
                p_star = idx;
            }
        }
        assert(p_star != -1);
        node->representative_idx = p_star;

        // 3. Conservative top-down pruning (Proposition 2)
        float d_max_sq_star = box.dist_sq_max((*points_)[p_star]);
        std::vector<int> pruned_pcand;
        pruned_pcand.reserve(pcand.size());

        for (int idx : pcand) {
            if (idx == p_star) {
                pruned_pcand.push_back(idx);
                continue;
            }
            float d_min_sq = box.dist_sq_min((*points_)[idx]);
            if (d_min_sq <= d_max_sq_star) {
                pruned_pcand.push_back(idx);
            }
        }
        pcand = std::move(pruned_pcand);

        // 4. Exact Voronoi Leaf Check (Theorem 1 & Lemma 1)
        // If |Pin| <= 1, check analytical containment
        if (pin.size() <= 1) {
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

        // 5. Stopping Criterion (Theorem 2: Mixed Error Bound)
        float diam_box = box.diameter();
        float dist_c_pstar = std::sqrt(min_dist_c);
        float approx_threshold = (2.0f * params_.epsilon / (2.0f + params_.epsilon)) * dist_c_pstar;
        float stop_thresh = std::max(params_.tau_min, approx_threshold);

        if (diam_box <= stop_thresh || depth >= params_.max_depth || pcand.size() <= 1) {
            node->leaf_type = (pcand.size() <= 1 && pin.size() <= 1) ? LeafType::EXACT : LeafType::APPROXIMATE;
            return node;
        }

        // 6. Adaptive Split Strategy (Section 4.1)
        // Eixo preferencial guiado por Voronoi entre p1 = p* e p2 (segundo competidor mais próximo)
        int p_second = -1;
        float second_min_dist = std::numeric_limits<float>::infinity();
        for (int idx : pcand) {
            if (idx == p_star) continue;
            float d2 = dist_sq(c_R, (*points_)[idx]);
            if (d2 < second_min_dist) {
                second_min_dist = d2;
                p_second = idx;
            }
        }

        size_t k_cand = 0;
        if (p_second != -1) {
            float max_diff = -1.0f;
            const Point& pt1 = (*points_)[p_star];
            const Point& pt2 = (*points_)[p_second];
            for (size_t j = 0; j < dim_; ++j) {
                float diff = std::abs(pt1[j] - pt2[j]);
                if (diff > max_diff) {
                    max_diff = diff;
                    k_cand = j;
                }
            }
        } else {
            k_cand = 0;
        }

        // Aspect ratio control: verify if longest axis > 2 * extension of k_cand
        size_t k_longest = 0;
        float max_len = box.max_bound[0] - box.min_bound[0];
        for (size_t j = 1; j < dim_; ++j) {
            float len = box.max_bound[j] - box.min_bound[j];
            if (len > max_len) {
                max_len = len;
                k_longest = j;
            }
        }

        size_t split_axis = k_cand;
        float k_cand_len = box.max_bound[k_cand] - box.min_bound[k_cand];
        if (max_len > 2.0f * k_cand_len) {
            split_axis = k_longest;
        }

        // Split coordinate calculation
        float split_val = 0.5f * (box.min_bound[split_axis] + box.max_bound[split_axis]);

        if (pin.size() >= 2) {
            // Median of internal points along split_axis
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
            } else {
                split_val = 0.5f * (box.min_bound[split_axis] + box.max_bound[split_axis]);
            }
        } else if (pin.size() == 1) {
            // Midpoint between point coordinate and furthest box boundary
            float pt_coord = (*points_)[pin[0]][split_axis];
            float dist_min = pt_coord - box.min_bound[split_axis];
            float dist_max = box.max_bound[split_axis] - pt_coord;
            float furthest_bound = (dist_min > dist_max) ? box.min_bound[split_axis] : box.max_bound[split_axis];
            split_val = 0.5f * (pt_coord + furthest_bound);
        } else {
            // Geometric midpoint
            split_val = 0.5f * (box.min_bound[split_axis] + box.max_bound[split_axis]);
        }

        // Ensure split_val is strictly inside (min_bound, max_bound)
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
        pin_left.reserve(pin.size());
        pin_right.reserve(pin.size());

        for (int idx : pin) {
            if ((*points_)[idx][split_axis] <= split_val) {
                pin_left.push_back(idx);
            } else {
                pin_right.push_back(idx);
            }
        }

        // Copies of candidate sets for left and right
        std::vector<int> pcand_left = pcand;
        std::vector<int> pcand_right = pcand;

        node->left = build_node(left_box, pin_left, pcand_left, depth + 1);
        node->right = build_node(right_box, pin_right, pcand_right, depth + 1);

        return node;
    }

    struct CollectItem {
        const VBNode* node;
        size_t depth;
    };

    VBTreeStats collect_stats() const {
        VBTreeStats s;
        if (!root_) return s;

        std::vector<CollectItem> stack = {{root_.get(), 0}};
        size_t leaf_depth_sum = 0;

        while (!stack.empty()) {
            CollectItem item = stack.back();
            stack.pop_back();
            const VBNode* curr = item.node;
            size_t depth = item.depth;
            s.total_nodes++;

            if (curr->is_leaf()) {
                s.leaf_nodes++;
                leaf_depth_sum += depth;
                if (depth > s.max_depth) {
                    s.max_depth = depth;
                }
                if (curr->leaf_type == LeafType::EXACT) {
                    s.exact_leaves++;
                } else if (curr->leaf_type == LeafType::APPROXIMATE) {
                    s.approx_leaves++;
                }
            } else {
                if (curr->left) stack.push_back({curr->left.get(), depth + 1});
                if (curr->right) stack.push_back({curr->right.get(), depth + 1});
            }
        }

        if (s.leaf_nodes > 0) {
            s.avg_leaf_depth = static_cast<double>(leaf_depth_sum) / s.leaf_nodes;
        }

        return s;
    }

    const Dataset* points_ = nullptr;
    VBTreeParams params_;
    size_t dim_ = 0;
    std::vector<float> norms_sq_;
    HyperRectangle global_box_;
    std::unique_ptr<VBNode> root_;
    VBTreeStats stats_;
};

} // namespace vbtree

