#pragma once

#include "types.hpp"
#include <memory>
#include <numeric>
#include <chrono>

namespace vbtree {

struct KDNode {
    int point_idx = -1;
    size_t axis = 0;
    std::unique_ptr<KDNode> left;
    std::unique_ptr<KDNode> right;
};

class ReferenceKDTree {
public:
    ReferenceKDTree() = default;

    void build(const Dataset& points) {
        auto start = std::chrono::high_resolution_clock::now();
        points_ = &points;
        dim_ = points.empty() ? 0 : points[0].size();

        std::vector<int> indices(points.size());
        std::iota(indices.begin(), indices.end(), 0);

        root_ = build_recursive(indices, 0);

        auto end = std::chrono::high_resolution_clock::now();
        build_time_ms_ = std::chrono::duration<double, std::milli>(end - start).count();
    }

    int query(const Point& q) const {
        assert(root_ != nullptr);
        int best_idx = -1;
        float best_dist_sq = std::numeric_limits<float>::infinity();

        search_recursive(root_.get(), q, best_idx, best_dist_sq);
        return best_idx;
    }

    double get_build_time_ms() const {
        return build_time_ms_;
    }

private:
    std::unique_ptr<KDNode> build_recursive(std::vector<int>& indices, size_t depth) {
        if (indices.empty()) return nullptr;

        size_t axis = depth % dim_;
        size_t mid = indices.size() / 2;

        std::nth_element(indices.begin(), indices.begin() + mid, indices.end(),
                         [this, axis](int a, int b) {
                             return (*points_)[a][axis] < (*points_)[b][axis];
                         });

        auto node = std::make_unique<KDNode>();
        node->point_idx = indices[mid];
        node->axis = axis;

        std::vector<int> left_indices(indices.begin(), indices.begin() + mid);
        std::vector<int> right_indices(indices.begin() + mid + 1, indices.end());

        node->left = build_recursive(left_indices, depth + 1);
        node->right = build_recursive(right_indices, depth + 1);

        return node;
    }

    void search_recursive(const KDNode* node, const Point& q, int& best_idx, float& best_dist_sq) const {
        if (!node) return;

        const Point& pt = (*points_)[node->point_idx];
        float d2 = dist_sq(q, pt);
        if (d2 < best_dist_sq) {
            best_dist_sq = d2;
            best_idx = node->point_idx;
        }

        size_t axis = node->axis;
        float diff = q[axis] - pt[axis];

        const KDNode* first = (diff <= 0.0f) ? node->left.get() : node->right.get();
        const KDNode* second = (diff <= 0.0f) ? node->right.get() : node->left.get();

        search_recursive(first, q, best_idx, best_dist_sq);

        // Backtracking check
        if (diff * diff < best_dist_sq) {
            search_recursive(second, q, best_idx, best_dist_sq);
        }
    }

    const Dataset* points_ = nullptr;
    size_t dim_ = 0;
    std::unique_ptr<KDNode> root_;
    double build_time_ms_ = 0.0;
};

} // namespace vbtree

