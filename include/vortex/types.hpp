#pragma once

#include <vector>
#include <cmath>
#include <algorithm>
#include <limits>
#include <cstdint>
#include <memory>
#include <cassert>

namespace vortex {

using Point = std::vector<float>;
using Dataset = std::vector<Point>;

inline float dist_sq(const Point& a, const Point& b) {
    assert(a.size() == b.size());
    float sum = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        float diff = a[i] - b[i];
        sum += diff * diff;
    }
    return sum;
}

inline float dist_l2(const Point& a, const Point& b) {
    return std::sqrt(dist_sq(a, b));
}

inline float norm_sq(const Point& a) {
    float sum = 0.0f;
    for (float v : a) {
        sum += v * v;
    }
    return sum;
}

inline float dot_product(const Point& a, const Point& b) {
    assert(a.size() == b.size());
    float sum = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        sum += a[i] * b[i];
    }
    return sum;
}

enum class LeafType : uint8_t {
    INTERNAL = 0,
    EXACT = 1,
    APPROXIMATE = 2,
    OUT_OF_BOUNDS = 3
};

struct HyperRectangle {
    Point min_bound;
    Point max_bound;

    HyperRectangle() = default;
    HyperRectangle(Point min_b, Point max_b)
        : min_bound(std::move(min_b)), max_bound(std::move(max_b)) {}

    size_t dim() const {
        return min_bound.size();
    }

    Point centroid() const {
        size_t d = dim();
        Point c(d);
        for (size_t i = 0; i < d; ++i) {
            c[i] = 0.5f * (min_bound[i] + max_bound[i]);
        }
        return c;
    }

    float diameter() const {
        size_t d = dim();
        float sum = 0.0f;
        for (size_t i = 0; i < d; ++i) {
            float len = max_bound[i] - min_bound[i];
            sum += len * len;
        }
        return std::sqrt(sum);
    }

    float dist_sq_min(const Point& p) const {
        size_t d = dim();
        float sum = 0.0f;
        for (size_t i = 0; i < d; ++i) {
            if (p[i] < min_bound[i]) {
                float diff = min_bound[i] - p[i];
                sum += diff * diff;
            } else if (p[i] > max_bound[i]) {
                float diff = p[i] - max_bound[i];
                sum += diff * diff;
            }
        }
        return sum;
    }

    float dist_min(const Point& p) const {
        return std::sqrt(dist_sq_min(p));
    }

    float dist_sq_max(const Point& p) const {
        size_t d = dim();
        float sum = 0.0f;
        for (size_t i = 0; i < d; ++i) {
            float d1 = (min_bound[i] - p[i]) * (min_bound[i] - p[i]);
            float d2 = (max_bound[i] - p[i]) * (max_bound[i] - p[i]);
            sum += std::max(d1, d2);
        }
        return sum;
    }

    float dist_max(const Point& p) const {
        return std::sqrt(dist_sq_max(p));
    }

    std::pair<HyperRectangle, HyperRectangle> split(size_t axis, float val) const {
        HyperRectangle left = *this;
        HyperRectangle right = *this;
        left.max_bound[axis] = val;
        right.min_bound[axis] = val;
        return {left, right};
    }

    static HyperRectangle compute_bounding_box(const Dataset& points) {
        assert(!points.empty());
        size_t d = points[0].size();
        Point min_b = points[0];
        Point max_b = points[0];

        for (size_t i = 1; i < points.size(); ++i) {
            for (size_t j = 0; j < d; ++j) {
                if (points[i][j] < min_b[j]) min_b[j] = points[i][j];
                if (points[i][j] > max_b[j]) max_b[j] = points[i][j];
            }
        }
        return HyperRectangle(min_b, max_b);
    }
};

struct VortexNode {
    std::unique_ptr<VortexNode> left;
    std::unique_ptr<VortexNode> right;
    
    // Orthogonal split
    float split_val = 0.0f;
    uint16_t split_axis = 0;
    
    // Extension 5: Oblique bisector split
    bool is_oblique = false;
    Point oblique_normal;
    float oblique_offset = 0.0f;

    // Representative and multi-representative candidate bucket (Extension 6)
    int representative_idx = -1;
    std::vector<int> candidate_bucket;

    LeafType leaf_type = LeafType::INTERNAL;

    bool is_leaf() const {
        return leaf_type != LeafType::INTERNAL;
    }
};

inline bool is_box_contained_in_halfspace(const HyperRectangle& box,
                                          const Point& p_star,
                                          const Point& p_j,
                                          float norm_sq_star,
                                          float norm_sq_j) {
    size_t d = box.dim();
    float sum_max = 0.0f;
    float rhs = norm_sq_j - norm_sq_star;
    for (size_t k = 0; k < d; ++k) {
        float c_k = 2.0f * (p_j[k] - p_star[k]);
        float term1 = c_k * box.min_bound[k];
        float term2 = c_k * box.max_bound[k];
        sum_max += std::max(term1, term2);
    }
    return sum_max <= rhs;
}

} // namespace vortex

