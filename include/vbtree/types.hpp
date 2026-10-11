#pragma once

#include <vector>
#include <cmath>
#include <algorithm>
#include <cassert>
#include <limits>
#include <iostream>

namespace vbtree {

using Point = std::vector<float>;
using Dataset = std::vector<Point>;

inline float dist_sq(const Point& a, const Point& b) {
    assert(a.size() == b.size());
    float sum = 0.0f;
    for (size_t k = 0; k < a.size(); ++k) {
        float diff = a[k] - b[k];
        sum += diff * diff;
    }
    return sum;
}

inline float dist_l2(const Point& a, const Point& b) {
    return std::sqrt(dist_sq(a, b));
}

inline float norm_sq(const Point& p) {
    float sum = 0.0f;
    for (float val : p) {
        sum += val * val;
    }
    return sum;
}

struct HyperRectangle {
    Point min_bound;
    Point max_bound;

    HyperRectangle() = default;

    HyperRectangle(Point min_b, Point max_b)
        : min_bound(std::move(min_b)), max_bound(std::move(max_b)) {
        assert(min_bound.size() == max_bound.size());
    }

    size_t dim() const {
        return min_bound.size();
    }

    Point centroid() const {
        Point c(dim());
        for (size_t k = 0; k < dim(); ++k) {
            c[k] = 0.5f * (min_bound[k] + max_bound[k]);
        }
        return c;
    }

    float diameter_sq() const {
        float sum = 0.0f;
        for (size_t k = 0; k < dim(); ++k) {
            float d = max_bound[k] - min_bound[k];
            sum += d * d;
        }
        return sum;
    }

    float diameter() const {
        return std::sqrt(diameter_sq());
    }

    bool contains(const Point& p) const {
        for (size_t k = 0; k < dim(); ++k) {
            if (p[k] < min_bound[k] || p[k] > max_bound[k]) {
                return false;
            }
        }
        return true;
    }

    void clamp(Point& p) const {
        assert(p.size() == dim());
        for (size_t k = 0; k < dim(); ++k) {
            p[k] = std::clamp(p[k], min_bound[k], max_bound[k]);
        }
    }

    Point clamped(const Point& p) const {
        Point res = p;
        clamp(res);
        return res;
    }

    std::pair<HyperRectangle, HyperRectangle> split(size_t axis, float split_val) const {
        assert(axis < dim());
        assert(split_val >= min_bound[axis] && split_val <= max_bound[axis]);

        HyperRectangle left = *this;
        HyperRectangle right = *this;

        left.max_bound[axis] = split_val;
        right.min_bound[axis] = split_val;

        return {std::move(left), std::move(right)};
    }

    // Extremal distances between box and external site p (Definition 3)
    float dist_sq_min(const Point& p) const {
        assert(p.size() == dim());
        float sum = 0.0f;
        for (size_t k = 0; k < dim(); ++k) {
            float delta = 0.0f;
            if (p[k] < min_bound[k]) {
                delta = min_bound[k] - p[k];
            } else if (p[k] > max_bound[k]) {
                delta = p[k] - max_bound[k];
            }
            sum += delta * delta;
        }
        return sum;
    }

    float dist_sq_max(const Point& p) const {
        assert(p.size() == dim());
        float sum = 0.0f;
        for (size_t k = 0; k < dim(); ++k) {
            float d1 = (min_bound[k] - p[k]) * (min_bound[k] - p[k]);
            float d2 = (max_bound[k] - p[k]) * (max_bound[k] - p[k]);
            sum += std::max(d1, d2);
        }
        return sum;
    }

    static HyperRectangle compute_bounding_box(const Dataset& points) {
        assert(!points.empty());
        size_t d = points[0].size();
        Point min_b(d, std::numeric_limits<float>::infinity());
        Point max_b(d, -std::numeric_limits<float>::infinity());

        for (const auto& p : points) {
            assert(p.size() == d);
            for (size_t k = 0; k < d; ++k) {
                if (p[k] < min_b[k]) min_b[k] = p[k];
                if (p[k] > max_b[k]) max_b[k] = p[k];
            }
        }
        return HyperRectangle(std::move(min_b), std::move(max_b));
    }
};

// Analytical Containment Test (Theorem 1)
// Checks if box R is contained within halfspace Hij: 2(pj - pi)^T x <= ||pj||^2 - ||pi||^2
inline bool is_box_contained_in_halfspace(const HyperRectangle& R,
                                          const Point& pi,
                                          const Point& pj,
                                          float norm_sq_pi,
                                          float norm_sq_pj) {
    size_t d = R.dim();
    float max_linear_val = 0.0f;
    float rhs = norm_sq_pj - norm_sq_pi;

    for (size_t k = 0; k < d; ++k) {
        float c_k = 2.0f * (pj[k] - pi[k]);
        if (c_k >= 0.0f) {
            max_linear_val += c_k * R.max_bound[k];
        } else {
            max_linear_val += c_k * R.min_bound[k];
        }
    }
    // Allow slight numerical tolerance for floating-point inaccuracies
    return max_linear_val <= rhs + 1e-6f;
}

} // namespace vbtree

