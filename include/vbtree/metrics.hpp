#pragma once

#include "types.hpp"
#include <vector>
#include <chrono>
#include <algorithm>

namespace vbtree {

struct BenchmarkMetrics {
    double build_time_ms = 0.0;
    double query_total_time_ms = 0.0;
    double qps = 0.0;
    double avg_latency_us = 0.0;
    double recall_at_1 = 0.0;
    
    // Theoretical bound checks (Theorem 2)
    size_t bound_violations = 0;
    double max_bound_ratio = 0.0; // (d_found - d_opt) / (epsilon * d_opt + tau_min)
    double max_relative_error = 0.0; // (d_found - d_opt) / (d_opt + 1e-9)
};

inline int brute_force_knn(const Dataset& points, const Point& q) {
    int best_idx = -1;
    float min_d2 = std::numeric_limits<float>::infinity();
    for (size_t i = 0; i < points.size(); ++i) {
        float d2 = dist_sq(q, points[i]);
        if (d2 < min_d2) {
            min_d2 = d2;
            best_idx = static_cast<int>(i);
        }
    }
    return best_idx;
}

inline std::vector<int> compute_ground_truth(const Dataset& points, const Dataset& queries) {
    std::vector<int> gt(queries.size());
    for (size_t i = 0; i < queries.size(); ++i) {
        gt[i] = brute_force_knn(points, queries[i]);
    }
    return gt;
}

inline BenchmarkMetrics evaluate_predictions(const Dataset& points,
                                             const Dataset& queries,
                                             const std::vector<int>& predictions,
                                             const std::vector<int>& ground_truth,
                                             float epsilon,
                                             float tau_min,
                                             double query_time_ms) {
    BenchmarkMetrics m;
    m.query_total_time_ms = query_time_ms;
    size_t n_queries = queries.size();

    if (query_time_ms > 0.0) {
        m.qps = (static_cast<double>(n_queries) / query_time_ms) * 1000.0;
        m.avg_latency_us = (query_time_ms * 1000.0) / static_cast<double>(n_queries);
    }

    size_t correct_hits = 0;
    for (size_t i = 0; i < n_queries; ++i) {
        int pred = predictions[i];
        int opt = ground_truth[i];

        float d_opt = dist_l2(queries[i], points[opt]);
        float d_pred = dist_l2(queries[i], points[pred]);

        // Exact match or equidistant neighbor
        if (pred == opt || std::abs(d_pred - d_opt) <= 1e-5f) {
            correct_hits++;
        }

        float excess = d_pred - d_opt;
        float allowed = epsilon * d_opt + tau_min;

        if (d_opt > 1e-7f) {
            double rel_err = static_cast<double>(excess) / d_opt;
            if (rel_err > m.max_relative_error) {
                m.max_relative_error = rel_err;
            }
        }

        double ratio = static_cast<double>(excess) / std::max(1e-7f, allowed);
        if (ratio > m.max_bound_ratio) {
            m.max_bound_ratio = ratio;
        }

        // Check if condition d_pred <= (1 + epsilon)*d_opt + tau_min is violated
        if (d_pred > (1.0f + epsilon) * d_opt + tau_min + 1e-5f) {
            m.bound_violations++;
        }
    }

    m.recall_at_1 = static_cast<double>(correct_hits) / n_queries;
    return m;
}

} // namespace vbtree

