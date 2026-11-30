#pragma once

#include "types.hpp"
#include <vector>
#include <random>
#include <algorithm>
#include <unordered_set>
#include <chrono>
#include <cassert>

namespace vortex {

struct Neighbor {
    int id = -1;
    float dist = std::numeric_limits<float>::infinity();

    bool operator<(const Neighbor& other) const {
        return dist < other.dist;
    }
};

class ProximityGraph {
public:
    std::vector<std::vector<int>> adj;
    double build_time_ms = 0.0;
    float nn_mean = 0.0f;
    float nn_std = 0.0f;

    ProximityGraph() = default;

    void clear() {
        adj.clear();
        adj.shrink_to_fit();
        nn_mean = 0.0f;
        nn_std = 0.0f;
    }

    void load_external(const Dataset& points,
                       const std::vector<std::vector<int>>& external_adj,
                       bool compute_nn_stats = false) {
        auto start = std::chrono::high_resolution_clock::now();
        size_t n = points.size();
        assert(external_adj.size() == n);
        adj = external_adj;
        nn_mean = 0.0f;
        nn_std = 0.0f;

        if (compute_nn_stats && n > 0) {
            std::vector<double> min_dists;
            min_dists.reserve(n);
            double sum_d = 0.0;
            for (size_t i = 0; i < n; ++i) {
                if (adj[i].empty()) continue;
                float best_sq = std::numeric_limits<float>::infinity();
                for (int nb : adj[i]) {
                    if (nb == static_cast<int>(i) || nb < 0 || static_cast<size_t>(nb) >= n) continue;
                    float d2 = dist_sq(points[i], points[nb]);
                    if (d2 < best_sq) {
                        best_sq = d2;
                    }
                }
                if (std::isfinite(best_sq)) {
                    double d = std::sqrt(static_cast<double>(best_sq));
                    min_dists.push_back(d);
                    sum_d += d;
                }
            }
            if (!min_dists.empty()) {
                double mean_d = sum_d / static_cast<double>(min_dists.size());
                double sum_sq = 0.0;
                for (double d : min_dists) {
                    double diff = d - mean_d;
                    sum_sq += diff * diff;
                }
                nn_mean = static_cast<float>(mean_d);
                nn_std = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(min_dists.size())));
            }
        }

        auto end = std::chrono::high_resolution_clock::now();
        build_time_ms = std::chrono::duration<double, std::milli>(end - start).count();
    }

    void build(const Dataset& points,
               size_t k_pool = 64,
               size_t max_degree = 24,
               size_t min_degree = 0,
               size_t nndescent_iters = 6,
               uint32_t seed = 42) {
        auto start = std::chrono::high_resolution_clock::now();
        size_t n = points.size();
        assert(n > 0);

        k_pool = std::min(k_pool, n - 1);
        max_degree = std::min(max_degree, n - 1);
        min_degree = std::min(min_degree, max_degree);

        // 1. Initialize random candidate pools for NN-Descent
        std::mt19937 rng(seed);
        std::vector<std::vector<Neighbor>> pools(n);

        for (size_t i = 0; i < n; ++i) {
            std::unordered_set<int> chosen;
            chosen.insert(static_cast<int>(i));
            pools[i].reserve(k_pool);

            while (pools[i].size() < k_pool) {
                int cand = rng() % n;
                if (chosen.insert(cand).second) {
                    float d = dist_l2(points[i], points[cand]);
                    pools[i].push_back({cand, d});
                }
            }
            std::sort(pools[i].begin(), pools[i].end());
        }

        // 2. NN-Descent iterations
        for (size_t iter = 0; iter < nndescent_iters; ++iter) {
            size_t updates = 0;

            for (size_t i = 0; i < n; ++i) {
                size_t pool_sz = pools[i].size();
                for (size_t u_idx = 0; u_idx < pool_sz; ++u_idx) {
                    int u = pools[i][u_idx].id;
                    for (size_t v_idx = u_idx + 1; v_idx < pool_sz; ++v_idx) {
                        int v = pools[i][v_idx].id;
                        if (u == v) continue;

                        float d_uv = dist_l2(points[u], points[v]);

                        updates += try_insert(pools[u], v, d_uv, k_pool);
                        updates += try_insert(pools[v], u, d_uv, k_pool);
                    }
                }
            }

            if (updates == 0) break;
        }

        // Compute 1-NN distance statistics from sorted NN-Descent pools before RNG pruning
        double sum_d = 0.0;
        size_t nn_count = 0;
        for (size_t i = 0; i < n; ++i) {
            if (!pools[i].empty()) {
                sum_d += static_cast<double>(pools[i][0].dist);
                ++nn_count;
            }
        }
        if (nn_count > 0) {
            double mean_d = sum_d / static_cast<double>(nn_count);
            double sum_sq = 0.0;
            for (size_t i = 0; i < n; ++i) {
                if (!pools[i].empty()) {
                    double diff = static_cast<double>(pools[i][0].dist) - mean_d;
                    sum_sq += diff * diff;
                }
            }
            nn_mean = static_cast<float>(mean_d);
            nn_std = static_cast<float>(std::sqrt(sum_sq / static_cast<double>(nn_count)));
        } else {
            nn_mean = 0.0f;
            nn_std = 0.0f;
        }

        // 3. RNG Angular Occlusion Pruning (Section 5.1, Eq. 23)
        // ||u - v||_2 < ||p - v||_2 rejects v
        adj.resize(n);
        for (size_t i = 0; i < n; ++i) {
            std::vector<int>& pruned = adj[i];
            pruned.reserve(max_degree);

            // Directly keep the first min_degree closest candidates without occlusion pruning
            size_t direct_count = std::min(min_degree, pools[i].size());
            for (size_t k = 0; k < direct_count; ++k) {
                pruned.push_back(pools[i][k].id);
            }

            // Occlusion pruning for remaining candidates
            for (size_t k = direct_count; k < pools[i].size(); ++k) {
                if (pruned.size() >= max_degree) break;
                int v = pools[i][k].id;
                float d_pv = pools[i][k].dist;
                bool occluded = false;

                for (int u : pruned) {
                    float d_uv = dist_l2(points[u], points[v]);
                    if (d_uv < d_pv) {
                        occluded = true;
                        break;
                    }
                }

                if (!occluded) {
                    pruned.push_back(v);
                }
            }
        }

        // 4. Symmetrization: ensure u in NG(v) <=> v in NG(u)
        std::vector<std::vector<int>> sym_adj = adj;
        for (size_t u = 0; u < n; ++u) {
            for (int v : adj[u]) {
                if (std::find(sym_adj[v].begin(), sym_adj[v].end(), static_cast<int>(u)) == sym_adj[v].end()) {
                    sym_adj[v].push_back(static_cast<int>(u));
                }
            }
        }

        // Cap symmetrized degree to at most 2 * max_degree to preserve sparsity
        size_t max_sym_degree = std::max(max_degree * 2, min_degree);
        for (size_t i = 0; i < n; ++i) {
            if (sym_adj[i].size() > max_sym_degree) {
                std::sort(sym_adj[i].begin(), sym_adj[i].end(),
                          [&points, i](int a, int b) {
                              return dist_sq(points[i], points[a]) < dist_sq(points[i], points[b]);
                          });
                sym_adj[i].resize(max_sym_degree);
            }
        }

        adj = std::move(sym_adj);

        auto end = std::chrono::high_resolution_clock::now();
        build_time_ms = std::chrono::duration<double, std::milli>(end - start).count();
    }

private:
    static size_t try_insert(std::vector<Neighbor>& pool, int new_id, float new_dist, size_t capacity) {
        for (const auto& nb : pool) {
            if (nb.id == new_id) return 0;
        }

        if (pool.size() < capacity) {
            Neighbor nb{new_id, new_dist};
            auto it = std::lower_bound(pool.begin(), pool.end(), nb);
            pool.insert(it, nb);
            return 1;
        } else if (new_dist < pool.back().dist) {
            pool.pop_back();
            Neighbor nb{new_id, new_dist};
            auto it = std::lower_bound(pool.begin(), pool.end(), nb);
            pool.insert(it, nb);
            return 1;
        }
        return 0;
    }
};

} // namespace vortex
