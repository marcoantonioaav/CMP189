#pragma once

#include "types.hpp"
#include <vector>
#include <random>
#include <algorithm>
#include <unordered_set>
#include <chrono>
#include <iostream>

namespace vbtree {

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

    ProximityGraph() = default;

    void clear() {
        adj.clear();
        adj.shrink_to_fit();
    }

    void build(const Dataset& points,
               size_t k_pool = 64,
               size_t max_degree = 24,
               size_t nndescent_iters = 6,
               uint32_t seed = 42) {
        auto start = std::chrono::high_resolution_clock::now();
        size_t n = points.size();
        assert(n > 0);

        k_pool = std::min(k_pool, n - 1);
        max_degree = std::min(max_degree, n - 1);

        // 1. Initialize random candidate pools for NN-Descent
        std::mt19937 rng(seed);
        std::vector<std::vector<Neighbor>> pools(n);

        for (size_t i = 0; i < n; ++i) {
            std::unordered_set<int> chosen;
            chosen.insert(static_cast<int>(i));
            pools[i].reserve(k_pool);

            // Random initialization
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
                // Examine pairs of neighbors in pool[i]
                size_t pool_sz = pools[i].size();
                for (size_t u_idx = 0; u_idx < pool_sz; ++u_idx) {
                    int u = pools[i][u_idx].id;
                    for (size_t v_idx = u_idx + 1; v_idx < pool_sz; ++v_idx) {
                        int v = pools[i][v_idx].id;
                        if (u == v) continue;

                        float d_uv = dist_l2(points[u], points[v]);

                        // Try updating u's pool with v
                        updates += try_insert(pools[u], v, d_uv, k_pool);
                        // Try updating v's pool with u
                        updates += try_insert(pools[v], u, d_uv, k_pool);
                    }
                }
            }

            if (updates == 0) break;
        }

        // 3. RNG Angular Occlusion Pruning (Equation 23)
        // ||u - v||_2 < ||p - v||_2 rejects v
        adj.resize(n);
        for (size_t i = 0; i < n; ++i) {
            std::vector<int>& pruned = adj[i];
            pruned.reserve(max_degree);

            for (const auto& cand : pools[i]) {
                int v = cand.id;
                float d_pv = cand.dist;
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
                    if (pruned.size() >= max_degree) break;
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
        size_t max_sym_degree = max_degree * 2;
        for (size_t i = 0; i < n; ++i) {
            if (sym_adj[i].size() > max_sym_degree) {
                // Sort by distance to points[i] and keep closest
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
            if (nb.id == new_id) return 0; // already present
        }

        if (pool.size() < capacity) {
            pool.push_back({new_id, new_dist});
            std::sort(pool.begin(), pool.end());
            return 1;
        } else if (new_dist < pool.back().dist) {
            pool.back() = {new_id, new_dist};
            std::sort(pool.begin(), pool.end());
            return 1;
        }
        return 0;
    }
};

} // namespace vbtree

