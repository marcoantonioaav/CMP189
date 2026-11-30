#pragma once

#include "types.hpp"
#include <algorithm>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <memory>
#include <numeric>
#include <queue>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#else
#include <mutex>
#endif

namespace vortex {

struct HcnngStats {
    size_t num_points = 0;
    size_t dim = 0;
    size_t num_edges = 0;
    size_t max_degree = 0;
    size_t min_degree = 0;
    double avg_degree = 0.0;
    double std_degree = 0.0;
    double build_time_ms = 0.0;
};

struct HcnngSearchResult {
    std::vector<int> indices;
    size_t dist_computations = 0;
};

/**
 * Faithful C++ implementation of HCNNG (Hierarchical Clustering-based Nearest Neighbor Graphs)
 * matching third_party/hcnng (Muñoz et al., Pattern Recognition 2019), extended with:
 * - Explicit entry-point parameter (entry_idx < 0 => random seed, >= 0 => external tree seed).
 * - Shared std::shared_ptr<const Dataset> storage to avoid copying large datasets (e.g. GIST1M).
 * - Zero-allocation visit-tag tracking during search.
 */
class HcnngIndex {
public:
    HcnngIndex() = default;

    void build(std::shared_ptr<const Dataset> points,
               int min_cluster_size = 1000,
               int num_trees = 20,
               int max_mst_degree = 3,
               uint32_t seed = 42) {
        auto start_t = std::chrono::high_resolution_clock::now();
        points_ = std::move(points);
        assert(points_ && !points_->empty());

        const int n = static_cast<int>(points_->size());
        const size_t dim = (*points_)[0].size();
        min_cluster_size = std::max(2, min_cluster_size);
        num_trees = std::max(1, num_trees);

        struct WeightedEdge {
            int v1 = -1;
            int v2 = -1;
            float weight = 0.0f;
            bool operator<(const WeightedEdge& other) const {
                return weight < other.weight;
            }
        };

        std::vector<std::vector<WeightedEdge>> graph(n);
        for (int i = 0; i < n; ++i) {
            graph[i].reserve(static_cast<size_t>(max_mst_degree) * static_cast<size_t>(num_trees));
        }

#ifdef _OPENMP
        std::vector<omp_lock_t> locks(n);
        for (int i = 0; i < n; ++i) {
            omp_init_lock(&locks[i]);
        }
#else
        std::vector<std::mutex> locks(n);
#endif

        auto lock_node = [&](int u) {
#ifdef _OPENMP
            omp_set_lock(&locks[u]);
#else
            locks[u].lock();
#endif
        };
        auto unlock_node = [&](int u) {
#ifdef _OPENMP
            omp_unset_lock(&locks[u]);
#else
            locks[u].unlock();
#endif
        };

        struct DisjointSet {
            std::vector<int> parent;
            std::vector<int> rank;
            explicit DisjointSet(int count) : parent(count), rank(count, 0) {
                std::iota(parent.begin(), parent.end(), 0);
            }
            int find(int x) {
                if (parent[x] != x) {
                    parent[x] = find(parent[x]);
                }
                return parent[x];
            }
            void unite(int x, int y) {
                int rx = find(x);
                int ry = find(y);
                if (rx == ry) return;
                if (rank[rx] < rank[ry]) {
                    parent[rx] = ry;
                } else {
                    parent[ry] = rx;
                    if (rank[rx] == rank[ry]) rank[rx]++;
                }
            }
        };

        auto has_neighbor = [](int u, const std::vector<WeightedEdge>& neigh) -> bool {
            for (const auto& e : neigh) {
                if (e.v2 == u) return true;
            }
            return false;
        };

        const Dataset& pts = *points_;

        auto create_exact_mst = [&](const int* idx_points, int left, int right) {
            int sub_n = right - left + 1;
            std::vector<WeightedEdge> edges;
            if (sub_n <= 1) return std::vector<std::vector<WeightedEdge>>(sub_n);
            edges.reserve(static_cast<size_t>(sub_n) * static_cast<size_t>(sub_n - 1) / 2);
            for (int i = 0; i < sub_n; ++i) {
                const Point& pi = pts[idx_points[left + i]];
                for (int j = i + 1; j < sub_n; ++j) {
                    float d = dist_sq(pi, pts[idx_points[left + j]]);
                    edges.push_back({i, j, d});
                }
            }
            std::sort(edges.begin(), edges.end());
            std::vector<std::vector<WeightedEdge>> mst(sub_n);
            DisjointSet dsu(sub_n);
            for (const auto& e : edges) {
                if (dsu.find(e.v1) != dsu.find(e.v2) &&
                    static_cast<int>(mst[e.v1].size()) < max_mst_degree &&
                    static_cast<int>(mst[e.v2].size()) < max_mst_degree) {
                    mst[e.v1].push_back({e.v1, e.v2, e.weight});
                    mst[e.v2].push_back({e.v2, e.v1, e.weight});
                    dsu.unite(e.v1, e.v2);
                }
            }
            return mst;
        };

        // Recursive balanced 2-pivot hierarchical clustering (faithful to hcnng.cpp::create_clusters)
        auto run_cluster_tree = [&](int tree_id) {
            std::mt19937 rng(seed + static_cast<uint32_t>(tree_id) * 2654435761u);
            std::vector<int> idx_points(n);
            std::iota(idx_points.begin(), idx_points.end(), 0);
            std::vector<uint32_t> taken_tag(n, 0);
            uint32_t cur_tag = 0;

            auto recurse = [&](auto& self, int left, int right) -> void {
                int num_points = right - left + 1;
                if (num_points < min_cluster_size) {
                    auto mst = create_exact_mst(idx_points.data(), left, right);
                    for (int i = 0; i < num_points; ++i) {
                        int u_global = idx_points[left + i];
                        if (mst[i].empty()) continue;
                        lock_node(u_global);
                        for (const auto& e : mst[i]) {
                            int v_global = idx_points[left + e.v2];
                            if (!has_neighbor(v_global, graph[u_global])) {
                                graph[u_global].push_back({u_global, v_global, e.weight});
                            }
                        }
                        unlock_node(u_global);
                    }
                    return;
                }

                std::uniform_int_distribution<int> pick_dist(left, right);
                int x = pick_dist(rng);
                int y = pick_dist(rng);
                while (y == x) y = pick_dist(rng);

                int pivot_x = idx_points[x];
                int pivot_y = idx_points[y];

                std::vector<std::pair<float, int>> dx(num_points);
                std::vector<std::pair<float, int>> dy(num_points);
                for (int i = 0; i < num_points; ++i) {
                    int id = idx_points[left + i];
                    dx[i] = {dist_sq(pts[pivot_x], pts[id]), id};
                    dy[i] = {dist_sq(pts[pivot_y], pts[id]), id};
                }
                std::sort(dx.begin(), dx.end());
                std::sort(dy.begin(), dy.end());

                ++cur_tag;
                if (cur_tag == 0) {
                    std::fill(taken_tag.begin(), taken_tag.end(), 0);
                    cur_tag = 1;
                }

                int i = 0, j = 0;
                int turn = std::uniform_int_distribution<int>(0, 1)(rng);
                int p = left;
                int q = right;
                while (i < num_points || j < num_points) {
                    if (turn == 0) {
                        if (i < num_points) {
                            int cand = dx[i].second;
                            if (taken_tag[cand] != cur_tag) {
                                idx_points[p++] = cand;
                                taken_tag[cand] = cur_tag;
                                turn = 1;
                            }
                            ++i;
                        } else {
                            turn = 1;
                        }
                    } else {
                        if (j < num_points) {
                            int cand = dy[j].second;
                            if (taken_tag[cand] != cur_tag) {
                                idx_points[q--] = cand;
                                taken_tag[cand] = cur_tag;
                                turn = 0;
                            }
                            ++j;
                        } else {
                            turn = 0;
                        }
                    }
                }

                std::vector<std::pair<float, int>>().swap(dx);
                std::vector<std::pair<float, int>>().swap(dy);

                self(self, left, p - 1);
                self(self, p, right);
            };

            recurse(recurse, 0, n - 1);
        };

#ifdef _OPENMP
        #pragma omp parallel for schedule(dynamic)
        for (int t = 0; t < num_trees; ++t) {
            run_cluster_tree(t);
        }
        for (int i = 0; i < n; ++i) {
            omp_destroy_lock(&locks[i]);
        }
#else
        for (int t = 0; t < num_trees; ++t) {
            run_cluster_tree(t);
        }
#endif

        // Sort adjacency lists by edge weight and convert to compact int AdjList
        adj_.assign(n, {});
#ifdef _OPENMP
        #pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            std::sort(graph[i].begin(), graph[i].end());
            adj_[i].resize(graph[i].size());
            for (size_t j = 0; j < graph[i].size(); ++j) {
                adj_[i][j] = graph[i][j].v2;
            }
            std::vector<WeightedEdge>().swap(graph[i]);
        }

        auto end_t = std::chrono::high_resolution_clock::now();
        collect_graph_stats(static_cast<size_t>(n), dim, std::chrono::duration<double, std::milli>(end_t - start_t).count());
    }

    /**
     * Persists adjacency lists in upstream jalvarm/hcnng binary .ivecs format
     * (int32 degree followed by degree int32 neighbor IDs per node).
     */
    bool save_graph(const std::string& path) const {
        if (adj_.empty()) return false;
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        if (!out.is_open()) return false;

        for (const auto& nbrs : adj_) {
            int32_t deg = static_cast<int32_t>(nbrs.size());
            out.write(reinterpret_cast<const char*>(&deg), sizeof(int32_t));
            if (deg > 0) {
                std::vector<int32_t> buf(nbrs.begin(), nbrs.end());
                out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(deg) * sizeof(int32_t));
            }
        }
        return out.good();
    }

    /**
     * Loads an .ivecs adjacency graph and binds it to an existing Dataset pointer.
     */
    bool load_graph(std::shared_ptr<const Dataset> points, const std::string& path) {
        if (!points || points->empty()) return false;
        std::ifstream in(path, std::ios::binary);
        if (!in.is_open()) return false;

        const size_t n = points->size();
        const size_t dim = (*points)[0].size();
        auto start_t = std::chrono::high_resolution_clock::now();

        std::vector<std::vector<int>> loaded(n);
        for (size_t i = 0; i < n; ++i) {
            int32_t deg = 0;
            if (!in.read(reinterpret_cast<char*>(&deg), sizeof(int32_t))) return false;
            if (deg < 0 || static_cast<size_t>(deg) > n) return false;
            loaded[i].reserve(static_cast<size_t>(deg));
            if (deg > 0) {
                std::vector<int32_t> buf(static_cast<size_t>(deg));
                if (!in.read(reinterpret_cast<char*>(buf.data()), static_cast<std::streamsize>(deg) * sizeof(int32_t))) {
                    return false;
                }
                for (int32_t nb : buf) {
                    if (nb >= 0 && static_cast<size_t>(nb) < n && nb != static_cast<int32_t>(i)) {
                        loaded[i].push_back(static_cast<int>(nb));
                    }
                }
            }
        }
        // Ensure EOF reached cleanly (no extra nodes from mismatched dataset scale)
        int32_t trailing = 0;
        if (in.read(reinterpret_cast<char*>(&trailing), sizeof(int32_t))) {
            return false;
        }

        points_ = std::move(points);
        adj_ = std::move(loaded);
        auto end_t = std::chrono::high_resolution_clock::now();
        collect_graph_stats(n, dim, std::chrono::duration<double, std::milli>(end_t - start_t).count());
        return true;
    }

    /**
     * Faithful implementation of search.cpp::search_KNN.
     * Supports external visit_tags/cur_tag for zero-allocation batch evaluation.
     */
    HcnngSearchResult search_with_tags(const Point& query,
                                       int k,
                                       int max_calc,
                                       int entry_idx,
                                       std::vector<uint32_t>& visit_tags,
                                       uint32_t& cur_tag) const {
        assert(points_ && !adj_.empty());
        const size_t n = points_->size();
        assert(entry_idx >= 0 && static_cast<size_t>(entry_idx) < n);
        assert(max_calc >= 1);

        ++cur_tag;
        if (cur_tag == 0) {
            std::fill(visit_tags.begin(), visit_tags.end(), 0);
            cur_tag = 1;
        }

        const Dataset& pts = *points_;
        int calc_left = max_calc - 1;
        visit_tags[entry_idx] = cur_tag;

        // Min-heap for graph traversal (-dist_sq, id) and max-heap for top-k (dist_sq, id)
        using Pair = std::pair<float, int>;
        std::priority_queue<Pair> q;
        std::priority_queue<Pair> knn;

        float d0 = dist_sq(pts[entry_idx], query);
        q.push({-d0, entry_idx});
        knn.push({d0, entry_idx});
        if (static_cast<int>(knn.size()) > k) {
            knn.pop();
        }

        while (!q.empty() && calc_left > 0) {
            auto [neg_d, v] = q.top();
            (void)neg_d;
            q.pop();

            for (int u : adj_[v]) {
                if (calc_left <= 0) break;
                if (visit_tags[u] == cur_tag) continue;
                visit_tags[u] = cur_tag;

                float d = dist_sq(pts[u], query);
                --calc_left;
                q.push({-d, u});
                knn.push({d, u});
                if (static_cast<int>(knn.size()) > k) {
                    knn.pop();
                }
            }
        }

        HcnngSearchResult res;
        res.dist_computations = static_cast<size_t>(max_calc - calc_left);
        res.indices.reserve(knn.size());
        while (!knn.empty()) {
            res.indices.push_back(knn.top().second);
            knn.pop();
        }
        std::reverse(res.indices.begin(), res.indices.end());
        return res;
    }

    HcnngSearchResult search(const Point& query, int k = 100, int max_calc = 300, int entry_idx = -1, uint32_t seed = 1337) const {
        assert(points_ && !points_->empty());
        if (entry_idx < 0) {
            std::mt19937 rng(seed);
            entry_idx = std::uniform_int_distribution<int>(0, static_cast<int>(points_->size()) - 1)(rng);
        }
        std::vector<uint32_t> visit_tags(points_->size(), 0);
        uint32_t cur_tag = 0;
        return search_with_tags(query, k, max_calc, entry_idx, visit_tags, cur_tag);
    }

    const std::vector<std::vector<int>>& get_adj() const {
        return adj_;
    }

    const HcnngStats& get_stats() const {
        return stats_;
    }

    const Dataset& get_dataset() const {
        assert(points_);
        return *points_;
    }

    std::shared_ptr<const Dataset> get_dataset_ptr() const {
        return points_;
    }

private:
    void collect_graph_stats(size_t n, size_t dim, double elapsed_ms) {
        stats_ = HcnngStats{};
        stats_.num_points = n;
        stats_.dim = dim;
        stats_.build_time_ms = elapsed_ms;

        if (n == 0 || adj_.empty()) return;

        size_t deg_sum = 0;
        size_t min_deg = std::numeric_limits<size_t>::max();
        size_t max_deg = 0;
        for (const auto& nbrs : adj_) {
            const size_t d = nbrs.size();
            deg_sum += d;
            if (d < min_deg) min_deg = d;
            if (d > max_deg) max_deg = d;
        }
        const double mean_deg = static_cast<double>(deg_sum) / static_cast<double>(n);
        double var_sum = 0.0;
        for (const auto& nbrs : adj_) {
            const double diff = static_cast<double>(nbrs.size()) - mean_deg;
            var_sum += diff * diff;
        }

        stats_.num_edges = deg_sum / 2;
        stats_.min_degree = min_deg;
        stats_.max_degree = max_deg;
        stats_.avg_degree = mean_deg;
        stats_.std_degree = std::sqrt(var_sum / static_cast<double>(n));
    }

    std::shared_ptr<const Dataset> points_;
    std::vector<std::vector<int>> adj_;
    HcnngStats stats_;
};

} // namespace vortex
