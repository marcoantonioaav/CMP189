#include "vortex/types.hpp"
#include "vortex/proximity_graph.hpp"
#include "vortex/vortex.hpp"
#include "vortex/flann_adapter.hpp"
#include "vortex/hcnng_adapter.hpp"
#include <iostream>
#include <cassert>
#include <random>

using namespace vortex;

void test_hyperrectangle() {
    Point min_b = {0.0f, 0.0f};
    Point max_b = {2.0f, 2.0f};
    HyperRectangle box(min_b, max_b);

    Point c = box.centroid();
    assert(std::abs(c[0] - 1.0f) < 1e-5f);
    assert(std::abs(c[1] - 1.0f) < 1e-5f);

    float diam = box.diameter();
    assert(std::abs(diam - std::sqrt(8.0f)) < 1e-5f);

    Point p_inside = {1.0f, 1.0f};
    assert(box.dist_sq_min(p_inside) == 0.0f);

    Point p_outside = {3.0f, 1.0f};
    assert(std::abs(box.dist_sq_min(p_outside) - 1.0f) < 1e-5f);

    auto [left, right] = box.split(0, 1.0f);
    assert(left.max_bound[0] == 1.0f);
    assert(right.min_bound[0] == 1.0f);

    std::cout << "[PASS] test_hyperrectangle\n";
}

void test_analytical_containment_theorem1() {
    // Two sites: p1 = (0, 0), p2 = (2, 0)
    // Bisector is x = 1.
    // Halfspace H_12 (closer to p1): x <= 1.
    Point p1 = {0.0f, 0.0f};
    Point p2 = {2.0f, 0.0f};
    float n1 = norm_sq(p1);
    float n2 = norm_sq(p2);

    // Box [0, 0.5] x [0, 0.5] is strictly in H_12
    HyperRectangle box_inside({0.0f, 0.0f}, {0.5f, 0.5f});
    assert(is_box_contained_in_halfspace(box_inside, p1, p2, n1, n2) == true);

    // Box [0, 1.5] x [0, 0.5] crosses bisector x = 1 -> not contained
    HyperRectangle box_cross({0.0f, 0.0f}, {1.5f, 0.5f});
    assert(is_box_contained_in_halfspace(box_cross, p1, p2, n1, n2) == false);

    // Box [1.2, 1.8] x [0, 0.5] is on the wrong side
    HyperRectangle box_outside({1.2f, 0.0f}, {1.8f, 0.5f});
    assert(is_box_contained_in_halfspace(box_outside, p1, p2, n1, n2) == false);

    std::cout << "[PASS] test_analytical_containment_theorem1\n";
}

void test_proximity_graph_rng() {
    Dataset pts = {
        {0.0f, 0.0f},
        {1.0f, 0.0f},
        {2.0f, 0.0f},
        {3.0f, 0.0f}
    };
    ProximityGraph g;
    // For 1D points on a line, RNG edges only connect adjacent points
    g.build(pts, 3, 2, 0, 4, 42);

    // Point 1 (at x=1) should connect to 0 and 2
    const auto& adj1 = g.adj[1];
    bool has0 = std::find(adj1.begin(), adj1.end(), 0) != adj1.end();
    bool has2 = std::find(adj1.begin(), adj1.end(), 2) != adj1.end();
    assert(has0 && has2);

    std::cout << "[PASS] test_proximity_graph_rng\n";
}

void test_vortex_end_to_end() {
    Dataset pts = {
        {0.1f, 0.1f},
        {0.9f, 0.1f},
        {0.1f, 0.9f},
        {0.9f, 0.9f}
    };

    VortexParams params;
    params.epsilon = 0.01f;
    params.max_depth = 16;
    params.k_pool = 3;
    params.max_degree = 3;
    params.min_degree = 3; // complete graph for 4 points
    params.enable_coalescing = true;
    params.enable_buckets = true;
    params.enable_variance_split = true;

    VortexIndex index;
    index.build(pts, params);

    assert(index.query({0.15f, 0.15f}) == 0);
    assert(index.query({0.85f, 0.15f}) == 1);
    assert(index.query({0.15f, 0.85f}) == 2);
    assert(index.query({0.85f, 0.85f}) == 3);

    const auto& stats = index.get_stats();
    assert(stats.leaf_nodes > 0);
    assert(stats.total_nodes > 0);

    std::cout << "[PASS] test_vortex_end_to_end\n";
}

void test_flann_kd_tree() {
    Dataset pts = {
        {0.1f, 0.1f},
        {0.9f, 0.1f},
        {0.1f, 0.9f},
        {0.9f, 0.9f}
    };

    FlannKDTree flann;
    flann.build(pts, 1);

    assert(flann.query({0.15f, 0.15f}, 32) == 0);
    assert(flann.query({0.85f, 0.15f}, 32) == 1);
    assert(flann.query({0.15f, 0.85f}, 32) == 2);
    assert(flann.query({0.85f, 0.85f}, 32) == 3);

    std::cout << "[PASS] test_flann_kd_tree\n";
}

void test_flann_kmeans_tree() {
    Dataset pts = {
        {0.1f, 0.1f},
        {0.9f, 0.1f},
        {0.1f, 0.9f},
        {0.9f, 0.9f}
    };

    FlannKMeansTree flann;
    flann.build(pts, 2, 5, 0.2f);

    assert(flann.query({0.15f, 0.15f}, 32) == 0);
    assert(flann.query({0.85f, 0.15f}, 32) == 1);
    assert(flann.query({0.15f, 0.85f}, 32) == 2);
    assert(flann.query({0.85f, 0.85f}, 32) == 3);

    std::cout << "[PASS] test_flann_kmeans_tree\n";
}

void test_vortex_variance_split() {
    // Points stretched along dimension 0, clustered along dimension 1
    Dataset pts = {
        {0.1f, 0.5f},
        {0.3f, 0.51f},
        {0.7f, 0.49f},
        {0.9f, 0.5f}
    };

    // 1. With variance split enabled (Extension 4)
    VortexParams params_var;
    params_var.epsilon = 0.01f;
    params_var.max_depth = 8;
    params_var.k_pool = 3;
    params_var.max_degree = 3;
    params_var.min_degree = 3;
    params_var.enable_variance_split = true;

    VortexIndex index_var;
    index_var.build(pts, params_var);
    assert(index_var.query({0.12f, 0.5f}) == 0);
    assert(index_var.query({0.88f, 0.5f}) == 3);

    // 2. With variance split disabled
    VortexParams params_no_var = params_var;
    params_no_var.enable_variance_split = false;

    VortexIndex index_no_var;
    index_no_var.build(pts, params_no_var);
    assert(index_no_var.query({0.12f, 0.5f}) == 0);
    assert(index_no_var.query({0.88f, 0.5f}) == 3);

    std::cout << "[PASS] test_vortex_variance_split\n";
}

void test_vortex_empty_box_exact_and_bucket_decoupling() {
    // Two points clustered in the bottom-left corner of [0, 1]^2:
    // Upper/right regions have |Pin| == 0 (empty boxes) but lie strictly inside p1's Voronoi cell.
    Dataset pts = {
        {0.05f, 0.05f},
        {0.15f, 0.05f}
    };

    VortexParams p_no_buckets;
    p_no_buckets.epsilon = 0.05f;
    p_no_buckets.max_depth = 10;
    p_no_buckets.k_pool = 1;
    p_no_buckets.max_degree = 1;
    p_no_buckets.min_degree = 1;
    p_no_buckets.enable_coalescing = false;
    p_no_buckets.enable_buckets = false;

    VortexIndex idx_no_buckets;
    idx_no_buckets.build(pts, p_no_buckets);
    const auto& s_no = idx_no_buckets.get_stats();

    assert(s_no.total_bucket_entries == 0);
    assert(s_no.exact_leaves >= 2);
    assert(idx_no_buckets.query({0.95f, 0.95f}) == 1);
    assert(idx_no_buckets.query({0.02f, 0.95f}) == 0);

    // Enabling buckets must NOT change tree structure / early stopping; it only enables candidate buckets at approximate leaves.
    VortexParams p_buckets = p_no_buckets;
    p_buckets.enable_buckets = true;

    VortexIndex idx_buckets;
    idx_buckets.build(pts, p_buckets);
    const auto& s_yes = idx_buckets.get_stats();

    assert(s_yes.exact_leaves == s_no.exact_leaves);
    assert(s_yes.approx_leaves == s_no.approx_leaves);
    assert(s_yes.max_depth == s_no.max_depth);
    assert(idx_buckets.query({0.95f, 0.95f}) == 1);
    assert(idx_buckets.query({0.02f, 0.95f}) == 0);

    std::cout << "[PASS] test_vortex_empty_box_exact_and_bucket_decoupling\n";
}

void test_vortex_auto_r_max_and_oob_coalescing() {
    // 2 tight clusters far apart in [0, 1]^2
    Dataset pts = {
        {0.10f, 0.10f}, {0.12f, 0.10f}, {0.10f, 0.12f}, {0.12f, 0.12f},
        {0.88f, 0.88f}, {0.90f, 0.88f}, {0.88f, 0.90f}, {0.90f, 0.90f}
    };

    VortexParams p;
    p.epsilon = 0.05f;
    p.max_depth = 12;
    p.k_pool = 4;
    p.max_degree = 4;
    p.min_degree = 2;
    p.r_max = -1.0f; // auto: nn_mean + 3 * nn_std
    p.enable_coalescing = true;
    p.enable_buckets = true;

    VortexIndex idx;
    idx.build(pts, p);
    const auto& st = idx.get_stats();

    // 1-NN distances are ~0.02 with near-zero std, so auto r_max should be ~0.02..0.03
    assert(st.effective_r_max > 0.0f && st.effective_r_max < 0.1f);
    assert(st.out_of_bounds_leaves > 0);
    // In-cluster queries still resolve accurately
    assert(idx.query({0.101f, 0.101f}) == 0);
    assert(idx.query({0.899f, 0.899f}) == 7);

    std::cout << "[PASS] test_vortex_auto_r_max_and_oob_coalescing\n";
}

void test_hcnng_and_vortex_from_graph() {
    auto pts = std::make_shared<Dataset>();
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);
    for (int i = 0; i < 64; ++i) {
        Point p(8);
        for (int j = 0; j < 8; ++j) p[j] = dist(rng);
        pts->push_back(std::move(p));
    }

    HcnngIndex hcnng;
    hcnng.build(pts, 16, 6, 3, 42);
    const auto& h_stats = hcnng.get_stats();
    assert(h_stats.num_points == 64);
    assert(h_stats.num_edges > 0);

    // 1. Build VORTEX reusing the HCNNG adjacency graph with auto r_max & enable_buckets=false
    VortexParams vparams;
    vparams.max_depth = 8;
    vparams.epsilon = 0.1f;
    vparams.r_max = -1.0f; // auto
    vparams.enable_buckets = false;
    vparams.enable_coalescing = true;
    vparams.enable_anchor_pstar = false;

    VortexIndex vtx;
    vtx.build_from_graph(*pts, hcnng.get_adj(), vparams);
    const auto& v_stats = vtx.get_stats();
    assert(v_stats.total_nodes > 0);
    assert(v_stats.total_bucket_entries == 0);
    assert(v_stats.effective_r_max > 0.0f);

    // 2. Query HCNNG seeded by VORTEX & random seed on exact point match
    Point q = (*pts)[10];
    int vtx_seed = vtx.query(q);
    auto res_vtx = hcnng.search(q, 5, 32, vtx_seed);
    auto res_rng = hcnng.search(q, 5, 32, -1);
    assert(res_vtx.indices.size() == 5);
    assert(res_rng.indices.size() == 5);
    assert(res_vtx.dist_computations > 0 && res_vtx.dist_computations <= 32);
    // Point 10 itself should be the exact nearest neighbor (first element)
    assert(res_vtx.indices[0] == 10);

    // 3. Save & reload graph via .ivecs cache format
    const std::string tmp_graph_path = "/tmp/vortex_test_hcnng.ivecs";
    assert(hcnng.save_graph(tmp_graph_path) == true);
    HcnngIndex loaded_hcnng;
    assert(loaded_hcnng.load_graph(pts, tmp_graph_path) == true);
    assert(loaded_hcnng.get_stats().num_edges == h_stats.num_edges);
    assert(loaded_hcnng.get_adj() == hcnng.get_adj());
    auto res_loaded = loaded_hcnng.search(q, 5, 32, vtx_seed);
    assert(res_loaded.indices == res_vtx.indices);
    std::remove(tmp_graph_path.c_str());

    std::cout << "[PASS] test_hcnng_and_vortex_from_graph\n";
}

void test_vortex_anchor_pstar() {
    // Cluster in bottom-left corner + distant points in opposite corners so empty
    // sub-boxes drift p_star away from the last non-empty ancestor anchor.
    Dataset pts = {
        {0.05f, 0.05f},
        {0.15f, 0.15f},
        {0.48f, 0.48f},
        {0.90f, 0.90f},
        {0.92f, 0.10f}
    };
    std::vector<std::vector<int>> adj = {
        {1, 2},
        {0, 2},
        {0, 1, 3, 4},
        {2, 4},
        {2, 3}
    };

    VortexParams p_no_anchor;
    p_no_anchor.epsilon = 1e-4f;
    p_no_anchor.max_depth = 4;
    p_no_anchor.max_degree = 4;
    p_no_anchor.enable_coalescing = false;
    p_no_anchor.enable_buckets = false;
    p_no_anchor.enable_anchor_pstar = false;

    VortexIndex idx_no_anchor;
    idx_no_anchor.build_from_graph(pts, adj, p_no_anchor);
    assert(idx_no_anchor.get_stats().total_bucket_entries == 0);

    VortexParams p_anchor = p_no_anchor;
    p_anchor.enable_anchor_pstar = true;
    VortexIndex idx_anchor;
    idx_anchor.build_from_graph(pts, adj, p_anchor);
    const auto& st_anchor = idx_anchor.get_stats();
    assert(st_anchor.total_bucket_entries > 0);
    // When buckets=False and anchor != p_star, each distinct empty leaf adds 2 entries (0 if anchor == p_star)
    assert(st_anchor.total_bucket_entries % 2 == 0);
    assert(st_anchor.total_bucket_entries <= st_anchor.approx_leaves * 2);

    // Every query should be at least as close under anchor_pstar as without it when p_star drifted
    Point q_near_origin = {0.06f, 0.06f};
    assert(idx_anchor.query(q_near_origin) == 0);
    Point q_corner = {0.91f, 0.91f};
    assert(idx_anchor.query(q_corner) == 3);

    // With both enable_buckets=true and enable_anchor_pstar=true, queries remain accurate
    VortexParams p_both = p_anchor;
    p_both.enable_buckets = true;
    VortexIndex idx_both;
    idx_both.build_from_graph(pts, adj, p_both);
    assert(idx_both.get_stats().total_bucket_entries >= st_anchor.total_bucket_entries);
    assert(idx_both.query(q_near_origin) == 0);
    assert(idx_both.query(q_corner) == 3);

    std::cout << "[PASS] test_vortex_anchor_pstar\n";
}

int main() {
    std::cout << "Running VORTEX C++ unit tests...\n";
    test_hyperrectangle();
    test_analytical_containment_theorem1();
    test_proximity_graph_rng();
    test_vortex_end_to_end();
    test_vortex_variance_split();
    test_vortex_empty_box_exact_and_bucket_decoupling();
    test_vortex_auto_r_max_and_oob_coalescing();
    test_hcnng_and_vortex_from_graph();
    test_vortex_anchor_pstar();
    test_flann_kd_tree();
    test_flann_kmeans_tree();
    std::cout << "All VORTEX C++ unit tests PASSED!\n";
    return 0;
}

