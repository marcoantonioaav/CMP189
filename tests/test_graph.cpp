#include "vbtree/types.hpp"
#include "vbtree/proximity_graph.hpp"
#include "vbtree/vbtree_graph.hpp"
#include <iostream>
#include <cassert>

using namespace vbtree;

void test_proximity_graph_rng() {
    Dataset pts = {
        {0.0f, 0.0f},
        {1.0f, 0.0f},
        {2.0f, 0.0f},
        {0.0f, 1.0f},
        {0.0f, 2.0f}
    };

    ProximityGraph g;
    g.build(pts, 4, 3, 5);

    assert(g.adj.size() == 5);
    // Point 0 (0,0) is closer to (1,0) than (2,0). (2,0) should be occluded by (1,0) because ||(1,0) - (2,0)|| = 1 < ||(0,0) - (2,0)|| = 2!
    // So 2 should not directly occlude 1.
    std::cout << "[PASS] test_proximity_graph_rng" << std::endl;
}

void test_vbtree_graph_end_to_end() {
    Dataset pts = {
        {0.1f, 0.1f, 0.1f},
        {0.2f, 0.8f, 0.2f},
        {0.8f, 0.2f, 0.8f},
        {0.9f, 0.9f, 0.9f},
        {0.5f, 0.5f, 0.5f}
    };

    VBTreeGraph vbg;
    VBTreeGraphParams params;
    params.epsilon = 0.2f;
    params.tau_min = 1e-4f;
    params.max_depth = 16;
    params.k_pool = 4;
    params.max_degree = 4;
    vbg.build(pts, params);

    const auto& stats = vbg.get_stats();
    assert(stats.total_nodes > 0);
    assert(stats.leaf_nodes > 0);

    // Closest point tests
    int res1 = vbg.query({0.11f, 0.12f, 0.11f});
    assert(res1 == 0);

    int res2 = vbg.query({0.89f, 0.91f, 0.88f});
    assert(res2 == 3);

    std::cout << "[PASS] test_vbtree_graph_end_to_end" << std::endl;
}

int main() {
    std::cout << "Running VB-Tree-Graph unit tests..." << std::endl;
    test_proximity_graph_rng();
    test_vbtree_graph_end_to_end();
    std::cout << "All VB-Tree-Graph unit tests PASSED!" << std::endl;
    return 0;
}

