#include "vbtree/types.hpp"
#include "vbtree/vbtree.hpp"
#include "vbtree/metrics.hpp"
#include <iostream>
#include <cassert>

using namespace vbtree;

void test_hyperrectangle() {
    HyperRectangle box({0.0f, 0.0f}, {2.0f, 4.0f});
    assert(box.dim() == 2);
    
    Point c = box.centroid();
    assert(std::abs(c[0] - 1.0f) < 1e-6f);
    assert(std::abs(c[1] - 2.0f) < 1e-6f);

    float d2 = box.diameter_sq();
    // 2^2 + 4^2 = 20
    assert(std::abs(d2 - 20.0f) < 1e-6f);

    Point in_pt = {1.0f, 1.0f};
    assert(box.contains(in_pt));

    Point out_pt = {3.0f, -1.0f};
    assert(!box.contains(out_pt));

    Point clamped = box.clamped(out_pt);
    assert(std::abs(clamped[0] - 2.0f) < 1e-6f);
    assert(std::abs(clamped[1] - 0.0f) < 1e-6f);

    auto [left, right] = box.split(1, 2.0f);
    assert(std::abs(left.max_bound[1] - 2.0f) < 1e-6f);
    assert(std::abs(right.min_bound[1] - 2.0f) < 1e-6f);

    std::cout << "[PASS] test_hyperrectangle" << std::endl;
}

void test_analytical_containment_theorem1() {
    // p1 = (0, 0), p2 = (2, 0)
    // Bisector is x = 1. Halfspace H12 is x <= 1.
    Point p1 = {0.0f, 0.0f};
    Point p2 = {2.0f, 0.0f};
    float norm_sq1 = norm_sq(p1);
    float norm_sq2 = norm_sq(p2);

    // Box strictly inside x <= 1
    HyperRectangle box_inside({0.1f, -0.5f}, {0.8f, 0.5f});
    bool res1 = is_box_contained_in_halfspace(box_inside, p1, p2, norm_sq1, norm_sq2);
    assert(res1 == true);

    // Box crossing x = 1
    HyperRectangle box_crossing({0.5f, -0.5f}, {1.5f, 0.5f});
    bool res2 = is_box_contained_in_halfspace(box_crossing, p1, p2, norm_sq1, norm_sq2);
    assert(res2 == false);

    // Box strictly outside x <= 1 (inside x > 1)
    HyperRectangle box_outside({1.2f, -0.5f}, {1.8f, 0.5f});
    bool res3 = is_box_contained_in_halfspace(box_outside, p1, p2, norm_sq1, norm_sq2);
    assert(res3 == false);

    // For p2, box_outside is inside H21: 2(p1 - p2)^T x <= ||p1||^2 - ||p2||^2 => -4x <= -4 => x >= 1
    bool res4 = is_box_contained_in_halfspace(box_outside, p2, p1, norm_sq2, norm_sq1);
    assert(res4 == true);

    std::cout << "[PASS] test_analytical_containment_theorem1" << std::endl;
}

void test_top_down_pruning() {
    HyperRectangle box({0.0f, 0.0f}, {1.0f, 1.0f});
    Point p_star = {0.5f, 0.5f}; // inside box
    Point p_far = {10.0f, 10.0f}; // far outside

    float d_max_sq_star = box.dist_sq_max(p_star);
    float d_min_sq_far = box.dist_sq_min(p_far);

    // d_max to (0.5, 0.5) is (0.5^2 + 0.5^2) = 0.5
    // d_min to (10, 10) is (9^2 + 9^2) = 162
    assert(d_min_sq_far > d_max_sq_star);
    std::cout << "[PASS] test_top_down_pruning" << std::endl;
}

void test_vbtree_end_to_end() {
    Dataset pts = {
        {0.1f, 0.1f},
        {0.2f, 0.8f},
        {0.8f, 0.2f},
        {0.9f, 0.9f}
    };

    VBTree tree;
    VBTreeParams params;
    params.epsilon = 0.05f;
    params.tau_min = 1e-4f;
    tree.build(pts, params);

    const auto& stats = tree.get_stats();
    assert(stats.total_nodes > 0);
    assert(stats.leaf_nodes > 0);

    // Queries near each point should return that point
    assert(tree.query({0.11f, 0.12f}) == 0);
    assert(tree.query({0.19f, 0.81f}) == 1);
    assert(tree.query({0.82f, 0.18f}) == 2);
    assert(tree.query({0.91f, 0.89f}) == 3);

    // Out of bounds query (projection test)
    assert(tree.query({-1.0f, -1.0f}) == 0);
    assert(tree.query({2.0f, 2.0f}) == 3);

    std::cout << "[PASS] test_vbtree_end_to_end" << std::endl;
}

int main() {
    std::cout << "Running VB-Tree unit tests..." << std::endl;
    test_hyperrectangle();
    test_analytical_containment_theorem1();
    test_top_down_pruning();
    test_vbtree_end_to_end();
    std::cout << "All unit tests PASSED!" << std::endl;
    return 0;
}

