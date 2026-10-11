#include "vbtree/types.hpp"
#include "vbtree/vbtree_graph.hpp"
#include "vbtree/flann_adapter.hpp"
#include "vbtree/metrics.hpp"

#include <iostream>
#include <fstream>
#include <string>
#include <sstream>
#include <random>
#include <iomanip>

using namespace vbtree;

Dataset generate_uniform_data(size_t n, size_t d, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(0.0f, 1.0f);

    Dataset data(n, Point(d));
    for (size_t i = 0; i < n; ++i) {
        for (size_t j = 0; j < d; ++j) {
            data[i][j] = dist(rng);
        }
    }
    return data;
}

int main(int argc, char* argv[]) {
    size_t dim = 16;
    size_t n_train = 2000;
    size_t n_test = 500;
    float epsilon = 0.2f;
    float tau_factor = 0.05f;
    size_t k_pool = 64;
    size_t max_degree = 24;
    size_t max_depth = 30;
    uint32_t seed = 42;
    std::string output_file = "";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--dim" && i + 1 < argc) dim = std::stoul(argv[++i]);
        else if (arg == "--n_train" && i + 1 < argc) n_train = std::stoul(argv[++i]);
        else if (arg == "--n_test" && i + 1 < argc) n_test = std::stoul(argv[++i]);
        else if (arg == "--epsilon" && i + 1 < argc) epsilon = std::stof(argv[++i]);
        else if (arg == "--tau_factor" && i + 1 < argc) tau_factor = std::stof(argv[++i]);
        else if (arg == "--k_pool" && i + 1 < argc) k_pool = std::stoul(argv[++i]);
        else if (arg == "--max_degree" && i + 1 < argc) max_degree = std::stoul(argv[++i]);
        else if (arg == "--max_depth" && i + 1 < argc) max_depth = std::stoul(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) seed = std::stoul(argv[++i]);
        else if (arg == "--output" && i + 1 < argc) output_file = argv[++i];
    }

    Dataset train_data = generate_uniform_data(n_train, dim, seed);
    Dataset test_queries = generate_uniform_data(n_test, dim, seed + 1000);

    HyperRectangle global_box = HyperRectangle::compute_bounding_box(train_data);
    float delta_0 = global_box.diameter();
    float tau_min = tau_factor * delta_0;

    // 1. Ground Truth (Exact Brute Force)
    auto gt_start = std::chrono::high_resolution_clock::now();
    std::vector<int> ground_truth = compute_ground_truth(train_data, test_queries);
    auto gt_end = std::chrono::high_resolution_clock::now();
    double gt_query_ms = std::chrono::duration<double, std::milli>(gt_end - gt_start).count();

    // 2. VB-Tree-Graph
    VBTreeGraph vbg;
    VBTreeGraphParams vbg_params;
    vbg_params.epsilon = epsilon;
    vbg_params.tau_min = tau_min;
    vbg_params.max_depth = max_depth;
    vbg_params.k_pool = k_pool;
    vbg_params.max_degree = max_degree;
    vbg.build(train_data, vbg_params);

    std::vector<int> vbg_preds(n_test);
    auto vbg_query_start = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < n_test; ++i) {
        vbg_preds[i] = vbg.query(test_queries[i]);
    }
    auto vbg_query_end = std::chrono::high_resolution_clock::now();
    double vbg_query_ms = std::chrono::duration<double, std::milli>(vbg_query_end - vbg_query_start).count();
    auto vbg_metrics = evaluate_predictions(train_data, test_queries, vbg_preds, ground_truth,
                                           epsilon, tau_min, vbg_query_ms);
    vbg_metrics.build_time_ms = vbg.get_stats().total_build_time_ms;

    // 2b. VB-Tree-Graph Walk (2-hop graph refinement)
    std::vector<int> vbg_walk_preds(n_test);
    auto vbg_walk_start = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < n_test; ++i) {
        vbg_walk_preds[i] = vbg.query_with_graph(test_queries[i], 2);
    }
    auto vbg_walk_end = std::chrono::high_resolution_clock::now();
    double vbg_walk_ms = std::chrono::duration<double, std::milli>(vbg_walk_end - vbg_walk_start).count();
    auto vbg_walk_metrics = evaluate_predictions(train_data, test_queries, vbg_walk_preds, ground_truth,
                                                epsilon, tau_min, vbg_walk_ms);
    vbg_walk_metrics.build_time_ms = vbg.get_stats().total_build_time_ms;

    // 3. FLANN KD-Tree
    FlannKDTree flann_tree;
    flann_tree.build(train_data);

    auto test_flann = [&](int checks) {
        std::vector<int> preds(n_test);
        auto q_start = std::chrono::high_resolution_clock::now();
        for (size_t i = 0; i < n_test; ++i) {
            preds[i] = flann_tree.query(test_queries[i], checks);
        }
        auto q_end = std::chrono::high_resolution_clock::now();
        double q_ms = std::chrono::duration<double, std::milli>(q_end - q_start).count();
        auto m = evaluate_predictions(train_data, test_queries, preds, ground_truth,
                                     epsilon, tau_min, q_ms);
        m.build_time_ms = flann_tree.get_build_time_ms();
        return m;
    };

    auto flann_exact_m = test_flann(-1);
    auto flann_approx_32 = test_flann(32);
    auto flann_approx_64 = test_flann(64);
    auto flann_approx_128 = test_flann(128);

    // Format JSON output
    std::ostringstream json;
    json << std::fixed << std::setprecision(5);
    json << "{\n";
    json << "  \"params\": {\n";
    json << "    \"dim\": " << dim << ",\n";
    json << "    \"n_train\": " << n_train << ",\n";
    json << "    \"n_test\": " << n_test << ",\n";
    json << "    \"epsilon\": " << epsilon << ",\n";
    json << "    \"tau_min\": " << tau_min << ",\n";
    json << "    \"k_pool\": " << k_pool << ",\n";
    json << "    \"max_degree\": " << max_degree << ",\n";
    json << "    \"max_depth\": " << max_depth << ",\n";
    json << "    \"delta_0\": " << delta_0 << "\n";
    json << "  },\n";

    const auto& s = vbg.get_stats();
    json << "  \"vbtree_graph_stats\": {\n";
    json << "    \"total_nodes\": " << s.total_nodes << ",\n";
    json << "    \"leaf_nodes\": " << s.leaf_nodes << ",\n";
    json << "    \"exact_leaves\": " << s.exact_leaves << ",\n";
    json << "    \"approx_leaves\": " << s.approx_leaves << ",\n";
    json << "    \"max_depth\": " << s.max_depth << ",\n";
    json << "    \"avg_leaf_depth\": " << s.avg_leaf_depth << ",\n";
    json << "    \"graph_build_time_ms\": " << s.graph_build_time_ms << ",\n";
    json << "    \"tree_build_time_ms\": " << s.tree_build_time_ms << ",\n";
    json << "    \"total_build_time_ms\": " << s.total_build_time_ms << "\n";
    json << "  },\n";

    auto write_metric = [&](const std::string& name, const BenchmarkMetrics& m, bool last = false) {
        json << "    \"" << name << "\": {\n";
        json << "      \"build_time_ms\": " << m.build_time_ms << ",\n";
        json << "      \"query_total_time_ms\": " << m.query_total_time_ms << ",\n";
        json << "      \"qps\": " << m.qps << ",\n";
        json << "      \"avg_latency_us\": " << m.avg_latency_us << ",\n";
        json << "      \"recall_at_1\": " << m.recall_at_1 << ",\n";
        json << "      \"bound_violations\": " << m.bound_violations << ",\n";
        json << "      \"max_bound_ratio\": " << m.max_bound_ratio << ",\n";
        json << "      \"max_relative_error\": " << m.max_relative_error << "\n";
        json << "    }" << (last ? "\n" : ",\n");
    };

    json << "  \"results\": {\n";
    write_metric("vbtree_graph_pure", vbg_metrics);
    write_metric("vbtree_graph_walk", vbg_walk_metrics);
    write_metric("flann_approx_32", flann_approx_32);
    write_metric("flann_approx_64", flann_approx_64);
    write_metric("flann_approx_128", flann_approx_128);
    write_metric("flann_exact", flann_exact_m);
    json << "    \"linear_scan\": {\n";
    json << "      \"query_total_time_ms\": " << gt_query_ms << ",\n";
    json << "      \"qps\": " << ((static_cast<double>(n_test) / gt_query_ms) * 1000.0) << "\n";
    json << "    }\n";
    json << "  }\n";
    json << "}\n";

    if (!output_file.empty()) {
        std::ofstream ofs(output_file);
        if (ofs.is_open()) {
            ofs << json.str();
        }
    }
    std::cout << json.str();

    return 0;
}

