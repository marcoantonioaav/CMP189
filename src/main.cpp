#include "vbtree/types.hpp"
#include "vbtree/vbtree.hpp"
#include "vbtree/flann_adapter.hpp"
#include "vbtree/kdtree.hpp"
#include "vbtree/metrics.hpp"

#include <iostream>
#include <fstream>
#include <string>
#include <sstream>
#include <random>
#include <iomanip>
#include <map>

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
    size_t dim = 4;
    size_t n_train = 5000;
    size_t n_test = 500;
    float epsilon = 0.1f;
    float tau_factor = 0.001f;
    size_t max_depth = 64;
    uint32_t seed = 42;
    int flann_checks = 32;
    std::string output_file = "";

    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--dim" && i + 1 < argc) dim = std::stoul(argv[++i]);
        else if (arg == "--n_train" && i + 1 < argc) n_train = std::stoul(argv[++i]);
        else if (arg == "--n_test" && i + 1 < argc) n_test = std::stoul(argv[++i]);
        else if (arg == "--epsilon" && i + 1 < argc) epsilon = std::stof(argv[++i]);
        else if (arg == "--tau_factor" && i + 1 < argc) tau_factor = std::stof(argv[++i]);
        else if (arg == "--max_depth" && i + 1 < argc) max_depth = std::stoul(argv[++i]);
        else if (arg == "--seed" && i + 1 < argc) seed = std::stoul(argv[++i]);
        else if (arg == "--flann_checks" && i + 1 < argc) flann_checks = std::stoi(argv[++i]);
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

    // 2. VB-Tree
    VBTree vbtree_idx;
    VBTreeParams vbp;
    vbp.epsilon = epsilon;
    vbp.tau_min = tau_min;
    vbp.max_depth = max_depth;
    vbtree_idx.build(train_data, vbp);

    std::vector<int> vb_preds(n_test);
    auto vb_start = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < n_test; ++i) {
        vb_preds[i] = vbtree_idx.query(test_queries[i]);
    }
    auto vb_end = std::chrono::high_resolution_clock::now();
    double vb_query_ms = std::chrono::duration<double, std::milli>(vb_end - vb_start).count();
    auto vb_metrics = evaluate_predictions(train_data, test_queries, vb_preds, ground_truth,
                                           epsilon, tau_min, vb_query_ms);
    vb_metrics.build_time_ms = vbtree_idx.get_stats().build_time_ms;

    // 3. FLANN Exact KD-Tree
    FlannKDTree flann_exact;
    flann_exact.build(train_data);
    std::vector<int> flann_exact_preds(n_test);
    auto flann_ex_start = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < n_test; ++i) {
        flann_exact_preds[i] = flann_exact.query(test_queries[i], -1);
    }
    auto flann_ex_end = std::chrono::high_resolution_clock::now();
    double flann_ex_query_ms = std::chrono::duration<double, std::milli>(flann_ex_end - flann_ex_start).count();
    auto flann_ex_metrics = evaluate_predictions(train_data, test_queries, flann_exact_preds, ground_truth,
                                                 epsilon, tau_min, flann_ex_query_ms);
    flann_ex_metrics.build_time_ms = flann_exact.get_build_time_ms();

    // 4. FLANN Approx KD-Tree
    std::vector<int> flann_ap_preds(n_test);
    auto flann_ap_start = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < n_test; ++i) {
        flann_ap_preds[i] = flann_exact.query(test_queries[i], flann_checks);
    }
    auto flann_ap_end = std::chrono::high_resolution_clock::now();
    double flann_ap_query_ms = std::chrono::duration<double, std::milli>(flann_ap_end - flann_ap_start).count();
    auto flann_ap_metrics = evaluate_predictions(train_data, test_queries, flann_ap_preds, ground_truth,
                                                 epsilon, tau_min, flann_ap_query_ms);
    flann_ap_metrics.build_time_ms = flann_exact.get_build_time_ms();

    // 5. Reference pure KD-Tree
    ReferenceKDTree ref_kdtree;
    ref_kdtree.build(train_data);
    std::vector<int> ref_kd_preds(n_test);
    auto ref_kd_start = std::chrono::high_resolution_clock::now();
    for (size_t i = 0; i < n_test; ++i) {
        ref_kd_preds[i] = ref_kdtree.query(test_queries[i]);
    }
    auto ref_kd_end = std::chrono::high_resolution_clock::now();
    double ref_kd_query_ms = std::chrono::duration<double, std::milli>(ref_kd_end - ref_kd_start).count();
    auto ref_kd_metrics = evaluate_predictions(train_data, test_queries, ref_kd_preds, ground_truth,
                                               epsilon, tau_min, ref_kd_query_ms);
    ref_kd_metrics.build_time_ms = ref_kdtree.get_build_time_ms();

    // Format JSON Output
    std::ostringstream json;
    json << std::fixed << std::setprecision(5);
    json << "{\n";
    json << "  \"params\": {\n";
    json << "    \"dim\": " << dim << ",\n";
    json << "    \"n_train\": " << n_train << ",\n";
    json << "    \"n_test\": " << n_test << ",\n";
    json << "    \"epsilon\": " << epsilon << ",\n";
    json << "    \"tau_min\": " << tau_min << ",\n";
    json << "    \"delta_0\": " << delta_0 << "\n";
    json << "  },\n";

    const auto& s = vbtree_idx.get_stats();
    json << "  \"vbtree_stats\": {\n";
    json << "    \"total_nodes\": " << s.total_nodes << ",\n";
    json << "    \"leaf_nodes\": " << s.leaf_nodes << ",\n";
    json << "    \"exact_leaves\": " << s.exact_leaves << ",\n";
    json << "    \"approx_leaves\": " << s.approx_leaves << ",\n";
    json << "    \"max_depth\": " << s.max_depth << ",\n";
    json << "    \"avg_leaf_depth\": " << s.avg_leaf_depth << "\n";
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
    write_metric("vbtree", vb_metrics);
    write_metric("flann_exact", flann_ex_metrics);
    write_metric("flann_approx", flann_ap_metrics);
    write_metric("ref_kdtree", ref_kd_metrics);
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

