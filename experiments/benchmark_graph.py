#!/usr/bin/env python3
"""
Benchmark VB-Tree-Graph against FLANN Approximate KD-Tree in moderate dimensions.
Controlled 100% via Python using native C++ bindings.
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root / "python"))

import vbtree
from vbtree.data import generate_uniform_data
from common import compute_ground_truth, evaluate_metrics, format_table


def run_benchmark_dimension(d, n_train, n_test, epsilon, tau_factor, k_pool, max_degree, max_depth):
    train_pts = generate_uniform_data(n_train, d, seed=42)
    query_pts = generate_uniform_data(n_test, d, seed=1000)

    # Compute domain diameter Delta_0
    min_b = [min(p[k] for p in train_pts) for k in range(d)]
    max_b = [max(p[k] for p in train_pts) for k in range(d)]
    delta_0 = math.sqrt(sum((max_b[k] - min_b[k]) ** 2 for k in range(d)))
    tau_min = tau_factor * delta_0

    # 1. Ground Truth (Exact Brute Force)
    t0 = time.perf_counter()
    gt = compute_ground_truth(train_pts, query_pts)
    gt_ms = (time.perf_counter() - t0) * 1000.0

    # 2. VB-Tree-Graph
    vbg = vbtree.VBTreeGraph(
        epsilon=epsilon, tau_factor=tau_factor, max_depth=max_depth,
        k_pool=k_pool, max_degree=max_degree
    )
    vbg.fit(train_pts)
    vbg_stats = vbg.get_stats()

    # 2a. VB-Tree-Graph Pure (Algorithm 2 zero backtracking)
    t0 = time.perf_counter()
    vbg_pure_preds = vbg.predict(query_pts, max_hops=0)
    vbg_pure_ms = (time.perf_counter() - t0) * 1000.0
    vbg_pure_m = evaluate_metrics(train_pts, query_pts, vbg_pure_preds, gt, epsilon, tau_min, vbg_pure_ms)
    vbg_pure_m["build_time_ms"] = vbg_stats["total_build_time_ms"]

    # 2b. VB-Tree-Graph Walk (2-hop graph refinement)
    t0 = time.perf_counter()
    vbg_walk_preds = vbg.predict(query_pts, max_hops=2)
    vbg_walk_ms = (time.perf_counter() - t0) * 1000.0
    vbg_walk_m = evaluate_metrics(train_pts, query_pts, vbg_walk_preds, gt, epsilon, tau_min, vbg_walk_ms)
    vbg_walk_m["build_time_ms"] = vbg_stats["total_build_time_ms"]

    # 3. FLANN KD-Tree (BBF with checks = 32, 64, 128, and exact)
    flann = vbtree.FlannKDTree(num_trees=1)
    flann.fit(train_pts)

    def test_flann(checks):
        t0 = time.perf_counter()
        preds = flann.predict(query_pts, checks=checks)
        ms = (time.perf_counter() - t0) * 1000.0
        m = evaluate_metrics(train_pts, query_pts, preds, gt, epsilon, tau_min, ms)
        m["build_time_ms"] = flann.build_time_ms
        return m

    flann_32 = test_flann(32)
    flann_64 = test_flann(64)
    flann_128 = test_flann(128)
    flann_exact = test_flann(-1)

    return {
        "dim": d,
        "n_train": n_train,
        "n_test": n_test,
        "epsilon": epsilon,
        "tau_min": tau_min,
        "delta_0": delta_0,
        "vbg_stats": vbg_stats,
        "results": {
            "vbtree_graph_pure": vbg_pure_m,
            "vbtree_graph_walk": vbg_walk_m,
            "flann_approx_32": flann_32,
            "flann_approx_64": flann_64,
            "flann_approx_128": flann_128,
            "flann_exact": flann_exact,
            "linear_scan": {
                "query_time_ms": gt_ms,
                "qps": (n_test / gt_ms * 1000.0) if gt_ms > 0 else 0.0,
                "avg_latency_us": (gt_ms * 1000.0 / n_test) if n_test > 0 else 0.0
            }
        }
    }


def main():
    parser = argparse.ArgumentParser(description="VB-Tree-Graph Benchmark (Python-driven)")
    parser.add_argument("--dims", nargs="+", type=int, default=[16, 32, 64], help="Moderate dimensions")
    parser.add_argument("--n_train", type=int, default=1500, help="Number of training points")
    parser.add_argument("--n_test", type=int, default=300, help="Number of query points")
    parser.add_argument("--epsilon", type=float, default=0.2, help="Epsilon parameter")
    parser.add_argument("--tau_factor", type=float, default=0.05, help="Tau factor")
    parser.add_argument("--k_pool", type=int, default=48, help="NN-Descent pool size")
    parser.add_argument("--max_degree", type=int, default=24, help="RNG max degree M")
    parser.add_argument("--max_depth", type=int, default=24, help="Tree max depth")
    parser.add_argument("--output_dir", default="results", help="Directory for results")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("================================================================================")
    print("      VB-TREE-GRAPH vs FLANN KD-TREE BENCHMARK (PYTHON CONTROLLED)              ")
    print("================================================================================")
    print(f"Dimensions: {args.dims} | N_train: {args.n_train} | N_test: {args.n_test} | Epsilon: {args.epsilon}")
    print()

    all_results = []
    perf_rows = []
    stat_rows = []

    for d in args.dims:
        print(f"Running dimension d={d}...", end="", flush=True)
        res = run_benchmark_dimension(
            d, args.n_train, args.n_test, args.epsilon, args.tau_factor,
            args.k_pool, args.max_degree, args.max_depth
        )
        print(" DONE")
        all_results.append(res)

        r = res["results"]
        s = res["vbg_stats"]

        vbg_p = r["vbtree_graph_pure"]
        perf_rows.append([d, "VB-Tree-Graph (Pure)", f"{vbg_p['build_time_ms']:.2f}",
                          f"{vbg_p['avg_latency_us']:.2f}", f"{vbg_p['qps']:.0f}",
                          f"{vbg_p['recall_at_1']*100:.1f}%", f"{vbg_p['max_bound_ratio']:.2f}",
                          f"{vbg_p['bound_violations']}"])

        vbg_w = r["vbtree_graph_walk"]
        perf_rows.append([d, "VB-Tree-Graph (Walk)", f"{vbg_w['build_time_ms']:.2f}",
                          f"{vbg_w['avg_latency_us']:.2f}", f"{vbg_w['qps']:.0f}",
                          f"{vbg_w['recall_at_1']*100:.1f}%", f"{vbg_w['max_bound_ratio']:.2f}",
                          f"{vbg_w['bound_violations']}"])

        fl_32 = r["flann_approx_32"]
        perf_rows.append([d, "FLANN Approx (chk=32)", f"{fl_32['build_time_ms']:.2f}",
                          f"{fl_32['avg_latency_us']:.2f}", f"{fl_32['qps']:.0f}",
                          f"{fl_32['recall_at_1']*100:.1f}%", "-", "-"])

        fl_64 = r["flann_approx_64"]
        perf_rows.append([d, "FLANN Approx (chk=64)", f"{fl_64['build_time_ms']:.2f}",
                          f"{fl_64['avg_latency_us']:.2f}", f"{fl_64['qps']:.0f}",
                          f"{fl_64['recall_at_1']*100:.1f}%", "-", "-"])

        fl_128 = r["flann_approx_128"]
        perf_rows.append([d, "FLANN Approx (chk=128)", f"{fl_128['build_time_ms']:.2f}",
                          f"{fl_128['avg_latency_us']:.2f}", f"{fl_128['qps']:.0f}",
                          f"{fl_128['recall_at_1']*100:.1f}%", "-", "-"])

        fl_ex = r["flann_exact"]
        perf_rows.append([d, "FLANN Exact", f"{fl_ex['build_time_ms']:.2f}",
                          f"{fl_ex['avg_latency_us']:.2f}", f"{fl_ex['qps']:.0f}",
                          f"{fl_ex['recall_at_1']*100:.1f}%", "-", "-"])

        ls = r["linear_scan"]
        perf_rows.append([d, "Linear Scan (Exact)", "-",
                          f"{ls['avg_latency_us']:.2f}", f"{ls['qps']:.0f}",
                          "100.0%", "-", "-"])

        stat_rows.append([d, f"{s['graph_build_time_ms']:.1f}", f"{s['tree_build_time_ms']:.1f}",
                          f"{s['total_build_time_ms']:.1f}", s["total_nodes"], s["leaf_nodes"],
                          s["max_depth"], f"{s['avg_leaf_depth']:.2f}"])

    perf_headers = ["Dim (d)", "Method", "Build (ms)", "Latency (us)", "QPS", "Recall@1", "Max Bound Ratio", "Violations"]
    stat_headers = ["Dim (d)", "Graph Build (ms)", "Tree Build (ms)", "Total Build (ms)", "Total Nodes", "Leaves", "Max Depth", "Avg Depth"]

    print("\n--- 1. PERFORMANCE COMPARISON IN MODERATE DIMENSIONS ---")
    perf_table = format_table(perf_headers, perf_rows)
    print(perf_table)

    print("\n--- 2. VB-TREE-GRAPH STRUCTURAL PROPERTIES ---")
    stat_table = format_table(stat_headers, stat_rows)
    print(stat_table)

    json_path = out_dir / "graph_benchmark_results.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved raw JSON results to {json_path}")

    report_path = out_dir / "graph_benchmark_report.md"
    with open(report_path, "w") as f:
        f.write("# VB-Tree-Graph vs FLANN Approximate KD-Tree Benchmark Report (Python-Driven)\n\n")
        f.write(f"- **Dimensions Evaluated**: {args.dims}\n")
        f.write(f"- **Data Distribution**: Uniform $U[0, 1]^d$\n")
        f.write(f"- **Training Points ($N$)**: {args.n_train}\n")
        f.write(f"- **Query Points**: {args.n_test}\n\n")
        f.write("## 1. Performance Comparison in Moderate Dimensions\n\n")
        f.write(perf_table + "\n\n")
        f.write("## 2. VB-Tree-Graph Indexing Breakdown & Structural Properties\n\n")
        f.write(stat_table + "\n\n")
    print(f"Saved Markdown report to {report_path}")


if __name__ == "__main__":
    main()

