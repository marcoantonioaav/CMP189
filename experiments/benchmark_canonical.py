#!/usr/bin/env python3
"""
Benchmark canonical VB-Tree against FLANN KD-Tree and Reference KD-Tree in low dimensions.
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


def run_benchmark_dimension(d, n_train, n_test, epsilon, tau_factor, max_depth, flann_checks):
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

    # 2. Canonical VB-Tree
    tree = vbtree.VBTree(epsilon=epsilon, tau_factor=tau_factor, max_depth=max_depth)
    tree.fit(train_pts)
    vb_stats = tree.get_stats()

    t0 = time.perf_counter()
    vb_preds = tree.predict(query_pts)
    vb_ms = (time.perf_counter() - t0) * 1000.0
    vb_metrics = evaluate_metrics(train_pts, query_pts, vb_preds, gt, epsilon, tau_min, vb_ms)
    vb_metrics["build_time_ms"] = vb_stats["build_time_ms"]

    # 3. FLANN KD-Tree (Approximate BBF)
    flann = vbtree.FlannKDTree(num_trees=1)
    flann.fit(train_pts)

    t0 = time.perf_counter()
    flann_ap_preds = flann.predict(query_pts, checks=flann_checks)
    flann_ap_ms = (time.perf_counter() - t0) * 1000.0
    flann_ap_metrics = evaluate_metrics(train_pts, query_pts, flann_ap_preds, gt, epsilon, tau_min, flann_ap_ms)
    flann_ap_metrics["build_time_ms"] = flann.build_time_ms

    # 4. FLANN KD-Tree (Exact)
    t0 = time.perf_counter()
    flann_ex_preds = flann.predict(query_pts, checks=-1)
    flann_ex_ms = (time.perf_counter() - t0) * 1000.0
    flann_ex_metrics = evaluate_metrics(train_pts, query_pts, flann_ex_preds, gt, epsilon, tau_min, flann_ex_ms)
    flann_ex_metrics["build_time_ms"] = flann.build_time_ms

    # 5. Reference KD-Tree
    ref_kd = vbtree.ReferenceKDTree()
    ref_kd.fit(train_pts)

    t0 = time.perf_counter()
    ref_preds = ref_kd.predict(query_pts, max_checks=-1)
    ref_ms = (time.perf_counter() - t0) * 1000.0
    ref_metrics = evaluate_metrics(train_pts, query_pts, ref_preds, gt, epsilon, tau_min, ref_ms)
    ref_metrics["build_time_ms"] = ref_kd.build_time_ms

    return {
        "dim": d,
        "n_train": n_train,
        "n_test": n_test,
        "epsilon": epsilon,
        "tau_min": tau_min,
        "delta_0": delta_0,
        "vb_stats": vb_stats,
        "results": {
            "vbtree": vb_metrics,
            "flann_approx": flann_ap_metrics,
            "flann_exact": flann_ex_metrics,
            "ref_kdtree": ref_metrics,
            "linear_scan": {
                "query_time_ms": gt_ms,
                "qps": (n_test / gt_ms * 1000.0) if gt_ms > 0 else 0.0,
                "avg_latency_us": (gt_ms * 1000.0 / n_test) if n_test > 0 else 0.0
            }
        }
    }


def main():
    parser = argparse.ArgumentParser(description="Canonical VB-Tree Benchmark (Python-driven)")
    parser.add_argument("--dims", nargs="+", type=int, default=None, help="Dimensions to evaluate")
    parser.add_argument("--quick", action="store_true", help="Quick mode for dims [2, 3, 4, 8]")
    parser.add_argument("--n_train", type=int, default=1000, help="Number of training points")
    parser.add_argument("--n_test", type=int, default=200, help="Number of query points")
    parser.add_argument("--flann_checks", type=int, default=32, help="FLANN checks limit")
    parser.add_argument("--output_dir", default="results", help="Directory for results")
    args = parser.parse_args()

    dims = args.dims if args.dims else ([2, 3, 4, 8] if args.quick else [2, 3, 4, 6, 8])
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("================================================================================")
    print("      CANONICAL VB-TREE vs KD-TREE BENCHMARK (PYTHON CONTROLLED)                ")
    print("================================================================================")
    print(f"Dimensions: {dims} | N_train: {args.n_train} | N_test: {args.n_test}")
    print()

    all_results = []
    perf_rows = []
    stat_rows = []

    for d in dims:
        tau_factor = 0.01 if d <= 4 else 0.05
        max_depth = 28 if d <= 4 else 22
        eps = 0.15

        print(f"Running dimension d={d}...", end="", flush=True)
        res = run_benchmark_dimension(d, args.n_train, args.n_test, eps, tau_factor, max_depth, args.flann_checks)
        print(" DONE")
        all_results.append(res)

        r = res["results"]
        s = res["vb_stats"]

        perf_rows.append([d, "VB-Tree", f"{r['vbtree']['build_time_ms']:.2f}",
                          f"{r['vbtree']['avg_latency_us']:.2f}", f"{r['vbtree']['qps']:.0f}",
                          f"{r['vbtree']['recall_at_1']*100:.1f}%", f"{r['vbtree']['max_bound_ratio']:.3f}",
                          f"{r['vbtree']['bound_violations']}"])

        perf_rows.append([d, "FLANN Approx", f"{r['flann_approx']['build_time_ms']:.2f}",
                          f"{r['flann_approx']['avg_latency_us']:.2f}", f"{r['flann_approx']['qps']:.0f}",
                          f"{r['flann_approx']['recall_at_1']*100:.1f}%", "-", "-"])

        perf_rows.append([d, "FLANN Exact", f"{r['flann_exact']['build_time_ms']:.2f}",
                          f"{r['flann_exact']['avg_latency_us']:.2f}", f"{r['flann_exact']['qps']:.0f}",
                          f"{r['flann_exact']['recall_at_1']*100:.1f}%", "-", "-"])

        perf_rows.append([d, "Ref KD-Tree", f"{r['ref_kdtree']['build_time_ms']:.2f}",
                          f"{r['ref_kdtree']['avg_latency_us']:.2f}", f"{r['ref_kdtree']['qps']:.0f}",
                          f"{r['ref_kdtree']['recall_at_1']*100:.1f}%", "-", "-"])

        perf_rows.append([d, "Linear Scan", "-",
                          f"{r['linear_scan']['avg_latency_us']:.2f}", f"{r['linear_scan']['qps']:.0f}",
                          "100.0%", "-", "-"])

        total_leaves = max(1, s["leaf_nodes"])
        exact_pct = (s["exact_leaves"] / total_leaves) * 100.0
        approx_pct = (s["approx_leaves"] / total_leaves) * 100.0
        stat_rows.append([d, s["total_nodes"], s["leaf_nodes"], f"{exact_pct:.1f}%", f"{approx_pct:.1f}%",
                          s["max_depth"], f"{s['avg_leaf_depth']:.2f}"])

    perf_headers = ["Dim (d)", "Method", "Build (ms)", "Latency (us)", "QPS", "Recall@1", "Max Bound Ratio", "Violations"]
    stat_headers = ["Dim (d)", "Total Nodes", "Leaves", "Exact Leaves (%)", "Approx Leaves (%)", "Max Depth", "Avg Leaf Depth"]

    print("\n--- 1. PERFORMANCE COMPARISON ACROSS DIMENSIONS ---")
    perf_table = format_table(perf_headers, perf_rows)
    print(perf_table)

    print("\n--- 2. VB-TREE STRUCTURAL PROPERTIES ---")
    stat_table = format_table(stat_headers, stat_rows)
    print(stat_table)

    json_path = out_dir / "benchmark_results.json"
    with open(json_path, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nSaved raw JSON results to {json_path}")

    report_path = out_dir / "benchmark_report.md"
    with open(report_path, "w") as f:
        f.write("# Canonical VB-Tree Benchmark Report (Python-Driven)\n\n")
        f.write(f"- **Data Distribution**: Uniform $U[0, 1]^d$\n")
        f.write(f"- **Training Points ($N$)**: {args.n_train}\n")
        f.write(f"- **Query Points**: {args.n_test}\n\n")
        f.write("## 1. Performance Comparison across Dimensions\n\n")
        f.write(perf_table + "\n\n")
        f.write("## 2. VB-Tree Structural & Voronoi Leaf Analysis\n\n")
        f.write(stat_table + "\n\n")
    print(f"Saved Markdown report to {report_path}")


if __name__ == "__main__":
    main()

