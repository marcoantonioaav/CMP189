#!/usr/bin/env python3
"""
Pareto efficiency & parameter sweep script comparing FLANN KD-Tree checks
against VB-Tree and VB-Tree-Graph.
Controlled 100% via Python using native C++ bindings.
"""

import argparse
import sys
import time
from pathlib import Path

repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root / "python"))

import vbtree
from vbtree.data import generate_uniform_data
from common import compute_ground_truth, format_table


def main():
    parser = argparse.ArgumentParser(description="Sweep FLANN checks and compare with VB-Tree")
    parser.add_argument("--dim", type=int, default=16, help="Dimensionality")
    parser.add_argument("--n_train", type=int, default=2000, help="Training points")
    parser.add_argument("--n_test", type=int, default=500, help="Query points")
    args = parser.parse_args()

    print("================================================================================")
    print("      KD-TREE CHECKS SWEEP vs VB-TREE-GRAPH PARETO COMPARISON                   ")
    print("================================================================================")
    print(f"Dimension: {args.dim} | N_train: {args.n_train} | N_test: {args.n_test}")
    print()

    train_pts = generate_uniform_data(args.n_train, args.dim, seed=42)
    query_pts = generate_uniform_data(args.n_test, args.dim, seed=1000)

    # 1. Ground Truth
    print("Computing exact ground truth...", end="", flush=True)
    t0 = time.perf_counter()
    gt = compute_ground_truth(train_pts, query_pts)
    gt_ms = (time.perf_counter() - t0) * 1000.0
    print(f" DONE (Latency: {gt_ms*1000/args.n_test:.2f} us)")

    # 2. VB-Tree-Graph
    print("Building VB-Tree-Graph...", end="", flush=True)
    vbg = vbtree.VBTreeGraph(k_pool=48, max_degree=24, max_depth=24)
    vbg.fit(train_pts)
    print(" DONE")

    # Pure query
    t0 = time.perf_counter()
    vbg_p_preds = vbg.predict(query_pts, max_hops=0)
    vbg_p_ms = (time.perf_counter() - t0) * 1000.0
    vbg_p_rec = sum(1 for i in range(args.n_test) if vbg_p_preds[i] == gt[i]) / args.n_test

    # Walk query (hops=1, 2, 3)
    walk_rows = []
    for hops in [1, 2, 3]:
        t0 = time.perf_counter()
        w_preds = vbg.predict(query_pts, max_hops=hops)
        w_ms = (time.perf_counter() - t0) * 1000.0
        w_rec = sum(1 for i in range(args.n_test) if w_preds[i] == gt[i]) / args.n_test
        walk_rows.append([f"VB-Tree-Graph (hops={hops})", f"{(w_ms*1000/args.n_test):.2f}", f"{(args.n_test/w_ms*1000):.0f}", f"{w_rec*100:.1f}%"])

    # 3. FLANN KD-Tree Checks Sweep
    print("Building FLANN KD-Tree...", end="", flush=True)
    flann = vbtree.FlannKDTree(num_trees=1)
    flann.fit(train_pts)
    print(" DONE")

    flann_rows = []
    checks_list = [1, 2, 4, 8, 16, 32, 64, 128, -1]
    for chk in checks_list:
        t0 = time.perf_counter()
        preds = flann.predict(query_pts, checks=chk)
        ms = (time.perf_counter() - t0) * 1000.0
        rec = sum(1 for i in range(args.n_test) if preds[i] == gt[i]) / args.n_test
        chk_name = f"FLANN (checks={chk if chk != -1 else 'exact'})"
        flann_rows.append([chk_name, f"{(ms*1000/args.n_test):.2f}", f"{(args.n_test/ms*1000):.0f}", f"{rec*100:.1f}%"])

    headers = ["Method / Configuration", "Latency (us)", "QPS", "Recall@1"]
    all_rows = [
        ["VB-Tree-Graph (Pure, 0 hops)", f"{(vbg_p_ms*1000/args.n_test):.2f}", f"{(args.n_test/vbg_p_ms*1000):.0f}", f"{vbg_p_rec*100:.1f}%"]
    ] + walk_rows + flann_rows

    print("\n--- PARETO PERFORMANCE SWEEP ---")
    print(format_table(headers, all_rows))


if __name__ == "__main__":
    main()

