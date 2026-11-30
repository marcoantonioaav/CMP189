"""
VORTEX Parameter Tuning vs FLANN KD-Trees (Seed-Level Pareto Experiment) on SIFT1M & GIST1M.

Evaluates a growing range of VORTEX (max_depth, epsilon) configurations built from
the cached HCNNG adjacency graph (enable_buckets=False, r_max="auto") against
FLANN KD-Trees (num_trees in {1, 5, 10, 20}, checks = num_trees) on seed-level
metrics only:
  - Seed QPS vs. Seed Recall@1
  - Seed QPS vs. Seed Spatial Proximity (||q - p*||_2 / ||q - p_seed||_2)
  - Indexing Time & Memory Footprint

Does not modify or deprecate experiments/ann_experiment.py.
"""

import argparse
import gc
import json
import sys
import time
from pathlib import Path
import numpy as np

# Add project root and python package to sys.path
repo_root = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(repo_root))
sys.path.insert(0, str(repo_root / "python"))

from vortex import Vortex, FlannKDTree, HcnngGraph, SharedDataset
from experiments.hcnng_experiment import (
    DATASET_PATHS,
    get_hcnng_cache_paths,
    load_texmex_dataset,
)
from experiments.common import (
    compute_pareto_frontier,
    format_markdown_table,
    render_chart,
    render_grouped_bar_chart,
    save_json,
)

DEFAULT_VTX_CONFIGS = [ #(depth, epsilon) pairs for VORTEX tuning
    #(4, 0.60),
    #(6, 0.40),
    #(8, 0.30),
    #(10, 0.20),
    #(12, 0.12),
    #(14, 0.08),
    #(16, 0.04),
    #(18, 0.02),
    (20, 0.01),
    #(20, 0.005),
    (21, 0.005),
    (22, 0.0025),
    #(23, 0.005),
    #(23, 0.0025),
    (24, 0.00125),
]


def parse_vtx_configs(raw_configs):
    if not raw_configs:
        return list(DEFAULT_VTX_CONFIGS)
    parsed = []
    for item in raw_configs:
        parts = item.split(":")
        if len(parts) != 2:
            raise ValueError(f"Invalid --vtx-configs entry '{item}'; expected DEPTH:EPSILON (e.g. 12:0.12).")
        parsed.append((int(parts[0]), float(parts[1])))
    return parsed


def evaluate_seed_predictions(preds, query_np, gt_np, base_mm, d_opt, predict_ms):
    """Computes seed-level QPS, Recall@1, and Spatial Proximity."""
    preds_arr = np.asarray(preds, dtype=np.int64)
    n_queries = query_np.shape[0]
    gt_top1 = gt_np[:, 0].astype(np.int64, copy=False)

    recall_at_1 = float(np.mean(preds_arr == gt_top1))

    # Read predicted base vectors from memory-mapped .fvecs (column 0 is vector dim header)
    pred_vecs = np.asarray(base_mm[preds_arr, 1:], dtype=np.float32)
    d_pred = np.linalg.norm(query_np - pred_vecs, axis=1).astype(np.float64)

    prox = np.where(
        d_pred <= 1e-12,
        np.where(d_opt <= 1e-12, 1.0, 0.0),
        np.minimum(1.0, d_opt / np.maximum(d_pred, 1e-12)),
    )
    avg_proximity = float(np.mean(prox))
    qps = float(n_queries / (predict_ms / 1000.0)) if predict_ms > 0 else 0.0
    return {
        "qps": qps,
        "seed_time_ms": float(predict_ms),
        "recall_at_1": recall_at_1,
        "avg_proximity": avg_proximity,
    }


def benchmark_predict(fn, repeats=3):
    """Runs 1 warmup + `repeats` timed calls, returning (preds, median_ms)."""
    preds = fn()
    times_ms = []
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        preds = fn()
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    return preds, float(np.median(times_ms))


def load_or_build_hcnng_for_tuning(ds_name, shared_ds, n_base, dim, args):
    ivecs_path, meta_path = get_hcnng_cache_paths(ds_name, args)
    hcnng = HcnngGraph(
        min_cluster_size=args.minsize,
        num_trees=args.num_trees,
        max_mst_degree=3,
        seed=42,
    )

    if not args.rebuild_graph and ivecs_path.exists() and meta_path.exists():
        print(f"\n--- Loading Cached HCNNG Graph from {ivecs_path} ---")
        try:
            with open(meta_path, "r") as f:
                meta = json.load(f)
            if (
                meta.get("n_base") == n_base
                and meta.get("dim") == dim
                and meta.get("min_cluster_size") == args.minsize
                and meta.get("num_trees") == args.num_trees
            ):
                t0 = time.perf_counter()
                hcnng.load(shared_ds, str(ivecs_path))
                load_s = time.perf_counter() - t0
                build_s = float(meta.get("build_time_s", load_s))
                print(
                    f"  Loaded cached HCNNG graph in {load_s:.2f} s "
                    f"(original build time: {build_s:.2f} s)"
                )
                return hcnng, build_s
        except Exception as exc:
            print(f"  Cache load failed ({exc}); rebuilding HCNNG graph.")

    print(f"\n--- Building Shared HCNNG Graph (minsize={args.minsize}, num_trees={args.num_trees}) ---")
    t0 = time.perf_counter()
    hcnng.fit(shared_ds)
    build_s = time.perf_counter() - t0
    hcnng.save(str(ivecs_path))
    with open(meta_path, "w") as f:
        json.dump(
            {
                "dataset": ds_name,
                "n_base": n_base,
                "dim": dim,
                "min_cluster_size": args.minsize,
                "num_trees": args.num_trees,
                "max_mst_degree": 3,
                "seed": 42,
                "build_time_s": build_s,
                "hcnng_stats": hcnng.get_stats(),
            },
            f,
            indent=2,
        )
    print(f"  Built in {build_s:.2f} s and cached to {ivecs_path}")
    return hcnng, build_s


def render_tuning_charts(ds_name, ds_entry, figures_dir):
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    n_base = ds_entry["n_base"]
    dim = ds_entry["dim"]
    kdt_runs = ds_entry["kdt_runs"]
    vtx_runs = ds_entry["vtx_runs"]

    kdt_rec_pts = [(r["qps"], r["recall_at_1"], r["label"]) for r in kdt_runs]
    vtx_rec_pts = [(r["qps"], r["recall_at_1"], r["label"]) for r in vtx_runs]
    render_chart(
        series_list=[
            {
                "name": "FLANN KD-Tree (1..20 trees)",
                "points": kdt_rec_pts,
                "color": (0.10, 0.46, 0.82),
                "marker": "square",
                "draw_pareto": True,
            },
            {
                "name": "VORTEX (HCNNG-Graph, r_max=auto)",
                "points": vtx_rec_pts,
                "color": (0.83, 0.18, 0.18),
                "marker": "diamond",
                "draw_pareto": True,
            },
        ],
        title=f"Seed Tuning Pareto: Seed QPS vs Seed Recall@1 ({ds_name.upper()}, d={dim}, N={n_base:,})",
        x_label="Seed Selection Throughput (QPS) [Higher is Better]",
        y_label="Seed Recall@1 [Higher is Better]",
        output_path=str(figures_dir / f"vortex_tuning_qps_vs_recall1_{ds_name}.png"),
        log_x=True,
        legend_loc="auto",
    )

    kdt_prox_pts = [(r["qps"], r["avg_proximity"], r["label"]) for r in kdt_runs]
    vtx_prox_pts = [(r["qps"], r["avg_proximity"], r["label"]) for r in vtx_runs]
    render_chart(
        series_list=[
            {
                "name": "FLANN KD-Tree (1..20 trees)",
                "points": kdt_prox_pts,
                "color": (0.10, 0.46, 0.82),
                "marker": "square",
                "draw_pareto": True,
            },
            {
                "name": "VORTEX (HCNNG-Graph, r_max=auto)",
                "points": vtx_prox_pts,
                "color": (0.83, 0.18, 0.18),
                "marker": "diamond",
                "draw_pareto": True,
            },
        ],
        title=f"Seed Tuning Pareto: Seed QPS vs Spatial Proximity ({ds_name.upper()}, d={dim}, N={n_base:,})",
        x_label="Seed Selection Throughput (QPS) [Higher is Better]",
        y_label="Seed Spatial Proximity (||q - p*|| / ||q - p_seed||) [Higher is Better]",
        output_path=str(figures_dir / f"vortex_tuning_qps_vs_proximity_{ds_name}.png"),
        log_x=True,
        y_limits=(0.0, 1.0),
        legend_loc="auto",
    )


def run_dataset_tuning(ds_name, args, vtx_configs, figures_dir):
    base_np, query_np, gt_np = load_texmex_dataset(ds_name, data_dir=args.data_dir)
    n_base, dim = base_np.shape
    n_queries = query_np.shape[0]
    dataset_mb = base_np.nbytes / (1024.0 * 1024.0)

    print("\n" + "=" * 80)
    print(f"VORTEX PARAMETER TUNING EXPERIMENT: {ds_name.upper()} | N={n_base:,}, d={dim}, Q={n_queries:,}")
    print("=" * 80)

    ds_dir = Path(args.data_dir) / ds_name if args.data_dir != "data" else Path(DATASET_PATHS[ds_name]["dir"])
    base_path = ds_dir / DATASET_PATHS[ds_name]["base"]
    base_mm = np.memmap(base_path, dtype=np.float32, mode="r", shape=(n_base, dim + 1))

    # Compute exact 1-NN ground-truth distances once while base_np is in memory
    gt_top1 = gt_np[:, 0].astype(np.int64, copy=False)
    d_opt = np.linalg.norm(query_np - base_np[gt_top1], axis=1).astype(np.float64)

    t_share0 = time.perf_counter()
    shared_ds = SharedDataset(base_np)
    del base_np
    gc.collect()
    print(f"Created C++ SharedDataset ({dataset_mb:.1f} MB) in {time.perf_counter() - t_share0:.2f} s")

    # 1. Load or build cached HCNNG graph (shared across all VORTEX configs)
    hcnng, hcnng_build_s = load_or_build_hcnng_for_tuning(ds_name, shared_ds, n_base, dim, args)
    h_stats = hcnng.get_stats()
    hcnng_graph_mb = (h_stats["num_edges"] * 2.0 * 4.0 + n_base * 24.0) / (1024.0 * 1024.0)
    hcnng_total_mb = dataset_mb + hcnng_graph_mb

    # 2. Sweep FLANN KD-Trees (1, 5, 10, 20)
    print(f"\n--- Benchmarking FLANN KD-Trees: {args.kdt_trees} ---")
    kdt_runs = []
    for m in args.kdt_trees:
        checks = m
        t0 = time.perf_counter()
        kdt = FlannKDTree(num_trees=m).fit(shared_ds)
        seed_build_s = time.perf_counter() - t0
        preds, med_ms = benchmark_predict(lambda: kdt.predict(query_np, checks=checks), repeats=args.repeats)
        metrics = evaluate_seed_predictions(preds, query_np, gt_np, base_mm, d_opt, med_ms)
        kdt_struct_mb = (m * 2.0 * n_base * 32.0 + dataset_mb * (1024.0 * 1024.0)) / (1024.0 * 1024.0)
        mem_mb = round(dataset_mb + kdt_struct_mb, 2)
        rec = {
            "family": "KD-Tree",
            "label": f"KDT({m})",
            "num_trees": m,
            "checks": checks,
            "seed_build_time_s": seed_build_s,
            "total_index_time_s": seed_build_s,
            "mem_mb": mem_mb,
            **metrics,
        }
        kdt_runs.append(rec)
        print(
            f"  KDT(trees={m:2d}, checks={checks:2d}) -> QPS={rec['qps']:9.1f} | "
            f"Recall@1={rec['recall_at_1']*100:6.2f}% | Prox={rec['avg_proximity']:.4f} | "
            f"Build={seed_build_s:.2f}s | RAM={mem_mb:.1f} MB"
        )
        del kdt
        gc.collect()

    # 3. Sweep VORTEX (max_depth, epsilon) from cached HCNNG graph (enable_buckets=False, r_max="auto")
    enable_anchor = not args.no_anchor_pstar
    print(
        f"\n--- Benchmarking VORTEX (HCNNG-Graph, buckets=False, anchor_pstar={enable_anchor}, r_max='auto'): "
        f"{len(vtx_configs)} configs ---"
    )
    vtx_runs = []
    for depth, eps in vtx_configs:
        label = f"d{depth},e{eps:g}"
        t0 = time.perf_counter()
        vtx = Vortex(
            max_depth=depth,
            epsilon=eps,
            enable_coalescing=True,
            enable_buckets=False,
            enable_variance_split=True,
            enable_anchor_pstar=enable_anchor,
            r_max="auto",
        ).fit_from_hcnng(shared_ds, hcnng)
        seed_build_s = time.perf_counter() - t0
        v_stats = vtx.get_stats()

        preds, med_ms = benchmark_predict(lambda: vtx.predict(query_np), repeats=args.repeats)
        metrics = evaluate_seed_predictions(preds, query_np, gt_np, base_mm, d_opt, med_ms)
        tree_mb = (
            v_stats.get("total_nodes", 0) * 64.0
            + v_stats.get("total_bucket_entries", 0) * 4.0
        ) / (1024.0 * 1024.0)
        mem_mb = round(hcnng_total_mb + tree_mb, 2)

        rec = {
            "family": "VORTEX",
            "label": label,
            "max_depth": depth,
            "epsilon": eps,
            "enable_buckets": False,
            "enable_anchor_pstar": enable_anchor,
            "r_max": "auto",
            "effective_r_max": v_stats.get("effective_r_max", 0.0),
            "total_nodes": v_stats.get("total_nodes", 0),
            "total_bucket_entries": v_stats.get("total_bucket_entries", 0),
            "exact_leaves": v_stats.get("exact_leaves", 0),
            "approx_leaves": v_stats.get("approx_leaves", 0),
            "oob_leaves": v_stats.get("out_of_bounds_leaves", 0),
            "seed_build_time_s": seed_build_s,
            "total_index_time_s": hcnng_build_s + seed_build_s,
            "mem_mb": mem_mb,
            **metrics,
        }
        vtx_runs.append(rec)
        print(
            f"  VORTEX(depth={depth:2d}, eps={eps:4.5f}) -> QPS={rec['qps']:9.1f} | "
            f"Recall@1={rec['recall_at_1']*100:6.2f}% | Prox={rec['avg_proximity']:.4f} | "
            f"Nodes={rec['total_nodes']:,} | Build={seed_build_s:.2f}s"
        )
        del vtx
        gc.collect()

    del base_mm, hcnng, shared_ds
    gc.collect()

    pareto_recall = [
        pt[2]
        for pt in compute_pareto_frontier(
            [(r["qps"], r["recall_at_1"], r) for r in vtx_runs],
            maximize_x=True,
            maximize_y=True,
        )
    ]
    pareto_prox = [
        pt[2]
        for pt in compute_pareto_frontier(
            [(r["qps"], r["avg_proximity"], r) for r in vtx_runs],
            maximize_x=True,
            maximize_y=True,
        )
    ]

    ds_entry = {
        "n_base": n_base,
        "dim": dim,
        "n_queries": n_queries,
        "hcnng_build_time_s": hcnng_build_s,
        "hcnng_stats": h_stats,
        "kdt_runs": kdt_runs,
        "vtx_runs": vtx_runs,
        "vtx_pareto_recall1_labels": [r["label"] for r in pareto_recall],
        "vtx_pareto_proximity_labels": [r["label"] for r in pareto_prox],
    }
    render_tuning_charts(ds_name, ds_entry, figures_dir)
    return ds_entry


def generate_tuning_summary_and_report(all_data, figures_dir="results/figures"):
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)
    ds_names = list(all_data.keys())
    ds_labels = [f"{d.upper()} (d={all_data[d]['dim']})" for d in ds_names]

    # Build up to 6 clean series for grouped bar charts (KDT counts + min/max VORTEX configs)
    bar_series_time = {}
    bar_series_mem = {}
    for d in ds_names:
        entry = all_data[d]
        for r in entry["kdt_runs"]:
            name = f"KD-Tree ({r['num_trees']}T)"
            bar_series_time.setdefault(name, []).append(r["seed_build_time_s"])
            bar_series_mem.setdefault(name, []).append(r["mem_mb"])
        if entry["vtx_runs"]:
            first_v = entry["vtx_runs"][0]
            last_v = entry["vtx_runs"][-1]
            v_min_key = "VORTEX (Min Depth)"
            v_max_key = "VORTEX (Max Depth)"
            bar_series_time.setdefault(v_min_key, []).append(first_v["seed_build_time_s"])
            bar_series_mem.setdefault(v_min_key, []).append(first_v["mem_mb"])
            bar_series_time.setdefault(v_max_key, []).append(last_v["seed_build_time_s"])
            bar_series_mem.setdefault(v_max_key, []).append(last_v["mem_mb"])

    if len(bar_series_time) <= 6 and bar_series_time:
        render_grouped_bar_chart(
            categories=ds_labels,
            series_dict=bar_series_time,
            title="Seed Selector Build Time Comparison (Excl. Cached HCNNG Build)",
            x_label="Dataset",
            y_label="Seeder Build Time (Seconds) [Lower is Better]",
            output_path=str(figures_dir / "vortex_tuning_indexing_time_comparison.png"),
            unit="s",
            log_y=False,
        )
        render_grouped_bar_chart(
            categories=ds_labels,
            series_dict=bar_series_mem,
            title="Seed Selector Memory Footprint Comparison",
            x_label="Dataset",
            y_label="Memory Footprint (MB) [Lower is Better]",
            output_path=str(figures_dir / "vortex_tuning_memory_comparison.png"),
            unit="MB",
            log_y=False,
        )

    rows = []
    for d in ds_names:
        entry = all_data[d]
        pareto_r = set(entry.get("vtx_pareto_recall1_labels", []))
        pareto_p = set(entry.get("vtx_pareto_proximity_labels", []))
        for r in entry["kdt_runs"]:
            rows.append([
                d.upper(),
                "KD-Tree",
                r["label"],
                f"{r['qps']:,.1f}",
                f"{r['recall_at_1']*100:.2f}%",
                f"{r['avg_proximity']:.4f}",
                f"{r['seed_build_time_s']:.2f}s",
                f"{r['mem_mb']:.1f}",
                "-",
            ])
        for r in entry["vtx_runs"]:
            flags = []
            if r["label"] in pareto_r:
                flags.append("R@1")
            if r["label"] in pareto_p:
                flags.append("Prox")
            rows.append([
                d.upper(),
                "VORTEX",
                r["label"],
                f"{r['qps']:,.1f}",
                f"{r['recall_at_1']*100:.2f}%",
                f"{r['avg_proximity']:.4f}",
                f"{r['seed_build_time_s']:.2f}s",
                f"{r['mem_mb']:.1f}",
                ",".join(flags) if flags else "dominated",
            ])

    headers = [
        "Dataset", "Family", "Config", "Seed QPS",
        "Seed Recall@1", "Spatial Prox", "Seeder Build", "RAM (MB)", "VORTEX Pareto",
    ]
    table_md = format_markdown_table(headers, rows)

    plot_links = "\n".join(
        f"- **{d.upper()}**: "
        f"[QPS vs Recall@1](figures/vortex_tuning_qps_vs_recall1_{d}.png) | "
        f"[QPS vs Spatial Proximity](figures/vortex_tuning_qps_vs_proximity_{d}.png)"
        for d in ds_names
    )

    report_md = f"""# VORTEX Parameter Tuning vs FLANN KD-Trees (Seed-Level Report)

Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}

## 1. Experiment Design

Compares **VORTEX** built from the cached **HCNNG** adjacency graph (`enable_buckets=False`, `r_max="auto"`) across progressive `(max_depth, epsilon)` pairs against **FLANN KD-Trees** (`num_trees` $\\in \\{{1, 5, 10, 20\\}}$, `checks = num_trees`) strictly on standalone seed-selection metrics:
- **Seed QPS** (Queries Per Second of standalone `predict()`)
- **Seed Recall@1** (fraction of queries where selected seed matches exact 1-NN ground truth)
- **Seed Spatial Proximity** ($\\frac{{\\|q - p^*\\|_2}}{{\\|q - p_{{\\text{{seed}}}}\\|_2}}$)

---

## 2. Results Summary

{table_md}

---

## 3. Pareto Frontier Plots

{plot_links}
- [Seeder Build Time Comparison](figures/vortex_tuning_indexing_time_comparison.png)
- [Memory Footprint Comparison](figures/vortex_tuning_memory_comparison.png)
"""
    report_path = Path("results/vortex_tuning_report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        f.write(report_md)
    print(f"\nSaved VORTEX tuning report to {report_path}")


def replot_from_json(json_path="results/vortex_tuning_results.json", figures_dir="results/figures"):
    p = Path(json_path)
    if not p.exists():
        print(f"Error: {p} does not exist.")
        return
    with open(p, "r") as f:
        all_data = json.load(f)
    for ds_name, entry in all_data.items():
        render_tuning_charts(ds_name, entry, figures_dir)
    generate_tuning_summary_and_report(all_data, figures_dir=figures_dir)


def main():
    parser = argparse.ArgumentParser(description="Tune VORTEX (max_depth, epsilon) vs FLANN KD-Trees on SIFT/GIST.")
    parser.add_argument("--datasets", nargs="+", choices=["sift", "gist"], default=["sift", "gist"])
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--minsize", type=int, default=1000, help="HCNNG leaf cluster size threshold.")
    parser.add_argument("--num-trees", type=int, default=20, help="HCNNG clustering iterations.")
    parser.add_argument("--rebuild-graph", action="store_true", help="Rebuild cached .ivecs HCNNG graph.")
    parser.add_argument("--kdt-trees", type=int, nargs="+", default=[1, 5, 10, 20], help="FLANN KD-Tree counts.")
    parser.add_argument(
        "--vtx-configs",
        type=str,
        nargs="+",
        default=None,
        help="Optional list of DEPTH:EPSILON pairs (e.g. 6:0.40 10:0.20 14:0.08).",
    )
    parser.add_argument("--repeats", type=int, default=3, help="Timed prediction repeats for median QPS.")
    parser.add_argument("--no-anchor-pstar", action="store_true", help="Disable preserving non-empty anchor p* in empty boxes.")
    parser.add_argument("--replot", action="store_true", help="Re-render charts from saved JSON.")
    args = parser.parse_args()

    if args.replot:
        replot_from_json()
        return

    vtx_configs = parse_vtx_configs(args.vtx_configs)
    figures_dir = Path("results/figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    all_data = {}
    for ds in args.datasets:
        all_data[ds] = run_dataset_tuning(ds, args, vtx_configs, figures_dir)

    save_json(all_data, "results/vortex_tuning_results.json")
    generate_tuning_summary_and_report(all_data, figures_dir=figures_dir)
    print("\nVORTEX parameter tuning experiment completed.")


if __name__ == "__main__":
    main()
