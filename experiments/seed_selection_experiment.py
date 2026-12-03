"""
Seed Selection Experiment on SIFT1M (d=128) and GIST1M (d=960).

Evaluates VORTEX as an entry-point (seed) selector for the faithful C++ HCNNG
(Hierarchical Clustering-based Nearest Neighbor Graphs) implementation,
comparing over the exact same built (and .ivecs-cached) HCNNG graph instance:
  1. HCNNG_RNG                : Baseline random initial vertex selection (jalvarm/hcnng)
  2. HCNNG_KDT                : 10 FLANN KD-Trees (num_trees=10, checks=10 per HCNNG paper)
  3. HCNNG_VTX (HCNNG-Graph)  : VORTEX tree (enable_buckets=False, r_max="auto")
                                built directly from the already-constructed HCNNG graph
  4. HCNNG_VTX (NN-Descent)   : VORTEX tree (enable_buckets=True, r_max="auto")
                                built with VORTEX's native NN-Descent + RNG graph oracle,
                                selecting the closest seed in the leaf bucket to the query

Target Metrics: Recall@100 vs QPS, Indexing Time, and Index Size.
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
from experiments.download_datasets import read_fvecs, read_ivecs
from experiments.common import (
    format_markdown_table,
    render_chart,
    render_chart_grid,
    render_grouped_bar_chart,
    save_json,
)


DATASET_PATHS = {
    "sift": {
        "label": "SIFT1M (d=128)",
        "dir": "data/sift",
        "base": "sift_base.fvecs",
        "query": "sift_query.fvecs",
        "gt": "sift_groundtruth.ivecs",
    },
    "gist": {
        "label": "GIST1M (d=960)",
        "dir": "data/gist",
        "base": "gist_base.fvecs",
        "query": "gist_query.fvecs",
        "gt": "gist_groundtruth.ivecs",
    },
}


def compute_recall_at_k(preds, gt_indices, k=100):
    """Computes mean Recall@k = |pred[:k] ∩ gt[:k]| / k across all queries."""
    n_queries = len(preds)
    if n_queries == 0:
        return 0.0
    total_recall = 0.0
    for i in range(n_queries):
        gt_set = set(gt_indices[i][:k].tolist())
        pred_set = set(preds[i][:k])
        total_recall += len(pred_set & gt_set) / float(k)
    return total_recall / n_queries


def load_texmex_dataset(name, data_dir="data"):
    spec = DATASET_PATHS[name]
    ds_dir = Path(data_dir) / name if data_dir != "data" else Path(spec["dir"])
    base_path = ds_dir / spec["base"]
    query_path = ds_dir / spec["query"]
    gt_path = ds_dir / spec["gt"]

    for p in (base_path, query_path, gt_path):
        if not p.exists():
            raise FileNotFoundError(
                f"Missing {p}. Run `python3 experiments/download_datasets.py --datasets {name}` first."
            )

    print(f"Loading {spec['label']} from {ds_dir} ...")
    t0 = time.perf_counter()
    base = read_fvecs(base_path)
    queries = read_fvecs(query_path)
    gt = read_ivecs(gt_path)
    print(
        f"  Loaded base={base.shape}, queries={queries.shape}, gt={gt.shape} "
        f"in {time.perf_counter() - t0:.2f} s"
    )
    return base, queries, gt


def kdt_label(num_trees, total_kdt_counts=1):
    if total_kdt_counts <= 1:
        return "HCNNG_KDT"
    return f"HCNNG_KDT ({num_trees} tree)" if num_trees == 1 else f"HCNNG_KDT ({num_trees} trees)"


def ordered_algorithm_names(results_dict):
    """Returns algorithm keys in canonical plot/report order."""
    names = []
    if "HCNNG_RNG" in results_dict:
        names.append("HCNNG_RNG")

    kdt_keys = []
    for k in results_dict:
        if k == "HCNNG_KDT":
            kdt_keys.append((0, k))
        elif k.startswith("HCNNG_KDT ("):
            try:
                m = int(k.split("(")[1].split()[0])
            except (IndexError, ValueError):
                m = 9999
            kdt_keys.append((m, k))
    kdt_keys.sort(key=lambda x: (x[0], x[1]))
    names.extend(k for _, k in kdt_keys)

    for tail in ("HCNNG_VTX (HCNNG-Graph)", "HCNNG_VTX (NN-Descent)"):
        if tail in results_dict:
            names.append(tail)
    for k in results_dict:
        if k not in names:
            names.append(k)
    return names


def get_algorithm_style(alg_name, kdt_index=0):
    if alg_name == "HCNNG_RNG":
        return (0.45, 0.48, 0.55), "circle"
    if alg_name == "HCNNG_KDT":
        return (0.10, 0.46, 0.82), "square"
    if alg_name == "HCNNG_VTX (HCNNG-Graph)":
        return (0.83, 0.18, 0.18), "diamond"
    if alg_name == "HCNNG_VTX (NN-Descent)":
        return (0.96, 0.49, 0.0), "triangle"
    kdt_palette = [
        (0.42, 0.70, 0.94),
        (0.10, 0.46, 0.82),
        (0.05, 0.23, 0.58),
        (0.16, 0.63, 0.60),
    ]
    return kdt_palette[kdt_index % len(kdt_palette)], "square"


def compute_visible_qps_limits(series_list, recall_min, recall_max, qps_min=None, qps_max=None, log_y=False):
    """Computes tight QPS axis bounds from points within [recall_min, recall_max]."""
    from experiments.common import compute_pareto_frontier

    if qps_min is not None and qps_max is not None:
        return (qps_min, qps_max)

    visible_y = []
    for s in series_list:
        pts = compute_pareto_frontier(s["points"], maximize_x=True, maximize_y=True)
        for x, y, *_ in pts:
            if recall_min - 1e-9 <= x <= recall_max + 1e-9:
                if not log_y or y > 0:
                    visible_y.append(y)

    if not visible_y:
        visible_y = [p[1] for s in series_list for p in s["points"] if not log_y or p[1] > 0]
    if not visible_y:
        return (qps_min, qps_max) if (qps_min is not None or qps_max is not None) else None

    min_v = min(visible_y)
    max_v = max(visible_y)
    if log_y:
        auto_min = min_v * 0.90
        auto_max = max_v * 1.10
    else:
        span = max_v - min_v if max_v > min_v else max(1.0, max_v * 0.2)
        auto_min = max(0.0, min_v - 0.08 * span)
        auto_max = max_v + 0.08 * span

    lo = qps_min if qps_min is not None else auto_min
    hi = qps_max if qps_max is not None else auto_max
    return (lo, hi)


def _build_dataset_series(ds_results):
    series_list = []
    kdt_idx = 0
    for alg_name in ordered_algorithm_names(ds_results):
        runs = ds_results.get(alg_name, [])
        if not runs:
            continue
        color, marker = get_algorithm_style(alg_name, kdt_idx)
        if alg_name.startswith("HCNNG_KDT"):
            kdt_idx += 1
        series_list.append({
            "name": alg_name,
            "points": [(r["recall_at_100"], r["qps"], f"T={r['T']}") for r in runs],
            "color": color,
            "marker": marker,
            "draw_pareto": True,
        })
    return series_list


def render_dataset_charts(
    ds_name,
    ds_results,
    n_base,
    dim,
    figures_dir,
    recall_limits=(0.50, 1.00),
    qps_limits=None,
    log_qps=False,
):
    figures_dir = Path(figures_dir)
    figures_dir.mkdir(parents=True, exist_ok=True)

    series_list = _build_dataset_series(ds_results)

    qps_min, qps_max = qps_limits if qps_limits is not None else (None, None)
    y_limits = compute_visible_qps_limits(
        series_list,
        recall_min=recall_limits[0],
        recall_max=recall_limits[1],
        qps_min=qps_min,
        qps_max=qps_max,
        log_y=log_qps,
    )

    out_path = figures_dir / f"seed_selection_qps_vs_recall100_{ds_name}.pdf"
    render_chart(
        series_list=series_list,
        title="",
        x_label="Recall@100",
        y_label="QPS (log scale)" if log_qps else "QPS",
        output_path=str(out_path),
        width=900,
        height=580,
        log_x=False,
        log_y=log_qps,
        x_limits=recall_limits,
        y_limits=y_limits,
        x_is_percent=True,
        y_is_percent=False,
        label_font_size=22,
        tick_font_size=19,
        legend_font_size=19,
        legend_loc="auto",
    )


def get_hcnng_cache_paths(ds_name, args):
    ds_dir = Path(args.data_dir) / ds_name if args.data_dir != "data" else Path(DATASET_PATHS[ds_name]["dir"])
    ivecs_path = ds_dir / f"hcnng_{ds_name}_min{args.minsize}_t{args.num_trees}_mst3_s42.ivecs"
    meta_path = ivecs_path.with_suffix(".meta.json")
    return ivecs_path, meta_path


def run_dataset_experiment(ds_name, args, figures_dir):
    base_np, query_np, gt_np = load_texmex_dataset(ds_name, data_dir=args.data_dir)
    n_base, dim = base_np.shape
    n_queries = query_np.shape[0]
    k = args.k

    dataset_mb = (n_base * dim * 4.0) / (1024.0 * 1024.0)

    print("\n" + "=" * 80)
    print(f"SEED SELECTION EXPERIMENT: {ds_name.upper()} | N={n_base:,}, d={dim}, Q={n_queries:,}, k={k}")
    print("=" * 80)

    ds_results = {}
    total_stages = 3 + len(args.kdt_trees)
    stage = 1

    # Transfer base array into single SharedDataset capsule, then drop Python copy to save RAM
    t_share0 = time.perf_counter()
    shared_ds = SharedDataset(base_np)
    del base_np
    gc.collect()
    print(f"Created C++ SharedDataset ({dataset_mb:.1f} MB) in {time.perf_counter() - t_share0:.2f} s")

    # 1. Load cached HCNNG graph or build & save ONE shared HCNNG graph instance
    ivecs_path, meta_path = get_hcnng_cache_paths(ds_name, args)
    hcnng = HcnngGraph(
        min_cluster_size=args.minsize,
        num_trees=args.num_trees,
        max_mst_degree=3,
        seed=42,
    )
    loaded_from_cache = False
    hcnng_build_s = None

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
                t_load0 = time.perf_counter()
                hcnng.load(shared_ds, str(ivecs_path))
                load_s = time.perf_counter() - t_load0
                hcnng_build_s = float(meta.get("build_time_s", load_s))
                loaded_from_cache = True
                print(
                    f"  Loaded cached HCNNG graph in {load_s:.2f} s "
                    f"(recorded original build time: {hcnng_build_s:.2f} s)"
                )
            else:
                print("  Cache metadata mismatch; rebuilding HCNNG graph.")
        except Exception as exc:
            print(f"  Cache load failed ({exc}); rebuilding HCNNG graph.")

    if not loaded_from_cache:
        print(f"\n--- Building Shared HCNNG Graph (minsize={args.minsize}, num_trees={args.num_trees}) ---")
        t_h0 = time.perf_counter()
        hcnng.fit(shared_ds)
        hcnng_build_s = time.perf_counter() - t_h0
        hcnng.save(str(ivecs_path))
        h_stats_tmp = hcnng.get_stats()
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
                    "build_time_s": hcnng_build_s,
                    "hcnng_stats": h_stats_tmp,
                },
                f,
                indent=2,
            )
        print(f"  Cached HCNNG graph to {ivecs_path} (+ {meta_path.name})")

    h_stats = hcnng.get_stats()
    # Memory: dataset + directed adjacency lists (2 * num_edges ints + N vector headers)
    hcnng_graph_mb = (h_stats["num_edges"] * 2.0 * 4.0 + n_base * 24.0) / (1024.0 * 1024.0)
    hcnng_total_mb = round(dataset_mb + hcnng_graph_mb, 2)
    print(
        f"  HCNNG Build: {hcnng_build_s:.2f} s | Edges: {h_stats['num_edges']:,} | "
        f"Avg Deg: {h_stats['avg_degree']:.2f} (Max: {h_stats['max_degree']}) | Index Size: {hcnng_total_mb:.2f} MB"
    )

    # 2. Evaluate HCNNG_RNG
    print(f"\n--- [{stage}/{total_stages}] Evaluating HCNNG_RNG (Random Entry Point) ---")
    stage += 1
    rng_runs = []
    for T in args.T:
        t0 = time.perf_counter()
        preds, avg_evals, seed_ms, total_ms = hcnng.predict_rng(query_np, k=k, T=T, seed=1337)
        wall_s = time.perf_counter() - t0
        rec = compute_recall_at_k(preds, gt_np, k=k)
        qps = n_queries / (total_ms / 1000.0) if total_ms > 0 else n_queries / max(1e-9, wall_s)
        rng_runs.append({
            "algorithm": "HCNNG_RNG",
            "T": T,
            "recall_at_100": rec,
            "qps": qps,
            "avg_dist_comps": avg_evals,
            "seed_time_ms": seed_ms,
            "total_search_ms": total_ms,
            "build_time_s": hcnng_build_s,
            "mem_mb": hcnng_total_mb,
        })
        print(f"  T={T:4d} -> Recall@{k}={rec*100:6.2f}% | QPS={qps:8.1f} | AvgDistEvals={avg_evals:6.1f}")
    ds_results["HCNNG_RNG"] = rng_runs

    # 3. Evaluate HCNNG_KDT across configured FLANN KD-Tree counts (default: 10 trees)
    for kdt_trees in args.kdt_trees:
        kdt_checks = kdt_trees if args.kdt_checks is None else args.kdt_checks
        alg_label = kdt_label(kdt_trees, total_kdt_counts=len(args.kdt_trees))
        print(
            f"\n--- [{stage}/{total_stages}] Evaluating {alg_label} "
            f"(FLANN KD-Trees: num_trees={kdt_trees}, checks={kdt_checks}) ---"
        )
        stage += 1
        t_k0 = time.perf_counter()
        kdt = FlannKDTree(num_trees=kdt_trees).fit(shared_ds)
        kdt_build_s = time.perf_counter() - t_k0
        kdt_index_s = hcnng_build_s + kdt_build_s
        # FLANN stores internal float buffer + randomized trees
        kdt_struct_mb = (kdt_trees * 2.0 * n_base * 32.0 + dataset_mb * (1024.0 * 1024.0)) / (1024.0 * 1024.0)
        kdt_total_mb = round(hcnng_total_mb + kdt_struct_mb, 2)
        print(f"  KD-Tree Build: {kdt_build_s:.2f} s | Combined Index Time: {kdt_index_s:.2f} s | RAM: {kdt_total_mb:.2f} MB")

        kdt_runs = []
        for T in args.T:
            t0 = time.perf_counter()
            preds, avg_evals, seed_ms, total_ms = hcnng.predict_kdt(
                query_np, kdt, checks=kdt_checks, k=k, T=T
            )
            wall_s = time.perf_counter() - t0
            rec = compute_recall_at_k(preds, gt_np, k=k)
            qps = n_queries / (total_ms / 1000.0) if total_ms > 0 else n_queries / max(1e-9, wall_s)
            kdt_runs.append({
                "algorithm": alg_label,
                "kdt_trees": kdt_trees,
                "kdt_checks": kdt_checks,
                "T": T,
                "recall_at_100": rec,
                "qps": qps,
                "avg_dist_comps": avg_evals + kdt_checks,
                "graph_dist_comps": avg_evals,
                "seed_time_ms": seed_ms,
                "total_search_ms": total_ms,
                "build_time_s": kdt_index_s,
                "seed_build_time_s": kdt_build_s,
                "mem_mb": kdt_total_mb,
            })
            print(
                f"  T={T:4d} -> Recall@{k}={rec*100:6.2f}% | QPS={qps:8.1f} | "
                f"GraphEvals={avg_evals:6.1f} | SeedTime={seed_ms:6.2f} ms"
            )
        ds_results[alg_label] = kdt_runs

        # Reclaim FLANN KD-Tree RAM before next tree count or VORTEX
        del kdt
        gc.collect()

    # 4. Evaluate HCNNG_VTX (HCNNG-Graph) -- reuses existing HCNNG graph (zero NN-Descent)
    print(
        f"\n--- [{stage}/{total_stages}] Evaluating HCNNG_VTX (HCNNG-Graph: depth={args.vtx_depth}, "
        f"buckets=False, r_max='auto') ---"
    )
    stage += 1
    t_vs0 = time.perf_counter()
    vtx_shared = Vortex(
        max_depth=args.vtx_depth,
        epsilon=args.vtx_epsilon,
        enable_coalescing=True,
        enable_buckets=False,
        enable_variance_split=True,
        r_max="auto",
    ).fit_from_hcnng(shared_ds, hcnng)
    vtx_shared_build_s = time.perf_counter() - t_vs0
    vs_stats = vtx_shared.get_stats()
    vs_index_s = hcnng_build_s + vtx_shared_build_s
    vs_bucket_entries = vs_stats.get("total_bucket_entries", 0)
    vs_tree_mb = (vs_stats.get("total_nodes", 0) * 64.0 + vs_bucket_entries * 4.0) / (1024.0 * 1024.0)
    vs_total_mb = round(hcnng_total_mb + vs_tree_mb, 2)
    print(
        f"  VORTEX (HCNNG-Graph) Build: {vtx_shared_build_s:.2f} s | Nodes: {vs_stats.get('total_nodes', 0):,} | "
        f"r_max={vs_stats.get('effective_r_max', 0.0):.3f} | Combined Index Time: {vs_index_s:.2f} s | Index Size: {vs_total_mb:.2f} MB"
    )

    vtx_shared_runs = []
    for T in args.T:
        t0 = time.perf_counter()
        preds, avg_evals, seed_ms, total_ms = hcnng.predict_vtx(query_np, vtx_shared, k=k, T=T)
        wall_s = time.perf_counter() - t0
        rec = compute_recall_at_k(preds, gt_np, k=k)
        qps = n_queries / (total_ms / 1000.0) if total_ms > 0 else n_queries / max(1e-9, wall_s)
        vtx_shared_runs.append({
            "algorithm": "HCNNG_VTX (HCNNG-Graph)",
            "T": T,
            "recall_at_100": rec,
            "qps": qps,
            "avg_dist_comps": avg_evals,
            "seed_time_ms": seed_ms,
            "total_search_ms": total_ms,
            "build_time_s": vs_index_s,
            "seed_build_time_s": vtx_shared_build_s,
            "mem_mb": vs_total_mb,
            "vortex_nodes": vs_stats.get("total_nodes", 0),
            "total_bucket_entries": vs_bucket_entries,
            "effective_r_max": vs_stats.get("effective_r_max", 0.0),
        })
        print(
            f"  T={T:4d} -> Recall@{k}={rec*100:6.2f}% | QPS={qps:8.1f} | "
            f"GraphEvals={avg_evals:6.1f} | SeedTime={seed_ms:6.2f} ms"
        )
    ds_results["HCNNG_VTX (HCNNG-Graph)"] = vtx_shared_runs

    del vtx_shared
    gc.collect()

    # 5. Evaluate HCNNG_VTX (NN-Descent) -- native VORTEX RNG graph + tree with candidate buckets
    print(
        f"\n--- [{stage}/{total_stages}] Evaluating HCNNG_VTX (NN-Descent: depth={args.vtx_depth}, eps={args.vtx_epsilon}, "
        f"k_pool={args.vtx_kpool}, deg={args.vtx_max_degree}, min_deg={args.vtx_min_degree}, "
        f"iters={args.vtx_iters}, buckets=True, r_max='auto') ---"
    )
    t_vn0 = time.perf_counter()
    vtx_nnd = Vortex(
        max_depth=args.vtx_depth,
        epsilon=args.vtx_epsilon,
        k_pool=args.vtx_kpool,
        max_degree=args.vtx_max_degree,
        min_degree=args.vtx_min_degree,
        iters=args.vtx_iters,
        enable_coalescing=True,
        enable_buckets=True,
        enable_variance_split=True,
        r_max="auto",
    ).fit(shared_ds)
    vtx_nnd_build_s = time.perf_counter() - t_vn0
    vn_stats = vtx_nnd.get_stats()
    vn_index_s = hcnng_build_s + vtx_nnd_build_s
    vn_bucket_entries = vn_stats.get("total_bucket_entries", 0)
    vn_avg_bucket = vn_bucket_entries / max(1, vn_stats.get("leaf_nodes", 1))
    vn_tree_mb = (vn_stats.get("total_nodes", 0) * 64.0 + vn_bucket_entries * 4.0) / (1024.0 * 1024.0)
    vn_total_mb = round(hcnng_total_mb + vn_tree_mb, 2)
    print(
        f"  VORTEX (NN-Descent) Build: {vtx_nnd_build_s:.2f} s | Nodes: {vn_stats.get('total_nodes', 0):,} | "
        f"AvgBucket: {vn_avg_bucket:.2f} | r_max={vn_stats.get('effective_r_max', 0.0):.3f} | "
        f"Combined Index Time: {vn_index_s:.2f} s | RAM: {vn_total_mb:.2f} MB"
    )

    vtx_nnd_runs = []
    for T in args.T:
        t0 = time.perf_counter()
        preds, avg_evals, seed_ms, total_ms = hcnng.predict_vtx(query_np, vtx_nnd, k=k, T=T)
        wall_s = time.perf_counter() - t0
        rec = compute_recall_at_k(preds, gt_np, k=k)
        qps = n_queries / (total_ms / 1000.0) if total_ms > 0 else n_queries / max(1e-9, wall_s)
        vtx_nnd_runs.append({
            "algorithm": "HCNNG_VTX (NN-Descent)",
            "T": T,
            "recall_at_100": rec,
            "qps": qps,
            "avg_dist_comps": avg_evals,
            "seed_time_ms": seed_ms,
            "total_search_ms": total_ms,
            "build_time_s": vn_index_s,
            "seed_build_time_s": vtx_nnd_build_s,
            "mem_mb": vn_total_mb,
            "vortex_nodes": vn_stats.get("total_nodes", 0),
            "avg_bucket_size": vn_avg_bucket,
            "total_bucket_entries": vn_bucket_entries,
            "effective_r_max": vn_stats.get("effective_r_max", 0.0),
        })
        print(
            f"  T={T:4d} -> Recall@{k}={rec*100:6.2f}% | QPS={qps:8.1f} | "
            f"GraphEvals={avg_evals:6.1f} | SeedTime={seed_ms:6.2f} ms"
        )
    ds_results["HCNNG_VTX (NN-Descent)"] = vtx_nnd_runs

    del vtx_nnd, hcnng, shared_ds
    gc.collect()

    render_dataset_charts(
        ds_name,
        ds_results,
        n_base,
        dim,
        figures_dir,
        recall_limits=(args.recall_min, args.recall_max),
        qps_limits=(args.qps_min, args.qps_max),
        log_qps=args.log_qps,
    )
    return {
        "n_base": n_base,
        "dim": dim,
        "n_queries": n_queries,
        "hcnng_stats": h_stats,
        "results": ds_results,
    }


def generate_summary_plots_and_report(
    all_data,
    figures_dir="results/figures",
    recall_limits=(0.50, 1.00),
    qps_limits=(None, None),
    log_qps=False,
):
    figures_dir = Path(figures_dir)
    ds_names = list(all_data.keys())
    merged_results = {}
    for d in ds_names:
        merged_results.update(all_data[d]["results"])
    algs = ordered_algorithm_names(merged_results)
    ds_labels = [d.upper() for d in ds_names]

    if len(ds_names) >= 2:
        qps_min, qps_max = qps_limits if qps_limits is not None else (None, None)
        pair_row = []
        for d in ds_names:
            series = _build_dataset_series(all_data[d]["results"])
            y_lim = compute_visible_qps_limits(
                series,
                recall_min=recall_limits[0],
                recall_max=recall_limits[1],
                qps_min=qps_min,
                qps_max=qps_max,
                log_y=log_qps,
            )
            pair_row.append({
                "series_list": series,
                "log_x": False,
                "log_y": log_qps,
                "x_limits": recall_limits,
                "y_limits": y_lim,
                "x_is_percent": True,
                "y_is_percent": False,
            })
        render_chart_grid(
            panels=[pair_row],
            output_path=str(figures_dir / "seed_selection_qps_vs_recall100_pair.pdf"),
            row_labels=None,
            col_labels=[d.upper() for d in ds_names],
            x_label="Recall@100",
            y_label="QPS (log scale)" if log_qps else "QPS",
            width=1280,
            height=540,
            share_x=True,
            share_y=False,
            label_font_size=24,
            tick_font_size=20,
            header_font_size=24,
            legend_font_size=21,
        )

    indexing_times = {a: [] for a in algs}
    memory_mb = {a: [] for a in algs}
    table_rows = []

    for d in ds_names:
        res = all_data[d]["results"]
        for a in algs:
            runs = res.get(a, [])
            indexing_times[a].append(runs[0]["build_time_s"] if runs else 0.0)
            memory_mb[a].append(runs[0]["mem_mb"] if runs else 0.0)

        by_alg_t = {a: {r["T"]: r for r in res.get(a, [])} for a in algs}
        t_values = [r["T"] for r in res.get("HCNNG_RNG", [])]
        for T_val in t_values:
            row = [d.upper(), str(T_val)]
            for a in algs:
                run = by_alg_t.get(a, {}).get(T_val)
                if run is not None:
                    row.append(f"{run['recall_at_100']*100:.2f}% ({run['qps']:,.0f} QPS)")
                else:
                    row.append("-")
            table_rows.append(row)

    render_grouped_bar_chart(
        categories=ds_labels,
        series_dict=indexing_times,
        title="",
        x_label="Dataset",
        y_label="Build Time (s)",
        output_path=str(figures_dir / "seed_selection_indexing_time_comparison.pdf"),
        unit="s",
        log_y=False,
    )
    render_grouped_bar_chart(
        categories=ds_labels,
        series_dict=memory_mb,
        title="",
        x_label="Dataset",
        y_label="Index Size (MB)",
        output_path=str(figures_dir / "seed_selection_index_size_comparison.pdf"),
        unit="MB",
        log_y=False,
    )

    headers = ["Dataset", "T (Max Evals)", *algs]
    table_md = format_markdown_table(headers, table_rows)

    plot_links = "\n".join(
        f"- **{d.upper()}**: [Recall@100 vs QPS](figures/seed_selection_qps_vs_recall100_{d}.pdf)"
        for d in ds_names
    )
    if len(ds_names) >= 2:
        plot_links += "\n- **SIFT & GIST (Side-by-Side)**: [Recall@100 vs QPS Pair](figures/seed_selection_qps_vs_recall100_pair.pdf)"

    kdt_summary = ", ".join(a for a in algs if a.startswith("HCNNG_KDT")) or "HCNNG_KDT"
    report_md = f"""# HCNNG Seed Selection Experiment Report (SIFT & GIST)

Generated on: {time.strftime('%Y-%m-%d %H:%M:%S')}

## 1. Experiment Overview

Evaluates **VORTEX** as an entry-point selector for **HCNNG** (`minsize=1000`, `num_trees=20`), compared over the **exact same built (`.ivecs`-cached) HCNNG graph instance** against:
- **`HCNNG_RNG`**: Default random vertex selection (`jalvarm/hcnng` baseline).
- **`{kdt_summary}`**: FLANN KD-Tree seeder (`num_trees=10`, `checks=10`, matching the HCNNG paper).
- **`HCNNG_VTX (HCNNG-Graph)`**: VORTEX tree (`enable_buckets=False`, `r_max="auto"`) built directly from the HCNNG adjacency graph.
- **`HCNNG_VTX (NN-Descent)`**: VORTEX tree (`enable_buckets=True`, `r_max="auto"`) built with VORTEX's native NN-Descent graph, returning the closest seed in the leaf bucket.

---

## 2. Recall@100 & QPS Summary

{table_md}

---

## 3. Visualizations

### 3.1 Recall@100 vs QPS Pareto Curves
{plot_links}

### 3.2 Indexing Time & Index Size
- [Indexing Time Comparison](figures/seed_selection_indexing_time_comparison.pdf)
- [Index Size Comparison](figures/seed_selection_index_size_comparison.pdf)
"""

    report_path = Path("results/seed_selection_report.md")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    with open(report_path, "w") as f:
        f.write(report_md)
    print(f"\nSaved Seed Selection benchmark report to {report_path}")


def replot_from_json(
    json_path="results/seed_selection_results.json",
    figures_dir="results/figures",
    recall_limits=(0.50, 1.00),
    qps_limits=(None, None),
    log_qps=False,
):
    p = Path(json_path)
    if not p.exists():
        print(f"Error: {p} does not exist.")
        return
    with open(p, "r") as f:
        all_data = json.load(f)
    for ds_name, entry in all_data.items():
        render_dataset_charts(
            ds_name,
            entry["results"],
            entry["n_base"],
            entry["dim"],
            figures_dir,
            recall_limits=recall_limits,
            qps_limits=qps_limits,
            log_qps=log_qps,
        )
    generate_summary_plots_and_report(
        all_data,
        figures_dir=figures_dir,
        recall_limits=recall_limits,
        qps_limits=qps_limits,
        log_qps=log_qps,
    )


def main():
    parser = argparse.ArgumentParser(description="Run HCNNG seed-selection experiment on SIFT and GIST.")
    parser.add_argument("--datasets", nargs="+", choices=["sift", "gist"], default=["sift", "gist"])
    parser.add_argument("--data-dir", type=str, default="data")
    parser.add_argument("--minsize", type=int, default=1000, help="HCNNG leaf cluster size threshold.")
    parser.add_argument("--num-trees", type=int, default=20, help="HCNNG clustering iterations.")
    parser.add_argument("--k", type=int, default=100, help="Recall@k target (default: 100).")
    parser.add_argument("--T", type=int, nargs="+", default=[100, 200, 300, 500, 1000, 1500, 2000, 2500, 3000, 4000, 5000, 7000], help="HCNNG search eval budgets.")
    parser.add_argument("--kdt-trees", type=int, nargs="+", default=[10], help="FLANN KD-Tree counts (HCNNG_KDT; default: 10).")
    parser.add_argument("--kdt-checks", type=int, default=None, help="Override FLANN checks per query (defaults to num_trees).")
    parser.add_argument("--rebuild-graph", action="store_true", help="Ignore cached .ivecs HCNNG graph and rebuild from scratch.")
    parser.add_argument("--vtx-depth", type=int, default=20, help="VORTEX tree max depth.")
    parser.add_argument("--vtx-epsilon", type=float, default=0.01, help="VORTEX epsilon.")
    parser.add_argument("--vtx-kpool", type=int, default=16, help="NN-Descent candidate pool for HCNNG_VTX (NN-Descent).")
    parser.add_argument("--vtx-max-degree", type=int, default=16, help="NN-Descent max degree (caps candidate bucket size at max_degree + 1).")
    parser.add_argument("--vtx-min-degree", type=int, default=8, help="NN-Descent min degree.")
    parser.add_argument("--vtx-iters", type=int, default=5, help="NN-Descent iterations.")
    parser.add_argument("--recall-min", type=float, default=0.50, help="Minimum Recall@100 shown on X-axis (default: 0.50).")
    parser.add_argument("--recall-max", type=float, default=1.00, help="Maximum Recall@100 shown on X-axis (default: 1.00).")
    parser.add_argument("--qps-min", type=float, default=None, help="Minimum QPS shown on Y-axis (default: tight auto-fit).")
    parser.add_argument("--qps-max", type=float, default=None, help="Maximum QPS shown on Y-axis (default: tight auto-fit).")
    parser.add_argument("--log-qps", action="store_true", help="Use logarithmic scale for QPS Y-axis.")
    parser.add_argument("--replot", action="store_true", help="Re-render charts from saved JSON.")
    args = parser.parse_args()

    if args.replot:
        replot_from_json(
            recall_limits=(args.recall_min, args.recall_max),
            qps_limits=(args.qps_min, args.qps_max),
            log_qps=args.log_qps,
        )
        return

    figures_dir = Path("results/figures")
    figures_dir.mkdir(parents=True, exist_ok=True)

    all_data = {}
    for ds in args.datasets:
        all_data[ds] = run_dataset_experiment(ds, args, figures_dir)

    save_json(all_data, "results/seed_selection_results.json")
    generate_summary_plots_and_report(
        all_data,
        figures_dir=figures_dir,
        recall_limits=recall_limits,
        qps_limits=qps_limits,
        log_qps=log_qps,
    )


if __name__ == "__main__":
    main()
