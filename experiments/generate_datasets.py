"""
Dedicated synthetic dataset generator with precomputed exact Euclidean ground truth.

Generates:
- Distributions: Uniform in [0, 1]^d and Clustered (Gaussian Mixture, k=10) in [0, 1]^d.
- Dimensions: d in {32, 64, 128}.
- Scale: N = 10,000 training points, Q = 1,000 query points (reproducible with fixed seeds).
- Gold Results: Precomputed exact 1-NN index and Euclidean distance using vectorised chunked BLAS.
- Saved as compressed NumPy archive (.npz) in data/synthetic/.
"""

import os
import sys
import time
import argparse
from pathlib import Path
import numpy as np


def generate_uniform(n, dim, seed=42):
    """Generates n points uniformly distributed in [0, 1]^dim."""
    rng = np.random.default_rng(seed)
    return rng.uniform(0.0, 1.0, size=(n, dim)).astype(np.float32)


def generate_clustered(n, dim, n_clusters=10, std=0.05, seed=42, centers_seed=None):
    """
    Generates n points sampled from a Gaussian mixture model in [0, 1]^dim.
    Cluster centers are placed uniformly in [0.15, 0.85]^dim using centers_seed
    (defaults to seed if None). Points are clipped to [0, 1]^dim.
    """
    c_rng = np.random.default_rng(seed if centers_seed is None else centers_seed)
    centers = c_rng.uniform(0.15, 0.85, size=(n_clusters, dim)).astype(np.float32)

    p_rng = np.random.default_rng(seed)
    # Assign points to centers uniformly
    assignments = p_rng.integers(0, n_clusters, size=n)
    jitter = p_rng.normal(0.0, std, size=(n, dim)).astype(np.float32)
    points = centers[assignments] + jitter
    # Bounded to [0, 1]^d
    np.clip(points, 0.0, 1.0, out=points)
    return points


def compute_exact_ground_truth(train_data, query_data, chunk_size=200):
    """
    Computes exact Euclidean nearest neighbors (1-NN) using chunked vectorised distance matrix.
    Distance formula: ||q - p||^2 = ||q||^2 + ||p||^2 - 2 * q . p
    """
    n_queries = query_data.shape[0]
    n_train = train_data.shape[0]

    gt_indices = np.empty(n_queries, dtype=np.int32)
    gt_distances = np.empty(n_queries, dtype=np.float32)

    # Precompute squared norms
    train_sq = np.sum(train_data.astype(np.float64) ** 2, axis=1)  # (N,)

    for i in range(0, n_queries, chunk_size):
        end_idx = min(i + chunk_size, n_queries)
        q_chunk = query_data[i:end_idx].astype(np.float64)  # (C, d)
        q_sq = np.sum(q_chunk ** 2, axis=1, keepdims=True)  # (C, 1)

        # Pairwise squared distances: (C, N)
        # Using double precision for exact ground truth calculation to avoid numerical ties
        dists_sq = q_sq + train_sq - 2.0 * np.dot(q_chunk, train_data.T.astype(np.float64))
        # Handle numerical precision issues (prevent negative squared distances)
        np.maximum(dists_sq, 0.0, out=dists_sq)

        min_idx = np.argmin(dists_sq, axis=1)
        min_dist = np.sqrt(np.take_along_axis(dists_sq, min_idx[:, None], axis=1).squeeze(axis=1))

        gt_indices[i:end_idx] = min_idx.astype(np.int32)
        gt_distances[i:end_idx] = min_dist.astype(np.float32)

    return gt_indices, gt_distances


def generate_dataset_suite(scale="10k", dims=(32, 64, 128), distributions=("uniform", "clustered"), output_dir="data/synthetic"):
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    if scale == "10k":
        n_train = 10000
        n_query = 1000
    elif scale == "100k":
        n_train = 100000
        n_query = 1000
    elif scale == "1m":
        n_train = 1000000
        n_query = 1000
    else:
        raise ValueError(f"Unknown scale: {scale}. Choose from 10k, 100k, 1m.")

    print("=" * 80)
    print(f"GENERATING SYNTHETIC BENCHMARK DATASETS (Scale: N={n_train:,}, Q={n_query:,})")
    print(f"Target Directory: {out_path.resolve()}")
    print("=" * 80)

    summary_records = []

    for dist in distributions:
        for dim in dims:
            filename = f"{dist}_d{dim}_{scale}.npz"
            file_dest = out_path / filename

            print(f"\n[Generating] Distribution: {dist:<10} | Dimension: d={dim:<3} -> {filename}")
            t0 = time.perf_counter()

            if dist == "uniform":
                train_data = generate_uniform(n_train, dim, seed=42)
                query_data = generate_uniform(n_query, dim, seed=1337)
            elif dist == "clustered":
                train_data = generate_clustered(n_train, dim, n_clusters=10, std=0.05, seed=42, centers_seed=42)
                query_data = generate_clustered(n_query, dim, n_clusters=10, std=0.05, seed=1337, centers_seed=42)
            else:
                raise ValueError(f"Unsupported distribution: {dist}")

            t_gen = time.perf_counter() - t0

            # Compute gold ground truth
            t_gt0 = time.perf_counter()
            gt_indices, gt_distances = compute_exact_ground_truth(train_data, query_data)
            t_gt = time.perf_counter() - t_gt0

            # Save to compressed .npz archive
            np.savez_compressed(
                file_dest,
                train=train_data,
                query=query_data,
                gt_indices=gt_indices,
                gt_distances=gt_distances,
                distribution=dist,
                dim=dim,
                n_train=n_train,
                n_query=n_query,
                metric="euclidean",
            )

            file_size_mb = file_dest.stat().st_size / (1024 * 1024)
            print(f"  ✓ Saved to {filename} ({file_size_mb:.2f} MB)")
            print(f"  ✓ Data Gen Time: {t_gen * 1000:.1f} ms | Ground Truth Time: {t_gt * 1000:.1f} ms")

            summary_records.append({
                "distribution": dist,
                "dim": dim,
                "n_train": n_train,
                "n_query": n_query,
                "filename": filename,
                "size_mb": file_size_mb,
            })

    print("\n" + "=" * 80)
    print("DATASET GENERATION COMPLETE")
    print("=" * 80)
    for rec in summary_records:
        print(f"• {rec['filename']:<28} | {rec['distribution']:<10} | d={rec['dim']:<3} | Size: {rec['size_mb']:5.2f} MB")


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic benchmark datasets with exact ground truth.")
    parser.add_argument("--scale", type=str, default="10k", choices=["10k", "100k", "1m"],
                        help="Data scale: 10k (10,000 vectors), 100k (100,000 vectors), or 1m (1,000,000 vectors).")
    parser.add_argument("--dims", type=str, default="32,64,128",
                        help="Comma-separated ambient dimensions (default: 32,64,128).")
    parser.add_argument("--distributions", type=str, default="uniform,clustered",
                        help="Comma-separated distributions (default: uniform,clustered).")
    parser.add_argument("--output_dir", type=str, default="data/synthetic",
                        help="Output directory for generated .npz files.")

    args = parser.parse_args()
    dims = [int(d.strip()) for d in args.dims.split(",") if d.strip()]
    distributions = [d.strip() for d in args.distributions.split(",") if d.strip()]

    generate_dataset_suite(
        scale=args.scale,
        dims=dims,
        distributions=distributions,
        output_dir=args.output_dir
    )


if __name__ == "__main__":
    main()
