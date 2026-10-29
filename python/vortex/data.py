"""
Synthetic and benchmark dataset generators for VORTEX experiments.
"""

import math
import random


def generate_uniform_data(n, dim, seed=42):
    """
    Generate n uniform random points in [0, 1]^dim.
    """
    rng = random.Random(seed)
    return [[rng.uniform(0.0, 1.0) for _ in range(dim)] for _ in range(n)]


def generate_manifold_data(n, ambient_dim, intrinsic_dim=4, seed=42):
    """
    Generate n points embedded on an intrinsic_dim manifold in ambient_dim space.
    """
    rng = random.Random(seed)
    # Random orthogonal projection matrix
    A = [[rng.gauss(0.0, 1.0) for _ in range(intrinsic_dim)] for _ in range(ambient_dim)]
    # Orthonormalize via Gram-Schmidt
    for j in range(intrinsic_dim):
        norm = math.sqrt(sum(A[i][j] ** 2 for i in range(ambient_dim)))
        if norm > 1e-9:
            for i in range(ambient_dim):
                A[i][j] /= norm
        for k in range(j + 1, intrinsic_dim):
            proj = sum(A[i][j] * A[i][k] for i in range(ambient_dim))
            for i in range(ambient_dim):
                A[i][k] -= proj * A[i][j]

    points = []
    for _ in range(n):
        coords = [rng.uniform(-1.0, 1.0) for _ in range(intrinsic_dim)]
        pt = [0.0] * ambient_dim
        for i in range(ambient_dim):
            pt[i] = sum(A[i][j] * coords[j] for j in range(intrinsic_dim)) + rng.gauss(0.0, 0.01)
        points.append(pt)
    return points


def generate_cluster_data(n, dim, n_clusters=5, seed=42):
    """
    Generate n points sampled from Gaussian mixture clusters in [0, 1]^dim.
    """
    rng = random.Random(seed)
    centers = [[rng.uniform(0.2, 0.8) for _ in range(dim)] for _ in range(n_clusters)]
    points = []
    for _ in range(n):
        c = rng.choice(centers)
        pt = [max(0.0, min(1.0, c[j] + rng.gauss(0.0, 0.05))) for j in range(dim)]
        points.append(pt)
    return points


def generate_toy_2d(n=20, seed=42):
    """
    Generate a 2D toy dataset with well-distributed points for Voronoi diagram visualization.
    """
    rng = random.Random(seed)
    points = []
    # Mix random points and grid-jittered points to ensure clean Voronoi boundaries
    for _ in range(n):
        points.append([round(rng.uniform(0.08, 0.92), 4), round(rng.uniform(0.08, 0.92), 4)])
    return points

