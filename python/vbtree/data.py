"""
Synthetic data generation utilities in Python.
"""

import math
import random


def generate_uniform_data(n: int, dim: int, seed: int = 42, low: float = 0.0, high: float = 1.0):
    """Generates n points uniformly distributed in [low, high]^dim."""
    rng = random.Random(seed)
    data = []
    for _ in range(n):
        point = [rng.uniform(low, high) for _ in range(dim)]
        data.append(point)
    return data


def generate_sphere_data(n: int, dim: int, seed: int = 42, radius: float = 1.0):
    """Generates n points uniformly distributed on the surface of a hypersphere S^{dim-1}."""
    rng = random.Random(seed)
    data = []
    for _ in range(n):
        raw = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        norm = math.sqrt(sum(x * x for x in raw))
        if norm < 1e-9:
            norm = 1.0
        point = [(x / norm) * radius for x in raw]
        data.append(point)
    return data


def generate_manifold_data(n: int, ambient_dim: int = 64, intrinsic_dim: int = 4,
                           noise: float = 0.01, seed: int = 42):
    """
    Generates n points lying on an intrinsic low-dimensional manifold embedded in ambient_dim.
    Directly reflects Section 5.4 of the VB-Tree paper (low intrinsic dimensionality).
    """
    rng = random.Random(seed)
    # Generate random projection matrix from intrinsic_dim to ambient_dim
    proj = []
    for _ in range(intrinsic_dim):
        v = [rng.gauss(0.0, 1.0) for _ in range(ambient_dim)]
        norm = math.sqrt(sum(x * x for x in v))
        if norm < 1e-9:
            norm = 1.0
        proj.append([x / norm for x in v])

    data = []
    for _ in range(n):
        # Latent coordinates in [0, 1]^intrinsic_dim
        coords = [rng.uniform(0.0, 1.0) for _ in range(intrinsic_dim)]
        point = [0.0] * ambient_dim
        for k in range(intrinsic_dim):
            c = coords[k]
            v = proj[k]
            for j in range(ambient_dim):
                point[j] += c * v[j]
        # Add small ambient noise
        if noise > 0.0:
            for j in range(ambient_dim):
                point[j] += rng.gauss(0.0, noise)
        data.append(point)
    return data
