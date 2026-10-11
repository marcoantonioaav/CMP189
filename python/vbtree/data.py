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
        # Sample standard normal coordinates
        raw = [rng.gauss(0.0, 1.0) for _ in range(dim)]
        norm = math.sqrt(sum(x * x for x in raw))
        if norm < 1e-9:
            norm = 1.0
        point = [(x / norm) * radius for x in raw]
        data.append(point)
    return data

