"""
Common benchmarking utilities, metrics, timing, and formatting for Python experiments.
"""

import math
import time
from pathlib import Path


def dist_l2(a, b):
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def compute_ground_truth(train_points, query_points):
    """Computes exact nearest neighbors using brute force."""
    gt = []
    for q in query_points:
        best_idx = 0
        best_d = float("inf")
        for i, p in enumerate(train_points):
            d = sum((x - y) ** 2 for x, y in zip(q, p))
            if d < best_d:
                best_d = d
                best_idx = i
        gt.append(best_idx)
    return gt


def evaluate_metrics(train_points, query_points, predictions, ground_truth, epsilon, tau_min, query_time_ms):
    """Computes recall@1, latency, QPS, and theoretical bound violation statistics."""
    n_queries = len(query_points)
    metrics = {
        "query_time_ms": query_time_ms,
        "qps": (n_queries / query_time_ms * 1000.0) if query_time_ms > 0 else 0.0,
        "avg_latency_us": (query_time_ms * 1000.0 / n_queries) if n_queries > 0 else 0.0,
        "recall_at_1": 0.0,
        "bound_violations": 0,
        "max_bound_ratio": 0.0,
        "max_relative_error": 0.0
    }

    correct = 0
    for i in range(n_queries):
        pred = predictions[i]
        opt = ground_truth[i]

        d_pred = dist_l2(query_points[i], train_points[pred])
        d_opt = dist_l2(query_points[i], train_points[opt])

        if pred == opt or abs(d_pred - d_opt) <= 1e-5:
            correct += 1

        excess = d_pred - d_opt
        allowed = epsilon * d_opt + tau_min

        if d_opt > 1e-7:
            rel_err = excess / d_opt
            if rel_err > metrics["max_relative_error"]:
                metrics["max_relative_error"] = rel_err

        ratio = excess / max(1e-7, allowed)
        if ratio > metrics["max_bound_ratio"]:
            metrics["max_bound_ratio"] = ratio

        if d_pred > (1.0 + epsilon) * d_opt + tau_min + 1e-5:
            metrics["bound_violations"] += 1

    metrics["recall_at_1"] = correct / n_queries
    return metrics


def format_table(headers, rows):
    col_widths = [len(h) for h in headers]
    for row in rows:
        for i, val in enumerate(row):
            col_widths[i] = max(col_widths[i], len(str(val)))
    header_line = "| " + " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers)) + " |"
    separator_line = "|-" + "-|-".join("-" * col_widths[i] for i in range(len(headers))) + "-|"
    data_lines = [
        "| " + " | ".join(str(val).ljust(col_widths[i]) for i, val in enumerate(row)) + " |"
        for row in rows
    ]
    return "\n".join([header_line, separator_line] + data_lines)

