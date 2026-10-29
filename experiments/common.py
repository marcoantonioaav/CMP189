"""
Common benchmarking utilities, metrics, timing, and PyCairo plotting for VORTEX experiments.
"""

import os
import math
import json
import time
from pathlib import Path
import cairo


def dist_l2(a, b):
    """Euclidean distance between two vectors."""
    return math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b)))


def compute_ground_truth(train_points, query_points):
    """
    Computes exact nearest neighbors using brute force.
    Returns:
        gt_indices: list[int]
        gt_distances: list[float]
    """
    gt_indices = []
    gt_distances = []
    for q in query_points:
        best_idx = 0
        best_sq = float("inf")
        for i, p in enumerate(train_points):
            sq = sum((x - y) ** 2 for x, y in zip(q, p))
            if sq < best_sq:
                best_sq = sq
                best_idx = i
        gt_indices.append(best_idx)
        gt_distances.append(math.sqrt(best_sq))
    return gt_indices, gt_distances


def evaluate_metrics(train_points, query_points, predictions, gt_indices, gt_distances, query_time_ms, epsilon=0.0):
    """
    Computes Recall@1, proximity, relative error, latency, and QPS.
    """
    n_queries = len(query_points)
    if n_queries == 0:
        return {}

    correct = 0
    rel_errors = []
    proximities = []
    bound_violations = 0
    max_rel_err = 0.0

    for i in range(n_queries):
        pred_idx = predictions[i]
        opt_idx = gt_indices[i]
        d_opt = gt_distances[i]

        d_pred = dist_l2(query_points[i], train_points[pred_idx])

        # Exact match or distance tie within numerical tolerance
        if pred_idx == opt_idx or abs(d_pred - d_opt) <= 1e-6:
            correct += 1
            rel_err = 0.0
            prox = 1.0
        else:
            if d_opt > 1e-9:
                rel_err = (d_pred - d_opt) / d_opt
                prox = min(1.0, max(0.0, d_opt / d_pred)) if d_pred > 1e-9 else 1.0
            else:
                rel_err = d_pred
                prox = 1.0 if d_pred < 1e-6 else 0.0

        rel_errors.append(rel_err)
        proximities.append(prox)
        if rel_err > max_rel_err:
            max_rel_err = rel_err

        if epsilon > 0.0 and d_pred > (1.0 + epsilon) * d_opt + 1e-6:
            bound_violations += 1

    avg_rel_err = sum(rel_errors) / n_queries
    avg_proximity = sum(proximities) / n_queries
    recall = correct / n_queries
    qps = (n_queries / (query_time_ms / 1000.0)) if query_time_ms > 0 else 0.0
    avg_latency_us = (query_time_ms * 1000.0 / n_queries) if n_queries > 0 else 0.0

    return {
        "n_queries": n_queries,
        "query_time_ms": query_time_ms,
        "qps": qps,
        "avg_latency_us": avg_latency_us,
        "recall_at_1": recall,
        "avg_relative_error": avg_rel_err,
        "max_relative_error": max_rel_err,
        "avg_proximity": avg_proximity,
        "bound_violations": bound_violations,
    }


def compute_pareto_frontier(points, maximize_x=True, maximize_y=True):
    """
    Given a list of (x, y, extra_data), returns non-dominated points sorted by x.
    """
    if not points:
        return []

    # Sort primarily by X (descending if maximize_x, ascending otherwise)
    sorted_pts = sorted(points, key=lambda p: (p[0] if maximize_x else -p[0], p[1] if maximize_y else -p[1]), reverse=True)
    frontier = []
    best_y = -float("inf") if maximize_y else float("inf")

    for pt in sorted_pts:
        x, y = pt[0], pt[1]
        is_better = (y >= best_y) if maximize_y else (y <= best_y)
        if is_better:
            frontier.append(pt)
            best_y = y

    # Sort frontier by X ascending for plotting
    frontier.sort(key=lambda p: p[0])
    return frontier


def format_markdown_table(headers, rows):
    """Formats a clean markdown table string."""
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


def save_json(data, filepath):
    """Saves dictionary to formatted JSON."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2)


def render_pareto_chart(
    series_list,
    title,
    x_label,
    y_label,
    output_path,
    width=900,
    height=600,
    log_x=False,
    x_limits=None,
    y_limits=None
):
    """
    Renders a high-resolution 2D Pareto trade-off curve using PyCairo.
    series_list: list of dicts:
      {
        "name": "VORTEX",
        "points": [(x, y, label), ...],
        "color": (r, g, b),
        "marker": "circle" or "square",
        "draw_line": True,
        "draw_pareto": True
      }
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # Collect all valid points to determine axis bounds
    all_x = []
    all_y = []
    for s in series_list:
        for pt in s["points"]:
            x, y = pt[0], pt[1]
            if log_x and x <= 0:
                continue
            all_x.append(x)
            all_y.append(y)

    if not all_x or not all_y:
        print(f"Warning: No points to plot for {output_path}")
        return

    # Calculate limits
    if x_limits:
        min_x, max_x = x_limits
    else:
        min_x = min(all_x)
        max_x = max(all_x)
        if log_x:
            min_x = 10 ** math.floor(math.log10(max(1e-3, min_x)))
            max_x = 10 ** math.ceil(math.log10(max(1e-2, max_x)))
        else:
            padding = (max_x - min_x) * 0.08 if max_x > min_x else 0.1
            min_x = max(0.0, min_x - padding)
            max_x = max_x + padding

    if y_limits:
        min_y, max_y = y_limits
    else:
        min_y = min(all_y)
        max_y = max(all_y)
        padding_y = (max_y - min_y) * 0.08 if max_y > min_y else 0.05
        min_y = max(0.0, min_y - padding_y)
        max_y = min(1.05, max_y + padding_y) if max_y <= 1.0 else max_y + padding_y

    # Setup Cairo surface
    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
    ctx = cairo.Context(surface)

    # Background
    ctx.set_source_rgb(0.98, 0.98, 0.99)
    ctx.paint()

    # Margins
    margin_left = 100
    margin_right = 50
    margin_top = 80
    margin_bottom = 80
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    # Plot area background
    ctx.set_source_rgb(1.0, 1.0, 1.0)
    ctx.rectangle(margin_left, margin_top, plot_w, plot_h)
    ctx.fill()

    # Coordinate transform helpers
    def transform_x(val):
        if log_x:
            lv = math.log10(max(1e-6, val))
            lmin = math.log10(max(1e-6, min_x))
            lmax = math.log10(max(1e-6, max_x))
            ratio = (lv - lmin) / (lmax - lmin + 1e-9)
        else:
            ratio = (val - min_x) / (max_x - min_x + 1e-9)
        return margin_left + max(0.0, min(1.0, ratio)) * plot_w

    def transform_y(val):
        ratio = (val - min_y) / (max_y - min_y + 1e-9)
        return margin_top + plot_h - max(0.0, min(1.0, ratio)) * plot_h

    # Gridlines and Ticks
    ctx.set_line_width(1.0)
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(12)

    # Y gridlines (6 divisions)
    n_y_ticks = 6
    for i in range(n_y_ticks + 1):
        y_val = min_y + i * (max_y - min_y) / n_y_ticks
        py = transform_y(y_val)
        ctx.set_source_rgba(0.88, 0.90, 0.93, 0.8)
        ctx.move_to(margin_left, py)
        ctx.line_to(margin_left + plot_w, py)
        ctx.stroke()

        # Tick label
        ctx.set_source_rgb(0.3, 0.35, 0.4)
        lbl = f"{y_val * 100:.0f}%" if max_y <= 1.05 and min_y >= 0.0 else f"{y_val:.2f}"
        extents = ctx.text_extents(lbl)
        ctx.move_to(margin_left - extents.width - 12, py + extents.height / 2)
        ctx.show_text(lbl)

    # X gridlines
    if log_x:
        start_exp = int(math.floor(math.log10(min_x)))
        end_exp = int(math.ceil(math.log10(max_x)))
        for exp in range(start_exp, end_exp + 1):
            x_val = 10 ** exp
            if min_x <= x_val <= max_x:
                px = transform_x(x_val)
                ctx.set_source_rgba(0.88, 0.90, 0.93, 0.8)
                ctx.move_to(px, margin_top)
                ctx.line_to(px, margin_top + plot_h)
                ctx.stroke()

                ctx.set_source_rgb(0.3, 0.35, 0.4)
                lbl = f"10^{exp}" if exp >= 4 or exp <= -2 else f"{x_val:g}"
                extents = ctx.text_extents(lbl)
                ctx.move_to(px - extents.width / 2, margin_top + plot_h + 20)
                ctx.show_text(lbl)
    else:
        n_x_ticks = 6
        for i in range(n_x_ticks + 1):
            x_val = min_x + i * (max_x - min_x) / n_x_ticks
            px = transform_x(x_val)
            ctx.set_source_rgba(0.88, 0.90, 0.93, 0.8)
            ctx.move_to(px, margin_top)
            ctx.line_to(px, margin_top + plot_h)
            ctx.stroke()

            ctx.set_source_rgb(0.3, 0.35, 0.4)
            lbl = f"{x_val:,.0f}" if max_x >= 100 else f"{x_val:.2f}"
            extents = ctx.text_extents(lbl)
            ctx.move_to(px - extents.width / 2, margin_top + plot_h + 20)
            ctx.show_text(lbl)

    # Plot border
    ctx.set_source_rgb(0.65, 0.70, 0.75)
    ctx.set_line_width(1.5)
    ctx.rectangle(margin_left, margin_top, plot_w, plot_h)
    ctx.stroke()

    # Draw Series Curves and Markers
    for s in series_list:
        color = s.get("color", (0.2, 0.4, 0.8))
        marker = s.get("marker", "circle")
        pts = s["points"]
        if not pts:
            continue

        # If pareto is enabled, compute Pareto frontier and draw curve
        if s.get("draw_pareto", True):
            frontier = compute_pareto_frontier(pts, maximize_x=True, maximize_y=True)
            if len(frontier) >= 2:
                ctx.set_source_rgba(color[0], color[1], color[2], 0.85)
                ctx.set_line_width(3.0)
                first = True
                for p in frontier:
                    px = transform_x(p[0])
                    py = transform_y(p[1])
                    if first:
                        ctx.move_to(px, py)
                        first = False
                    else:
                        ctx.line_to(px, py)
                ctx.stroke()

        # Draw all individual data points
        for p in pts:
            px = transform_x(p[0])
            py = transform_y(p[1])
            ctx.set_source_rgba(color[0], color[1], color[2], 0.9)
            if marker == "circle":
                ctx.arc(px, py, 5.0, 0, 2 * math.pi)
                ctx.fill_preserve()
                ctx.set_source_rgb(1.0, 1.0, 1.0)
                ctx.set_line_width(1.5)
                ctx.stroke()
            elif marker == "square":
                sz = 8.0
                ctx.rectangle(px - sz / 2, py - sz / 2, sz, sz)
                ctx.fill_preserve()
                ctx.set_source_rgb(1.0, 1.0, 1.0)
                ctx.set_line_width(1.5)
                ctx.stroke()
            elif marker == "diamond":
                sz = 6.0
                ctx.move_to(px, py - sz)
                ctx.line_to(px + sz, py)
                ctx.line_to(px, py + sz)
                ctx.line_to(px - sz, py)
                ctx.close_path()
                ctx.fill_preserve()
                ctx.set_source_rgb(1.0, 1.0, 1.0)
                ctx.set_line_width(1.5)
                ctx.stroke()

    # Chart Title
    ctx.set_source_rgb(0.1, 0.15, 0.2)
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(18)
    title_ext = ctx.text_extents(title)
    ctx.move_to(margin_left + (plot_w - title_ext.width) / 2, margin_top - 35)
    ctx.show_text(title)

    # X-axis label
    ctx.set_font_size(14)
    x_ext = ctx.text_extents(x_label)
    ctx.move_to(margin_left + (plot_w - x_ext.width) / 2, height - 25)
    ctx.show_text(x_label)

    # Y-axis label (Rotated)
    ctx.save()
    ctx.translate(margin_left - 60, margin_top + plot_h / 2)
    ctx.rotate(-math.pi / 2)
    y_ext = ctx.text_extents(y_label)
    ctx.move_to(-y_ext.width / 2, 0)
    ctx.show_text(y_label)
    ctx.restore()

    # Legend in top-right or designated area
    legend_x = margin_left + plot_w - 220
    legend_y = margin_top + 20
    ctx.set_source_rgba(1.0, 1.0, 1.0, 0.85)
    ctx.rectangle(legend_x - 10, legend_y - 10, 210, 25 * len(series_list) + 15)
    ctx.fill_preserve()
    ctx.set_source_rgb(0.75, 0.8, 0.85)
    ctx.set_line_width(1.0)
    ctx.stroke()

    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(13)
    for idx, s in enumerate(series_list):
        cy = legend_y + idx * 24 + 10
        color = s.get("color", (0.2, 0.4, 0.8))
        marker = s.get("marker", "circle")

        # Line sample
        ctx.set_source_rgba(color[0], color[1], color[2], 0.9)
        ctx.set_line_width(2.5)
        ctx.move_to(legend_x, cy)
        ctx.line_to(legend_x + 25, cy)
        ctx.stroke()

        # Marker sample
        if marker == "circle":
            ctx.arc(legend_x + 12.5, cy, 4.5, 0, 2 * math.pi)
            ctx.fill()
        elif marker == "square":
            ctx.rectangle(legend_x + 8, cy - 4.5, 9, 9)
            ctx.fill()

        # Text
        ctx.set_source_rgb(0.2, 0.25, 0.3)
        ctx.move_to(legend_x + 35, cy + 4)
        ctx.show_text(s["name"])

    # Write surface to PNG
    surface.write_to_png(output_path)
    print(f"Chart saved successfully: {output_path}")
