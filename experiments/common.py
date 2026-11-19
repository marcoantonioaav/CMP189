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
    A point is Pareto-optimal if no other point has both greater-or-equal x and y
    (with at least one strict inequality).
    """
    if not points:
        return []

    # Sort primarily by X (descending if maximize_x, ascending otherwise), secondary by Y
    sorted_pts = sorted(
        points,
        key=lambda p: (p[0] if maximize_x else -p[0], p[1] if maximize_y else -p[1]),
        reverse=True
    )
    frontier = []
    best_y = -float("inf") if maximize_y else float("inf")

    for pt in sorted_pts:
        x, y = pt[0], pt[1]
        is_better = (y > best_y) if maximize_y else (y < best_y)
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


class NumpyEncoder(json.JSONEncoder):
    """JSON encoder that converts numpy types to standard python types."""
    def default(self, obj):
        import numpy as np
        if isinstance(obj, (np.floating, float)):
            return float(obj)
        elif isinstance(obj, (np.integer, int)):
            return int(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def save_json(data, filepath):
    """Saves dictionary to formatted JSON."""
    Path(filepath).parent.mkdir(parents=True, exist_ok=True)
    with open(filepath, "w") as f:
        json.dump(data, f, indent=2, cls=NumpyEncoder)


def render_chart(
    series_list,
    title,
    x_label,
    y_label,
    output_path,
    width=900,
    height=600,
    log_x=False,
    x_limits=None,
    y_limits=None,
    legend_loc="auto"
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

    # Coordinate transform helpers (unclamped so Cairo clipping cleanly handles boundaries)
    def transform_x(val):
        if log_x:
            lv = math.log10(max(1e-6, val))
            lmin = math.log10(max(1e-6, min_x))
            lmax = math.log10(max(1e-6, max_x))
            ratio = (lv - lmin) / (lmax - lmin + 1e-9)
        else:
            ratio = (val - min_x) / (max_x - min_x + 1e-9)
        return margin_left + ratio * plot_w

    def transform_y(val):
        ratio = (val - min_y) / (max_y - min_y + 1e-9)
        return margin_top + plot_h - ratio * plot_h

    # Gridlines and Ticks
    ctx.set_line_width(1.0)
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(12)

    # Y gridlines (clean integer % intervals)
    if max_y <= 1.05 and min_y >= 0.0:
        n_y_ticks = 5
    else:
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
    superscripts = {"0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹", "-": "⁻"}
    if log_x:
        start_exp = int(math.floor(math.log10(min_x)))
        end_exp = int(math.ceil(math.log10(max_x)))

        # Sub-decade gridlines
        ctx.set_line_width(0.6)
        for exp in range(start_exp, end_exp):
            for sub in [2, 3, 4, 5, 6, 7, 8, 9]:
                x_val = sub * (10 ** exp)
                if min_x <= x_val <= max_x:
                    px = transform_x(x_val)
                    ctx.set_source_rgba(0.92, 0.94, 0.96, 0.6)
                    ctx.move_to(px, margin_top)
                    ctx.line_to(px, margin_top + plot_h)
                    ctx.stroke()

        # Major decade gridlines
        ctx.set_line_width(1.0)
        for exp in range(start_exp, end_exp + 1):
            x_val = 10 ** exp
            if min_x * 0.99 <= x_val <= max_x * 1.01:
                px = transform_x(x_val)
                ctx.set_source_rgba(0.88, 0.90, 0.93, 0.85)
                ctx.move_to(px, margin_top)
                ctx.line_to(px, margin_top + plot_h)
                ctx.stroke()

                ctx.set_source_rgb(0.3, 0.35, 0.4)
                sup = "".join(superscripts.get(c, c) for c in str(exp))
                lbl = f"10{sup}"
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

    # Clip series lines and markers to the plot bounding box
    ctx.save()
    ctx.rectangle(margin_left, margin_top, plot_w, plot_h)
    ctx.clip()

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
            display_pts = frontier
        else:
            display_pts = pts

        # Draw individual data points (only Pareto-optimal points when pareto curve is drawn)
        for p in display_pts:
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
            elif marker == "triangle":
                sz = 7.0
                ctx.move_to(px, py - sz)
                ctx.line_to(px + sz, py + sz * 0.8)
                ctx.line_to(px - sz, py + sz * 0.8)
                ctx.close_path()
                ctx.fill_preserve()
                ctx.set_source_rgb(1.0, 1.0, 1.0)
                ctx.set_line_width(1.5)
                ctx.stroke()

    ctx.restore()

    # Plot border (drawn on top of clipped curves)
    ctx.set_source_rgb(0.65, 0.70, 0.75)
    ctx.set_line_width(1.5)
    ctx.rectangle(margin_left, margin_top, plot_w, plot_h)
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

    # Legend in optimal whitespace area
    legend_w = 175
    legend_h = 24 * len(series_list) + 14

    if legend_loc == "auto":
        corners = {
            "top_right": (margin_left + plot_w - legend_w - 15, margin_top + 15),
            "bottom_left": (margin_left + 15, margin_top + plot_h - legend_h - 15),
            "top_left": (margin_left + 15, margin_top + 15),
            "bottom_right": (margin_left + plot_w - legend_w - 15, margin_top + plot_h - legend_h - 15),
        }
        # Find corner furthest from any point or segment
        pixel_pts = []
        segments = []
        for s in series_list:
            pts = s.get("points", [])
            if s.get("draw_pareto", True):
                pts = compute_pareto_frontier(pts, maximize_x=True, maximize_y=True)
            prev_p = None
            for p in pts:
                px = transform_x(p[0])
                py = transform_y(p[1])
                pixel_pts.append((px, py))
                if prev_p is not None and s.get("draw_pareto", True):
                    segments.append((prev_p, (px, py)))
                prev_p = (px, py)

        best_loc = "top_right"
        max_min_dist = -1e9
        for loc, (lx, ly) in corners.items():
            rx1, ry1 = lx - 10, ly - 10
            rx2, ry2 = lx + legend_w + 10, ly + legend_h + 10
            corner_min_dist = 1e9
            for px, py in pixel_pts:
                dx = max(rx1 - px, 0, px - rx2)
                dy = max(ry1 - py, 0, py - ry2)
                dist = math.hypot(dx, dy)
                if dist < corner_min_dist:
                    corner_min_dist = dist
            for (x1, y1), (x2, y2) in segments:
                for t in [0.2, 0.4, 0.6, 0.8]:
                    mx = x1 + t * (x2 - x1)
                    my = y1 + t * (y2 - y1)
                    dx = max(rx1 - mx, 0, mx - rx2)
                    dy = max(ry1 - my, 0, my - ry2)
                    dist = math.hypot(dx, dy)
                    if dist < corner_min_dist:
                        corner_min_dist = dist
            if corner_min_dist > max_min_dist:
                max_min_dist = corner_min_dist
                best_loc = loc
        legend_x, legend_y = corners[best_loc]
    elif legend_loc == "bottom_left":
        legend_x = margin_left + 15
        legend_y = margin_top + plot_h - legend_h - 15
    elif legend_loc == "bottom_right":
        legend_x = margin_left + plot_w - legend_w - 15
        legend_y = margin_top + plot_h - legend_h - 15
    elif legend_loc == "top_left":
        legend_x = margin_left + 15
        legend_y = margin_top + 15
    else:  # top_right
        legend_x = margin_left + plot_w - legend_w - 15
        legend_y = margin_top + 15

    ctx.set_source_rgba(1.0, 1.0, 1.0, 0.90)
    ctx.rectangle(legend_x - 8, legend_y - 8, legend_w, legend_h)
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
        elif marker == "diamond":
            ctx.move_to(legend_x + 12.5, cy - 5)
            ctx.line_to(legend_x + 18, cy)
            ctx.line_to(legend_x + 12.5, cy + 5)
            ctx.line_to(legend_x + 7, cy)
            ctx.close_path()
            ctx.fill()
        elif marker == "triangle":
            ctx.move_to(legend_x + 12.5, cy - 5)
            ctx.line_to(legend_x + 18, cy + 4.5)
            ctx.line_to(legend_x + 7, cy + 4.5)
            ctx.close_path()
            ctx.fill()

        # Text
        ctx.set_source_rgb(0.2, 0.25, 0.3)
        ctx.move_to(legend_x + 35, cy + 4)
        ctx.show_text(s["name"])

    # Write surface to PNG
    surface.write_to_png(output_path)
    print(f"Chart saved successfully: {output_path}")


def measure_memory_footprint(build_func, *args, **kwargs):
    """
    Measures the incremental resident memory (RSS in MB) allocated by build_func(*args, **kwargs).
    Returns (result, elapsed_seconds, mem_delta_mb).
    """
    import gc
    import psutil
    gc.collect()
    proc = psutil.Process()
    mem_before = proc.memory_info().rss
    t0 = time.perf_counter()
    result = build_func(*args, **kwargs)
    elapsed_time = time.perf_counter() - t0
    gc.collect()
    mem_after = proc.memory_info().rss
    mem_delta_mb = max(0.01, (mem_after - mem_before) / (1024.0 * 1024.0))
    return result, elapsed_time, mem_delta_mb


def render_grouped_bar_chart(
    categories,
    series_dict,
    title,
    x_label,
    y_label,
    output_path,
    log_y=False,
    unit="",
    figsize=(10, 6)
):
    """
    Renders a publication-ready grouped bar chart (histogram) comparing algorithms across categories.

    Parameters
    ----------
    categories : list of str
        Category labels for X-axis (e.g. ["d=32", "d=64", "d=128"]).
    series_dict : dict of {str: list of float}
        Mapping of algorithm names to their values across categories.
    title : str
        Chart title.
    x_label : str
        X-axis label.
    y_label : str
        Y-axis label.
    output_path : str or Path
        Destination PNG path.
    log_y : bool, default=False
        Whether to use log scale on Y-axis.
    unit : str, default=""
        Unit suffix for value annotations (e.g. "s", "ms", "MB").
    """
    os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    algorithms = list(series_dict.keys())
    n_series = len(algorithms)
    n_categories = len(categories)

    # Distinct color palette
    palette = [
        "#D32F2F",  # Crimson (VORTEX)
        "#1976D2",  # Royal Blue (FLANN KD-Tree)
        "#F57C00",  # Amber/Orange (FLANN KMeans-Tree)
        "#388E3C",  # Emerald Green (NMSLIB VP-Tree)
        "#7B1FA2",  # Purple
        "#0097A7",  # Teal
    ]

    fig, ax = plt.subplots(figsize=figsize, dpi=180)
    fig.patch.set_facecolor("#FCFDFF")
    ax.set_facecolor("#FFFFFF")

    indices = np.arange(n_categories)
    bar_width = 0.8 / max(1, n_series)

    for i, alg in enumerate(algorithms):
        values = series_dict[alg]
        x_positions = indices - (0.8 / 2) + (i + 0.5) * bar_width
        color = palette[i % len(palette)]
        bars = ax.bar(x_positions, values, width=bar_width * 0.92, label=alg, color=color, alpha=0.92, edgecolor="black", linewidth=0.5)

        # Annotate values on top of bars
        for bar, val in zip(bars, values):
            h = bar.get_height()
            if log_y:
                text_y = h * 1.15
            else:
                text_y = h + 0.02 * max(1e-3, max(values))
            if val < 0.01:
                label_txt = f"{val:.3f}"
            elif val < 10.0:
                label_txt = f"{val:.2f}"
            else:
                label_txt = f"{val:.1f}"
            if unit:
                label_txt += f" {unit}"
            ax.annotate(
                label_txt,
                xy=(bar.get_x() + bar.get_width() / 2, text_y),
                xytext=(0, 2),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
                fontweight="semibold",
                color="#212121",
                rotation=0
            )

    ax.set_title(title, fontsize=15, fontweight="bold", pad=16, color="#1A202C")
    ax.set_xlabel(x_label, fontsize=12, fontweight="medium", labelpad=10, color="#2D3748")
    ax.set_ylabel(y_label, fontsize=12, fontweight="medium", labelpad=10, color="#2D3748")
    ax.set_xticks(indices)
    ax.set_xticklabels(categories, fontsize=11, fontweight="semibold", color="#2D3748")

    if log_y:
        ax.set_yscale("log")
        ax.grid(axis="y", which="both", linestyle="--", alpha=0.3, color="#718096")
    else:
        ax.grid(axis="y", linestyle="--", alpha=0.4, color="#A0AEC0")

    ax.legend(
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=10,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.14),
        ncol=n_series
    )
    plt.tight_layout()
    plt.savefig(output_path)
    plt.close(fig)
    print(f"Histogram saved successfully: {output_path}")

