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


def _format_subscript_mathtext(text):
    """Converts tokens like HCNNG_VTX into Matplotlib mathtext HCNNG$_{\\mathrm{VTX}}$."""
    import re
    return re.sub(r"([A-Za-z0-9]+)_([A-Za-z0-9]+)", r"\1$_{\\mathrm{\2}}$", text)


def _draw_text_with_subscripts(ctx, text, x, y, font_size, measure_only=False):
    """Draws text on a Cairo context, rendering tokens like A_B with B as a subscript. Returns total advance width."""
    import re
    pattern = re.compile(r"([A-Za-z0-9]+)_([A-Za-z0-9]+)")
    pos = 0
    cursor_x = x
    sub_size = max(8.0, font_size * 0.72)
    sub_offset_y = font_size * 0.26

    for m in pattern.finditer(text):
        if m.start() > pos:
            prefix = text[pos:m.start()]
            ctx.set_font_size(font_size)
            if not measure_only:
                ctx.move_to(cursor_x, y)
                ctx.show_text(prefix)
            cursor_x += ctx.text_extents(prefix).x_advance

        base, sub = m.group(1), m.group(2)
        ctx.set_font_size(font_size)
        if not measure_only:
            ctx.move_to(cursor_x, y)
            ctx.show_text(base)
        cursor_x += ctx.text_extents(base).x_advance

        ctx.set_font_size(sub_size)
        if not measure_only:
            ctx.move_to(cursor_x, y + sub_offset_y)
            ctx.show_text(sub)
        cursor_x += ctx.text_extents(sub).x_advance
        pos = m.end()

    if pos < len(text):
        tail = text[pos:]
        ctx.set_font_size(font_size)
        if not measure_only:
            ctx.move_to(cursor_x, y)
            ctx.show_text(tail)
        cursor_x += ctx.text_extents(tail).x_advance

    ctx.set_font_size(font_size)
    return cursor_x - x


def _nice_tick_values(min_val, max_val, target_ticks=6):
    """Generates human-friendly rounded tick values strictly within [min_val, max_val]."""
    span = max_val - min_val
    if span <= 0:
        return [min_val]
    raw_step = span / max(1, target_ticks - 1)
    mag = 10 ** math.floor(math.log10(raw_step))
    norm = raw_step / mag
    if norm <= 1.0:
        step = 1.0 * mag
    elif norm <= 2.0:
        step = 2.0 * mag
    elif norm <= 2.5:
        step = 2.5 * mag
    elif norm <= 5.0:
        step = 5.0 * mag
    else:
        step = 10.0 * mag

    start_k = math.ceil((min_val - 1e-9 * span) / step)
    end_k = math.floor((max_val + 1e-9 * span) / step)
    ticks = [k * step for k in range(start_k, end_k + 1)]
    if len(ticks) < 2:
        ticks = [min_val + i * span / max(1, target_ticks - 1) for i in range(target_ticks)]
    return ticks


def _compute_axis_bounds_and_ticks(
    all_x,
    all_y,
    log_x=False,
    log_y=False,
    x_limits=None,
    y_limits=None,
    x_is_percent=None,
    y_is_percent=None,
):
    """Computes axis bounds, percent flags, and clean tick/sub-grid lists."""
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
        if log_y:
            min_y = min_y * 0.85
            max_y = max_y * 1.15
        else:
            padding_y = (max_y - min_y) * 0.08 if max_y > min_y else 0.05
            min_y = max(0.0, min_y - padding_y)
            max_y = min(1.05, max_y + padding_y) if max_y <= 1.0 else max_y + padding_y

    if x_is_percent is None:
        x_is_percent = False
    if y_is_percent is None:
        y_is_percent = (not log_y and max_y <= 1.05 and min_y >= 0.0)

    def format_axis_val(val, is_percent, span_max):
        if is_percent:
            return f"{val * 100:.0f}%"
        return f"{val:,.0f}" if span_max >= 100 else f"{val:.2f}"

    superscripts = {"0": "⁰", "1": "¹", "2": "²", "3": "³", "4": "⁴", "5": "⁵", "6": "⁶", "7": "⁷", "8": "⁸", "9": "⁹", "-": "⁻"}

    sub_y_vals = []
    if log_y:
        start_y_exp = int(math.floor(math.log10(max(1e-6, min_y))))
        end_y_exp = int(math.ceil(math.log10(max(1e-5, max_y))))
        for exp in range(start_y_exp, end_y_exp + 1):
            for sub in [2, 3, 4, 5, 6, 7, 8, 9]:
                yv = sub * (10 ** exp)
                if min_y <= yv <= max_y:
                    sub_y_vals.append(yv)
        y_ticks = []
        decade_span = math.log10(max(1e-6, max_y)) - math.log10(max(1e-6, min_y))
        if decade_span >= 1.8:
            for exp in range(start_y_exp, end_y_exp + 1):
                yv = 10 ** exp
                if min_y * 0.99 <= yv <= max_y * 1.01:
                    sup = "".join(superscripts.get(c, c) for c in str(exp))
                    y_ticks.append((yv, f"10{sup}"))
        else:
            for exp in range(start_y_exp, end_y_exp + 1):
                for m in [1, 1.5, 2, 3, 4, 5, 7, 8]:
                    yv = m * (10 ** exp)
                    if min_y * 0.999 <= yv <= max_y * 1.001:
                        y_ticks.append((yv, format_axis_val(yv, False, max_y)))
    elif y_is_percent:
        n_y_ticks = 5
        y_ticks = [
            (min_y + i * (max_y - min_y) / n_y_ticks, f"{(min_y + i * (max_y - min_y) / n_y_ticks) * 100:.0f}%")
            for i in range(n_y_ticks + 1)
        ]
    else:
        raw_y_ticks = _nice_tick_values(min_y, max_y, target_ticks=6)
        y_ticks = [(yv, format_axis_val(yv, False, max_y)) for yv in raw_y_ticks]

    sub_x_vals = []
    if log_x:
        start_x_exp = int(math.floor(math.log10(max(1e-6, min_x))))
        end_x_exp = int(math.ceil(math.log10(max(1e-5, max_x))))
        for exp in range(start_x_exp, end_x_exp):
            for sub in [2, 3, 4, 5, 6, 7, 8, 9]:
                xv = sub * (10 ** exp)
                if min_x <= xv <= max_x:
                    sub_x_vals.append(xv)
        x_ticks = []
        for exp in range(start_x_exp, end_x_exp + 1):
            xv = 10 ** exp
            if min_x * 0.99 <= xv <= max_x * 1.01:
                sup = "".join(superscripts.get(c, c) for c in str(exp))
                x_ticks.append((xv, f"10{sup}"))
    else:
        n_x_ticks = 5 if x_is_percent else 6
        x_ticks = []
        for i in range(n_x_ticks + 1):
            xv = min_x + i * (max_x - min_x) / n_x_ticks
            x_ticks.append((xv, format_axis_val(xv, x_is_percent, max_x)))

    return min_x, max_x, min_y, max_y, x_ticks, y_ticks, sub_x_vals, sub_y_vals


def _draw_marker(ctx, marker, px, py, radius=6.0):
    if marker == "circle":
        ctx.arc(px, py, radius, 0, 2 * math.pi)
    elif marker == "square":
        sz = radius * 1.65
        ctx.rectangle(px - sz / 2, py - sz / 2, sz, sz)
    elif marker == "diamond":
        sz = radius * 1.2
        ctx.move_to(px, py - sz)
        ctx.line_to(px + sz, py)
        ctx.line_to(px, py + sz)
        ctx.line_to(px - sz, py)
        ctx.close_path()
    elif marker == "triangle":
        sz = radius * 1.3
        ctx.move_to(px, py - sz)
        ctx.line_to(px + sz, py + sz * 0.8)
        ctx.line_to(px - sz, py + sz * 0.8)
        ctx.close_path()
    elif marker == "pentagon":
        sz = radius * 1.2
        for k_v in range(5):
            ang = -math.pi / 2 + k_v * (2 * math.pi / 5)
            vx = px + sz * math.cos(ang)
            vy = py + sz * math.sin(ang)
            if k_v == 0:
                ctx.move_to(vx, vy)
            else:
                ctx.line_to(vx, vy)
        ctx.close_path()
    else:
        ctx.arc(px, py, radius, 0, 2 * math.pi)


def render_chart(
    series_list,
    title,
    x_label,
    y_label,
    output_path,
    width=900,
    height=580,
    log_x=False,
    log_y=False,
    x_limits=None,
    y_limits=None,
    x_is_percent=None,
    y_is_percent=None,
    title_font_size=22,
    label_font_size=22,
    tick_font_size=19,
    legend_font_size=19,
    line_width=3.2,
    marker_radius=6.0,
    legend_loc="auto"
):
    """
    Renders a high-resolution 2D Pareto trade-off curve using PyCairo.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    all_x = []
    all_y = []
    for s in series_list:
        for pt in s["points"]:
            x, y = pt[0], pt[1]
            if (log_x and x <= 0) or (log_y and y <= 0):
                continue
            all_x.append(x)
            all_y.append(y)

    if not all_x or not all_y:
        print(f"Warning: No points to plot for {output_path}")
        return

    min_x, max_x, min_y, max_y, x_ticks, y_ticks, sub_x_vals, sub_y_vals = _compute_axis_bounds_and_ticks(
        all_x, all_y, log_x, log_y, x_limits, y_limits, x_is_percent, y_is_percent
    )

    # Setup Cairo surface (vector PDF when output_path ends with .pdf, otherwise PNG)
    is_pdf = str(output_path).lower().endswith(".pdf")
    if is_pdf:
        surface = cairo.PDFSurface(str(output_path), width, height)
    else:
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
    ctx = cairo.Context(surface)

    # Transparent outer background so PDFs blend seamlessly with any paper shade

    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(tick_font_size)
    max_y_tick_w = max((ctx.text_extents(lbl).width for _, lbl in y_ticks), default=45.0)
    margin_left = max(100, int(math.ceil(max_y_tick_w + label_font_size * 1.85 + 26)))
    margin_right = 32
    margin_top = max(80, int(math.ceil(title_font_size * 3.1 + 18))) if title else 22
    margin_bottom = max(78, int(math.ceil(tick_font_size * 1.55 + label_font_size * 1.65 + 20)))
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    ctx.set_source_rgb(1.0, 1.0, 1.0)
    ctx.rectangle(margin_left, margin_top, plot_w, plot_h)
    ctx.fill()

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
        if log_y:
            lv = math.log10(max(1e-6, val))
            lmin = math.log10(max(1e-6, min_y))
            lmax = math.log10(max(1e-6, max_y))
            ratio = (lv - lmin) / (lmax - lmin + 1e-9)
        else:
            ratio = (val - min_y) / (max_y - min_y + 1e-9)
        return margin_top + plot_h - ratio * plot_h

    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(tick_font_size)

    ctx.set_line_width(0.6)
    for y_val in sub_y_vals:
        py = transform_y(y_val)
        ctx.set_source_rgba(0.92, 0.94, 0.96, 0.6)
        ctx.move_to(margin_left, py)
        ctx.line_to(margin_left + plot_w, py)
        ctx.stroke()

    ctx.set_line_width(1.0)
    for y_val, lbl in y_ticks:
        py = transform_y(y_val)
        ctx.set_source_rgba(0.88, 0.90, 0.93, 0.85)
        ctx.move_to(margin_left, py)
        ctx.line_to(margin_left + plot_w, py)
        ctx.stroke()

        ctx.set_source_rgb(0.25, 0.30, 0.35)
        extents = ctx.text_extents(lbl)
        ctx.move_to(margin_left - extents.width - 12, py + extents.height / 2)
        ctx.show_text(lbl)

    ctx.set_line_width(0.6)
    for x_val in sub_x_vals:
        px = transform_x(x_val)
        ctx.set_source_rgba(0.92, 0.94, 0.96, 0.6)
        ctx.move_to(px, margin_top)
        ctx.line_to(px, margin_top + plot_h)
        ctx.stroke()

    ctx.set_line_width(1.0)
    for x_val, lbl in x_ticks:
        px = transform_x(x_val)
        ctx.set_source_rgba(0.88, 0.90, 0.93, 0.85)
        ctx.move_to(px, margin_top)
        ctx.line_to(px, margin_top + plot_h)
        ctx.stroke()

        ctx.set_source_rgb(0.25, 0.30, 0.35)
        extents = ctx.text_extents(lbl)
        ctx.move_to(px - extents.width / 2, margin_top + plot_h + tick_font_size + 10)
        ctx.show_text(lbl)

    ctx.save()
    ctx.rectangle(margin_left, margin_top, plot_w, plot_h)
    ctx.clip()

    for s in series_list:
        color = s.get("color", (0.2, 0.4, 0.8))
        marker = s.get("marker", "circle")
        pts = s["points"]
        if not pts:
            continue

        if s.get("draw_pareto", True):
            frontier = compute_pareto_frontier(pts, maximize_x=True, maximize_y=True)
            if len(frontier) >= 2:
                ctx.set_source_rgba(color[0], color[1], color[2], 0.88)
                ctx.set_line_width(line_width)
                for idx_p, p in enumerate(frontier):
                    px = transform_x(p[0])
                    py = transform_y(p[1])
                    if idx_p == 0:
                        ctx.move_to(px, py)
                    else:
                        ctx.line_to(px, py)
                ctx.stroke()
            display_pts = frontier
        else:
            display_pts = pts

        for p in display_pts:
            px = transform_x(p[0])
            py = transform_y(p[1])
            ctx.set_source_rgba(color[0], color[1], color[2], 0.95)
            _draw_marker(ctx, marker, px, py, radius=marker_radius)
            ctx.fill_preserve()
            ctx.set_source_rgb(1.0, 1.0, 1.0)
            ctx.set_line_width(1.6)
            ctx.stroke()

    ctx.restore()

    ctx.set_source_rgb(0.60, 0.65, 0.72)
    ctx.set_line_width(1.6)
    ctx.rectangle(margin_left, margin_top, plot_w, plot_h)
    ctx.stroke()

    ctx.set_source_rgb(0.1, 0.15, 0.2)
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    if title:
        actual_title_size = title_font_size
        ctx.set_font_size(actual_title_size)
        title_ext = ctx.text_extents(title)
        while title_ext.width > width - 36 and actual_title_size > 14:
            actual_title_size -= 1
            ctx.set_font_size(actual_title_size)
            title_ext = ctx.text_extents(title)
        title_x = max(18, min(width - title_ext.width - 18, margin_left + (plot_w - title_ext.width) / 2))
        ctx.move_to(title_x, margin_top - max(26, int(actual_title_size * 1.4)))
        ctx.show_text(title)

    ctx.set_font_size(label_font_size)
    if x_label:
        x_ext = ctx.text_extents(x_label)
        ctx.move_to(margin_left + (plot_w - x_ext.width) / 2, height - max(14, int(label_font_size * 0.75)))
        ctx.show_text(x_label)

    if y_label:
        ctx.save()
        y_label_x = max(int(label_font_size * 1.05) + 6, margin_left - int(max_y_tick_w) - 26)
        ctx.translate(y_label_x, margin_top + plot_h / 2)
        ctx.rotate(-math.pi / 2)
        y_ext = ctx.text_extents(y_label)
        ctx.move_to(-y_ext.width / 2, 0)
        ctx.show_text(y_label)
        ctx.restore()

    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(legend_font_size)
    max_lbl_w = max(
        (_draw_text_with_subscripts(ctx, s["name"], 0, 0, legend_font_size, measure_only=True) for s in series_list),
        default=100.0,
    )
    legend_row_h = max(26, int(math.ceil(legend_font_size * 1.7)))
    legend_w = max(185, int(math.ceil(max_lbl_w)) + 68)
    legend_h = legend_row_h * len(series_list) + 14

    if legend_loc == "auto":
        corners = {
            "top_right": (margin_left + plot_w - legend_w - 15, margin_top + 15),
            "bottom_left": (margin_left + 15, margin_top + plot_h - legend_h - 15),
            "top_left": (margin_left + 15, margin_top + 15),
            "bottom_right": (margin_left + plot_w - legend_w - 15, margin_top + plot_h - legend_h - 15),
        }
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
    else:
        legend_x = margin_left + plot_w - legend_w - 15
        legend_y = margin_top + 15

    ctx.set_source_rgba(1.0, 1.0, 1.0, 0.92)
    ctx.rectangle(legend_x - 8, legend_y - 8, legend_w, legend_h)
    ctx.fill_preserve()
    ctx.set_source_rgb(0.75, 0.8, 0.85)
    ctx.set_line_width(1.2)
    ctx.stroke()

    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(legend_font_size)
    for idx, s in enumerate(series_list):
        cy = legend_y + idx * legend_row_h + int(legend_row_h * 0.42)
        color = s.get("color", (0.2, 0.4, 0.8))
        marker = s.get("marker", "circle")

        ctx.set_source_rgba(color[0], color[1], color[2], 0.92)
        ctx.set_line_width(2.8)
        ctx.move_to(legend_x, cy)
        ctx.line_to(legend_x + 28, cy)
        ctx.stroke()

        _draw_marker(ctx, marker, legend_x + 14.0, cy, radius=max(4.5, marker_radius * 0.85))
        ctx.fill()

        ctx.set_source_rgb(0.2, 0.25, 0.3)
        _draw_text_with_subscripts(
            ctx, s["name"], legend_x + 38, cy + legend_font_size * 0.34, legend_font_size, measure_only=False
        )

    if is_pdf:
        surface.finish()
    else:
        surface.write_to_png(output_path)
    print(f"Chart saved successfully: {output_path}")


def render_chart_grid(
    panels,
    output_path,
    row_labels=None,
    col_labels=None,
    x_label="",
    y_label="",
    width=1400,
    height=840,
    share_x=True,
    share_y=True,
    label_font_size=24,
    tick_font_size=20,
    header_font_size=24,
    legend_font_size=21,
    line_width=3.2,
    marker_radius=6.0,
):
    """
    Renders a multi-panel grid of Pareto trade-off plots with a single shared top legend.
    `panels` is a 2D list [n_rows][n_cols] of panel config dicts.
    """
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    n_rows = len(panels)
    n_cols = len(panels[0]) if n_rows > 0 else 0
    if n_rows == 0 or n_cols == 0:
        return

    is_pdf = str(output_path).lower().endswith(".pdf")
    if is_pdf:
        surface = cairo.PDFSurface(str(output_path), width, height)
    else:
        surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, width, height)
    ctx = cairo.Context(surface)

    # Transparent outer background so PDFs blend seamlessly with any paper shade

    # Collect unique legend items preserving appearance order
    legend_items = []
    seen_names = set()
    for row in panels:
        for panel in row:
            if not panel:
                continue
            for s in panel.get("series_list", []):
                if s["name"] not in seen_names:
                    seen_names.add(s["name"])
                    legend_items.append(s)

    # Precompute bounds and ticks per panel
    panel_meta = [[None] * n_cols for _ in range(n_rows)]
    max_y_tick_w = 45.0
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(tick_font_size)

    for r in range(n_rows):
        for c in range(n_cols):
            p = panels[r][c]
            if not p:
                continue
            log_x = p.get("log_x", False)
            log_y = p.get("log_y", False)
            all_x, all_y = [], []
            for s in p.get("series_list", []):
                for pt in s["points"]:
                    x, y = pt[0], pt[1]
                    if (log_x and x <= 0) or (log_y and y <= 0):
                        continue
                    all_x.append(x)
                    all_y.append(y)
            if not all_x or not all_y:
                continue
            bounds = _compute_axis_bounds_and_ticks(
                all_x,
                all_y,
                log_x=log_x,
                log_y=log_y,
                x_limits=p.get("x_limits"),
                y_limits=p.get("y_limits"),
                x_is_percent=p.get("x_is_percent"),
                y_is_percent=p.get("y_is_percent"),
            )
            panel_meta[r][c] = bounds
            for _, lbl in bounds[5]:
                max_y_tick_w = max(max_y_tick_w, ctx.text_extents(lbl).width)

    # Layout shared top legend (wrap into rows if wider than canvas)
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_font_size(legend_font_size)
    item_gap = 28
    sample_w = 42
    item_widths = [
        sample_w + _draw_text_with_subscripts(ctx, s["name"], 0, 0, legend_font_size, measure_only=True)
        for s in legend_items
    ]
    max_legend_row_w = width - 80
    legend_rows = []
    cur_row = []
    cur_w = 0.0
    for s, iw in zip(legend_items, item_widths):
        add_w = iw + (item_gap if cur_row else 0)
        if cur_row and cur_w + add_w > max_legend_row_w:
            legend_rows.append((cur_row, cur_w))
            cur_row = [(s, iw)]
            cur_w = iw
        else:
            cur_row.append((s, iw))
            cur_w += add_w
    if cur_row:
        legend_rows.append((cur_row, cur_w))

    legend_row_h = max(30, int(math.ceil(legend_font_size * 1.6)))
    legend_box_h = len(legend_rows) * legend_row_h + 14
    legend_box_w = min(width - 40, max((rw for _, rw in legend_rows), default=200.0) + 32)
    legend_top = 14

    if legend_items:
        lx0 = (width - legend_box_w) / 2
        ctx.set_source_rgba(1.0, 1.0, 1.0, 0.94)
        ctx.rectangle(lx0, legend_top, legend_box_w, legend_box_h)
        ctx.fill_preserve()
        ctx.set_source_rgb(0.75, 0.8, 0.85)
        ctx.set_line_width(1.2)
        ctx.stroke()

        for r_idx, (items_in_row, rw) in enumerate(legend_rows):
            cy = legend_top + 7 + r_idx * legend_row_h + legend_row_h * 0.5
            cx = (width - rw) / 2
            for s, iw in items_in_row:
                color = s.get("color", (0.2, 0.4, 0.8))
                marker = s.get("marker", "circle")
                ctx.set_source_rgba(color[0], color[1], color[2], 0.92)
                ctx.set_line_width(2.8)
                ctx.move_to(cx, cy)
                ctx.line_to(cx + 28, cy)
                ctx.stroke()
                _draw_marker(ctx, marker, cx + 14.0, cy, radius=max(4.5, marker_radius * 0.85))
                ctx.fill()
                ctx.set_source_rgb(0.2, 0.25, 0.3)
                _draw_text_with_subscripts(
                    ctx, s["name"], cx + 36, cy + legend_font_size * 0.34, legend_font_size, measure_only=False
                )
                cx += iw + item_gap

    col_header_h = (header_font_size + 18) if col_labels else 8
    row_label_w = (header_font_size + 18) if row_labels else 0
    y_label_w = (label_font_size + 16) if y_label else 0
    margin_left = int(math.ceil(y_label_w + row_label_w + max_y_tick_w + 26))
    margin_right = max(38, int(math.ceil(tick_font_size * 1.7)))
    margin_top = legend_top + (legend_box_h if legend_items else 0) + 16 + col_header_h
    margin_bottom = int(math.ceil(tick_font_size * 1.55 + (label_font_size * 1.65 if x_label else 0) + 22))

    h_gap = max(46, int(math.ceil(tick_font_size * 2.3))) if share_y else int(math.ceil(max_y_tick_w + 34))
    v_gap = 28 if share_x else int(math.ceil(tick_font_size * 1.8 + 18))

    cell_w = (width - margin_left - margin_right - h_gap * (n_cols - 1)) / n_cols
    cell_h = (height - margin_top - margin_bottom - v_gap * (n_rows - 1)) / n_rows

    for r in range(n_rows):
        for c in range(n_cols):
            meta = panel_meta[r][c]
            p = panels[r][c]
            if meta is None or p is None:
                continue

            min_x, max_x, min_y, max_y, x_ticks, y_ticks, sub_x_vals, sub_y_vals = meta
            log_x = p.get("log_x", False)
            log_y = p.get("log_y", False)
            px0 = margin_left + c * (cell_w + h_gap)
            py0 = margin_top + r * (cell_h + v_gap)

            def tx(val, _px0=px0, _min_x=min_x, _max_x=max_x, _log_x=log_x):
                if _log_x:
                    lv = math.log10(max(1e-6, val))
                    lmin = math.log10(max(1e-6, _min_x))
                    lmax = math.log10(max(1e-6, _max_x))
                    ratio = (lv - lmin) / (lmax - lmin + 1e-9)
                else:
                    ratio = (val - _min_x) / (_max_x - _min_x + 1e-9)
                return _px0 + ratio * cell_w

            def ty(val, _py0=py0, _min_y=min_y, _max_y=max_y, _log_y=log_y):
                if _log_y:
                    lv = math.log10(max(1e-6, val))
                    lmin = math.log10(max(1e-6, _min_y))
                    lmax = math.log10(max(1e-6, _max_y))
                    ratio = (lv - lmin) / (lmax - lmin + 1e-9)
                else:
                    ratio = (val - _min_y) / (_max_y - _min_y + 1e-9)
                return _py0 + cell_h - ratio * cell_h

            ctx.set_source_rgb(1.0, 1.0, 1.0)
            ctx.rectangle(px0, py0, cell_w, cell_h)
            ctx.fill()

            ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
            ctx.set_font_size(tick_font_size)

            ctx.set_line_width(0.6)
            for yv in sub_y_vals:
                py = ty(yv)
                ctx.set_source_rgba(0.92, 0.94, 0.96, 0.6)
                ctx.move_to(px0, py)
                ctx.line_to(px0 + cell_w, py)
                ctx.stroke()

            show_y_ticks = (not share_y) or (c == 0)
            ctx.set_line_width(1.0)
            for yv, lbl in y_ticks:
                py = ty(yv)
                ctx.set_source_rgba(0.88, 0.90, 0.93, 0.85)
                ctx.move_to(px0, py)
                ctx.line_to(px0 + cell_w, py)
                ctx.stroke()
                if show_y_ticks:
                    ctx.set_source_rgb(0.25, 0.30, 0.35)
                    ext = ctx.text_extents(lbl)
                    ctx.move_to(px0 - ext.width - 10, py + ext.height / 2)
                    ctx.show_text(lbl)

            ctx.set_line_width(0.6)
            for xv in sub_x_vals:
                px = tx(xv)
                ctx.set_source_rgba(0.92, 0.94, 0.96, 0.6)
                ctx.move_to(px, py0)
                ctx.line_to(px, py0 + cell_h)
                ctx.stroke()

            show_x_ticks = (not share_x) or (r == n_rows - 1)
            ctx.set_line_width(1.0)
            for xv, lbl in x_ticks:
                px = tx(xv)
                ctx.set_source_rgba(0.88, 0.90, 0.93, 0.85)
                ctx.move_to(px, py0)
                ctx.line_to(px, py0 + cell_h)
                ctx.stroke()
                if show_x_ticks:
                    ctx.set_source_rgb(0.25, 0.30, 0.35)
                    ext = ctx.text_extents(lbl)
                    ctx.move_to(px - ext.width / 2, py0 + cell_h + tick_font_size + 8)
                    ctx.show_text(lbl)

            ctx.save()
            ctx.rectangle(px0, py0, cell_w, cell_h)
            ctx.clip()

            for s in p.get("series_list", []):
                color = s.get("color", (0.2, 0.4, 0.8))
                marker = s.get("marker", "circle")
                pts = s["points"]
                if not pts:
                    continue
                if s.get("draw_pareto", True):
                    frontier = compute_pareto_frontier(pts, maximize_x=True, maximize_y=True)
                    if len(frontier) >= 2:
                        ctx.set_source_rgba(color[0], color[1], color[2], 0.88)
                        ctx.set_line_width(line_width)
                        for idx_p, pt in enumerate(frontier):
                            px, py = tx(pt[0]), ty(pt[1])
                            if idx_p == 0:
                                ctx.move_to(px, py)
                            else:
                                ctx.line_to(px, py)
                        ctx.stroke()
                    display_pts = frontier
                else:
                    display_pts = pts

                for pt in display_pts:
                    px, py = tx(pt[0]), ty(pt[1])
                    ctx.set_source_rgba(color[0], color[1], color[2], 0.95)
                    _draw_marker(ctx, marker, px, py, radius=marker_radius)
                    ctx.fill_preserve()
                    ctx.set_source_rgb(1.0, 1.0, 1.0)
                    ctx.set_line_width(1.6)
                    ctx.stroke()

            ctx.restore()

            ctx.set_source_rgb(0.60, 0.65, 0.72)
            ctx.set_line_width(1.6)
            ctx.rectangle(px0, py0, cell_w, cell_h)
            ctx.stroke()

    # Column labels above top row
    ctx.set_source_rgb(0.15, 0.20, 0.25)
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    if col_labels:
        ctx.set_font_size(header_font_size)
        for c, clbl in enumerate(col_labels):
            px0 = margin_left + c * (cell_w + h_gap)
            ext = ctx.text_extents(clbl)
            ctx.move_to(px0 + (cell_w - ext.width) / 2, margin_top - 14)
            ctx.show_text(clbl)

    # Row labels on left of each row
    if row_labels:
        ctx.set_font_size(header_font_size)
        for r, rlbl in enumerate(row_labels):
            py0 = margin_top + r * (cell_h + v_gap)
            ctx.save()
            ctx.translate(y_label_w + header_font_size * 0.9, py0 + cell_h / 2)
            ctx.rotate(-math.pi / 2)
            ext = ctx.text_extents(rlbl)
            ctx.move_to(-ext.width / 2, 0)
            ctx.show_text(rlbl)
            ctx.restore()

    # Shared axis labels
    ctx.set_font_size(label_font_size)
    grid_w = n_cols * cell_w + (n_cols - 1) * h_gap
    grid_h = n_rows * cell_h + (n_rows - 1) * v_gap
    if x_label:
        x_ext = ctx.text_extents(x_label)
        ctx.move_to(margin_left + (grid_w - x_ext.width) / 2, height - max(14, int(label_font_size * 0.7)))
        ctx.show_text(x_label)

    if y_label:
        ctx.save()
        ctx.translate(max(int(label_font_size * 1.05) + 4, y_label_w * 0.85), margin_top + grid_h / 2)
        ctx.rotate(-math.pi / 2)
        y_ext = ctx.text_extents(y_label)
        ctx.move_to(-y_ext.width / 2, 0)
        ctx.show_text(y_label)
        ctx.restore()

    if is_pdf:
        surface.finish()
    else:
        surface.write_to_png(output_path)
    print(f"Grid chart saved successfully: {output_path}")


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
        bars = ax.bar(
            x_positions,
            values,
            width=bar_width * 0.92,
            label=_format_subscript_mathtext(alg),
            color=color,
            alpha=0.92,
            edgecolor="black",
            linewidth=0.5,
        )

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
                fontsize=8.5 if n_series >= 4 else 10.5,
                fontweight="semibold",
                color="#212121",
                rotation=0
            )

    legend_cols = 3 if n_series > 4 else max(1, n_series)
    if title:
        title_pad = 48 if n_series > legend_cols else 34
        ax.set_title(title, fontsize=18, fontweight="bold", pad=title_pad, color="#1A202C")
    ax.set_xlabel(x_label, fontsize=16, fontweight="medium", labelpad=10, color="#2D3748")
    ax.set_ylabel(y_label, fontsize=16, fontweight="medium", labelpad=10, color="#2D3748")
    ax.set_xticks(indices)
    ax.set_xticklabels(categories, fontsize=14, fontweight="semibold", color="#2D3748")
    ax.tick_params(axis="y", labelsize=14)

    if log_y:
        ax.set_yscale("log")
        ax.grid(axis="y", which="both", linestyle="--", alpha=0.3, color="#718096")
    else:
        max_all = max((max(v) for v in series_dict.values() if v), default=1.0)
        ax.set_ylim(0, max_all * 1.14)
        ax.grid(axis="y", linestyle="--", alpha=0.4, color="#A0AEC0")

    ax.legend(
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=13.5,
        loc="lower center",
        bbox_to_anchor=(0.5, 1.01),
        ncol=legend_cols
    )
    plt.tight_layout()
    plt.savefig(output_path, bbox_inches="tight", pad_inches=0.2, transparent=True)
    plt.close(fig)
    print(f"Histogram saved successfully: {output_path}")

