"""
2D Voronoi Diagram Visualization Experiment.

Compares VORTEX Voronoi cell approximations with increasing parameter quality
side-by-side against the Exact Voronoi Diagram on 2D toy data.
Generates publication-quality composite visualizations using PyCairo and Pillow.
"""

import sys
import math
import colorsys
import time
from pathlib import Path
import cairo
from PIL import Image

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "python"))

from vortex import Vortex
from vortex.data import generate_toy_2d
from experiments.common import compute_ground_truth


def generate_distinct_colors(n):
    """Generates n visually distinct, pleasing pastel colors for Voronoi cell shading."""
    colors = []
    for i in range(n):
        hue = (i * 0.618033988749895) % 1.0  # Golden ratio spacing
        sat = 0.55 + 0.15 * ((i % 3) / 2.0)
        val = 0.90 + 0.08 * ((i % 2) / 1.0)
        r, g, b = colorsys.hsv_to_rgb(hue, sat, val)
        colors.append((int(r * 255), int(g * 255), int(b * 255)))
    return colors


def render_voronoi_panel(predictions, grid_res, palette, seed_points):
    """
    Renders a single Voronoi cell image from 1D grid predictions.
    Also draws cell boundaries and seed point locations.
    """
    img = Image.new("RGB", (grid_res, grid_res))
    pixels = []

    # Map each predicted site index to color
    for idx in predictions:
        c = palette[idx % len(palette)]
        pixels.append(c)

    img.putdata(pixels)

    # Edge detection to highlight cell boundaries
    img_data = list(img.getdata())
    edge_pixels = list(img_data)
    for y in range(grid_res):
        for x in range(grid_res):
            idx = y * grid_res + x
            curr_pred = predictions[idx]
            # Check right and down neighbors
            is_edge = False
            if x + 1 < grid_res and predictions[idx + 1] != curr_pred:
                is_edge = True
            elif y + 1 < grid_res and predictions[idx + grid_res] != curr_pred:
                is_edge = True

            if is_edge:
                edge_pixels[idx] = (40, 45, 55)

    img.putdata(edge_pixels)
    return img


def run_voronoi_experiment(output_path="results/figures/voronoi_comparison_2d.png", grid_res=320):
    print("=" * 80)
    print("RUNNING 2D VORONOI DIAGRAM COMPARISON EXPERIMENT")
    print("=" * 80)

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)

    # 1. Generate 2D toy dataset
    n_points = 20
    seed_points = generate_toy_2d(n=n_points, seed=42)
    palette = generate_distinct_colors(n_points)

    print(f"Generated {n_points} 2D seed points in [0, 1]^2.")

    # 2. Build dense grid of evaluation points in [0, 1]^2
    grid_coords = []
    for y in range(grid_res):
        py = y / (grid_res - 1)
        for x in range(grid_res):
            px = x / (grid_res - 1)
            grid_coords.append([px, py])

    total_grid_pts = len(grid_coords)
    print(f"Sampling dense grid: {grid_res}x{grid_res} = {total_grid_pts:,} query coordinates.")

    # 3. Compute Exact Ground Truth Voronoi Partition
    t0 = time.perf_counter()
    gt_indices, _ = compute_ground_truth(seed_points, grid_coords)
    gt_time = (time.perf_counter() - t0) * 1000.0
    print(f"Exact Voronoi computed via brute-force in {gt_time:.1f} ms.")

    # 4. Configure VORTEX Quality Levels
    configurations = [
        {
            "name": "VORTEX Coarse",
            "subtitle": "depth=4, eps=0.30, single-rep",
            "depth": 4,
            "epsilon": 0.30,
            "tau_factor": 0.05,
            "enable_buckets": False,
        },
        {
            "name": "VORTEX Medium",
            "subtitle": "depth=8, eps=0.10, single-rep",
            "depth": 8,
            "epsilon": 0.10,
            "tau_factor": 0.01,
            "enable_buckets": False,
        },
        {
            "name": "VORTEX Fine",
            "subtitle": "depth=12, eps=0.03, buckets",
            "depth": 12,
            "epsilon": 0.03,
            "tau_factor": 0.005,
            "enable_buckets": True,
        },
        {
            "name": "VORTEX High-Quality",
            "subtitle": "depth=16, eps=0.005, buckets",
            "depth": 16,
            "epsilon": 0.005,
            "tau_factor": 0.001,
            "enable_buckets": True,
        },
    ]

    panel_results = [
        {
            "title": "Exact Voronoi Diagram",
            "subtitle": "Ground Truth (Analytical)",
            "predictions": gt_indices,
            "accuracy": 1.0,
            "exact_leaves": 0,
            "approx_leaves": 0,
            "build_time_ms": gt_time,
        }
    ]

    for cfg in configurations:
        vortex = Vortex(
            max_depth=cfg["depth"],
            epsilon=cfg["epsilon"],
            tau_factor=cfg["tau_factor"],
            k_pool=20,
            max_degree=10,
            min_degree=4,
            enable_coalescing=True,
            enable_oblique=False,
            enable_buckets=cfg["enable_buckets"],
        )
        t_b0 = time.perf_counter()
        vortex.fit(seed_points)
        b_time = (time.perf_counter() - t_b0) * 1000.0

        preds = vortex.predict(grid_coords)
        stats = vortex.get_stats()

        correct = sum(1 for p, g in zip(preds, gt_indices) if p == g)
        acc = correct / total_grid_pts

        panel_results.append({
            "title": cfg["name"],
            "subtitle": cfg["subtitle"],
            "predictions": preds,
            "accuracy": acc,
            "exact_leaves": stats.get("exact_leaves", 0),
            "approx_leaves": stats.get("approx_leaves", 0),
            "build_time_ms": b_time,
        })
        print(f"Rendered {cfg['name']}: Accuracy = {acc*100:5.2f}% | Build = {b_time:.2f} ms")

    # 5. Render Panels into Composite PyCairo Canvas
    n_panels = len(panel_results)
    panel_w = 320
    panel_h = 320
    pad_x = 30
    pad_y = 40
    top_bar = 90
    bottom_bar = 60

    total_w = pad_x * (n_panels + 1) + panel_w * n_panels
    total_h = top_bar + panel_h + bottom_bar

    surface = cairo.ImageSurface(cairo.FORMAT_ARGB32, total_w, total_h)
    ctx = cairo.Context(surface)

    # Clean background
    ctx.set_source_rgb(0.97, 0.98, 0.99)
    ctx.paint()

    # Main Header
    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
    ctx.set_source_rgb(0.1, 0.15, 0.25)
    ctx.set_font_size(22)
    header_text = "Voronoi Partition Convergence: Exact Voronoi vs VORTEX Parameter Tiers"
    ext = ctx.text_extents(header_text)
    ctx.move_to((total_w - ext.width) / 2, 40)
    ctx.show_text(header_text)

    ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
    ctx.set_font_size(13)
    ctx.set_source_rgb(0.4, 0.45, 0.55)
    subhead = f"Dataset: 2D Uniform Toy Points (N={n_points}) | Dense Evaluation Domain: {grid_res}x{grid_res} Grid"
    ext_sub = ctx.text_extents(subhead)
    ctx.move_to((total_w - ext_sub.width) / 2, 65)
    ctx.show_text(subhead)

    # Render each panel
    for i, res in enumerate(panel_results):
        px = pad_x + i * (panel_w + pad_x)
        py = top_bar

        # Generate raster Voronoi image via PIL and save temporary png to load into Cairo
        pil_img = render_voronoi_panel(res["predictions"], grid_res, palette, seed_points)
        temp_png = f"/tmp/voronoi_panel_{i}.png"
        pil_img.save(temp_png)

        panel_surf = cairo.ImageSurface.create_from_png(temp_png)
        ctx.save()
        ctx.translate(px, py)
        ctx.set_source_surface(panel_surf, 0, 0)
        ctx.paint()

        # Draw seed points on top
        for idx, pt in enumerate(seed_points):
            sx = pt[0] * panel_w
            sy = pt[1] * panel_h

            # Outer glow
            ctx.set_source_rgba(0.0, 0.0, 0.0, 0.3)
            ctx.arc(sx, sy, 5.0, 0, 2 * math.pi)
            ctx.fill()

            # White boundary
            ctx.set_source_rgb(1.0, 1.0, 1.0)
            ctx.arc(sx, sy, 3.5, 0, 2 * math.pi)
            ctx.fill()

            # Dark center
            ctx.set_source_rgb(0.1, 0.1, 0.15)
            ctx.arc(sx, sy, 2.0, 0, 2 * math.pi)
            ctx.fill()

        # Border around panel
        ctx.set_source_rgb(0.3, 0.35, 0.4)
        ctx.set_line_width(1.5)
        ctx.rectangle(0, 0, panel_w, panel_h)
        ctx.stroke()
        ctx.restore()

        # Panel Title
        ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(15)
        ctx.set_source_rgb(0.15, 0.2, 0.3)
        ext_t = ctx.text_extents(res["title"])
        ctx.move_to(px + (panel_w - ext_t.width) / 2, py - 18)
        ctx.show_text(res["title"])

        # Panel Subtitle
        ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(11)
        ctx.set_source_rgb(0.45, 0.5, 0.6)
        ext_st = ctx.text_extents(res["subtitle"])
        ctx.move_to(px + (panel_w - ext_st.width) / 2, py - 5)
        ctx.show_text(res["subtitle"])

        # Bottom Metric Tag
        ctx.set_font_size(12)
        ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        if i == 0:
            tag_text = "Exact Ground Truth (100.0%)"
            ctx.set_source_rgb(0.1, 0.55, 0.3)
        else:
            acc_val = res["accuracy"] * 100.0
            tag_text = f"Voronoi Fidelity: {acc_val:.1f}%"
            if acc_val >= 98.0:
                ctx.set_source_rgb(0.1, 0.55, 0.3)
            elif acc_val >= 90.0:
                ctx.set_source_rgb(0.2, 0.4, 0.8)
            else:
                ctx.set_source_rgb(0.8, 0.4, 0.1)

        ext_tag = ctx.text_extents(tag_text)
        ctx.move_to(px + (panel_w - ext_tag.width) / 2, py + panel_h + 24)
        ctx.show_text(tag_text)

        # Bottom secondary stats
        if i > 0:
            ctx.set_font_size(11)
            ctx.select_font_face("Sans", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_NORMAL)
            ctx.set_source_rgb(0.5, 0.55, 0.6)
            stats_lbl = f"Leaves: {res['exact_leaves']} exact, {res['approx_leaves']} approx"
            ext_sl = ctx.text_extents(stats_lbl)
            ctx.move_to(px + (panel_w - ext_sl.width) / 2, py + panel_h + 42)
            ctx.show_text(stats_lbl)

    surface.write_to_png(output_path)
    print(f"\nSuccessfully generated side-by-side Voronoi visualization: {output_path}")


if __name__ == "__main__":
    run_voronoi_experiment()

