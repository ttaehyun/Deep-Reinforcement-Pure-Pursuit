#!/usr/bin/env python3
"""Interactive GUI track/path inspector for DRPP v2 (.txt / .csv waypoints).

Visualizes:
  - 2D track layout colored by curvature or target speed, with start/end markers & direction arrows
  - Curvature profile k(s) along arc length
  - Waypoint spacing ds(s) and physics-based speed profile v(s)
  - Closure gap (start-to-end distance), total length, min turning radius, and multi-track overlay

Examples:
    # Inspect a single extracted CARLA / RoadRunner track
    python src/control_ws/scripts/view_track.py src/control_ws/path/roadrunner_track.txt

    # Match CARLA top-down orientation (invert Y axis)
    python src/control_ws/scripts/view_track.py src/control_ws/path/roadrunner_track.txt --carla

    # Overlay 2 tracks (e.g., Inside + Outside lanes)
    python src/control_ws/scripts/view_track.py inside.txt outside.txt

    # Open file picker dialog when no file is given
    python src/control_ws/scripts/view_track.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import List, Optional

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np

_PKG_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))

from drpp.path_utils import GlobalPath, load_waypoints_file
from drpp.pure_pursuit import compute_curvature_velocity_profile


def _pick_file_dialog(initial_dir: Path) -> List[Path]:
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        paths = filedialog.askopenfilenames(
            title="Select track .txt / .csv file(s)",
            initialdir=str(initial_dir),
            filetypes=[("Track files", "*.txt *.csv"), ("All files", "*.*")],
        )
        root.destroy()
        return [Path(p) for p in paths]
    except Exception:
        return []


def plot_tracks(
    track_files: List[Path],
    carla_coords: bool = False,
    color_by: str = "speed",
    v_max: float = 5.56,
    a_lat_max: float = 5.0,
    save_png: Optional[Path] = None,
) -> None:
    fig = plt.figure(figsize=(14, 7.5))
    fig.canvas.manager.set_window_title(f"DRPP Track Viewer - {', '.join(p.name for p in track_files)}")
    gs = fig.add_gridspec(2, 2, width_ratios=[1.65, 1.0], hspace=0.32, wspace=0.25)

    ax_map = fig.add_subplot(gs[:, 0])
    ax_curv = fig.add_subplot(gs[0, 1])
    ax_prof = fig.add_subplot(gs[1, 1])

    overlay_colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#9467bd"]
    summary_lines: List[str] = []

    for idx_f, fpath in enumerate(track_files):
        xy = load_waypoints_file(fpath)
        gp = GlobalPath(xy, is_closed=True)
        seg_ds = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))
        closure_gap = float(np.hypot(xy[-1, 0] - xy[0, 0], xy[-1, 1] - xy[0, 1]))

        speed_prof = compute_curvature_velocity_profile(
            gp.xy,
            gp.curvatures,
            v_min=1.0,
            v_max=v_max,
            a_lat_max=a_lat_max,
            a_accel_max=1.5,
            a_brake_max=3.0,
            is_closed=True,
        )
        abs_k = np.abs(gp.curvatures)
        max_k = float(np.max(abs_k))
        min_r = (1.0 / max_k) if max_k > 1e-6 else float("inf")

        summary_lines.append(
            f"{fpath.name}: {len(xy)} pts | len={gp.total_length:.1f}m | "
            f"ds={np.mean(seg_ds):.2f}m (max {np.max(seg_ds):.2f}m) | "
            f"gap={closure_gap:.2f}m | R_min={min_r:.1f}m"
        )
        print(f"[TRACK] {summary_lines[-1]}")

        plot_x = gp.xy[:, 0]
        plot_y = -gp.xy[:, 1] if carla_coords else gp.xy[:, 1]

        if idx_f == 0:
            # Primary track: colored line segments by speed or |curvature|
            pts = np.column_stack((plot_x, plot_y)).reshape(-1, 1, 2)
            segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
            if color_by == "speed":
                c_vals = speed_prof[:-1]
                cmap = "turbo"
                cbar_label = "Target Speed [m/s]"
            else:
                c_vals = abs_k[:-1]
                cmap = "plasma"
                cbar_label = "|Curvature| [1/m]"

            lc = LineCollection(segs, cmap=cmap, linewidths=3.0, zorder=3)
            lc.set_array(c_vals)
            ax_map.add_collection(lc)
            cbar = fig.colorbar(lc, ax=ax_map, fraction=0.042, pad=0.02)
            cbar.set_label(cbar_label)

            # Direction arrows every ~15 points
            step_arr = max(1, len(plot_x) // 25)
            dx = np.diff(plot_x)
            dy = np.diff(plot_y)
            norms = np.maximum(np.hypot(dx, dy), 1e-9)
            ax_map.quiver(
                plot_x[:-1:step_arr],
                plot_y[:-1:step_arr],
                dx[::step_arr] / norms[::step_arr],
                dy[::step_arr] / norms[::step_arr],
                color="#222222",
                scale=28,
                width=0.004,
                zorder=5,
                alpha=0.8,
            )

            # Start & End markers
            ax_map.scatter([plot_x[0]], [plot_y[0]], color="#2ca02c", marker="*", s=220, zorder=6, label="Start (idx 0)")
            ax_map.scatter([plot_x[-1]], [plot_y[-1]], color="#d62728", marker="X", s=110, zorder=6, label=f"End (gap={closure_gap:.2f}m)")
        else:
            col = overlay_colors[idx_f % len(overlay_colors)]
            ax_map.plot(plot_x, plot_y, "--", color=col, lw=2.0, zorder=4, label=fpath.name)
            ax_map.scatter([plot_x[0]], [plot_y[0]], color=col, marker="o", s=50, zorder=6)

        # Right-side diagnostic plots
        col = overlay_colors[idx_f % len(overlay_colors)]
        ax_curv.plot(gp.s, gp.curvatures, color=col, lw=1.4, label=fpath.name)
        ax_prof.plot(gp.s, speed_prof, color=col, lw=1.6, label=f"{fpath.name} v(s) [m/s]")
        if idx_f == 0:
            ax_prof_ds = ax_prof.twinx()
            ax_prof_ds.plot(gp.s[:-1], seg_ds[: len(gp.s) - 1], ":", color="#888888", lw=1.1, label="spacing ds [m]")
            ax_prof_ds.set_ylabel("Waypoint Spacing [m]", color="#666666")
            ax_prof_ds.tick_params(axis="y", labelcolor="#666666")

    ax_map.autoscale()
    ax_map.set_aspect("equal", adjustable="datalim")
    ax_map.set_xlabel("X [m]")
    ax_map.set_ylabel("-Y [m] (CARLA top-down)" if carla_coords else "Y [m]")
    ax_map.set_title("\n".join(summary_lines), fontsize=9.5)
    ax_map.legend(loc="best", fontsize=8.5)
    ax_map.grid(True, alpha=0.3)

    ax_curv.axhline(0.0, color="#666666", lw=0.8)
    ax_curv.set_title("Signed Curvature κ(s)")
    ax_curv.set_xlabel("Arc Length s [m]")
    ax_curv.set_ylabel("Curvature [1/m]")
    ax_curv.legend(loc="best", fontsize=8)
    ax_curv.grid(True, alpha=0.3)

    ax_prof.set_title(f"Target Speed Profile (v_max={v_max:.2f} m/s, a_lat={a_lat_max:.1f} m/s²)")
    ax_prof.set_xlabel("Arc Length s [m]")
    ax_prof.set_ylabel("Speed [m/s]")
    ax_prof.legend(loc="lower left", fontsize=8)
    ax_prof.grid(True, alpha=0.3)

    if save_png is not None:
        fig.savefig(save_png, dpi=150, bbox_inches="tight")
        print(f"[TRACK] Saved plot image -> {save_png}")
    else:
        plt.show()


def main() -> None:
    pkg_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Interactive GUI Track/Path Viewer for .txt/.csv files.")
    parser.add_argument("files", nargs="*", type=Path, help="One or more track .txt/.csv files")
    parser.add_argument("--carla", action="store_true", help="Flip Y axis to match CARLA top-down view")
    parser.add_argument("--color-by", choices=["speed", "curvature"], default="speed")
    parser.add_argument("--v-max", type=float, default=5.56)
    parser.add_argument("--a-lat-max", type=float, default=5.0)
    parser.add_argument("--save", type=Path, default=None, help="Save PNG instead of opening GUI window")
    args = parser.parse_args()

    files = list(args.files)
    if not files:
        files = _pick_file_dialog(pkg_root / "path")
    if not files:
        print("No track file selected. Pass a file path, e.g.:")
        print("  python src/control_ws/scripts/view_track.py src/control_ws/path/CompetitionTestMap2.txt")
        sys.exit(1)

    plot_tracks(
        track_files=files,
        carla_coords=args.carla,
        color_by=args.color_by,
        v_max=args.v_max,
        a_lat_max=args.a_lat_max,
        save_png=args.save,
    )


if __name__ == "__main__":
    main()
