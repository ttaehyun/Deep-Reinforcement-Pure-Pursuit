"""Fast NumPy path utilities and Frenet cubic-spline local path generator.

Matches the math in `local_path` (`frenet_utils.h` and `path_generator.cpp`)
so 2D simulation training and real/FSDS deployment share identical geometry.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np


def normalize_angle(angle: float) -> float:
    """Wrap angle to (-pi, pi]."""
    return float((angle + math.pi) % (2.0 * math.pi) - math.pi)


def load_waypoints_file(file_path: Union[str, Path]) -> np.ndarray:
    """Load 2D waypoints (N, 2) from comma- or whitespace-separated text/csv files."""
    points = []
    with open(file_path, "r", encoding="utf-8") as f:
        for raw_line in f:
            line = raw_line.strip()
            if not line or line.startswith("#"):
                continue
            parts = [p for p in line.replace(",", " ").split() if p]
            if len(parts) < 2:
                continue
            try:
                x = float(parts[0])
                y = float(parts[1])
            except ValueError:
                # Skip header lines like "x,y"
                continue
            if not points or (abs(x - points[-1][0]) > 1e-6 or abs(y - points[-1][1]) > 1e-6):
                points.append((x, y))

    if len(points) < 3:
        raise ValueError(f"Track file '{file_path}' contains fewer than 3 valid waypoints.")
    return np.asarray(points, dtype=np.float64)


def generate_random_closed_track(
    rng: np.random.Generator,
    num_points: int = 400,
    base_radius: float = 28.0,
) -> np.ndarray:
    """Generate a smooth closed racing track with varied corners and straights."""
    theta = np.linspace(0.0, 2.0 * math.pi, num_points, endpoint=False)
    r = np.full_like(theta, base_radius * rng.uniform(0.75, 1.35))
    # Combine low/mid-frequency harmonics to form chicanes, hairpins, and sweepers
    for k, amp_scale in ((2, 0.28), (3, 0.20), (4, 0.12), (5, 0.06)):
        amp = base_radius * rng.uniform(0.0, amp_scale)
        phase = rng.uniform(0.0, 2.0 * math.pi)
        r = r + amp * np.cos(k * theta + phase)

    r = np.maximum(r, 8.0)
    x = r * np.cos(theta)
    y = r * np.sin(theta)
    if rng.random() < 0.5:
        y = -y  # Randomize CW / CCW direction
    return np.column_stack((x, y))


def solve_cubic_spline_coeffs(
    q_i: float,
    dq_i: float,
    q_f: float,
    dq_f: float,
    ds: float,
) -> Tuple[float, float, float, float]:
    """Solve q(t) = a*t^3 + b*t^2 + c*t + d matching frenet_utils::solve_cubic_spline_coeffs."""
    ds = max(float(ds), 1e-3)
    d = float(q_i)
    c = float(dq_i)
    ds2 = ds * ds
    ds3 = ds2 * ds
    b1 = q_f - (c * ds + d)
    b2 = dq_f - c
    # Analytic solution of the 2x2 system [[ds^3, ds^2], [3*ds^2, 2*ds]] [a, b]^T = [b1, b2]^T
    a = (ds * b2 - 2.0 * b1) / ds3
    b = (3.0 * b1 - ds * b2) / ds2
    return a, b, c, d


class GlobalPath:
    """Arc-length parameterized 2D path with O(1) local-window search and Frenet ops."""

    def __init__(self, xy: np.ndarray, is_closed: bool = True):
        xy = np.asarray(xy, dtype=np.float64)
        if xy.ndim != 2 or xy.shape[1] < 2 or len(xy) < 3:
            raise ValueError("GlobalPath requires an array of shape (N>=3, 2).")
        xy = xy[:, :2].copy()

        # Remove duplicate closing point if already closed
        if is_closed and np.hypot(xy[-1, 0] - xy[0, 0], xy[-1, 1] - xy[0, 1]) < 1e-3:
            xy = xy[:-1]

        self.xy = xy
        self.n = len(xy)
        self.is_closed = bool(is_closed)

        # Build closed or open polyline arrays for O(1) interpolation
        if self.is_closed:
            self._xy_ext = np.vstack((xy, xy[0:1]))
        else:
            self._xy_ext = xy

        diffs = np.diff(self._xy_ext, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        seg_lens = np.maximum(seg_lens, 1e-9)
        self._seg_lens = seg_lens
        self._s_ext = np.concatenate(([0.0], np.cumsum(seg_lens)))
        self.total_length = float(self._s_ext[-1])
        self.s = self._s_ext[: self.n]

        # Unit tangents & normals at every vertex
        if self.is_closed:
            prev_xy = np.roll(xy, 1, axis=0)
            next_xy = np.roll(xy, -1, axis=0)
            tangents = next_xy - prev_xy
        else:
            tangents = np.zeros_like(xy)
            tangents[0] = xy[1] - xy[0]
            tangents[-1] = xy[-1] - xy[-2]
            tangents[1:-1] = xy[2:] - xy[:-2]

        t_norms = np.maximum(np.hypot(tangents[:, 0], tangents[:, 1]), 1e-9)
        self.tx = tangents[:, 0] / t_norms
        self.ty = tangents[:, 1] / t_norms
        self.yaws = np.arctan2(self.ty, self.tx)
        # Left normal (-ty, tx) matching frenet_utils::frenetToCartesian
        self.nx = -self.ty
        self.ny = self.tx

        # 3-point curvature estimate
        self.curvatures = self._compute_curvatures()

    def _compute_curvatures(self) -> np.ndarray:
        if self.is_closed:
            p_prev = np.roll(self.xy, 1, axis=0)
            p_curr = self.xy
            p_next = np.roll(self.xy, -1, axis=0)
        else:
            p_prev = np.vstack((self.xy[0:1], self.xy[:-1]))
            p_curr = self.xy
            p_next = np.vstack((self.xy[1:], self.xy[-1:]))

        a = p_curr - p_prev
        b = p_next - p_curr
        c = p_next - p_prev
        cross = a[:, 0] * b[:, 1] - a[:, 1] * b[:, 0]
        denom = np.hypot(a[:, 0], a[:, 1]) * np.hypot(b[:, 0], b[:, 1]) * np.hypot(c[:, 0], c[:, 1])
        curv = np.where(denom > 1e-9, 2.0 * cross / np.maximum(denom, 1e-9), 0.0)
        if not self.is_closed:
            curv[0] = curv[1]
            curv[-1] = curv[-2]
        return curv

    def wrap_s(self, s: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        if self.is_closed:
            return s % self.total_length
        return np.clip(s, 0.0, self.total_length)

    def find_nearest_index(
        self,
        cx: float,
        cy: float,
        hint_idx: Optional[int] = None,
        window: int = 35,
    ) -> int:
        """Find nearest waypoint index using O(1) local window with global fallback."""
        if hint_idx is not None and self.n > 2 * window + 1:
            if self.is_closed:
                idxs = (np.arange(hint_idx - window, hint_idx + window + 1)) % self.n
            else:
                lo = max(0, hint_idx - window)
                hi = min(self.n, hint_idx + window + 1)
                idxs = np.arange(lo, hi)
            dx = self.xy[idxs, 0] - cx
            dy = self.xy[idxs, 1] - cy
            d2 = dx * dx + dy * dy
            best_local = int(np.argmin(d2))
            # If best point is on window edge or far away, fall back to global search
            if 0 < best_local < len(idxs) - 1 and d2[best_local] < 25.0:
                return int(idxs[best_local])

        dx = self.xy[:, 0] - cx
        dy = self.xy[:, 1] - cy
        return int(np.argmin(dx * dx + dy * dy))

    def project_frenet(
        self,
        cx: float,
        cy: float,
        yaw: float,
        hint_idx: Optional[int] = None,
    ) -> Tuple[int, float, float, float]:
        """Project (cx, cy, yaw) onto path -> (nearest_idx, s, q, heading_error).

        `q` is signed lateral offset (left positive, matching SignedLateralOffset).
        `heading_error` is `normalize_angle(path_yaw - yaw)`.
        """
        idx = self.find_nearest_index(cx, cy, hint_idx=hint_idx)
        px, py = self.xy[idx, 0], self.xy[idx, 1]
        tx, ty = self.tx[idx], self.ty[idx]

        rx = cx - px
        ry = cy - py
        # Longitudinal projection along tangent
        ds_proj = rx * tx + ry * ty
        s = float(self.wrap_s(self.s[idx] + ds_proj))

        # Signed lateral offset: cross(tangent, robot_vec)
        q = float(tx * ry - ty * rx)
        path_yaw = float(self.yaws[idx])
        heading_error = normalize_angle(path_yaw - yaw)
        return idx, s, q, heading_error

    def sample_at_s(self, s_vals: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Interpolate (x, y, nx, ny) at arc-length array `s_vals`."""
        s_wrapped = self.wrap_s(np.asarray(s_vals, dtype=np.float64))
        x = np.interp(s_wrapped, self._s_ext, self._xy_ext[:, 0])
        y = np.interp(s_wrapped, self._s_ext, self._xy_ext[:, 1])

        if self.is_closed:
            nx_ext = np.append(self.nx, self.nx[0])
            ny_ext = np.append(self.ny, self.ny[0])
        else:
            nx_ext = self.nx
            ny_ext = self.ny

        nx = np.interp(s_wrapped, self._s_ext, nx_ext)
        ny = np.interp(s_wrapped, self._s_ext, ny_ext)
        n_norm = np.maximum(np.hypot(nx, ny), 1e-9)
        return x, y, nx / n_norm, ny / n_norm

    def frenet_to_cartesian(self, s_vals: np.ndarray, q_vals: np.ndarray) -> np.ndarray:
        """Convert Frenet arrays (s, q) to Cartesian (M, 2) array."""
        x, y, nx, ny = self.sample_at_s(s_vals)
        q_arr = np.asarray(q_vals, dtype=np.float64)
        return np.column_stack((x + q_arr * nx, y + q_arr * ny))

    def create_offset_path(self, lateral_offset: float) -> "GlobalPath":
        """Create a parallel lane path offset along the left normal by `lateral_offset` [m]."""
        offset_xy = np.column_stack(
            (self.xy[:, 0] + lateral_offset * self.nx, self.xy[:, 1] + lateral_offset * self.ny)
        )
        return GlobalPath(offset_xy, is_closed=self.is_closed)


class FrenetLocalPathGenerator:
    """Python/NumPy replica of `local_path/src/path_generator.cpp`.

    Generates a 4m ~ 10m cubic-spline local path starting from the vehicle's
    current Frenet state (q_i, tan(dtheta)) toward `lane_offset`.
    """

    def __init__(
        self,
        s_min: float = 4.0,
        s_max: float = 10.0,
        num_samples: int = 10,
        dtheta_clamp_deg: float = 60.0,
    ):
        self.s_min = float(s_min)
        self.s_max = float(s_max)
        self.num_samples = int(num_samples)
        self.dtheta_clamp_rad = math.radians(dtheta_clamp_deg)

    def compute_delta_s_vel(self, speed: float, v_max: float) -> float:
        v_max = max(float(v_max), 1e-3)
        s_cand = self.s_min + (self.s_max - self.s_min) * (abs(speed) / v_max)
        return float(min(s_cand, self.s_max))

    def generate(
        self,
        global_path: GlobalPath,
        s_car: float,
        q_car: float,
        car_yaw: float,
        path_yaw: float,
        speed: float,
        v_max: float,
        lane_offset: float = 0.0,
        shorten_limit: Optional[float] = None,
        extension_length: float = 0.0,
    ) -> np.ndarray:
        """Generate local path waypoints (M, 2) in map coordinates."""
        delta_s_vel = self.compute_delta_s_vel(speed, v_max)
        bend_length = delta_s_vel
        if shorten_limit is not None:
            bend_length = max(self.s_min * 0.75, min(delta_s_vel, float(shorten_limit)))

        dtheta = normalize_angle(car_yaw - path_yaw)
        dtheta = max(-self.dtheta_clamp_rad, min(self.dtheta_clamp_rad, dtheta))

        q_i = float(q_car)
        dq_i = math.tan(dtheta)
        q_f = float(lane_offset)
        dq_f = 0.0

        a, b, c, d = solve_cubic_spline_coeffs(q_i, dq_i, q_f, dq_f, bend_length)

        t_bend = np.linspace(0.0, bend_length, self.num_samples)
        q_bend = ((a * t_bend + b) * t_bend + c) * t_bend + d
        s_bend = s_car + t_bend

        if extension_length > 1e-3:
            dt_bend = bend_length / max(self.num_samples - 1, 1)
            num_ext = max(1, int(round(extension_length / max(dt_bend, 1e-3))))
            t_ext = bend_length + np.linspace(extension_length / num_ext, extension_length, num_ext)
            s_all = np.concatenate((s_bend, s_car + t_ext))
            q_all = np.concatenate((q_bend, np.full(num_ext, q_f)))
        else:
            s_all = s_bend
            q_all = q_bend

        return global_path.frenet_to_cartesian(s_all, q_all)


def world_to_vehicle_frame(xy: np.ndarray, cx: float, cy: float, yaw: float) -> np.ndarray:
    """Transform world coordinates (M, 2) into vehicle local frame (x forward, y left)."""
    dx = xy[:, 0] - cx
    dy = xy[:, 1] - cy
    cos_y = math.cos(yaw)
    sin_y = math.sin(yaw)
    local_x = cos_y * dx + sin_y * dy
    local_y = -sin_y * dx + cos_y * dy
    return np.column_stack((local_x, local_y))


def resample_local_path(
    world_xy: np.ndarray,
    cx: float,
    cy: float,
    yaw: float,
    num_samples: int = 10,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Convert `/local_path` to vehicle frame and resample at 10%..100% normalized arc-length.

    Returns:
        local_xy_raw: Full local path in vehicle coordinates (M, 2)
        sampled_xy: Resampled points at 10%..100% of remaining path length (num_samples, 2)
        path_length: Remaining arc length from nearest point on local path to its end [m]
    """
    world_xy = np.asarray(world_xy, dtype=np.float64)
    if world_xy.ndim != 2 or len(world_xy) < 2:
        zeros = np.zeros((num_samples, 2), dtype=np.float64)
        return zeros, zeros, 0.0

    local_xy = world_to_vehicle_frame(world_xy, cx, cy, yaw)

    # Start from the point closest to the vehicle (normally index 0 for local_path_real)
    d2 = local_xy[:, 0] ** 2 + local_xy[:, 1] ** 2
    start_idx = int(np.argmin(d2))
    trimmed = local_xy[start_idx:]
    if len(trimmed) < 2:
        # Fallback if car is at the very end of the local path
        trimmed = local_xy[-2:]

    diffs = np.diff(trimmed, axis=0)
    seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
    cum_s = np.concatenate(([0.0], np.cumsum(seg_lens)))
    total_len = float(cum_s[-1])

    if total_len < 1e-4:
        sampled = np.repeat(trimmed[-1:], num_samples, axis=0)
        return trimmed, sampled, 0.0

    # Sample at 10%, 20%, ..., 100% of local path length
    ratios = np.linspace(1.0 / num_samples, 1.0, num_samples)
    target_s = ratios * total_len
    sx = np.interp(target_s, cum_s, trimmed[:, 0])
    sy = np.interp(target_s, cum_s, trimmed[:, 1])
    sampled = np.column_stack((sx, sy))
    return trimmed, sampled, total_len
