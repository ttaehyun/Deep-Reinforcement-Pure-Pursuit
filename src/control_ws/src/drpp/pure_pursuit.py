"""Pure Pursuit steering, longitudinal PID, velocity profiling, and rule-based LFD."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


class PurePursuitController:
    """Pure Pursuit lateral controller operating on vehicle-frame local paths."""

    def __init__(self, wheel_base: float = 1.55, max_steering_angle: float = 1.0):
        self.wheel_base = float(wheel_base)
        self.max_steering_angle = float(max_steering_angle)

    def find_lookahead_point(self, local_xy: np.ndarray, lfd: float) -> Tuple[float, float]:
        """Find lookahead point along vehicle-frame polyline `local_xy` (M, 2) with linear interpolation.

        Always returns a valid point (clamps to path end if `lfd` exceeds path length),
        preventing steering drop-to-zero bugs when `/local_path` shortens near obstacles.
        """
        if len(local_xy) == 0:
            return 1.0, 0.0
        if len(local_xy) == 1:
            return float(local_xy[0, 0]), float(local_xy[0, 1])

        lfd = max(float(lfd), 0.1)
        diffs = np.diff(local_xy, axis=0)
        seg_lens = np.hypot(diffs[:, 0], diffs[:, 1])
        cum_s = np.concatenate(([0.0], np.cumsum(seg_lens)))
        total_len = float(cum_s[-1])

        if total_len <= 1e-6:
            return float(local_xy[-1, 0]), float(local_xy[-1, 1])

        target_s = min(lfd, total_len)
        tx = float(np.interp(target_s, cum_s, local_xy[:, 0]))
        ty = float(np.interp(target_s, cum_s, local_xy[:, 1]))
        return tx, ty

    def compute_steering(self, local_xy: np.ndarray, lfd: float) -> Tuple[float, Tuple[float, float]]:
        """Compute steering angle [rad] and vehicle-frame target point (tx, ty)."""
        tx, ty = self.find_lookahead_point(local_xy, lfd)
        dist_sq = tx * tx + ty * ty
        if dist_sq < 1e-6:
            return 0.0, (tx, ty)

        # Standard geometric Pure Pursuit: kappa = 2 * sin(alpha) / Ld = 2 * ty / (tx^2 + ty^2)
        curvature = (2.0 * ty) / dist_sq
        steering = math.atan(curvature * self.wheel_base)
        steering = max(-self.max_steering_angle, min(self.max_steering_angle, steering))
        return float(steering), (tx, ty)


class SpeedPIDController:
    """Longitudinal PID velocity controller with anti-windup and explicit episode reset."""

    def __init__(
        self,
        kp_accel: float = 0.08,
        ki_accel: float = 0.02,
        kd_accel: float = 0.0,
        kp_brake: float = 0.12,
        ki_brake: float = 0.02,
        kd_brake: float = 0.0,
        integral_limit: float = 1.0,
    ):
        self.kp_accel = float(kp_accel)
        self.ki_accel = float(ki_accel)
        self.kd_accel = float(kd_accel)
        self.kp_brake = float(kp_brake)
        self.ki_brake = float(ki_brake)
        self.kd_brake = float(kd_brake)
        self.integral_limit = float(integral_limit)
        self.integral = 0.0
        self.prev_error = 0.0

    def reset(self) -> None:
        self.integral = 0.0
        self.prev_error = 0.0

    def compute(self, target_speed: float, current_speed: float, dt: float) -> Tuple[float, float]:
        """Return (throttle, brake) in [0.0, 1.0]."""
        if dt <= 1e-5:
            return 0.0, 0.0
        dt = min(float(dt), 0.25)

        error = float(target_speed) - float(current_speed)
        if error * self.prev_error < 0.0:
            self.integral = 0.0

        self.integral = max(
            -self.integral_limit,
            min(self.integral_limit, self.integral + error * dt),
        )
        derivative = (error - self.prev_error) / dt
        self.prev_error = error

        if error >= 0.0:
            output = self.kp_accel * error + self.ki_accel * self.integral + self.kd_accel * derivative
        else:
            output = self.kp_brake * error + self.ki_brake * self.integral + self.kd_brake * derivative

        if output >= 0.0:
            return float(min(1.0, output)), 0.0
        return 0.0, float(min(1.0, -output))


def compute_curvature_velocity_profile(
    xy: np.ndarray,
    curvatures: np.ndarray,
    v_min: float = 1.5,
    v_max: float = 10.0,
    a_lat_max: float = 5.0,
    a_accel_max: float = 2.5,
    a_brake_max: float = 4.0,
    is_closed: bool = True,
) -> np.ndarray:
    """Compute physics-based racing speed profile with lateral, accel, and brake limits."""
    n = len(xy)
    abs_k = np.abs(np.asarray(curvatures, dtype=np.float64))
    v_lat = np.sqrt(a_lat_max / np.maximum(abs_k, 1e-4))
    v = np.clip(v_lat, v_min, v_max)

    # Segment lengths between consecutive points
    if is_closed:
        next_xy = np.roll(xy, -1, axis=0)
        ds = np.hypot(next_xy[:, 0] - xy[:, 0], next_xy[:, 1] - xy[:, 1])
    else:
        ds = np.hypot(np.diff(xy[:, 0]), np.diff(xy[:, 1]))

    passes = 2 if is_closed else 1
    for _ in range(passes):
        # Forward pass (acceleration limit)
        for i in range(n - (0 if is_closed else 1)):
            j = (i + 1) % n
            v_next_max = math.sqrt(v[i] * v[i] + 2.0 * a_accel_max * ds[i])
            if v[j] > v_next_max:
                v[j] = v_next_max
        # Backward pass (braking limit)
        for i in range(n - 1 - (0 if is_closed else 1), -1, -1):
            j = (i + 1) % n
            v_prev_max = math.sqrt(v[j] * v[j] + 2.0 * a_brake_max * ds[i])
            if v[i] > v_prev_max:
                v[i] = v_prev_max

    return np.clip(v, v_min, v_max)


class RuleBasedLfdPolicy:
    """Speed-adaptive rule-based LFD baseline with path-length clamping."""

    def __init__(
        self,
        k_v: float = 0.4,
        b_v: float = 1.0,
        lfd_min: float = 1.0,
        lfd_max: float = 5.0,
        path_length_ratio: float = 0.98,
    ):
        self.k_v = float(k_v)
        self.b_v = float(b_v)
        self.lfd_min = float(lfd_min)
        self.lfd_max = float(lfd_max)
        self.path_length_ratio = float(path_length_ratio)

    def predict_lfd(self, current_speed: float, local_path_length: float) -> float:
        raw_lfd = self.k_v * abs(float(current_speed)) + self.b_v
        dyn_max = max(self.lfd_min, min(self.lfd_max, self.path_length_ratio * float(local_path_length)))
        return float(max(self.lfd_min, min(dyn_max, raw_lfd)))
