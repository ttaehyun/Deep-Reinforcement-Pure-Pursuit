"""Shared observation construction and safe 1D LFD action mapping.

Used identically across 2D training, FSDS fine-tuning, and real-car inference
so there is zero train/deploy feature mismatch.
"""

from __future__ import annotations

import numpy as np


def map_action_to_lfd(
    action_norm: float,
    local_path_length: float,
    lfd_min: float = 1.0,
    lfd_max: float = 5.0,
    path_length_ratio: float = 0.98,
    prev_lfd: float | None = None,
    dt: float = 0.05,
    max_rate: float = 0.0,
) -> float:
    """Map normalized RL action in [-1, 1] to safe physical LFD [m].

    The upper bound automatically respects `path_length_ratio * local_path_length`
    so Pure Pursuit never runs past the end of a shortened `/local_path`.
    """
    a = float(np.clip(action_norm, -1.0, 1.0))
    eff_max = max(lfd_min, min(lfd_max, path_length_ratio * max(float(local_path_length), lfd_min)))
    lfd = lfd_min + 0.5 * (a + 1.0) * (eff_max - lfd_min)

    if prev_lfd is not None and max_rate > 0.0 and dt > 0.0:
        max_delta = max_rate * dt
        lfd = float(np.clip(lfd, prev_lfd - max_delta, prev_lfd + max_delta))

    return float(np.clip(lfd, lfd_min, eff_max))


class ObsBuilder:
    """Builds the 25-dim observation vector from vehicle state and `/local_path`.

    Layout (25 floats, when `num_waypoints=10`):
        0: current_speed [m/s]
        1: target_speed - current_speed [m/s] (acceleration/braking preview)
        2: yaw_rate [rad/s]
        3: local_path_length [m]
        4: prev_lfd [m]
        5..24: 10 resampled local_path waypoints (x, y) at 10%..100% arc-length in vehicle frame
    """

    def __init__(self, num_waypoints: int = 10):
        self.num_waypoints = int(num_waypoints)
        self.obs_dim = 5 + 2 * self.num_waypoints

    def build(
        self,
        current_speed: float,
        target_speed: float,
        yaw_rate: float,
        local_path_length: float,
        prev_lfd: float,
        sampled_local_waypoints: np.ndarray,
    ) -> np.ndarray:
        obs = np.empty(self.obs_dim, dtype=np.float32)
        obs[0] = float(current_speed)
        obs[1] = float(target_speed - current_speed)
        obs[2] = float(yaw_rate)
        obs[3] = float(local_path_length)
        obs[4] = float(prev_lfd)
        obs[5:] = np.asarray(sampled_local_waypoints, dtype=np.float32).reshape(-1)[: 2 * self.num_waypoints]
        return obs
