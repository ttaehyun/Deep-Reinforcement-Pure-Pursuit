"""Unit tests for drpp.path_utils and drpp.pure_pursuit."""

from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np
import pytest

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT / "src"))

from drpp.path_utils import (
    FrenetLocalPathGenerator,
    GlobalPath,
    generate_random_closed_track,
    load_waypoints_file,
    normalize_angle,
    resample_local_path,
    solve_cubic_spline_coeffs,
)
from drpp.pure_pursuit import (
    PurePursuitController,
    SpeedPIDController,
    compute_curvature_velocity_profile,
)


def test_cubic_spline_boundary_conditions() -> None:
    q_i, dq_i, q_f, dq_f, ds = -0.8, 0.25, 2.2, 0.0, 6.5
    a, b, c, d = solve_cubic_spline_coeffs(q_i, dq_i, q_f, dq_f, ds)

    q0 = d
    dq0 = c
    qf = a * ds**3 + b * ds**2 + c * ds + d
    dqf = 3.0 * a * ds**2 + 2.0 * b * ds + c

    assert q0 == pytest.approx(q_i, abs=1e-9)
    assert dq0 == pytest.approx(dq_i, abs=1e-9)
    assert qf == pytest.approx(q_f, abs=1e-9)
    assert dqf == pytest.approx(dq_f, abs=1e-9)


def test_global_path_local_window_matches_brute_force() -> None:
    rng = np.random.default_rng(123)
    xy = generate_random_closed_track(rng, num_points=300)
    gp = GlobalPath(xy, is_closed=True)

    hint = 0
    for idx in range(0, gp.n, 5):
        px = gp.xy[idx, 0] + rng.uniform(-0.5, 0.5)
        py = gp.xy[idx, 1] + rng.uniform(-0.5, 0.5)
        fast_idx = gp.find_nearest_index(px, py, hint_idx=hint)
        brute_idx = gp.find_nearest_index(px, py, hint_idx=None)
        assert fast_idx == brute_idx
        hint = fast_idx


def test_load_waypoints_comma_and_space_formats(tmp_path: Path) -> None:
    # Real repo track (comma-separated)
    real_track = PKG_ROOT / "path" / "CompetitionTestMap2.txt"
    xy_comma = load_waypoints_file(real_track)
    assert xy_comma.ndim == 2 and xy_comma.shape[1] == 2 and len(xy_comma) > 100

    # Competition local_path style (space-separated with # comments)
    space_file = tmp_path / "inside.txt"
    space_file.write_text("# comment\n0.0 0.0\n1.0 0.0\n2.0 0.5\n2.0 0.5\n3.0 1.0\n", encoding="utf-8")
    xy_space = load_waypoints_file(space_file)
    assert xy_space.shape == (4, 2)  # duplicate (2.0, 0.5) removed


def test_frenet_local_path_and_resampling_short_and_long() -> None:
    theta = np.linspace(0.0, 2.0 * math.pi, 360, endpoint=False)
    gp = GlobalPath(np.column_stack((20.0 * np.cos(theta), 20.0 * np.sin(theta))), is_closed=True)
    gen = FrenetLocalPathGenerator(s_min=4.0, s_max=10.0, num_samples=10)

    cx, cy = 20.5, 0.0
    yaw = math.pi / 2.0
    idx, s_car, q_car, _ = gp.project_frenet(cx, cy, yaw)

    # Full speed -> ~10m local path switching to +2.0m lane
    lp_long = gen.generate(
        gp, s_car=s_car, q_car=q_car, car_yaw=yaw, path_yaw=float(gp.yaws[idx]),
        speed=10.0, v_max=10.0, lane_offset=2.0,
    )
    _, sampled_long, len_long = resample_local_path(lp_long, cx, cy, yaw, num_samples=10)
    assert sampled_long.shape == (10, 2)
    assert 8.0 < len_long < 13.0

    # Obstacle shortened -> ~4m local path
    lp_short = gen.generate(
        gp, s_car=s_car, q_car=q_car, car_yaw=yaw, path_yaw=float(gp.yaws[idx]),
        speed=10.0, v_max=10.0, lane_offset=0.0, shorten_limit=4.0,
    )
    local_raw, sampled_short, len_short = resample_local_path(lp_short, cx, cy, yaw, num_samples=10)
    assert sampled_short.shape == (10, 2)
    assert 3.0 < len_short < 5.0

    # PurePursuit must NOT drop steering to 0 even if LFD > short path length
    pp = PurePursuitController(wheel_base=1.55, max_steering_angle=1.0)
    steer, target = pp.compute_steering(local_raw, lfd=8.0)
    assert np.isfinite(steer) and abs(steer) > 1e-3
    assert target[0] > 0.0


def test_speed_pid_reset_and_profile() -> None:
    pid = SpeedPIDController()
    t1, b1 = pid.compute(target_speed=8.0, current_speed=2.0, dt=0.05)
    assert t1 > 0.0 and b1 == 0.0
    assert pid.integral != 0.0
    pid.reset()
    assert pid.integral == 0.0 and pid.prev_error == 0.0

    theta = np.linspace(0.0, 2.0 * math.pi, 200, endpoint=False)
    gp = GlobalPath(np.column_stack((15.0 * np.cos(theta), 15.0 * np.sin(theta))), is_closed=True)
    prof = compute_curvature_velocity_profile(gp.xy, gp.curvatures, v_min=1.5, v_max=10.0, a_lat_max=5.0)
    # R=15m, a_lat=5 -> v ~ sqrt(75) = 8.66 m/s
    assert np.all(prof >= 1.5) and np.all(prof <= 10.0)
    assert float(np.mean(prof)) == pytest.approx(math.sqrt(15.0 * 5.0), rel=0.08)
    assert normalize_angle(3.0 * math.pi) == pytest.approx(-math.pi, abs=1e-6)
