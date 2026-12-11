"""Unit tests for Sim2DLfdEnv (2-lane Frenet switching, obstacle shortening, full lap)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import yaml

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT / "src"))

from drpp.envs.sim2d_env import Sim2DLfdEnv
from drpp.pure_pursuit import RuleBasedLfdPolicy


def _load_configs():
    with open(PKG_ROOT / "config" / "vehicle.yaml", "r", encoding="utf-8") as f:
        veh = yaml.safe_load(f)
    with open(PKG_ROOT / "config" / "train.yaml", "r", encoding="utf-8") as f:
        trn = yaml.safe_load(f)
    return veh, trn


def test_sim2d_obs_action_shapes_and_reset() -> None:
    veh, trn = _load_configs()
    env = Sim2DLfdEnv(vehicle_cfg=veh, train_cfg=trn, eval_mode=False, seed=42)

    obs, info = env.reset(seed=42)
    assert obs.shape == (25,)
    assert obs.dtype == np.float32
    assert np.all(np.isfinite(obs))
    assert "track_length" in info

    obs2, reward, terminated, truncated, step_info = env.step(np.array([0.0], dtype=np.float32))
    assert obs2.shape == (25,)
    assert np.all(np.isfinite(obs2))
    assert np.isfinite(reward)
    assert isinstance(terminated, bool) and isinstance(truncated, bool)
    assert step_info["lfd"] <= 0.98 * step_info["local_path_length"] + 1e-4


def test_sim2d_lane_switching_and_shortening_completes_without_offtrack() -> None:
    veh, trn = _load_configs()
    env = Sim2DLfdEnv(
        vehicle_cfg=veh,
        train_cfg=trn,
        eval_mode=True,
        fixed_track_path=str(PKG_ROOT / "path" / "CompetitionTestMap2.txt"),
        seed=7,
    )
    rule = RuleBasedLfdPolicy(k_v=0.4, b_v=1.0, lfd_min=1.0, lfd_max=5.0, path_length_ratio=0.98)

    obs, _ = env.reset(seed=7)
    lane_switches = 0
    prev_lane = env.target_lane

    for step in range(500):
        # Force explicit lane switch & obstacle shortening events mid-run
        if step in (120, 260, 380):
            env.target_lane = 1 - env.target_lane
        if step == 200:
            env.shorten_timer = 30
            env.shorten_limit = 4.0

        lfd = rule.predict_lfd(current_speed=float(obs[0]), local_path_length=float(obs[3]))
        eff_max = max(env.lfd_min + 1e-6, min(env.lfd_max, env.path_length_ratio * float(obs[3])))
        act = np.array([np.clip(2.0 * (lfd - env.lfd_min) / (eff_max - env.lfd_min) - 1.0, -1.0, 1.0)], dtype=np.float32)

        obs, _, terminated, truncated, info = env.step(act)
        if info["target_lane"] != prev_lane:
            lane_switches += 1
            prev_lane = info["target_lane"]

        assert not terminated, f"Vehicle went off-track at step {step} (cte={info['cte']:.2f})"
        assert info["lfd"] <= env.lfd_max + 1e-5
        if truncated:
            break

    assert lane_switches >= 3
    assert info["total_progress"] > 100.0


def test_gymnasium_check_env_if_available() -> None:
    try:
        from gymnasium.utils.env_checker import check_env
    except ImportError:
        return  # Skip gracefully when gymnasium is not installed in runtime-only env

    veh, trn = _load_configs()
    env = Sim2DLfdEnv(vehicle_cfg=veh, train_cfg=trn, eval_mode=False, seed=0)
    check_env(env)
