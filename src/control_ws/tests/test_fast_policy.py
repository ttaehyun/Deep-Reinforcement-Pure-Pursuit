"""Unit tests and latency benchmark for FastNumpyPolicy."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import numpy as np
import pytest

PKG_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PKG_ROOT / "src"))

from drpp.fast_policy import FastNumpyPolicy
from drpp.obs_builder import ObsBuilder, map_action_to_lfd


def _make_synthetic_npz(path: Path, obs_dim: int = 25, hidden: int = 64) -> dict:
    rng = np.random.default_rng(99)
    w0 = rng.normal(0.0, 0.2, size=(hidden, obs_dim)).astype(np.float32)
    b0 = rng.normal(0.0, 0.05, size=(hidden,)).astype(np.float32)
    w1 = rng.normal(0.0, 0.2, size=(hidden, hidden)).astype(np.float32)
    b1 = rng.normal(0.0, 0.05, size=(hidden,)).astype(np.float32)
    w2 = rng.normal(0.0, 0.2, size=(1, hidden)).astype(np.float32)
    b2 = rng.normal(0.0, 0.05, size=(1,)).astype(np.float32)

    obs_mean = rng.normal(0.0, 1.0, size=(obs_dim,)).astype(np.float32)
    obs_var = rng.uniform(0.5, 4.0, size=(obs_dim,)).astype(np.float32)

    np.savez(
        path,
        num_layers=np.array(3, dtype=np.int32),
        activations=np.array(["relu", "relu", "tanh"]),
        use_norm=np.array(True, dtype=np.bool_),
        obs_mean=obs_mean,
        obs_var=obs_var,
        clip_obs=np.array(10.0, dtype=np.float32),
        norm_eps=np.array(1e-8, dtype=np.float32),
        lfd_min=np.array(1.0, dtype=np.float32),
        lfd_max=np.array(5.0, dtype=np.float32),
        path_length_ratio=np.array(0.98, dtype=np.float32),
        max_rate=np.array(4.0, dtype=np.float32),
        W_0=w0,
        b_0=b0,
        W_1=w1,
        b_1=b1,
        W_2=w2,
        b_2=b2,
    )
    return {"W": [w0, w1, w2], "b": [b0, b1, b2], "mean": obs_mean, "var": obs_var}


def test_fast_policy_exact_math_and_safety_clamping(tmp_path: Path) -> None:
    npz_path = tmp_path / "policy.npz"
    ref = _make_synthetic_npz(npz_path, obs_dim=25, hidden=64)
    policy = FastNumpyPolicy.load(npz_path)

    obs = np.linspace(-1.0, 2.0, 25, dtype=np.float32)
    out = policy.predict_action(obs)

    # Independent reference forward pass
    x = np.clip((obs - ref["mean"]) / np.sqrt(ref["var"] + 1e-8), -10.0, 10.0)
    x = np.maximum(0.0, ref["W"][0] @ x + ref["b"][0])
    x = np.maximum(0.0, ref["W"][1] @ x + ref["b"][1])
    expected = np.tanh(ref["W"][2] @ x + ref["b"][2])

    assert np.allclose(out, expected, atol=1e-6)
    assert -1.0 <= float(out[0]) <= 1.0

    # Shortened local_path (3.5m) must clamp LFD <= 0.98 * 3.5 = 3.43m
    lfd_short = map_action_to_lfd(1.0, local_path_length=3.5, lfd_min=1.0, lfd_max=5.0, path_length_ratio=0.98)
    assert lfd_short == pytest.approx(3.43, abs=1e-5)

    # Rate limiter check: max_rate=4.0 m/s at dt=0.05s -> max delta = 0.20 m
    lfd_limited = map_action_to_lfd(
        1.0, local_path_length=10.0, lfd_min=1.0, lfd_max=5.0, prev_lfd=2.0, dt=0.05, max_rate=4.0
    )
    assert lfd_limited == pytest.approx(2.20, abs=1e-5)


def test_fast_policy_inference_latency_under_0_2ms(tmp_path: Path) -> None:
    npz_path = tmp_path / "bench_policy.npz"
    _make_synthetic_npz(npz_path, obs_dim=25, hidden=64)
    policy = FastNumpyPolicy.load(npz_path)

    builder = ObsBuilder(num_waypoints=10)
    wp = np.column_stack((np.linspace(0.8, 8.0, 10), np.linspace(0.0, 0.5, 10)))
    obs = builder.build(5.0, 6.0, 0.1, 8.0, 2.5, wp)

    # Warmup
    for _ in range(50):
        policy.predict_lfd(obs, local_path_length=8.0, prev_lfd=2.5, dt=0.05)

    iters = 1000
    t0 = time.perf_counter()
    for _ in range(iters):
        policy.predict_lfd(obs, local_path_length=8.0, prev_lfd=2.5, dt=0.05)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / iters

    assert avg_ms < 0.2, f"FastNumpyPolicy too slow: {avg_ms:.4f} ms"
