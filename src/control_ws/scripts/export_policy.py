#!/usr/bin/env python3
"""Export a trained SB3 model (.zip + VecNormalize .pkl) to a pure-NumPy `.npz` policy
and verify numerical equivalence against SB3's `model.predict(..., deterministic=True)`.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import yaml

_PKG_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))

from drpp.fast_policy import FastNumpyPolicy, export_sb3_to_npz


def _load_model(algo: str, model_path: Path):
    name = algo.lower()
    if name == "tqc":
        from sb3_contrib import TQC

        return TQC.load(str(model_path))
    if name == "crossq":
        from sb3_contrib import CrossQ

        return CrossQ.load(str(model_path))
    if name == "sac":
        from stable_baselines3 import SAC

        return SAC.load(str(model_path))
    if name == "td3":
        from stable_baselines3 import TD3

        return TD3.load(str(model_path))
    raise ValueError(f"Unsupported algo: {algo}")


def main() -> None:
    pkg_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Export SB3 actor + VecNormalize to .npz")
    parser.add_argument("--algo", choices=["tqc", "crossq", "sac", "td3"], default="tqc")
    parser.add_argument("--model", type=Path, required=True, help="Path to SB3 .zip model")
    parser.add_argument("--vecnorm", type=Path, default=None, help="Path to VecNormalize .pkl")
    parser.add_argument("--out", type=Path, required=True, help="Output .npz path")
    parser.add_argument(
        "--vehicle-config",
        type=Path,
        default=pkg_root / "config" / "vehicle.yaml",
    )
    args = parser.parse_args()

    with open(args.vehicle_config, "r", encoding="utf-8") as f:
        vehicle_cfg = yaml.safe_load(f) or {}
    lfd_cfg = vehicle_cfg.get("lfd", {})

    model = _load_model(args.algo, args.model)
    vec_norm = None
    if args.vecnorm is not None:
        import pickle

        with open(args.vecnorm, "rb") as f:
            vec_norm = pickle.load(f)

    out_path = export_sb3_to_npz(
        model,
        out_path=args.out,
        vec_normalize=vec_norm,
        lfd_min=float(lfd_cfg.get("min", 1.0)),
        lfd_max=float(lfd_cfg.get("max", 5.0)),
        path_length_ratio=float(lfd_cfg.get("path_length_ratio", 0.98)),
        max_rate=float(lfd_cfg.get("max_rate", 4.0)),
    )

    # Verify numerical equivalence & benchmark latency
    fast = FastNumpyPolicy.load(out_path)
    rng = np.random.default_rng(0)
    obs_batch = rng.normal(0.0, 2.0, size=(200, fast.obs_dim)).astype(np.float32)

    max_err = 0.0
    for obs in obs_batch:
        sb3_obs = vec_norm.normalize_obs(obs) if vec_norm is not None else obs
        sb3_act, _ = model.predict(sb3_obs, deterministic=True)
        np_act = fast.predict_action(obs)
        max_err = max(max_err, float(np.max(np.abs(sb3_act - np_act))))

    t0 = time.perf_counter()
    for obs in obs_batch:
        fast.predict_action(obs)
    avg_ms = (time.perf_counter() - t0) * 1000.0 / len(obs_batch)

    print(f"[EXPORT] Wrote: {out_path}")
    print(f"[VERIFY] Max abs diff vs SB3: {max_err:.3e} | Avg NumPy inference: {avg_ms:.4f} ms")
    if max_err > 1e-4:
        raise RuntimeError(f"Export verification failed: max_err={max_err}")


if __name__ == "__main__":
    main()
