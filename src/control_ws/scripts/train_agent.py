#!/usr/bin/env python3
"""Train DRPP v2 1D LFD policies in 2D parallel simulation or FSDS ROS.

Supports switching algorithms via YAML or `--algo`:
    tqc (default) | crossq | sac | td3

Example:
    python3 src/control_ws/scripts/train_agent.py --mode sim2d
    python3 src/control_ws/scripts/train_agent.py --mode sim2d --algo crossq --n-envs 8
    python3 src/control_ws/scripts/train_agent.py --mode fsds --resume models/drpp_v2_tqc/final_model
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np
import yaml

# Allow running directly without `catkin_make` install
_PKG_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))

from drpp.envs.sim2d_env import Sim2DLfdEnv
from drpp.fast_policy import export_sb3_to_npz


def _load_yaml(path: Path) -> Dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f) or {}


def _resolve_algo_class(algo_name: str) -> Any:
    name = algo_name.strip().lower()
    if name == "tqc":
        try:
            from sb3_contrib import TQC
        except ImportError as exc:
            raise ImportError(
                "TQC requires `sb3-contrib`. Install it with: pip install sb3-contrib"
            ) from exc
        return TQC
    if name == "crossq":
        try:
            from sb3_contrib import CrossQ
        except ImportError as exc:
            raise ImportError(
                "CrossQ requires `sb3-contrib>=2.4.0`. Install it with: pip install -U sb3-contrib"
            ) from exc
        return CrossQ
    if name == "sac":
        from stable_baselines3 import SAC

        return SAC
    if name == "td3":
        from stable_baselines3 import TD3

        return TD3
    raise ValueError(f"Unsupported algorithm '{algo_name}'. Choose from: tqc, crossq, sac, td3.")


def _make_sim2d_env(
    vehicle_cfg: Dict[str, Any],
    train_cfg: Dict[str, Any],
    rank: int,
    seed: int,
    eval_mode: bool = False,
) -> Callable[[], Any]:
    from stable_baselines3.common.monitor import Monitor

    def _init() -> Any:
        env = Sim2DLfdEnv(
            vehicle_cfg=vehicle_cfg,
            train_cfg=train_cfg,
            eval_mode=eval_mode,
            seed=seed + rank,
        )
        return Monitor(env)

    return _init


def _make_fsds_env(
    vehicle_cfg: Dict[str, Any],
    train_cfg: Dict[str, Any],
    eval_mode: bool = False,
) -> Callable[[], Any]:
    from stable_baselines3.common.monitor import Monitor
    from drpp.envs.fsds_env import FsdsLfdEnv

    def _init() -> Any:
        env = FsdsLfdEnv(vehicle_cfg=vehicle_cfg, train_cfg=train_cfg, eval_mode=eval_mode)
        return Monitor(env)

    return _init


def _make_carla_env(
    vehicle_cfg: Dict[str, Any],
    train_cfg: Dict[str, Any],
    track_path: Optional[str],
    blueprint: str,
    host: str,
    port: int,
    no_render: bool,
    seed: int,
    eval_mode: bool = False,
) -> Callable[[], Any]:
    from stable_baselines3.common.monitor import Monitor
    from drpp.envs.carla_env import CarlaLfdEnv

    def _init() -> Any:
        env = CarlaLfdEnv(
            vehicle_cfg=vehicle_cfg,
            train_cfg=train_cfg,
            track_path=track_path,
            blueprint=blueprint,
            host=host,
            port=port,
            no_render=no_render,
            eval_mode=eval_mode,
            seed=seed,
        )
        return Monitor(env)

    return _init


def _build_callbacks(
    train_cfg: Dict[str, Any],
    vehicle_cfg: Dict[str, Any],
    save_dir: Path,
    eval_env: Optional[Any],
    n_envs: int,
    mode: str,
    use_wandb: bool,
    render_train: bool = False,
    render_every: int = 4,
) -> Tuple[Any, Optional[Any]]:
    from stable_baselines3.common.callbacks import (
        BaseCallback,
        CallbackList,
        CheckpointCallback,
        EvalCallback,
    )

    cb_cfg = train_cfg.get("callbacks", {})
    callbacks = []

    if mode == "fsds":
        import rospy

        class RosShutdownCallback(BaseCallback):
            def _on_step(self) -> bool:
                if rospy.is_shutdown():
                    rospy.logwarn("ROS shutdown received. Stopping training cleanly...")
                    return False
                return True

        callbacks.append(RosShutdownCallback())

    ckpt_freq = max(1, int(cb_cfg.get("checkpoint_freq", 50000)) // max(1, n_envs))
    callbacks.append(
        CheckpointCallback(
            save_freq=ckpt_freq,
            save_path=str(save_dir / "checkpoints"),
            name_prefix="drpp",
            save_replay_buffer=bool(cb_cfg.get("save_replay_buffer", True)),
            save_vecnormalize=True,
        )
    )

    if eval_env is not None:
        lfd_cfg = vehicle_cfg.get("lfd", {})

        class SaveBestVecNormAndNpzCallback(BaseCallback):
            def _on_step(self) -> bool:
                vec_env = self.model.get_vec_normalize_env()
                if vec_env is not None:
                    vec_env.save(str(save_dir / "best_vecnormalize.pkl"))
                export_sb3_to_npz(
                    self.model,
                    out_path=save_dir / "best_policy.npz",
                    vec_normalize=vec_env,
                    lfd_min=float(lfd_cfg.get("min", 1.0)),
                    lfd_max=float(lfd_cfg.get("max", 5.0)),
                    path_length_ratio=float(lfd_cfg.get("path_length_ratio", 0.98)),
                    max_rate=float(lfd_cfg.get("max_rate", 4.0)),
                )
                return True

        eval_freq = max(1, int(cb_cfg.get("eval_freq", 10000)) // max(1, n_envs))
        callbacks.append(
            EvalCallback(
                eval_env,
                best_model_save_path=str(save_dir),
                log_path=str(save_dir / "eval_logs"),
                eval_freq=eval_freq,
                n_eval_episodes=int(cb_cfg.get("n_eval_episodes", 5)),
                deterministic=True,
                callback_on_new_best=SaveBestVecNormAndNpzCallback(),
            )
        )

    if render_train and mode == "sim2d":
        import math
        import matplotlib.pyplot as plt

        class LiveTrainRenderCallback(BaseCallback):
            """Real-time Matplotlib 2D viewer for single-env training exploration."""

            def __init__(self, every: int = 4):
                super().__init__()
                self.every = max(1, int(every))
                self.ep_count = 0
                self.ep_rew = 0.0
                self.last_track = ""
                self.hist_xy: list = []
                self.lfds: list = []
                self.speeds: list = []
                self.ctes: list = []
                plt.ion()
                self.fig = plt.figure(figsize=(13, 6))
                gs = self.fig.add_gridspec(2, 2, width_ratios=[1.6, 1.0])
                self.ax_map = self.fig.add_subplot(gs[:, 0])
                self.ax_lfd = self.fig.add_subplot(gs[0, 1])
                self.ax_cte = self.fig.add_subplot(gs[1, 1])

            def _get_sim_env(self) -> Any:
                env0 = self.training_env.envs[0]
                return env0.unwrapped if hasattr(env0, "unwrapped") else env0

            def _on_step(self) -> bool:
                if not plt.fignum_exists(self.fig.number):
                    print("[DRPP] Live render window closed. Stopping training cleanly...")
                    return False

                sim_env = self._get_sim_env()
                st = sim_env.get_render_state()
                track_name = st.get("track_name", "Unknown")

                rewards = self.locals.get("rewards")
                dones = self.locals.get("dones")
                if rewards is not None:
                    self.ep_rew += float(rewards[0])

                if track_name != self.last_track:
                    self.last_track = track_name
                    self.ep_count += 1
                    print(f"[TRAIN] Ep {self.ep_count} (step {self.num_timesteps}) | Track: {track_name}")

                self.hist_xy.append((st["x"], st["y"]))
                self.lfds.append(st["lfd"])
                self.speeds.append(st["v"])
                self.ctes.append(st["cte"])

                if self.n_calls % self.every == 0:
                    ax_m = self.ax_map
                    ax_m.clear()
                    b_xy, o_xy = st["base_xy"], st["outside_xy"]
                    c0 = "#1f77b4" if st["target_lane"] == 0 else "#bbbbbb"
                    c1 = "#1f77b4" if st["target_lane"] == 1 else "#bbbbbb"
                    ax_m.plot(b_xy[:, 0], b_xy[:, 1], "--", color=c0, lw=1.2, label="Inside")
                    ax_m.plot(o_xy[:, 0], o_xy[:, 1], "--", color=c1, lw=1.2, label="Outside")
                    if len(self.hist_xy) > 1:
                        hx, hy = zip(*self.hist_xy[-150:])
                        ax_m.plot(hx, hy, "-", color="#2ca02c", lw=1.8, alpha=0.85, label="Driven")
                    lp_xy = st["local_path_world"]
                    ax_m.plot(lp_xy[:, 0], lp_xy[:, 1], "-o", color="#ff7f0e", lw=2.0, ms=3, label="/local_path")
                    lx, ly = st["lookahead_world"]
                    ax_m.scatter([lx], [ly], color="#d62728", s=55, zorder=6, label="Lookahead")
                    ax_m.scatter([st["x"]], [st["y"]], color="#111111", s=65, zorder=7, label="Car")
                    ax_m.arrow(
                        st["x"], st["y"],
                        1.6 * math.cos(st["yaw"]), 1.6 * math.sin(st["yaw"]),
                        head_width=0.4, color="#111111", zorder=7,
                    )
                    ax_m.set_xlim(st["x"] - 18.0, st["x"] + 18.0)
                    ax_m.set_ylim(st["y"] - 18.0, st["y"] + 18.0)
                    ax_m.set_aspect("equal")
                    ax_m.set_title(
                        f"LIVE TRAIN | Step {self.num_timesteps} | Ep {self.ep_count} (Rew={self.ep_rew:.1f})\n"
                        f"Track: {track_name} | v={st['v']:.1f}/{st['target_v']:.1f} m/s | LFD={st['lfd']:.2f} m"
                    )
                    ax_m.legend(loc="upper right", fontsize=8)
                    ax_m.grid(True, alpha=0.3)

                    self.ax_lfd.clear()
                    self.ax_lfd.plot(self.lfds[-150:], color="#ff7f0e", label="LFD [m]")
                    self.ax_lfd.plot(self.speeds[-150:], color="#1f77b4", alpha=0.7, label="Speed [m/s]")
                    self.ax_lfd.set_title("LFD & Speed")
                    self.ax_lfd.legend(loc="upper right", fontsize=8)
                    self.ax_lfd.grid(True, alpha=0.3)

                    self.ax_cte.clear()
                    self.ax_cte.plot(self.ctes[-150:], color="#d62728", label="CTE [m]")
                    self.ax_cte.axhline(0.0, color="#666666", lw=0.8)
                    self.ax_cte.set_title("Cross Track Error")
                    self.ax_cte.legend(loc="upper right", fontsize=8)
                    self.ax_cte.grid(True, alpha=0.3)
                    plt.pause(0.001)

                if dones is not None and bool(dones[0]):
                    self.ep_rew = 0.0
                    self.hist_xy.clear()
                    self.last_track = ""
                return True

        callbacks.append(LiveTrainRenderCallback(every=render_every))

    wandb_run = None
    if use_wandb:
        import wandb
        from wandb.integration.sb3 import WandbCallback

        exp_cfg = train_cfg.get("experiment", {})
        wandb_run = wandb.init(
            project=exp_cfg.get("wandb_project", "DRPP_v2"),
            name=exp_cfg.get("name", "drpp_v2"),
            config={"train": train_cfg, "vehicle": vehicle_cfg, "mode": mode},
            sync_tensorboard=True,
        )
        callbacks.append(WandbCallback(verbose=1))

    return CallbackList(callbacks), wandb_run


def parse_args() -> argparse.Namespace:
    pkg_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Train DRPP v2 1D LFD agent.")
    parser.add_argument("--mode", choices=["sim2d", "fsds", "carla"], default="sim2d")
    parser.add_argument(
        "--vehicle-config",
        type=Path,
        default=pkg_root / "config" / "vehicle.yaml",
    )
    parser.add_argument(
        "--train-config",
        type=Path,
        default=pkg_root / "config" / "train.yaml",
    )
    parser.add_argument("--algo", type=str, default=None, help="Override algorithm (tqc|crossq|sac|td3)")
    parser.add_argument("--device", type=str, default=None, help="Override device (auto|cuda|cpu)")
    parser.add_argument("--timesteps", type=int, default=None, help="Override total_timesteps")
    parser.add_argument("--n-envs", type=int, default=None, help="Override parallel env count for sim2d")
    parser.add_argument("--track", type=str, default=None, help="Track .txt path (used in --mode carla)")
    parser.add_argument("--blueprint", type=str, default="vehicle.erp42.erp42", help="CARLA vehicle blueprint ID")
    parser.add_argument("--host", type=str, default="localhost", help="CARLA host")
    parser.add_argument("--port", type=int, default=2000, help="CARLA port")
    parser.add_argument("--no-render", action="store_true", help="Enable CARLA no_rendering_mode for fast fine-tuning")
    parser.add_argument(
        "--resume",
        type=Path,
        default=None,
        help="Path prefix or .zip model to resume/fine-tune (loads matching .pkl and replay buffer if present)",
    )
    parser.add_argument(
        "--fresh-buffer",
        action="store_true",
        help="Skip loading previous replay buffer on --resume (recommended when fine-tuning sim2d -> carla)",
    )
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--wandb", action="store_true", help="Enable Weights & Biases logging")
    parser.add_argument(
        "--render-train",
        action="store_true",
        help="Show live 2D training visualization (forces n_envs=1; useful for inspecting tracks & exploration)",
    )
    parser.add_argument("--render-every", type=int, default=4, help="Redraw interval in steps for --render-train")
    return parser.parse_args()


def main() -> None:
    from stable_baselines3.common.noise import NormalActionNoise
    from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv, VecNormalize

    args = parse_args()
    vehicle_cfg = _load_yaml(args.vehicle_config)
    train_cfg = _load_yaml(args.train_config)

    exp_cfg = train_cfg.get("experiment", {})
    algo_cfg = train_cfg.get("algorithm", {})
    lfd_cfg = vehicle_cfg.get("lfd", {})

    algo_name = (args.algo or algo_cfg.get("name", "tqc")).lower()
    device = str(args.device or algo_cfg.get("device", "auto"))
    total_timesteps = int(args.timesteps or algo_cfg.get("total_timesteps", 400000))
    seed = int(exp_cfg.get("seed", 42))
    n_envs = 1 if (args.mode in ("fsds", "carla") or args.render_train) else int(args.n_envs or algo_cfg.get("n_envs", 8))

    out_root = args.output_dir or Path(exp_cfg.get("output_dir", "models"))
    run_name = f"{exp_cfg.get('name', 'drpp_v2')}_{args.mode}_{algo_name}"
    save_dir = out_root / run_name
    save_dir.mkdir(parents=True, exist_ok=True)
    tb_dir = save_dir / "tb_logs"

    # Build vectorized training environment
    if args.mode == "sim2d":
        env_fns = [_make_sim2d_env(vehicle_cfg, train_cfg, i, seed, eval_mode=False) for i in range(n_envs)]
        vec_env: Any = SubprocVecEnv(env_fns) if n_envs > 1 else DummyVecEnv(env_fns)
        eval_raw = DummyVecEnv([_make_sim2d_env(vehicle_cfg, train_cfg, 1000, seed, eval_mode=True)])
    elif args.mode == "carla":
        vec_env = DummyVecEnv(
            [
                _make_carla_env(
                    vehicle_cfg=vehicle_cfg,
                    train_cfg=train_cfg,
                    track_path=args.track,
                    blueprint=args.blueprint,
                    host=args.host,
                    port=args.port,
                    no_render=bool(args.no_render),
                    seed=seed,
                    eval_mode=False,
                )
            ]
        )
        eval_raw = None
    else:
        vec_env = DummyVecEnv([_make_fsds_env(vehicle_cfg, train_cfg, eval_mode=False)])
        eval_raw = None

    # Resolve optional resume paths
    resume_zip: Optional[Path] = None
    resume_pkl: Optional[Path] = None
    resume_rb: Optional[Path] = None
    if args.resume is not None:
        base = args.resume
        resume_zip = base if base.suffix == ".zip" else base.with_suffix(".zip")
        if not resume_zip.exists():
            raise FileNotFoundError(f"Resume model not found: {resume_zip}")
        for cand in [
            resume_zip.with_suffix(".pkl"),
            resume_zip.parent / "vecnormalize.pkl",
            resume_zip.parent / "best_vecnormalize.pkl",
        ]:
            if cand.exists():
                resume_pkl = cand
                break
        for cand in [
            resume_zip.parent / f"{resume_zip.stem}_replay_buffer.pkl",
            resume_zip.parent / "replay_buffer.pkl",
        ]:
            if cand.exists():
                resume_rb = cand
                break

    if resume_pkl is not None:
        print(f"[DRPP] Loading VecNormalize stats from {resume_pkl}")
        vec_env = VecNormalize.load(str(resume_pkl), vec_env)
        vec_env.training = True
        vec_env.norm_reward = True
    else:
        vec_env = VecNormalize(vec_env, norm_obs=True, norm_reward=True, clip_obs=10.0)

    eval_env = None
    if eval_raw is not None:
        eval_env = VecNormalize(eval_raw, norm_obs=True, norm_reward=False, training=False, clip_obs=10.0)
        eval_env.obs_rms = vec_env.obs_rms

    algo_cls = _resolve_algo_class(algo_name)
    net_arch = list(algo_cfg.get("net_arch", [64, 64]))

    if resume_zip is not None:
        print(f"[DRPP] Resuming {algo_name.upper()} from {resume_zip}")
        model = algo_cls.load(str(resume_zip), env=vec_env, device=device, tensorboard_log=str(tb_dir))
        skip_rb = bool(args.fresh_buffer or args.mode == "carla")
        if resume_rb is not None and not skip_rb:
            print(f"[DRPP] Loading replay buffer from {resume_rb}")
            model.load_replay_buffer(str(resume_rb))
        elif skip_rb:
            print("[DRPP] Starting with a fresh replay buffer for CARLA fine-tuning.")
            # Collect a small warmup of real CARLA transitions before gradient updates
            model.learning_starts = int(model.num_timesteps) + 500
    else:
        policy_kwargs: Dict[str, Any] = {"net_arch": net_arch}
        kwargs: Dict[str, Any] = dict(
            policy="MlpPolicy",
            env=vec_env,
            learning_rate=float(algo_cfg.get("learning_rate", 3e-4)),
            buffer_size=int(algo_cfg.get("buffer_size", 300000)),
            learning_starts=int(algo_cfg.get("learning_starts", 5000)),
            batch_size=int(algo_cfg.get("batch_size", 256)),
            gamma=float(algo_cfg.get("gamma", 0.99)),
            train_freq=int(algo_cfg.get("train_freq", 1)),
            gradient_steps=int(algo_cfg.get("gradient_steps", 1)),
            device=device,
            seed=seed,
            verbose=1,
            tensorboard_log=str(tb_dir),
        )
        if algo_name != "crossq":
            kwargs["tau"] = float(algo_cfg.get("tau", 0.005))
        if algo_name == "tqc":
            policy_kwargs["n_quantiles"] = int(algo_cfg.get("tqc_n_quantiles", 25))
            policy_kwargs["n_critics"] = int(algo_cfg.get("tqc_n_critics", 2))
            kwargs["top_quantiles_to_drop_per_net"] = int(
                algo_cfg.get("tqc_top_quantiles_to_drop_per_net", 2)
            )
        elif algo_name == "td3":
            sigma = float(algo_cfg.get("td3_action_noise_sigma", 0.15))
            n_actions = vec_env.action_space.shape[-1]
            kwargs["action_noise"] = NormalActionNoise(
                mean=np.zeros(n_actions), sigma=sigma * np.ones(n_actions)
            )

        kwargs["policy_kwargs"] = policy_kwargs
        model = algo_cls(**kwargs)

    use_wandb = bool(args.wandb or exp_cfg.get("use_wandb", False))
    callbacks, wandb_run = _build_callbacks(
        train_cfg=train_cfg,
        vehicle_cfg=vehicle_cfg,
        save_dir=save_dir,
        eval_env=eval_env,
        n_envs=n_envs,
        mode=args.mode,
        use_wandb=use_wandb,
        render_train=bool(args.render_train),
        render_every=int(args.render_every),
    )

    print(
        f"[DRPP] Starting {algo_name.upper()} training | mode={args.mode} | "
        f"n_envs={n_envs} | steps={total_timesteps} | save_dir={save_dir}"
    )
    try:
        model.learn(
            total_timesteps=total_timesteps,
            reset_num_timesteps=(resume_zip is None),
            callback=callbacks,
            progress_bar=False,
        )
    except KeyboardInterrupt:
        print("\n[DRPP] Training interrupted by user. Saving current checkpoint...")
    finally:
        final_zip = save_dir / "final_model.zip"
        final_pkl = save_dir / "vecnormalize.pkl"
        final_npz = save_dir / "final_policy.npz"
        model.save(str(final_zip))
        vec_env.save(str(final_pkl))
        if bool(train_cfg.get("callbacks", {}).get("save_replay_buffer", True)):
            try:
                model.save_replay_buffer(str(save_dir / "replay_buffer.pkl"))
            except Exception as exc:
                print(f"[DRPP] Skipped replay buffer save: {exc}")

        export_sb3_to_npz(
            model,
            out_path=final_npz,
            vec_normalize=vec_env,
            lfd_min=float(lfd_cfg.get("min", 1.0)),
            lfd_max=float(lfd_cfg.get("max", 5.0)),
            path_length_ratio=float(lfd_cfg.get("path_length_ratio", 0.98)),
            max_rate=float(lfd_cfg.get("max_rate", 4.0)),
        )
        print(f"[DRPP] Saved SB3 model:  {final_zip}")
        print(f"[DRPP] Saved VecNorm:    {final_pkl}")
        print(f"[DRPP] Exported NumPy:   {final_npz}")
        vec_env.close()
        if eval_env is not None:
            eval_env.close()
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
