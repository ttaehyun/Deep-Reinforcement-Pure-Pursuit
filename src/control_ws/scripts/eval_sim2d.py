#!/usr/bin/env python3
"""Evaluate and visually compare RL (.npz) vs Rule-Based Pure Pursuit side-by-side in 2D.

Examples:
    # Rule-based baseline only (1 lap)
    python src/control_ws/scripts/eval_sim2d.py --laps 1 --render

    # Side-by-side RL (.npz) vs Rule-Based comparison (1 lap, prints comparison table)
    python src/control_ws/scripts/eval_sim2d.py --policy models/drpp_v2_tqc_sim2d_tqc/best_policy.npz --laps 1 --render

    # Continuous driving until plot window is closed
    python src/control_ws/scripts/eval_sim2d.py --policy models/drpp_v2_tqc_sim2d_tqc/best_policy.npz --steps 0 --render
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import yaml

_PKG_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))

from drpp.envs.sim2d_env import Sim2DLfdEnv
from drpp.fast_policy import FastNumpyPolicy
from drpp.pure_pursuit import RuleBasedLfdPolicy


def _lfd_to_action_norm(
    lfd: float,
    local_path_length: float,
    lfd_min: float,
    lfd_max: float,
    ratio: float,
) -> float:
    eff_max = max(lfd_min + 1e-6, min(lfd_max, ratio * max(local_path_length, lfd_min)))
    norm = 2.0 * (lfd - lfd_min) / (eff_max - lfd_min) - 1.0
    return float(np.clip(norm, -1.0, 1.0))


def _summarize(
    ctes: List[float],
    steerings: List[float],
    lfds: List[float],
    speeds: List[float],
    comp_times_ms: List[float],
    progress_m: float,
    terminated: bool,
) -> Dict[str, Any]:
    abs_cte = np.abs(ctes) if ctes else np.array([0.0])
    return {
        "steps": len(ctes),
        "terminated_off_track": terminated,
        "progress_m": float(progress_m),
        "avg_speed_ms": float(np.mean(speeds)) if speeds else 0.0,
        "avg_cte_m": float(np.mean(abs_cte)),
        "max_cte_m": float(np.max(abs_cte)),
        "steering_std_rad": float(np.std(steerings)) if steerings else 0.0,
        "avg_lfd_m": float(np.mean(lfds)) if lfds else 0.0,
        "avg_policy_ms": float(np.mean(comp_times_ms)) if comp_times_ms else 0.0,
    }


def _print_single_summary(label: str, m: Dict[str, Any]) -> None:
    print("=" * 60)
    print(f" {label}")
    print("-" * 60)
    print(f"  Steps / Off-track : {m['steps']} / {m['terminated_off_track']}")
    print(f"  Progress          : {m['progress_m']:.1f} m")
    print(f"  Avg Speed         : {m['avg_speed_ms']:.2f} m/s")
    print(f"  Avg |CTE|         : {m['avg_cte_m']:.3f} m")
    print(f"  Max |CTE|         : {m['max_cte_m']:.3f} m")
    print(f"  Steering Std Dev  : {m['steering_std_rad']:.4f} rad")
    print(f"  Avg LFD           : {m['avg_lfd_m']:.2f} m")
    print(f"  Avg Policy Time   : {m['avg_policy_ms']:.4f} ms")
    print("=" * 60)


def _fmt_diff(rl_val: float, rule_val: float, lower_is_better: bool = True) -> str:
    if abs(rule_val) < 1e-9:
        return "   n/a"
    pct = (rl_val - rule_val) / abs(rule_val) * 100.0
    better = (pct < 0.0) if lower_is_better else (pct > 0.0)
    tag = "OK" if better else "  "
    return f"{pct:+6.1f}% {tag}"


def _print_comparison_table(rl_label: str, rl: Dict[str, Any], rule: Dict[str, Any]) -> None:
    print("\n" + "=" * 76)
    print(f" DRPP v2 Comparison: {rl_label}  vs  Rule-Based Pure Pursuit")
    print("-" * 76)
    print(f" {'Metric':<22} | {'Rule-Based':>13} | {'RL (.npz)':>13} | {'Diff (RL vs Rule)':>16}")
    print("-" * 76)
    print(
        f" {'Steps':<22} | {rule['steps']:>13d} | {rl['steps']:>13d} | {'':>16}"
    )
    print(
        f" {'Off-track':<22} | {str(rule['terminated_off_track']):>13} | {str(rl['terminated_off_track']):>13} | {'':>16}"
    )
    print(
        f" {'Progress [m]':<22} | {rule['progress_m']:>13.1f} | {rl['progress_m']:>13.1f} | "
        f"{_fmt_diff(rl['progress_m'], rule['progress_m'], lower_is_better=False):>16}"
    )
    print(
        f" {'Avg Speed [m/s]':<22} | {rule['avg_speed_ms']:>13.2f} | {rl['avg_speed_ms']:>13.2f} | "
        f"{_fmt_diff(rl['avg_speed_ms'], rule['avg_speed_ms'], lower_is_better=False):>16}"
    )
    print(
        f" {'Avg |CTE| [m]':<22} | {rule['avg_cte_m']:>13.3f} | {rl['avg_cte_m']:>13.3f} | "
        f"{_fmt_diff(rl['avg_cte_m'], rule['avg_cte_m'], lower_is_better=True):>16}"
    )
    print(
        f" {'Max |CTE| [m]':<22} | {rule['max_cte_m']:>13.3f} | {rl['max_cte_m']:>13.3f} | "
        f"{_fmt_diff(rl['max_cte_m'], rule['max_cte_m'], lower_is_better=True):>16}"
    )
    print(
        f" {'Steering Std [rad]':<22} | {rule['steering_std_rad']:>13.4f} | {rl['steering_std_rad']:>13.4f} | "
        f"{_fmt_diff(rl['steering_std_rad'], rule['steering_std_rad'], lower_is_better=True):>16}"
    )
    print(
        f" {'Avg LFD [m]':<22} | {rule['avg_lfd_m']:>13.2f} | {rl['avg_lfd_m']:>13.2f} | {'':>16}"
    )
    print(
        f" {'Avg Policy Time [ms]':<22} | {rule['avg_policy_ms']:>13.4f} | {rl['avg_policy_ms']:>13.4f} | {'':>16}"
    )
    print("=" * 76 + "\n", flush=True)


def run_comparison(
    rl_env: Optional[Sim2DLfdEnv],
    rule_env: Sim2DLfdEnv,
    rl_policy: Optional[FastNumpyPolicy],
    rule_policy: RuleBasedLfdPolicy,
    max_steps: int,
    target_laps: Optional[float],
    seed: int,
    render: bool = False,
    policy_name: str = "RL Policy",
    watch_policy_path: Optional[Path] = None,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
    # Remove training episode step cap during evaluation
    rule_env.max_episode_steps = 10**9
    rule_obs, rule_reset_info = rule_env.reset(seed=seed)
    track_length = float(rule_reset_info.get("track_length", 200.0))
    target_progress = (target_laps * track_length) if target_laps is not None else None

    rl_obs = None
    if rl_env is not None and rl_policy is not None:
        rl_env.max_episode_steps = 10**9
        rl_obs, _ = rl_env.reset(seed=seed)

    # Metrics storage
    rule_ctes: List[float] = []
    rule_steers: List[float] = []
    rule_lfds: List[float] = []
    rule_speeds: List[float] = []
    rule_times: List[float] = []
    rule_hist_xy: List[Tuple[float, float]] = []
    rule_term = False
    rule_prog = 0.0

    rl_ctes: List[float] = []
    rl_steers: List[float] = []
    rl_lfds: List[float] = []
    rl_speeds: List[float] = []
    rl_times: List[float] = []
    rl_hist_xy: List[Tuple[float, float]] = []
    rl_term = False
    rl_prog = 0.0

    fig = ax_map = ax_lfd = ax_cte = None
    plt = None
    if render:
        import matplotlib.pyplot as _plt

        plt = _plt
        plt.ion()
        fig = plt.figure(figsize=(14, 6.5))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1.0])
        ax_map = fig.add_subplot(gs[:, 0])
        ax_lfd = fig.add_subplot(gs[0, 1])
        ax_cte = fig.add_subplot(gs[1, 1])

    step = 0
    reload_count = 0
    last_mtime = watch_policy_path.stat().st_mtime if (watch_policy_path and watch_policy_path.exists()) else 0.0

    while True:
        if max_steps > 0 and step >= max_steps:
            break
        if render and plt is not None and fig is not None and not plt.fignum_exists(fig.number):
            break

        # Hot-reload updated `.npz` policy during `--watch` mode (0% training slowdown)
        if watch_policy_path is not None and step % 20 == 0 and watch_policy_path.exists():
            try:
                mtime = watch_policy_path.stat().st_mtime
                if mtime > last_mtime + 1e-3:
                    rl_policy = FastNumpyPolicy.load(watch_policy_path)
                    last_mtime = mtime
                    reload_count += 1
                    print(
                        f"[WATCH] Reloaded updated policy #{reload_count}: {watch_policy_path.name} (step {step})",
                        flush=True,
                    )
                    # Reset both cars on the track so the new policy starts cleanly
                    rule_obs, _ = rule_env.reset(seed=seed)
                    if rl_env is not None:
                        rl_obs, _ = rl_env.reset(seed=seed)
                    rule_term = rl_term = False
                    rule_hist_xy.clear()
                    rl_hist_xy.clear()
            except Exception:
                pass  # File may still be mid-write; retry next check

        # Synchronize dynamic lane-switch & obstacle-shortening events so comparison is 100% fair
        if rl_env is not None and not rl_term and not rule_term:
            rule_env.target_lane = rl_env.target_lane
            rule_env.shorten_timer = rl_env.shorten_timer
            rule_env.shorten_limit = rl_env.shorten_limit

        # 1. Step Rule-Based car
        if not rule_term:
            t0 = time.perf_counter()
            rule_lfd = rule_policy.predict_lfd(
                current_speed=float(rule_obs[0]),
                local_path_length=float(rule_obs[3]),
            )
            rule_act = np.array(
                [
                    _lfd_to_action_norm(
                        rule_lfd,
                        float(rule_obs[3]),
                        rule_env.lfd_min,
                        rule_env.lfd_max,
                        rule_env.path_length_ratio,
                    )
                ],
                dtype=np.float32,
            )
            rule_times.append((time.perf_counter() - t0) * 1000.0)
            rule_obs, _, rule_term, _, rule_info = rule_env.step(rule_act)
            rule_ctes.append(float(rule_info["cte"]))
            rule_steers.append(float(rule_info["steering"]))
            rule_lfds.append(float(rule_info["lfd"]))
            rule_speeds.append(float(rule_info["speed"]))
            rule_prog = float(rule_info["total_progress"])
            st_rule = rule_env.get_render_state()
            rule_hist_xy.append((st_rule["x"], st_rule["y"]))
        else:
            st_rule = rule_env.get_render_state()

        # 2. Step RL car (if provided)
        st_rl = None
        if rl_env is not None and rl_policy is not None and rl_obs is not None:
            if not rl_term:
                t0 = time.perf_counter()
                rl_act = rl_policy.predict_action(rl_obs)
                rl_times.append((time.perf_counter() - t0) * 1000.0)
                rl_obs, _, rl_term, _, rl_info = rl_env.step(rl_act)
                rl_ctes.append(float(rl_info["cte"]))
                rl_steers.append(float(rl_info["steering"]))
                rl_lfds.append(float(rl_info["lfd"]))
                rl_speeds.append(float(rl_info["speed"]))
                rl_prog = float(rl_info["total_progress"])
            st_rl = rl_env.get_render_state()
            if not rl_term:
                rl_hist_xy.append((st_rl["x"], st_rl["y"]))

        step += 1

        # Stop conditions
        lap_done = False
        if target_progress is not None:
            ref_prog = rl_prog if st_rl is not None else rule_prog
            if ref_prog >= target_progress:
                lap_done = True
        both_terminated = rule_term and (rl_term if st_rl is not None else True)

        if render and plt is not None and (step % 3 == 0 or lap_done or both_terminated):
            st_focus = st_rl if st_rl is not None else st_rule
            ax_map.clear()
            base_xy = st_focus["base_xy"]
            out_xy = st_focus["outside_xy"]
            c0 = "#1f77b4" if st_focus["target_lane"] == 0 else "#bbbbbb"
            c1 = "#1f77b4" if st_focus["target_lane"] == 1 else "#bbbbbb"
            ax_map.plot(base_xy[:, 0], base_xy[:, 1], "--", color=c0, lw=1.2, label="Inside Lane")
            ax_map.plot(out_xy[:, 0], out_xy[:, 1], "--", color=c1, lw=1.2, label="Outside Lane")

            # Rule-based trail & vehicle
            if len(rule_hist_xy) > 1:
                rx, ry = zip(*rule_hist_xy[-200:])
                ax_map.plot(rx, ry, ":", color="#9467bd", lw=1.8, alpha=0.85, label="Rule Trail")
            ax_map.scatter([st_rule["x"]], [st_rule["y"]], color="#9467bd", marker="s", s=55, zorder=5, label="Rule Car")
            ax_map.arrow(
                st_rule["x"],
                st_rule["y"],
                1.5 * math.cos(st_rule["yaw"]),
                1.5 * math.sin(st_rule["yaw"]),
                head_width=0.4,
                color="#9467bd",
                zorder=5,
            )

            # RL trail, local path, lookahead & vehicle
            if st_rl is not None:
                if len(rl_hist_xy) > 1:
                    hx, hy = zip(*rl_hist_xy[-200:])
                    ax_map.plot(hx, hy, "-", color="#2ca02c", lw=2.0, alpha=0.9, label="RL Trail")
                lp_xy = st_rl["local_path_world"]
                ax_map.plot(lp_xy[:, 0], lp_xy[:, 1], "-o", color="#ff7f0e", lw=2.2, ms=3, label="RL /local_path")
                lx, ly = st_rl["lookahead_world"]
                ax_map.scatter([lx], [ly], color="#d62728", s=60, zorder=6, label="RL Lookahead")
                ax_map.scatter([st_rl["x"]], [st_rl["y"]], color="#111111", s=70, zorder=7, label="RL Car")
                ax_map.arrow(
                    st_rl["x"],
                    st_rl["y"],
                    1.8 * math.cos(st_rl["yaw"]),
                    1.8 * math.sin(st_rl["yaw"]),
                    head_width=0.45,
                    color="#111111",
                    zorder=7,
                )
                laps_str = f"Lap {rl_prog / track_length:.2f}"
                watch_tag = f" [WATCH #{reload_count}]" if watch_policy_path is not None else ""
                track_label = st_rl.get("track_name", "")
                ax_map.set_title(
                    f"RL vs Rule-Based{watch_tag} | {track_label} | Step {step} ({laps_str})\n"
                    f"v={st_rl['v']:.1f} m/s | LFD: RL={st_rl['lfd']:.2f}m vs Rule={st_rule['lfd']:.2f}m"
                )
            else:
                lp_xy = st_rule["local_path_world"]
                ax_map.plot(lp_xy[:, 0], lp_xy[:, 1], "-o", color="#ff7f0e", lw=2.0, ms=3, label="/local_path")
                laps_str = f"Lap {rule_prog / track_length:.2f}"
                track_label = st_rule.get("track_name", "")
                ax_map.set_title(
                    f"Rule-Based PP | {track_label} | Step {step} ({laps_str}) | v={st_rule['v']:.1f} m/s | LFD={st_rule['lfd']:.2f}m"
                )

            ax_map.set_xlim(st_focus["x"] - 18.0, st_focus["x"] + 18.0)
            ax_map.set_ylim(st_focus["y"] - 18.0, st_focus["y"] + 18.0)
            ax_map.set_aspect("equal")
            ax_map.legend(loc="upper right", fontsize=8)
            ax_map.grid(True, alpha=0.3)

            # LFD & Speed comparison
            ax_lfd.clear()
            ax_lfd.plot(rule_lfds[-180:], "--", color="#9467bd", lw=1.6, label="Rule LFD [m]")
            if st_rl is not None:
                ax_lfd.plot(rl_lfds[-180:], "-", color="#ff7f0e", lw=2.0, label="RL LFD [m]")
                ax_lfd.plot(rl_speeds[-180:], "-", color="#1f77b4", alpha=0.5, label="Speed [m/s]")
            else:
                ax_lfd.plot(rule_speeds[-180:], "-", color="#1f77b4", alpha=0.6, label="Speed [m/s]")
            ax_lfd.set_title("LFD Comparison & Speed")
            ax_lfd.legend(loc="upper right", fontsize=8)
            ax_lfd.grid(True, alpha=0.3)

            # CTE comparison
            ax_cte.clear()
            ax_cte.plot(np.abs(rule_ctes[-180:]), "--", color="#9467bd", lw=1.6, label="Rule |CTE| [m]")
            if st_rl is not None:
                ax_cte.plot(np.abs(rl_ctes[-180:]), "-", color="#d62728", lw=2.0, label="RL |CTE| [m]")
            ax_cte.set_title("Cross Track Error |CTE| Comparison (Lower is Better)")
            ax_cte.legend(loc="upper right", fontsize=8)
            ax_cte.grid(True, alpha=0.3)

            plt.pause(0.001)

        if lap_done or both_terminated:
            if watch_policy_path is not None:
                # In watch mode, seamlessly reset and keep monitoring until window closed
                rule_obs, _ = rule_env.reset(seed=seed)
                if rl_env is not None:
                    rl_obs, _ = rl_env.reset(seed=seed)
                rule_term = rl_term = False
                rule_hist_xy.clear()
                rl_hist_xy.clear()
                continue
            break

    rule_metrics = _summarize(rule_ctes, rule_steers, rule_lfds, rule_speeds, rule_times, rule_prog, rule_term)
    rl_metrics = (
        _summarize(rl_ctes, rl_steers, rl_lfds, rl_speeds, rl_times, rl_prog, rl_term)
        if rl_policy is not None
        else None
    )

    # Print comparison table BEFORE blocking on plt.show() so user sees metrics immediately!
    if rl_metrics is not None:
        _print_comparison_table(policy_name, rl_metrics, rule_metrics)
    else:
        _print_single_summary("Rule-Based Pure Pursuit Baseline", rule_metrics)

    if render and plt is not None and fig is not None and plt.fignum_exists(fig.number):
        plt.ioff()
        plt.show()

    return rl_metrics, rule_metrics


def main() -> None:
    pkg_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Side-by-side 2D evaluation: RL (.npz) vs Rule-Based PP.")
    parser.add_argument("--policy", type=Path, default=None, help="Path to exported .npz policy")
    parser.add_argument("--track", type=str, default=str(pkg_root / "path" / "CompetitionTestMap2.txt"))
    parser.add_argument("--outside-track", type=str, default=None, help="Optional 2nd global lane file")
    parser.add_argument("--vehicle-config", type=Path, default=pkg_root / "config" / "vehicle.yaml")
    parser.add_argument("--train-config", type=Path, default=pkg_root / "config" / "train.yaml")
    parser.add_argument(
        "--steps",
        type=int,
        default=1200,
        help="Max steps to run (0 = run until --laps reached or plot window closed)",
    )
    parser.add_argument(
        "--laps",
        type=float,
        default=None,
        help="Stop after completing N laps (e.g., --laps 1 or --laps 2). Overrides --steps if --steps 0.",
    )
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--render", action="store_true", help="Show real-time side-by-side Matplotlib 2D viewer")
    parser.add_argument(
        "--watch",
        action="store_true",
        help="Auto-reload --policy .npz whenever training updates it (0% training slowdown)",
    )
    args = parser.parse_args()

    with open(args.vehicle_config, "r", encoding="utf-8") as f:
        vehicle_cfg = yaml.safe_load(f) or {}
    with open(args.train_config, "r", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f) or {}

    rule_cfg = vehicle_cfg.get("rule_based_lfd", {})
    lfd_cfg = vehicle_cfg.get("lfd", {})
    rule_policy = RuleBasedLfdPolicy(
        k_v=float(rule_cfg.get("k_v", 0.4)),
        b_v=float(rule_cfg.get("b_v", 1.0)),
        lfd_min=float(lfd_cfg.get("min", 1.0)),
        lfd_max=float(lfd_cfg.get("max", 5.0)),
        path_length_ratio=float(lfd_cfg.get("path_length_ratio", 0.98)),
    )

    rule_env = Sim2DLfdEnv(
        vehicle_cfg=vehicle_cfg,
        train_cfg=train_cfg,
        eval_mode=True,
        fixed_track_path=args.track,
        fixed_outside_track_path=args.outside_track,
        seed=args.seed,
    )

    rl_env = None
    rl_policy = None
    policy_name = "RL Policy"
    watch_path: Optional[Path] = args.policy if args.watch else None
    if args.policy is not None:
        if args.watch and not args.policy.exists():
            print(f"[WATCH] Waiting for policy file to appear: {args.policy} ...", flush=True)
            while not args.policy.exists():
                time.sleep(1.0)
        rl_policy = FastNumpyPolicy.load(args.policy)
        policy_name = args.policy.name
        rl_env = Sim2DLfdEnv(
            vehicle_cfg=vehicle_cfg,
            train_cfg=train_cfg,
            eval_mode=True,
            fixed_track_path=args.track,
            fixed_outside_track_path=args.outside_track,
            seed=args.seed,
        )

    if args.watch:
        max_steps = 0
    else:
        max_steps = 0 if (args.laps is not None and args.steps == 1200) else args.steps

    run_comparison(
        rl_env=rl_env,
        rule_env=rule_env,
        rl_policy=rl_policy,
        rule_policy=rule_policy,
        max_steps=max_steps,
        target_laps=args.laps,
        seed=args.seed,
        render=args.render,
        policy_name=policy_name,
        watch_policy_path=watch_path,
    )


if __name__ == "__main__":
    main()
