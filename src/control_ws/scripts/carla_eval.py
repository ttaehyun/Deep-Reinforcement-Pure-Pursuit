#!/usr/bin/env python3
"""CARLA 1.0 (UE5) evaluation & comparison script for DRPP v2 (ERP42 + RoadRunner).

Connects directly to CARLA Python API in Synchronous Mode (20Hz) without needing
a ROS bridge, sharing the exact `drpp` core (`FastNumpyPolicy`, `PurePursuitController`,
`FrenetLocalPathGenerator`, `ObsBuilder`, `SpeedPIDController`, `RuleBasedLfdPolicy`).

Examples:
    # 1. Quick spawn + steering direction check on ERP42
    python src/control_ws/scripts/carla_eval.py --smoke-test

    # 2. Extract RoadRunner track centerline to a .txt file
    python src/control_ws/scripts/carla_eval.py --extract-map src/control_ws/path/roadrunner_track.txt

    # 3. Compare Rule-Based vs DRPP v2 (`best_policy.npz`) for 1 lap in CARLA
    python src/control_ws/scripts/carla_eval.py \
      --policy models/drpp_v2_real_car_sim2d_tqc/best_policy.npz \
      --laps 1 --mode both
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

from drpp.fast_policy import FastNumpyPolicy
from drpp.obs_builder import ObsBuilder
from drpp.path_utils import (
    FrenetLocalPathGenerator,
    GlobalPath,
    load_waypoints_file,
    normalize_angle,
    resample_local_path,
)
from drpp.pure_pursuit import (
    PurePursuitController,
    RuleBasedLfdPolicy,
    SpeedPIDController,
    compute_curvature_velocity_profile,
)


def _import_carla():
    try:
        import carla  # type: ignore

        return carla
    except ImportError as exc:
        raise ImportError(
            "CARLA Python API not found in this environment.\n"
            "Install it into .venv with:\n"
            "  uv pip install --python .venv/bin/python /home/th/CarlaUE5/Build/PythonAPI/dist/carla-*.whl"
        ) from exc


def extract_closed_lane_waypoints(
    carla_map: Any,
    start_transform: Any,
    step_m: float = 0.5,
    max_points: int = 4000,
) -> np.ndarray:
    """Walk OpenDRIVE lane waypoints from `start_transform` to form an ordered loop (N, 2) in CARLA coords."""
    wp = carla_map.get_waypoint(start_transform.location, project_to_road=True)
    if wp is None:
        raise RuntimeError("Could not project start location onto CARLA OpenDRIVE road.")

    pts: List[Tuple[float, float]] = [(wp.transform.location.x, wp.transform.location.y)]
    start_x, start_y = pts[0]
    curr = wp

    for i in range(max_points):
        nxt_list = curr.next(step_m)
        if not nxt_list:
            break
        # Pick waypoint most aligned with current heading
        if len(nxt_list) == 1:
            curr = nxt_list[0]
        else:
            cur_yaw = math.radians(curr.transform.rotation.yaw)
            curr = min(
                nxt_list,
                key=lambda w: abs(normalize_angle(math.radians(w.transform.rotation.yaw) - cur_yaw)),
            )

        x, y = curr.transform.location.x, curr.transform.location.y
        pts.append((x, y))

        # Close loop once we have traveled > 30m and returned near start
        if i > int(30.0 / step_m) and math.hypot(x - start_x, y - start_y) < max(2.0, step_m * 3.0):
            break

    if len(pts) < 10:
        raise RuntimeError(f"Extracted too few waypoints ({len(pts)}). Check OpenDRIVE map.")
    return np.asarray(pts, dtype=np.float64)


def _carla_xy_to_rh(xy_carla: np.ndarray) -> np.ndarray:
    """Convert CARLA left-handed (x, y) to DRPP right-handed (x, -y)."""
    out = np.asarray(xy_carla, dtype=np.float64).copy()
    out[:, 1] = -out[:, 1]
    return out


def _follow_spectator(carla: Any, world: Any, vehicle: Any) -> None:
    tf = vehicle.get_transform()
    yaw_rad = math.radians(tf.rotation.yaw)
    cam_loc = carla.Location(
        x=tf.location.x - 6.0 * math.cos(yaw_rad),
        y=tf.location.y - 6.0 * math.sin(yaw_rad),
        z=tf.location.z + 3.2,
    )
    cam_rot = carla.Rotation(pitch=-20.0, yaw=tf.rotation.yaw, roll=0.0)
    world.get_spectator().set_transform(carla.Transform(cam_loc, cam_rot))


def _draw_debug_path(
    carla: Any,
    world: Any,
    local_world_rh: np.ndarray,
    lookahead_rh: Tuple[float, float],
    vehicle_loc: Any,
    life_time: float = 0.08,
) -> None:
    dbg = world.debug
    orange = carla.Color(r=255, g=140, b=0)
    red = carla.Color(r=255, g=20, b=20)
    z = vehicle_loc.z + 0.35

    for i in range(len(local_world_rh) - 1):
        p0 = carla.Location(x=float(local_world_rh[i, 0]), y=float(-local_world_rh[i, 1]), z=z)
        p1 = carla.Location(x=float(local_world_rh[i + 1, 0]), y=float(-local_world_rh[i + 1, 1]), z=z)
        dbg.draw_line(p0, p1, thickness=0.08, color=orange, life_time=life_time)

    lx, ly = lookahead_rh
    dbg.draw_point(carla.Location(x=float(lx), y=float(-ly), z=z + 0.1), size=0.18, color=red, life_time=life_time)


def run_smoke_test(carla: Any, world: Any, bp_id: str, spawn_idx: int) -> None:
    bp_lib = world.get_blueprint_library()
    bp = bp_lib.find(bp_id)
    spawn_points = world.get_map().get_spawn_points()
    if not spawn_points:
        raise RuntimeError("No spawn points found in CARLA map.")
    sp = spawn_points[spawn_idx % len(spawn_points)]

    vehicle = world.spawn_actor(bp, sp)
    print(f"[SMOKE] Spawned '{bp_id}' at ({sp.location.x:.2f}, {sp.location.y:.2f}, {sp.location.z:.2f})")
    try:
        for label, throttle, steer, steps in [
            ("Forward", 0.35, 0.0, 30),
            ("Steer RIGHT (+0.5)", 0.30, 0.5, 25),
            ("Steer LEFT  (-0.5)", 0.30, -0.5, 25),
            ("Brake", 0.0, 0.0, 15),
        ]:
            print(f"[SMOKE] {label} ...")
            for _ in range(steps):
                ctrl = carla.VehicleControl(
                    throttle=throttle,
                    steer=steer,
                    brake=(1.0 if label == "Brake" else 0.0),
                )
                vehicle.apply_control(ctrl)
                world.tick()
                _follow_spectator(carla, world, vehicle)
        v = vehicle.get_velocity()
        print(f"[SMOKE] Done! Final speed = {math.hypot(v.x, v.y):.2f} m/s")
    finally:
        vehicle.destroy()


def run_single_eval(
    carla: Any,
    world: Any,
    bp_id: str,
    gp_rh: GlobalPath,
    speed_profile: np.ndarray,
    cfg: Dict[str, Any],
    policy: Optional[FastNumpyPolicy],
    rule_policy: RuleBasedLfdPolicy,
    target_laps: float,
    max_steps: int,
    dt: float,
    follow_cam: bool,
    draw_debug: bool,
    v_max_override: Optional[float] = None,
    kp_accel: float = 0.85,
    ki_accel: float = 0.25,
    kp_brake: float = 0.60,
    z_spawn_offset: float = 0.35,
) -> Dict[str, Any]:
    veh_cfg = cfg.get("vehicle", {})
    lp_cfg = cfg.get("local_path", {})
    sp_cfg = cfg.get("speed_profile", {})

    wheel_base = float(veh_cfg.get("wheel_base", 1.212))
    max_steer = float(veh_cfg.get("max_steering_angle", 0.3491))
    v_max = float(v_max_override) if v_max_override is not None else float(sp_cfg.get("v_max", 5.56))
    num_wp = int(lp_cfg.get("num_obs_waypoints", 10))
    run_tag = "RL" if policy is not None else "RULE"

    local_gen = FrenetLocalPathGenerator(
        s_min=float(lp_cfg.get("s_min", 4.0)),
        s_max=float(lp_cfg.get("s_max", 10.0)),
        num_samples=num_wp,
        dtheta_clamp_deg=float(lp_cfg.get("dtheta_clamp_deg", 60.0)),
    )
    obs_builder = ObsBuilder(num_waypoints=num_wp)
    pp = PurePursuitController(wheel_base=wheel_base, max_steering_angle=max_steer)
    pid = SpeedPIDController(
        kp_accel=kp_accel,
        ki_accel=ki_accel,
        kd_accel=0.0,
        kp_brake=kp_brake,
        ki_brake=0.08,
        kd_brake=0.0,
        integral_limit=4.0,
    )

    # Spawn vehicle cleanly on the first waypoint of the track
    start_x_c = float(gp_rh.xy[0, 0])
    start_y_c = float(-gp_rh.xy[0, 1])
    start_yaw_deg = float(-math.degrees(gp_rh.yaws[0]))
    wp0 = world.get_map().get_waypoint(carla.Location(x=start_x_c, y=start_y_c, z=0.0), project_to_road=True)
    start_z = (wp0.transform.location.z if wp0 is not None else 0.0) + z_spawn_offset
    spawn_tf = carla.Transform(
        carla.Location(x=start_x_c, y=start_y_c, z=start_z),
        carla.Rotation(pitch=0.0, yaw=start_yaw_deg, roll=0.0),
    )

    bp = world.get_blueprint_library().find(bp_id)
    vehicle = world.spawn_actor(bp, spawn_tf)

    ctes: List[float] = []
    steerings: List[float] = []
    lfds: List[float] = []
    speeds: List[float] = []
    comp_times_ms: List[float] = []
    off_track = False
    total_progress = 0.0

    try:
        # Let suspension settle for 10 ticks
        for _ in range(10):
            vehicle.apply_control(carla.VehicleControl(throttle=0.0, brake=1.0, steer=0.0))
            world.tick()

        prev_lfd = max(float(cfg.get("lfd", {}).get("min", 2.0)), 2.5)
        hint_idx: Optional[int] = 0
        prev_s = 0.0
        target_progress = target_laps * gp_rh.total_length

        for step in range(max_steps):
            tf = vehicle.get_transform()
            vel = vehicle.get_velocity()
            ang = vehicle.get_angular_velocity()

            # Convert CARLA left-handed state -> DRPP right-handed state
            cx_rh = float(tf.location.x)
            cy_rh = float(-tf.location.y)
            yaw_rh = normalize_angle(-math.radians(tf.rotation.yaw))
            speed = math.hypot(vel.x, vel.y)
            yaw_rate_rh = -math.radians(ang.z)

            idx, s_now, cte, _ = gp_rh.project_frenet(cx_rh, cy_rh, yaw_rh, hint_idx=hint_idx)
            hint_idx = idx
            target_v = float(speed_profile[idx])

            ds = s_now - prev_s
            if ds < -0.5 * gp_rh.total_length:
                ds += gp_rh.total_length
            elif ds > 0.5 * gp_rh.total_length:
                ds -= gp_rh.total_length
            total_progress += max(0.0, float(ds))
            prev_s = s_now

            # ---- Pure computation timer starts here ----
            t0 = time.perf_counter()

            local_world_rh = local_gen.generate(
                global_path=gp_rh,
                s_car=s_now,
                q_car=cte,
                car_yaw=yaw_rh,
                path_yaw=float(gp_rh.yaws[idx]),
                speed=speed,
                v_max=v_max,
                lane_offset=0.0,
            )
            local_raw, sampled_wp, path_len = resample_local_path(
                local_world_rh, cx=cx_rh, cy=cy_rh, yaw=yaw_rh, num_samples=num_wp
            )

            if policy is not None:
                obs = obs_builder.build(speed, target_v, yaw_rate_rh, path_len, prev_lfd, sampled_wp)
                lfd = policy.predict_lfd(obs, local_path_length=path_len, prev_lfd=prev_lfd, dt=dt)
            else:
                lfd = rule_policy.predict_lfd(current_speed=speed, local_path_length=path_len)
            prev_lfd = lfd

            steering_rh, target_local = pp.compute_steering(local_raw, lfd)
            throttle, brake = pid.compute(target_v, speed, dt)

            comp_ms = (time.perf_counter() - t0) * 1000.0
            # ---- Pure computation timer ends here ----

            # Convert RH steering (+left) -> CARLA steer (+right, normalized [-1, 1])
            steer_carla = float(np.clip(-steering_rh / max(max_steer, 1e-4), -1.0, 1.0))
            vehicle.apply_control(carla.VehicleControl(throttle=throttle, steer=steer_carla, brake=brake))
            world.tick()

            if follow_cam:
                _follow_spectator(carla, world, vehicle)
            steer_deg = math.degrees(steering_rh)
            lap_pct = min(100.0, 100.0 * total_progress / max(target_progress, 1e-3))
            if draw_debug:
                cos_y, sin_y = math.cos(yaw_rh), math.sin(yaw_rh)
                la_world = (
                    cx_rh + cos_y * target_local[0] - sin_y * target_local[1],
                    cy_rh + sin_y * target_local[0] + cos_y * target_local[1],
                )
                _draw_debug_path(carla, world, local_world_rh, la_world, tf.location, life_time=dt * 1.1)

            if step % max(1, int(round(0.5 / dt))) == 0:
                print(
                    f"[{run_tag:4s}] {lap_pct:5.1f}% ({total_progress:5.1f}/{target_progress:.0f}m) | "
                    f"v={speed * 3.6:4.1f}/{target_v * 3.6:4.1f} km/h ({speed:.2f} m/s) | "
                    f"steer={steer_deg:+5.1f} deg (cmd={steer_carla:+.2f}) | "
                    f"LFD={lfd:.2f}m | CTE={cte:+.2f}m | thr={throttle:.2f} brk={brake:.2f}",
                    flush=True,
                )

            ctes.append(abs(cte))
            steerings.append(steering_rh)
            lfds.append(lfd)
            speeds.append(speed)
            comp_times_ms.append(comp_ms)

            if abs(cte) > 4.0:
                off_track = True
                break
            if total_progress >= target_progress:
                break

    finally:
        vehicle.destroy()

    steps_done = len(ctes)
    return {
        "steps": steps_done,
        "lap_time_s": steps_done * dt,
        "off_track": off_track,
        "progress_m": total_progress,
        "avg_speed_ms": float(np.mean(speeds)) if speeds else 0.0,
        "avg_cte_m": float(np.mean(ctes)) if ctes else 0.0,
        "max_cte_m": float(np.max(ctes)) if ctes else 0.0,
        "steering_std_rad": float(np.std(steerings)) if steerings else 0.0,
        "avg_lfd_m": float(np.mean(lfds)) if lfds else 0.0,
        "avg_comp_ms": float(np.mean(comp_times_ms)) if comp_times_ms else 0.0,
    }


def _fmt_diff(rl_val: float, rule_val: float, lower_is_better: bool = True) -> str:
    if abs(rule_val) < 1e-9:
        return "   n/a"
    pct = (rl_val - rule_val) / abs(rule_val) * 100.0
    better = (pct < 0.0) if lower_is_better else (pct > 0.0)
    return f"{pct:+6.1f}% {'OK' if better else '  '}"


def _print_results(rl: Optional[Dict[str, Any]], rule: Optional[Dict[str, Any]]) -> None:
    print("\n" + "=" * 76)
    if rl is not None and rule is not None:
        print(" CARLA 1.0 Comparison: DRPP v2 (.npz)  vs  Rule-Based Pure Pursuit")
        print("-" * 76)
        print(f" {'Metric':<22} | {'Rule-Based':>13} | {'RL (.npz)':>13} | {'Diff (RL vs Rule)':>16}")
        print("-" * 76)
        print(f" {'Off-track':<22} | {str(rule['off_track']):>13} | {str(rl['off_track']):>13} | {'':>16}")
        print(f" {'Lap Time [s]':<22} | {rule['lap_time_s']:>13.2f} | {rl['lap_time_s']:>13.2f} | {_fmt_diff(rl['lap_time_s'], rule['lap_time_s'], True):>16}")
        print(f" {'Progress [m]':<22} | {rule['progress_m']:>13.1f} | {rl['progress_m']:>13.1f} | {_fmt_diff(rl['progress_m'], rule['progress_m'], False):>16}")
        print(f" {'Avg Speed [m/s]':<22} | {rule['avg_speed_ms']:>13.2f} | {rl['avg_speed_ms']:>13.2f} | {_fmt_diff(rl['avg_speed_ms'], rule['avg_speed_ms'], False):>16}")
        print(f" {'Avg |CTE| [m]':<22} | {rule['avg_cte_m']:>13.3f} | {rl['avg_cte_m']:>13.3f} | {_fmt_diff(rl['avg_cte_m'], rule['avg_cte_m'], True):>16}")
        print(f" {'Max |CTE| [m]':<22} | {rule['max_cte_m']:>13.3f} | {rl['max_cte_m']:>13.3f} | {_fmt_diff(rl['max_cte_m'], rule['max_cte_m'], True):>16}")
        print(f" {'Steering Std [rad]':<22} | {rule['steering_std_rad']:>13.4f} | {rl['steering_std_rad']:>13.4f} | {_fmt_diff(rl['steering_std_rad'], rule['steering_std_rad'], True):>16}")
        print(f" {'Avg LFD [m]':<22} | {rule['avg_lfd_m']:>13.2f} | {rl['avg_lfd_m']:>13.2f} | {'':>16}")
        print(f" {'Avg Comp Time [ms]':<22} | {rule['avg_comp_ms']:>13.4f} | {rl['avg_comp_ms']:>13.4f} | {'':>16}")
    else:
        m = rl if rl is not None else rule
        assert m is not None
        label = "DRPP v2 (.npz)" if rl is not None else "Rule-Based Pure Pursuit"
        print(f" CARLA 1.0 Result: {label}")
        print("-" * 76)
        for k, v in m.items():
            print(f"  {k:<20}: {v:.4f}" if isinstance(v, float) else f"  {k:<20}: {v}")
    print("=" * 76 + "\n")


def main() -> None:
    pkg_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="Evaluate DRPP v2 on CARLA 1.0 (ERP42 + RoadRunner).")
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=2000)
    parser.add_argument("--blueprint", type=str, default="vehicle.erp42.erp42")
    parser.add_argument("--vehicle-config", type=Path, default=pkg_root / "config" / "vehicle_real.yaml")
    parser.add_argument("--policy", type=Path, default=None, help="Path to exported .npz policy")
    parser.add_argument("--track", type=Path, default=None, help="Track .txt in CARLA coords (auto-extracted if omitted)")
    parser.add_argument("--extract-map", type=Path, default=None, help="Extract OpenDRIVE centerline to file and exit")
    parser.add_argument("--spawn-index", type=int, default=0, help="Spawn point index for smoke test / map extraction")
    parser.add_argument("--mode", choices=["both", "rl", "rule"], default="both")
    parser.add_argument("--laps", type=float, default=1.0)
    parser.add_argument("--max-steps", type=int, default=6000)
    parser.add_argument("--hz", type=float, default=20.0, help="Synchronous control frequency [Hz]")
    parser.add_argument("--v-max-kmh", type=float, default=None, help="Override max target speed [km/h] (default from yaml)")
    parser.add_argument("--kp-accel", type=float, default=0.85, help="CARLA throttle PID Kp")
    parser.add_argument("--ki-accel", type=float, default=0.25, help="CARLA throttle PID Ki")
    parser.add_argument("--kp-brake", type=float, default=0.60, help="CARLA brake PID Kp")
    parser.add_argument("--no-follow-cam", action="store_true")
    parser.add_argument("--no-debug", action="store_true")
    parser.add_argument("--smoke-test", action="store_true", help="Spawn ERP42 and test throttle/steer directions")
    args = parser.parse_args()

    carla = _import_carla()
    with open(args.vehicle_config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    client = carla.Client(args.host, args.port)
    client.set_timeout(20.0)
    world = client.get_world()
    orig_settings = world.get_settings()

    dt = 1.0 / max(args.hz, 1.0)
    try:
        # Enable deterministic Synchronous Mode
        settings = world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = dt
        world.apply_settings(settings)

        if args.smoke_test:
            run_smoke_test(carla, world, args.blueprint, args.spawn_index)
            return

        if args.extract_map is not None:
            sps = world.get_map().get_spawn_points()
            if not sps:
                raise RuntimeError("No spawn points in CARLA map.")
            pts = extract_closed_lane_waypoints(world.get_map(), sps[args.spawn_index % len(sps)])
            args.extract_map.parent.mkdir(parents=True, exist_ok=True)
            np.savetxt(args.extract_map, pts, fmt="%.6f", delimiter=", ")
            print(f"[CARLA] Extracted {len(pts)} waypoints -> {args.extract_map}")
            return

        # Load or auto-extract track centerline (CARLA coords -> RH coords)
        if args.track is not None:
            xy_carla = load_waypoints_file(args.track)
        else:
            sps = world.get_map().get_spawn_points()
            if not sps:
                raise RuntimeError("No spawn points found; pass --track <file.txt> explicitly.")
            xy_carla = extract_closed_lane_waypoints(world.get_map(), sps[args.spawn_index % len(sps)])
            print(f"[CARLA] Auto-extracted {len(xy_carla)} OpenDRIVE waypoints from current map.")

        gp_rh = GlobalPath(_carla_xy_to_rh(xy_carla), is_closed=True)
        sp_cfg = cfg.get("speed_profile", {})
        eff_v_max = (args.v_max_kmh / 3.6) if args.v_max_kmh is not None else float(sp_cfg.get("v_max", 5.56))
        print(
            f"[CARLA] Track length = {gp_rh.total_length:.1f} m | "
            f"v_max = {eff_v_max * 3.6:.1f} km/h ({eff_v_max:.2f} m/s)"
        )
        speed_profile = compute_curvature_velocity_profile(
            gp_rh.xy,
            gp_rh.curvatures,
            v_min=float(sp_cfg.get("v_min", 1.0)),
            v_max=eff_v_max,
            a_lat_max=float(sp_cfg.get("a_lat_max", 5.0)),
            a_accel_max=float(sp_cfg.get("a_accel_max", 1.5)),
            a_brake_max=float(sp_cfg.get("a_brake_max", 3.0)),
            is_closed=True,
        )

        lfd_cfg = cfg.get("lfd", {})
        rule_cfg = cfg.get("rule_based_lfd", {})
        rule_policy = RuleBasedLfdPolicy(
            k_v=float(rule_cfg.get("k_v", 0.4)),
            b_v=float(rule_cfg.get("b_v", 1.0)),
            lfd_min=float(lfd_cfg.get("min", 2.0)),
            lfd_max=float(lfd_cfg.get("max", 8.0)),
            path_length_ratio=float(lfd_cfg.get("path_length_ratio", 0.98)),
        )
        rl_policy = FastNumpyPolicy.load(args.policy) if args.policy is not None else None

        rule_res = rl_res = None
        if args.mode in ("both", "rule"):
            print("[CARLA] Running Rule-Based Pure Pursuit...")
            rule_res = run_single_eval(
                carla, world, args.blueprint, gp_rh, speed_profile, cfg,
                policy=None, rule_policy=rule_policy,
                target_laps=args.laps, max_steps=args.max_steps, dt=dt,
                follow_cam=not args.no_follow_cam, draw_debug=not args.no_debug,
                v_max_override=eff_v_max,
                kp_accel=args.kp_accel, ki_accel=args.ki_accel, kp_brake=args.kp_brake,
            )

        if args.mode in ("both", "rl"):
            if rl_policy is None:
                raise ValueError("--policy <path.npz> is required for --mode rl or both.")
            print(f"[CARLA] Running DRPP v2 ({args.policy.name})...")
            rl_res = run_single_eval(
                carla, world, args.blueprint, gp_rh, speed_profile, cfg,
                policy=rl_policy, rule_policy=rule_policy,
                target_laps=args.laps, max_steps=args.max_steps, dt=dt,
                follow_cam=not args.no_follow_cam, draw_debug=not args.no_debug,
                v_max_override=eff_v_max,
                kp_accel=args.kp_accel, ki_accel=args.ki_accel, kp_brake=args.kp_brake,
            )

        _print_results(rl_res, rule_res)
    finally:
        world.apply_settings(orig_settings)


if __name__ == "__main__":
    main()
