"""CARLA 1.0 (UE5) Gymnasium environment for fine-tuning DRPP v2 directly on Chaos Physics.

Supports:
  - Synchronous Mode (20Hz) + optional `no_rendering_mode=True` for fast fine-tuning
  - Exact coordinate conversion between CARLA left-handed world and DRPP right-handed core
  - Fast in-place teleport reset to random waypoints along the track
  - Safe restoration of CARLA world settings and actor cleanup on close()
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from drpp.obs_builder import ObsBuilder, map_action_to_lfd
from drpp.path_utils import (
    FrenetLocalPathGenerator,
    GlobalPath,
    load_waypoints_file,
    normalize_angle,
    resample_local_path,
)
from drpp.pure_pursuit import (
    PurePursuitController,
    SpeedPIDController,
    compute_curvature_velocity_profile,
)


def _import_carla():
    try:
        import carla  # type: ignore

        return carla
    except ImportError as exc:
        raise ImportError(
            "CARLA Python API not found. Install your CARLA wheel into .venv first."
        ) from exc


class CarlaLfdEnv(gym.Env):
    """Gymnasium environment for fine-tuning 1D LFD policies in CARLA 1.0 (UE5)."""

    def __init__(
        self,
        vehicle_cfg: Optional[Dict[str, Any]] = None,
        train_cfg: Optional[Dict[str, Any]] = None,
        track_path: Optional[str] = None,
        blueprint: str = "vehicle.erp42.erp42",
        host: str = "localhost",
        port: int = 2000,
        no_render: bool = True,
        eval_mode: bool = False,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.carla = _import_carla()
        self.vehicle_cfg = vehicle_cfg or {}
        self.train_cfg = train_cfg or {}
        self.eval_mode = bool(eval_mode)
        self.rng = np.random.default_rng(seed)

        veh = self.vehicle_cfg.get("vehicle", {})
        lfd_cfg = self.vehicle_cfg.get("lfd", {})
        sp_cfg = self.vehicle_cfg.get("speed_profile", {})
        lp_cfg = self.vehicle_cfg.get("local_path", {})
        ros_cfg = self.vehicle_cfg.get("ros", {})
        sim_cfg = self.train_cfg.get("sim2d", {})
        rew_cfg = self.train_cfg.get("reward", {})

        self.wheel_base = float(veh.get("wheel_base", 1.212))
        self.max_steer = float(veh.get("max_steering_angle", 0.3491))
        self.lfd_min = float(lfd_cfg.get("min", 2.0))
        self.lfd_max = float(lfd_cfg.get("max", 8.0))
        self.path_length_ratio = float(lfd_cfg.get("path_length_ratio", 0.98))
        self.max_lfd_rate = float(lfd_cfg.get("max_rate", 4.0))

        self.v_min = float(sp_cfg.get("v_min", 1.0))
        self.v_max = float(sp_cfg.get("v_max", 5.56))
        self.a_lat_max = float(sp_cfg.get("a_lat_max", 5.0))
        self.a_accel_max = float(sp_cfg.get("a_accel_max", 1.5))
        self.a_brake_max = float(sp_cfg.get("a_brake_max", 3.0))

        self.hz = float(ros_cfg.get("control_rate_hz", 20.0))
        self.dt = 1.0 / max(self.hz, 1.0)
        self.max_episode_steps = int(sim_cfg.get("max_episode_steps", 1200))
        self.max_cte_terminate = float(sim_cfg.get("max_cte_terminate", 2.2))

        self.num_obs_waypoints = int(lp_cfg.get("num_obs_waypoints", 10))
        self.local_gen = FrenetLocalPathGenerator(
            s_min=float(lp_cfg.get("s_min", 4.0)),
            s_max=float(lp_cfg.get("s_max", 10.0)),
            num_samples=self.num_obs_waypoints,
            dtheta_clamp_deg=float(lp_cfg.get("dtheta_clamp_deg", 60.0)),
        )
        self.obs_builder = ObsBuilder(num_waypoints=self.num_obs_waypoints)
        self.pp = PurePursuitController(wheel_base=self.wheel_base, max_steering_angle=self.max_steer)
        # Tuned CARLA Chaos Vehicle longitudinal PID gains
        self.pid = SpeedPIDController(
            kp_accel=0.85,
            ki_accel=0.25,
            kd_accel=0.0,
            kp_brake=0.60,
            ki_brake=0.08,
            kd_brake=0.0,
            integral_limit=4.0,
        )

        # Reward weights
        self.w_cte = float(rew_cfg.get("w_cte", -10.0))
        self.w_heading = float(rew_cfg.get("w_heading", -2.0))
        self.w_steer_rate = float(rew_cfg.get("w_steer_rate", -1.5))
        self.w_lfd_rate = float(rew_cfg.get("w_lfd_rate", -0.8))
        self.w_progress = float(rew_cfg.get("w_progress", 0.0))
        self.w_alive = float(rew_cfg.get("w_alive", 0.2))
        self.termination_penalty = float(rew_cfg.get("termination_penalty", -50.0))

        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.obs_builder.obs_dim,),
            dtype=np.float32,
        )
        self.action_space = spaces.Box(
            low=np.array([-1.0], dtype=np.float32),
            high=np.array([1.0], dtype=np.float32),
            shape=(1,),
            dtype=np.float32,
        )

        # Connect to CARLA server
        self.blueprint_id = blueprint
        self.client = self.carla.Client(host, int(port))
        self.client.set_timeout(20.0)
        self.world = self.client.get_world()
        self.carla_map = self.world.get_map()
        self._orig_settings = self.world.get_settings()

        settings = self.world.get_settings()
        settings.synchronous_mode = True
        settings.fixed_delta_seconds = self.dt
        settings.no_rendering_mode = bool(no_render)
        self.world.apply_settings(settings)

        # Load track in CARLA coordinates -> convert to DRPP right-handed (x, -y)
        xy_carla = self._load_or_extract_track(track_path)
        xy_rh = xy_carla.copy()
        xy_rh[:, 1] = -xy_rh[:, 1]
        self.gp_rh = GlobalPath(xy_rh, is_closed=True)
        self.speed_profile = compute_curvature_velocity_profile(
            self.gp_rh.xy,
            self.gp_rh.curvatures,
            v_min=self.v_min,
            v_max=self.v_max,
            a_lat_max=self.a_lat_max,
            a_accel_max=self.a_accel_max,
            a_brake_max=self.a_brake_max,
            is_closed=True,
        )

        # Precompute ground Z for each waypoint so teleport resets are smooth
        self._track_z = np.zeros(self.gp_rh.n, dtype=np.float64)
        for i in range(self.gp_rh.n):
            loc = self.carla.Location(x=float(xy_carla[i, 0]), y=float(xy_carla[i, 1]), z=0.0)
            wp = self.carla_map.get_waypoint(loc, project_to_road=True)
            self._track_z[i] = float(wp.transform.location.z) if wp is not None else 0.0

        self.vehicle: Any = None
        self.step_count = 0
        self.prev_lfd = max(self.lfd_min, 2.5)
        self.prev_steering = 0.0
        self.prev_s = 0.0
        self.hint_idx: Optional[int] = None
        self.current_local_xy = np.zeros((self.num_obs_waypoints, 2), dtype=np.float64)
        self.current_local_path_length = 6.0
        self.current_target_v = self.v_min

    def _load_or_extract_track(self, track_path: Optional[str]) -> np.ndarray:
        if track_path:
            p = Path(track_path)
            if p.exists():
                return load_waypoints_file(p)
            repo_root = Path(__file__).resolve().parents[5]
            if (repo_root / p).exists():
                return load_waypoints_file(repo_root / p)
            raise FileNotFoundError(f"Track file not found: {track_path}")

        sps = self.carla_map.get_spawn_points()
        if not sps:
            raise RuntimeError("No spawn points in CARLA map; pass --track <file.txt>.")
        wp = self.carla_map.get_waypoint(sps[0].location, project_to_road=True)
        pts = [(wp.transform.location.x, wp.transform.location.y)]
        sx, sy = pts[0]
        curr = wp
        for i in range(4000):
            nxts = curr.next(0.5)
            if not nxts:
                break
            curr = nxts[0]
            x, y = curr.transform.location.x, curr.transform.location.y
            pts.append((x, y))
            if i > 60 and math.hypot(x - sx, y - sy) < 2.0:
                break
        return np.asarray(pts, dtype=np.float64)

    def _spawn_or_teleport(self, start_idx: int) -> None:
        x_c = float(self.gp_rh.xy[start_idx, 0])
        y_c = float(-self.gp_rh.xy[start_idx, 1])
        z_c = float(self._track_z[start_idx]) + 0.35
        yaw_deg = float(-math.degrees(self.gp_rh.yaws[start_idx]))
        tf = self.carla.Transform(
            self.carla.Location(x=x_c, y=y_c, z=z_c),
            self.carla.Rotation(pitch=0.0, yaw=yaw_deg, roll=0.0),
        )

        if self.vehicle is None or not self.vehicle.is_alive:
            bp = self.world.get_blueprint_library().find(self.blueprint_id)
            self.vehicle = self.world.spawn_actor(bp, tf)
        else:
            self.vehicle.set_transform(tf)
            zero = self.carla.Vector3D(0.0, 0.0, 0.0)
            self.vehicle.set_target_velocity(zero)
            self.vehicle.set_target_angular_velocity(zero)

        # Settle suspension for a few ticks
        brake_cmd = self.carla.VehicleControl(throttle=0.0, steer=0.0, brake=1.0)
        for _ in range(6):
            self.vehicle.apply_control(brake_cmd)
            self.world.tick()

    def _read_state_and_obs(self) -> Tuple[np.ndarray, float, float, float, float]:
        tf = self.vehicle.get_transform()
        vel = self.vehicle.get_velocity()
        ang = self.vehicle.get_angular_velocity()

        cx_rh = float(tf.location.x)
        cy_rh = float(-tf.location.y)
        yaw_rh = normalize_angle(-math.radians(tf.rotation.yaw))
        speed = math.hypot(vel.x, vel.y)
        yaw_rate_rh = -math.radians(ang.z)

        idx, s_now, cte, heading_err = self.gp_rh.project_frenet(cx_rh, cy_rh, yaw_rh, hint_idx=self.hint_idx)
        self.hint_idx = idx
        target_v = float(self.speed_profile[idx])
        self.current_target_v = target_v

        local_world_rh = self.local_gen.generate(
            global_path=self.gp_rh,
            s_car=s_now,
            q_car=cte,
            car_yaw=yaw_rh,
            path_yaw=float(self.gp_rh.yaws[idx]),
            speed=speed,
            v_max=self.v_max,
            lane_offset=0.0,
        )
        local_raw, sampled_wp, path_len = resample_local_path(
            local_world_rh, cx=cx_rh, cy=cy_rh, yaw=yaw_rh, num_samples=self.num_obs_waypoints
        )
        self.current_local_xy = local_raw
        self.current_local_path_length = path_len

        obs = self.obs_builder.build(
            current_speed=speed,
            target_speed=target_v,
            yaw_rate=yaw_rate_rh,
            local_path_length=path_len,
            prev_lfd=self.prev_lfd,
            sampled_local_waypoints=sampled_wp,
        )
        return obs, cte, heading_err, s_now, speed

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self.pid.reset()
        self.step_count = 0
        self.prev_lfd = max(self.lfd_min, 2.5)
        self.prev_steering = 0.0

        start_idx = 0 if self.eval_mode else int(self.rng.integers(0, self.gp_rh.n))
        self.hint_idx = start_idx
        self._spawn_or_teleport(start_idx)

        obs, _, _, s0, _ = self._read_state_and_obs()
        self.prev_s = s0
        return obs, {"start_idx": start_idx}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        self.step_count += 1
        action_scalar = float(np.asarray(action).reshape(-1)[0])
        lfd = map_action_to_lfd(
            action_norm=action_scalar,
            local_path_length=self.current_local_path_length,
            lfd_min=self.lfd_min,
            lfd_max=self.lfd_max,
            path_length_ratio=self.path_length_ratio,
            prev_lfd=self.prev_lfd,
            dt=self.dt,
            max_rate=self.max_lfd_rate,
        )

        steering_rh, _ = self.pp.compute_steering(self.current_local_xy, lfd)
        vel = self.vehicle.get_velocity()
        cur_v = math.hypot(vel.x, vel.y)
        throttle, brake = self.pid.compute(self.current_target_v, cur_v, self.dt)

        steer_carla = float(np.clip(-steering_rh / max(self.max_steer, 1e-4), -1.0, 1.0))
        self.vehicle.apply_control(
            self.carla.VehicleControl(throttle=throttle, steer=steer_carla, brake=brake)
        )
        self.world.tick()

        obs, cte, heading_err, s_now, new_speed = self._read_state_and_obs()
        ds = s_now - self.prev_s
        if ds < -0.5 * self.gp_rh.total_length:
            ds += self.gp_rh.total_length
        elif ds > 0.5 * self.gp_rh.total_length:
            ds -= self.gp_rh.total_length
        step_progress = max(0.0, float(ds))
        self.prev_s = s_now

        d_steer = steering_rh - self.prev_steering
        d_lfd = lfd - self.prev_lfd
        reward = (
            self.w_cte * (cte ** 2)
            + self.w_heading * (heading_err ** 2)
            + self.w_steer_rate * (d_steer ** 2)
            + self.w_lfd_rate * (d_lfd ** 2)
            + self.w_progress * step_progress
            + self.w_alive
        )

        terminated = bool(abs(cte) > self.max_cte_terminate)
        if terminated:
            reward += self.termination_penalty
        truncated = bool(self.step_count >= self.max_episode_steps)

        self.prev_lfd = lfd
        self.prev_steering = steering_rh

        info = {
            "cte": cte,
            "heading_error": heading_err,
            "lfd": lfd,
            "steering": steering_rh,
            "speed": new_speed,
        }
        return obs, float(reward), terminated, truncated, info

    def close(self) -> None:
        try:
            if self.vehicle is not None and self.vehicle.is_alive:
                self.vehicle.destroy()
                self.vehicle = None
        except Exception:
            pass
        try:
            self.world.apply_settings(self._orig_settings)
        except Exception:
            pass
