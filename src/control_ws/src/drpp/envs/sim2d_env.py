"""High-speed 2D Dynamic Bicycle RL environment with 2-lane Frenet local path switching.

Designed to mirror `local_path_real.cpp` / `path_generator.cpp` (4m~10m cubic Frenet
local path, 20Hz loop, Inside/Outside lane switching, obstacle path shortening) with
Domain Randomization for strong Sim-to-Real transfer.
"""

from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Tuple

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces

    _HAS_GYM = True
except ImportError:  # Allows running pure-NumPy eval/tests without gymnasium installed
    _HAS_GYM = False

    class _DummyEnv:
        metadata: Dict[str, Any] = {}

        def reset(self, *, seed: Optional[int] = None, options: Optional[Dict[str, Any]] = None) -> Any:
            return None, {}

    class _DummyBox:
        def __init__(self, low: Any, high: Any, shape: Tuple[int, ...], dtype: Any = np.float32):
            self.low = np.broadcast_to(np.asarray(low, dtype=dtype), shape).copy()
            self.high = np.broadcast_to(np.asarray(high, dtype=dtype), shape).copy()
            self.shape = shape
            self.dtype = dtype

        def sample(self) -> np.ndarray:
            return np.random.uniform(self.low, self.high).astype(self.dtype)

    class _DummyGym:
        Env = _DummyEnv

    class _DummySpaces:
        Box = _DummyBox

    gym = _DummyGym()  # type: ignore
    spaces = _DummySpaces()  # type: ignore

from drpp.obs_builder import ObsBuilder, map_action_to_lfd
from drpp.path_utils import (
    FrenetLocalPathGenerator,
    GlobalPath,
    generate_random_closed_track,
    load_waypoints_file,
    normalize_angle,
    resample_local_path,
)
from drpp.pure_pursuit import PurePursuitController, compute_curvature_velocity_profile


class Sim2DLfdEnv(gym.Env):
    """Gymnasium environment for 1D LFD control over Frenet cubic-spline local paths."""

    metadata = {"render_modes": ["human"]}

    def __init__(
        self,
        vehicle_cfg: Optional[Dict[str, Any]] = None,
        train_cfg: Optional[Dict[str, Any]] = None,
        eval_mode: bool = False,
        fixed_track_path: Optional[str] = None,
        fixed_outside_track_path: Optional[str] = None,
        seed: Optional[int] = None,
    ):
        super().__init__()
        self.vehicle_cfg = vehicle_cfg or {}
        self.train_cfg = train_cfg or {}
        self.eval_mode = bool(eval_mode)
        self.rng = np.random.default_rng(seed)

        veh = self.vehicle_cfg.get("vehicle", {})
        lfd_cfg = self.vehicle_cfg.get("lfd", {})
        sp_cfg = self.vehicle_cfg.get("speed_profile", {})
        lp_cfg = self.vehicle_cfg.get("local_path", {})
        sim_cfg = self.train_cfg.get("sim2d", {})
        rew_cfg = self.train_cfg.get("reward", {})

        # Nominal vehicle & LFD parameters
        self.base_wheel_base = float(veh.get("wheel_base", 1.55))
        self.max_steering_angle = float(veh.get("max_steering_angle", 1.0))
        self.lfd_min = float(lfd_cfg.get("min", 1.0))
        self.lfd_max = float(lfd_cfg.get("max", 5.0))
        self.path_length_ratio = float(lfd_cfg.get("path_length_ratio", 0.98))
        self.max_lfd_rate = float(lfd_cfg.get("max_rate", 4.0))

        self.base_v_min = float(sp_cfg.get("v_min", 1.5))
        self.base_v_max = float(sp_cfg.get("v_max", 10.0))
        self.base_a_lat_max = float(sp_cfg.get("a_lat_max", 5.0))
        self.a_accel_max = float(sp_cfg.get("a_accel_max", 2.5))
        self.a_brake_max = float(sp_cfg.get("a_brake_max", 4.0))

        # Local path generator (matches path_generator.cpp)
        self.num_obs_waypoints = int(lp_cfg.get("num_obs_waypoints", 10))
        self.local_gen = FrenetLocalPathGenerator(
            s_min=float(lp_cfg.get("s_min", 4.0)),
            s_max=float(lp_cfg.get("s_max", 10.0)),
            num_samples=self.num_obs_waypoints,
            dtheta_clamp_deg=float(lp_cfg.get("dtheta_clamp_deg", 60.0)),
        )
        self.obs_builder = ObsBuilder(num_waypoints=self.num_obs_waypoints)

        # Simulation timing & episode parameters
        self.dt = float(sim_cfg.get("dt", 0.05))
        self.physics_substeps = int(sim_cfg.get("physics_substeps", 5))
        self.max_episode_steps = int(sim_cfg.get("max_episode_steps", 1500))
        self.max_cte_terminate = float(sim_cfg.get("max_cte_terminate", 2.2))

        self.lane_width_range = tuple(sim_cfg.get("lane_width_range", [1.8, 3.0]))
        self.lane_switch_prob = float(sim_cfg.get("lane_switch_prob_per_sec", 0.12)) * self.dt
        self.obstacle_shorten_prob = float(sim_cfg.get("obstacle_shorten_prob_per_sec", 0.08)) * self.dt
        self.include_random_tracks = bool(sim_cfg.get("include_random_tracks", True))

        # Domain randomization config
        self.dr_cfg = sim_cfg.get("domain_randomization", {})
        self.use_dr = bool(self.dr_cfg.get("enabled", True)) and not self.eval_mode

        # Reward weights
        self.w_cte = float(rew_cfg.get("w_cte", -2.0))
        self.w_heading = float(rew_cfg.get("w_heading", -1.5))
        self.w_steer_rate = float(rew_cfg.get("w_steer_rate", -1.2))
        self.w_lfd_rate = float(rew_cfg.get("w_lfd_rate", -0.15))
        self.w_progress = float(rew_cfg.get("w_progress", 1.5))
        self.w_alive = float(rew_cfg.get("w_alive", 0.05))
        self.termination_penalty = float(rew_cfg.get("termination_penalty", -50.0))

        # Load configured track files as (name, waypoints)
        self.fixed_track_path = fixed_track_path
        self.fixed_outside_track_path = fixed_outside_track_path
        self.loaded_tracks: List[Tuple[str, np.ndarray]] = self._load_track_pool(sim_cfg.get("tracks", []))
        self.current_track_name: str = "RandomTrack"

        # Spaces: 25-dim observation, 1-dim normalized LFD action in [-1, 1]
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

        # Episode state (initialized in reset)
        self.pp = PurePursuitController(self.base_wheel_base, self.max_steering_angle)
        self.base_path: Optional[GlobalPath] = None
        self.outside_path: Optional[GlobalPath] = None
        self.speed_profiles: List[np.ndarray] = []
        self.lane_width: float = 2.2
        self.target_lane: int = 0  # 0: base (inside), 1: outside

        self.x = 0.0
        self.y = 0.0
        self.yaw = 0.0
        self.v = 0.0
        self.yaw_rate = 0.0
        self.actual_steering = 0.0
        self.prev_cmd_steering = 0.0
        self.prev_lfd = 2.5
        self.step_count = 0
        self.hint_idx: Optional[int] = None
        self.prev_s = 0.0
        self.total_progress = 0.0

        # Active randomized physics
        self.wheel_base = self.base_wheel_base
        self.steering_tau = 0.05
        self.accel_tau = 0.35
        self.understeer_grad = 0.004
        self.v_max = self.base_v_max
        self.a_lat_max = self.base_a_lat_max
        self.steer_delay_queue: Deque[float] = deque([0.0], maxlen=1)

        # Current local path & obstacle shortening timer
        self.shorten_timer = 0
        self.shorten_limit: Optional[float] = None
        self.current_local_path_world = np.zeros((self.num_obs_waypoints, 2), dtype=np.float64)
        self.current_local_xy = np.zeros((self.num_obs_waypoints, 2), dtype=np.float64)
        self.current_local_path_length = 6.0
        self.current_target_speed = 4.0
        self.last_target_point_local = (2.5, 0.0)
        self.last_cte = 0.0
        self.last_heading_error = 0.0

    def _load_track_pool(self, track_paths: List[str]) -> List[Tuple[str, np.ndarray]]:
        pool: List[Tuple[str, np.ndarray]] = []
        candidates = [self.fixed_track_path] if self.fixed_track_path else list(track_paths)
        pkg_root = Path(__file__).resolve().parents[3]   # .../src/control_ws
        repo_root = Path(__file__).resolve().parents[5]  # repo root

        for p_str in candidates:
            if not p_str:
                continue
            raw = Path(p_str)
            resolved = None
            for cand in (raw, repo_root / raw, pkg_root / raw):
                if cand.exists() and cand.stat().st_size > 0:
                    resolved = cand
                    break
            if resolved is not None:
                try:
                    pool.append((resolved.name, load_waypoints_file(resolved)))
                except ValueError:
                    continue
        return pool

    def _sample_episode_track_and_physics(self) -> None:
        # 1. Select or generate base track
        if self.fixed_track_path and self.loaded_tracks:
            track_name, raw_xy = self.loaded_tracks[0]
            base_xy = raw_xy.copy()
            self.current_track_name = track_name
        elif self.loaded_tracks and (not self.include_random_tracks or self.rng.random() < 0.65):
            track_name, raw_xy = self.loaded_tracks[int(self.rng.integers(0, len(self.loaded_tracks)))]
            base_xy = raw_xy.copy()
            tags: List[str] = []
            if self.use_dr and self.rng.random() < 0.5:
                base_xy[:, 1] = -base_xy[:, 1]  # Mirror track
                tags.append("mirrored")
            if self.use_dr and self.rng.random() < 0.5:
                base_xy = base_xy[::-1].copy()  # Reverse direction
                tags.append("reversed")
            self.current_track_name = f"{track_name} [{', '.join(tags)}]" if tags else track_name
        else:
            base_xy = generate_random_closed_track(self.rng)
            self.current_track_name = "RandomTrack"

        self.base_path = GlobalPath(base_xy, is_closed=True)

        # 2. Build 2nd lane (outside)
        if self.fixed_outside_track_path:
            out_xy = load_waypoints_file(self.fixed_outside_track_path)
            self.outside_path = GlobalPath(out_xy, is_closed=True)
            # Estimate mean lane spacing
            _, _, q_est, _ = self.base_path.project_frenet(out_xy[0, 0], out_xy[0, 1], 0.0)
            self.lane_width = float(q_est) if abs(q_est) > 0.5 else 2.2
        else:
            w = float(self.rng.uniform(self.lane_width_range[0], self.lane_width_range[1])) if self.use_dr else 2.2
            sign = 1.0 if (not self.use_dr or self.rng.random() < 0.5) else -1.0
            self.lane_width = sign * w
            self.outside_path = self.base_path.create_offset_path(self.lane_width)

        # 3. Domain randomization for vehicle dynamics
        if self.use_dr:
            wb_lo, wb_hi = self.dr_cfg.get("wheel_base_scale", [0.65, 1.10])
            self.wheel_base = self.base_wheel_base * float(self.rng.uniform(wb_lo, wb_hi))
            st_lo, st_hi = self.dr_cfg.get("steering_tau", [0.02, 0.12])
            self.steering_tau = float(self.rng.uniform(st_lo, st_hi))
            dl_lo, dl_hi = self.dr_cfg.get("steering_delay_steps", [0, 2])
            delay_steps = int(self.rng.integers(int(dl_lo), int(dl_hi) + 1))
            ac_lo, ac_hi = self.dr_cfg.get("accel_tau", [0.20, 0.70])
            self.accel_tau = float(self.rng.uniform(ac_lo, ac_hi))
            us_lo, us_hi = self.dr_cfg.get("understeer_grad", [0.0, 0.015])
            self.understeer_grad = float(self.rng.uniform(us_lo, us_hi))
            vm_lo, vm_hi = self.dr_cfg.get("v_max_range", [4.5, 10.0])
            self.v_max = float(self.rng.uniform(vm_lo, vm_hi))
            ay_lo, ay_hi = self.dr_cfg.get("a_lat_max_range", [3.5, 6.0])
            self.a_lat_max = float(self.rng.uniform(ay_lo, ay_hi))
        else:
            self.wheel_base = self.base_wheel_base
            self.steering_tau = 0.05
            delay_steps = 1
            self.accel_tau = 0.35
            self.understeer_grad = 0.004
            self.v_max = self.base_v_max
            self.a_lat_max = self.base_a_lat_max

        self.steer_delay_queue = deque([0.0] * (delay_steps + 1), maxlen=delay_steps + 1)
        # Controller knows nominal wheel_base (or slightly noisy estimate)
        self.pp = PurePursuitController(
            wheel_base=self.wheel_base,
            max_steering_angle=self.max_steering_angle,
        )

        # 4. Precompute curvature-based target velocity profiles for both lanes
        self.speed_profiles = [
            compute_curvature_velocity_profile(
                lane.xy,
                lane.curvatures,
                v_min=self.base_v_min,
                v_max=self.v_max,
                a_lat_max=self.a_lat_max,
                a_accel_max=self.a_accel_max,
                a_brake_max=self.a_brake_max,
                is_closed=True,
            )
            for lane in (self.base_path, self.outside_path)
        ]

    def _active_lane_offset(self) -> float:
        return 0.0 if self.target_lane == 0 else self.lane_width

    def _active_global_path(self) -> GlobalPath:
        assert self.base_path is not None and self.outside_path is not None
        return self.base_path if self.target_lane == 0 else self.outside_path

    def _build_local_path_and_obs(self) -> np.ndarray:
        assert self.base_path is not None and self.outside_path is not None

        # Project vehicle onto base reference path for Frenet local_path generation
        idx, s_car, q_car, _ = self.base_path.project_frenet(self.x, self.y, self.yaw, hint_idx=self.hint_idx)
        self.hint_idx = idx
        path_yaw = float(self.base_path.yaws[idx])

        # Target speed from active lane's curvature speed profile
        active_path = self._active_global_path()
        active_idx = active_path.find_nearest_index(self.x, self.y)
        self.current_target_speed = float(self.speed_profiles[self.target_lane][active_idx])

        # If obstacle shortening is active, also reduce target speed slightly (realistic backoff)
        shorten_lim = self.shorten_limit if self.shorten_timer > 0 else None
        if shorten_lim is not None:
            self.current_target_speed = min(self.current_target_speed, max(2.0, 0.7 * shorten_lim))

        # Generate cubic Frenet local path identical to `path_generator.cpp`
        self.current_local_path_world = self.local_gen.generate(
            global_path=self.base_path,
            s_car=s_car,
            q_car=q_car,
            car_yaw=self.yaw,
            path_yaw=path_yaw,
            speed=self.v,
            v_max=self.v_max,
            lane_offset=self._active_lane_offset(),
            shorten_limit=shorten_lim,
        )

        # Inject realistic sensor/localization noise into observation (when DR enabled)
        obs_x, obs_y, obs_yaw = self.x, self.y, self.yaw
        obs_v, obs_yaw_rate = self.v, self.yaw_rate
        if self.use_dr:
            noise = self.dr_cfg.get("obs_noise", {})
            obs_x += float(self.rng.normal(0.0, noise.get("pos_std", 0.03)))
            obs_y += float(self.rng.normal(0.0, noise.get("pos_std", 0.03)))
            obs_yaw = normalize_angle(obs_yaw + float(self.rng.normal(0.0, noise.get("yaw_std", 0.015))))
            obs_v = max(0.0, obs_v + float(self.rng.normal(0.0, noise.get("speed_std", 0.08))))
            obs_yaw_rate += float(self.rng.normal(0.0, noise.get("yaw_rate_std", 0.02)))

        local_raw, sampled_wp, path_len = resample_local_path(
            self.current_local_path_world,
            cx=obs_x,
            cy=obs_y,
            yaw=obs_yaw,
            num_samples=self.num_obs_waypoints,
        )
        self.current_local_xy = local_raw
        self.current_local_path_length = path_len

        return self.obs_builder.build(
            current_speed=obs_v,
            target_speed=self.current_target_speed,
            yaw_rate=obs_yaw_rate,
            local_path_length=path_len,
            prev_lfd=self.prev_lfd,
            sampled_local_waypoints=sampled_wp,
        )

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.rng = np.random.default_rng(seed)

        self._sample_episode_track_and_physics()
        assert self.base_path is not None

        # Start at random position along track during training, or index 0 during eval
        start_idx = 0 if self.eval_mode else int(self.rng.integers(0, self.base_path.n))
        self.target_lane = 0 if self.eval_mode else int(self.rng.integers(0, 2))
        start_path = self._active_global_path()
        start_idx = start_idx % start_path.n

        init_q_jitter = 0.0 if self.eval_mode else float(self.rng.uniform(-0.4, 0.4))
        init_yaw_jitter = 0.0 if self.eval_mode else float(self.rng.uniform(-0.15, 0.15))

        self.x = float(start_path.xy[start_idx, 0] + init_q_jitter * start_path.nx[start_idx])
        self.y = float(start_path.xy[start_idx, 1] + init_q_jitter * start_path.ny[start_idx])
        self.yaw = normalize_angle(float(start_path.yaws[start_idx]) + init_yaw_jitter)
        self.v = float(self.base_v_min if self.eval_mode else self.rng.uniform(self.base_v_min, min(5.0, self.v_max)))
        self.yaw_rate = 0.0
        self.actual_steering = 0.0
        self.prev_cmd_steering = 0.0
        self.prev_lfd = 2.5
        self.step_count = 0
        self.shorten_timer = 0
        self.shorten_limit = None
        self.hint_idx = None

        _, s0, _, _ = self.base_path.project_frenet(self.x, self.y, self.yaw)
        self.prev_s = s0
        self.total_progress = 0.0

        obs = self._build_local_path_and_obs()
        return obs, {
            "target_lane": self.target_lane,
            "track_length": self.base_path.total_length,
            "track_name": self.current_track_name,
        }

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        assert self.base_path is not None and self.outside_path is not None
        self.step_count += 1

        # 1. Map normalized action [-1, 1] -> safe physical LFD respecting local_path_length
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

        # 2. Pure Pursuit steering on the current `/local_path`
        cmd_steering, target_pt_local = self.pp.compute_steering(self.current_local_xy, lfd)
        self.last_target_point_local = target_pt_local

        # Push command through actuator latency queue
        self.steer_delay_queue.append(cmd_steering)
        delayed_steering_cmd = self.steer_delay_queue[0]

        # 3. Integrate 2D vehicle physics with substeps (100Hz)
        sub_dt = self.dt / self.physics_substeps
        for _ in range(self.physics_substeps):
            # First-order steering actuator lag
            alpha_s = sub_dt / max(self.steering_tau, sub_dt)
            self.actual_steering += alpha_s * (delayed_steering_cmd - self.actual_steering)
            self.actual_steering = max(-self.max_steering_angle, min(self.max_steering_angle, self.actual_steering))

            # First-order longitudinal speed tracking (models motor/brake lag)
            alpha_v = sub_dt / max(self.accel_tau, sub_dt)
            dv = alpha_v * (self.current_target_speed - self.v)
            dv = max(-self.a_brake_max * sub_dt, min(self.a_accel_max * sub_dt, dv))
            self.v = max(0.0, self.v + dv)

            # Dynamic bicycle yaw rate with speed-dependent understeer gradient
            eff_curvature = math.tan(self.actual_steering) / (
                self.wheel_base * (1.0 + self.understeer_grad * self.v * self.v)
            )
            # Clamp lateral acceleration to physical tire grip limit
            max_yaw_rate = self.a_lat_max / max(self.v, 0.5)
            self.yaw_rate = max(-max_yaw_rate, min(max_yaw_rate, self.v * eff_curvature))

            self.x += self.v * math.cos(self.yaw) * sub_dt
            self.y += self.v * math.sin(self.yaw) * sub_dt
            self.yaw = normalize_angle(self.yaw + self.yaw_rate * sub_dt)

        # 4. Evaluate true state against target lane & track corridor
        _, s_now, q_base, _ = self.base_path.project_frenet(self.x, self.y, self.yaw, hint_idx=self.hint_idx)
        _, _, q_target, heading_err = self._active_global_path().project_frenet(self.x, self.y, self.yaw)
        self.last_cte = q_target
        self.last_heading_error = heading_err

        # Arc-length progress with wrap-around handling
        ds = s_now - self.prev_s
        if ds < -0.5 * self.base_path.total_length:
            ds += self.base_path.total_length
        elif ds > 0.5 * self.base_path.total_length:
            ds -= self.base_path.total_length
        step_progress = max(0.0, float(ds))
        self.prev_s = s_now
        self.total_progress += step_progress

        # 5. Compute reward (outcome-based: follow target lane smoothly without oscillation)
        d_steer = cmd_steering - self.prev_cmd_steering
        d_lfd = lfd - self.prev_lfd

        # Cap CTE penalty slightly during immediate lane switch so gradients stay well-behaved
        cte_clipped = max(-3.0, min(3.0, q_target))
        reward = (
            self.w_cte * (cte_clipped ** 2)
            + self.w_heading * (heading_err ** 2)
            + self.w_steer_rate * (d_steer ** 2)
            + self.w_lfd_rate * (d_lfd ** 2)
            + self.w_progress * step_progress
            + self.w_alive
        )

        # 6. Corridor boundary termination (allows safe lane switching between Inside & Outside!)
        q_lo = min(0.0, self.lane_width) - self.max_cte_terminate
        q_hi = max(0.0, self.lane_width) + self.max_cte_terminate
        terminated = bool(q_base < q_lo or q_base > q_hi)
        if terminated:
            reward += self.termination_penalty

        truncated = bool(self.step_count >= self.max_episode_steps)

        # 7. Simulate dynamic local planner events (lane switching & obstacle shortening)
        if not terminated and not truncated:
            if self.rng.random() < self.lane_switch_prob:
                self.target_lane = 1 - self.target_lane
            if self.shorten_timer > 0:
                self.shorten_timer -= 1
            elif self.rng.random() < self.obstacle_shorten_prob:
                self.shorten_timer = int(self.rng.integers(20, 60))  # 1 ~ 3 sec
                self.shorten_limit = float(self.rng.uniform(self.local_gen.s_min, 7.0))

        self.prev_lfd = lfd
        self.prev_cmd_steering = cmd_steering

        obs = self._build_local_path_and_obs()
        info = {
            "cte": q_target,
            "heading_error": heading_err,
            "lfd": lfd,
            "steering": cmd_steering,
            "speed": self.v,
            "target_speed": self.current_target_speed,
            "target_lane": self.target_lane,
            "track_name": self.current_track_name,
            "local_path_length": self.current_local_path_length,
            "total_progress": self.total_progress,
        }
        return obs, float(reward), terminated, truncated, info

    def get_render_state(self) -> Dict[str, Any]:
        """Snapshot of geometry for optional Matplotlib 2D visualization."""
        assert self.base_path is not None and self.outside_path is not None
        lx, ly = self.last_target_point_local
        cos_y, sin_y = math.cos(self.yaw), math.sin(self.yaw)
        tx_world = self.x + cos_y * lx - sin_y * ly
        ty_world = self.y + sin_y * lx + cos_y * ly
        return {
            "base_xy": self.base_path.xy,
            "outside_xy": self.outside_path.xy,
            "local_path_world": self.current_local_path_world,
            "x": self.x,
            "y": self.y,
            "yaw": self.yaw,
            "v": self.v,
            "target_v": self.current_target_speed,
            "lfd": self.prev_lfd,
            "cte": self.last_cte,
            "steering": self.prev_cmd_steering,
            "target_lane": self.target_lane,
            "track_name": self.current_track_name,
            "lookahead_world": (tx_world, ty_world),
        }
