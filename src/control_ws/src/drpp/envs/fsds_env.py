"""FSDS ROS Gymnasium environment for fine-tuning and evaluation.

Shares the exact same ObsBuilder, FrenetLocalPathGenerator, and PurePursuitController
as Sim2DLfdEnv and `run_agent.py` so trained policies transfer 1-to-1.
"""

from __future__ import annotations

import math
import threading
import time
from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

import rospy
from fs_msgs.msg import ControlCommand
from fs_msgs.srv import Reset
from geometry_msgs.msg import TwistWithCovarianceStamped
from nav_msgs.msg import Odometry, Path as RosPath
from sensor_msgs.msg import Imu
from std_msgs.msg import Float32
from tf.transformations import euler_from_quaternion

from drpp.obs_builder import ObsBuilder, map_action_to_lfd
from drpp.path_utils import (
    FrenetLocalPathGenerator,
    GlobalPath,
    resample_local_path,
)
from drpp.pure_pursuit import (
    PurePursuitController,
    SpeedPIDController,
    compute_curvature_velocity_profile,
)


class FsdsLfdEnv(gym.Env):
    """FSDS ROS environment supporting both `/local_path` and `/trajectory` modes."""

    def __init__(
        self,
        vehicle_cfg: Optional[Dict[str, Any]] = None,
        train_cfg: Optional[Dict[str, Any]] = None,
        eval_mode: bool = False,
    ):
        super().__init__()
        self.vehicle_cfg = vehicle_cfg or {}
        self.train_cfg = train_cfg or {}
        self.eval_mode = bool(eval_mode)

        veh = self.vehicle_cfg.get("vehicle", {})
        lfd_cfg = self.vehicle_cfg.get("lfd", {})
        sp_cfg = self.vehicle_cfg.get("speed_profile", {})
        pid_cfg = self.vehicle_cfg.get("pid", {})
        lp_cfg = self.vehicle_cfg.get("local_path", {})
        ros_cfg = self.vehicle_cfg.get("ros", {})
        topics = ros_cfg.get("topics", {})
        rew_cfg = self.train_cfg.get("reward", {})

        self.steering_sign = float(veh.get("steering_sign", -1.0))
        self.lfd_min = float(lfd_cfg.get("min", 1.0))
        self.lfd_max = float(lfd_cfg.get("max", 5.0))
        self.path_length_ratio = float(lfd_cfg.get("path_length_ratio", 0.98))
        self.max_lfd_rate = float(lfd_cfg.get("max_rate", 4.0))

        self.v_min = float(sp_cfg.get("v_min", 1.5))
        self.v_max = float(sp_cfg.get("v_max", 10.0))
        self.a_lat_max = float(sp_cfg.get("a_lat_max", 5.0))
        self.a_accel_max = float(sp_cfg.get("a_accel_max", 2.5))
        self.a_brake_max = float(sp_cfg.get("a_brake_max", 4.0))

        self.control_rate_hz = float(ros_cfg.get("control_rate_hz", 20.0))
        self.dt = 1.0 / max(self.control_rate_hz, 1.0)
        self.path_mode = str(ros_cfg.get("path_mode", "global"))

        self.num_obs_waypoints = int(lp_cfg.get("num_obs_waypoints", 10))
        self.local_gen = FrenetLocalPathGenerator(
            s_min=float(lp_cfg.get("s_min", 4.0)),
            s_max=float(lp_cfg.get("s_max", 10.0)),
            num_samples=self.num_obs_waypoints,
            dtheta_clamp_deg=float(lp_cfg.get("dtheta_clamp_deg", 60.0)),
        )
        self.obs_builder = ObsBuilder(num_waypoints=self.num_obs_waypoints)
        self.pp = PurePursuitController(
            wheel_base=float(veh.get("wheel_base", 1.55)),
            max_steering_angle=float(veh.get("max_steering_angle", 1.0)),
        )
        self.pid = SpeedPIDController(
            kp_accel=float(pid_cfg.get("kp_accel", 0.08)),
            ki_accel=float(pid_cfg.get("ki_accel", 0.02)),
            kd_accel=float(pid_cfg.get("kd_accel", 0.0)),
            kp_brake=float(pid_cfg.get("kp_brake", 0.12)),
            ki_brake=float(pid_cfg.get("ki_brake", 0.02)),
            kd_brake=float(pid_cfg.get("kd_brake", 0.0)),
            integral_limit=float(pid_cfg.get("integral_limit", 1.0)),
        )

        # Reward weights
        self.w_cte = float(rew_cfg.get("w_cte", -2.0))
        self.w_heading = float(rew_cfg.get("w_heading", -1.5))
        self.w_steer_rate = float(rew_cfg.get("w_steer_rate", -1.2))
        self.w_lfd_rate = float(rew_cfg.get("w_lfd_rate", -0.15))
        self.w_progress = float(rew_cfg.get("w_progress", 1.5))
        self.w_alive = float(rew_cfg.get("w_alive", 0.05))
        self.termination_penalty = float(rew_cfg.get("termination_penalty", -50.0))
        self.max_cte_terminate = float(self.train_cfg.get("sim2d", {}).get("max_cte_terminate", 2.0))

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

        # Thread-safe ROS state
        self._lock = threading.Lock()
        self._x = 0.0
        self._y = 0.0
        self._yaw = 0.0
        self._speed = 0.0
        self._yaw_rate = 0.0
        self._target_speed = self.v_min
        self._odom_ready = False
        self._global_path: Optional[GlobalPath] = None
        self._speed_profile: Optional[np.ndarray] = None
        self._external_local_xy: Optional[np.ndarray] = None

        # Episode state
        self.prev_lfd = 2.5
        self.prev_steering = 0.0
        self.prev_s = 0.0
        self.hint_idx: Optional[int] = None
        self.last_pid_time = time.perf_counter()
        self.current_local_xy = np.zeros((self.num_obs_waypoints, 2), dtype=np.float64)
        self.current_local_path_length = 6.0

        # Initialize ROS node & interfaces
        if not rospy.core.is_initialized():
            rospy.init_node("drpp_fsds_env", anonymous=True)

        self.cmd_pub = rospy.Publisher(
            topics.get("control_cmd", "/fsds/control_command"),
            ControlCommand,
            queue_size=1,
        )
        rospy.Subscriber(topics.get("odom", "/fsds/testing_only/odom"), Odometry, self._odom_cb, queue_size=1)
        rospy.Subscriber(topics.get("speed", "/fsds/gss"), TwistWithCovarianceStamped, self._gss_cb, queue_size=1)
        rospy.Subscriber(topics.get("imu", "/fsds/imu"), Imu, self._imu_cb, queue_size=1)
        rospy.Subscriber(topics.get("global_path", "/trajectory"), RosPath, self._global_path_cb, queue_size=1)
        rospy.Subscriber(topics.get("local_path", "/local_path"), RosPath, self._local_path_cb, queue_size=1)
        rospy.Subscriber(topics.get("target_speed", "/target_v"), Float32, self._target_v_cb, queue_size=1)

        rospy.wait_for_service("/fsds/reset")
        self.reset_client = rospy.ServiceProxy("/fsds/reset", Reset)

    def _odom_cb(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        _, _, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
        with self._lock:
            self._x = msg.pose.pose.position.x
            self._y = msg.pose.pose.position.y
            self._yaw = yaw
            self._odom_ready = True

    def _gss_cb(self, msg: TwistWithCovarianceStamped) -> None:
        with self._lock:
            self._speed = float(msg.twist.twist.linear.x)

    def _imu_cb(self, msg: Imu) -> None:
        with self._lock:
            self._yaw_rate = float(msg.angular_velocity.z)

    def _target_v_cb(self, msg: Float32) -> None:
        with self._lock:
            self._target_speed = float(msg.data)

    def _global_path_cb(self, msg: RosPath) -> None:
        if len(msg.poses) < 3:
            return
        xy = np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses], dtype=np.float64)
        gp = GlobalPath(xy, is_closed=True)
        profile = compute_curvature_velocity_profile(
            gp.xy,
            gp.curvatures,
            v_min=self.v_min,
            v_max=self.v_max,
            a_lat_max=self.a_lat_max,
            a_accel_max=self.a_accel_max,
            a_brake_max=self.a_brake_max,
            is_closed=True,
        )
        with self._lock:
            self._global_path = gp
            self._speed_profile = profile

    def _local_path_cb(self, msg: RosPath) -> None:
        if len(msg.poses) < 2:
            return
        xy = np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses], dtype=np.float64)
        with self._lock:
            self._external_local_xy = xy

    def _get_state_and_obs(self) -> Tuple[np.ndarray, float, float, float, float]:
        """Snapshot state and build observation -> (obs, cte, heading_err, s_now, target_speed)."""
        with self._lock:
            cx, cy, yaw = self._x, self._y, self._yaw
            speed, yaw_rate = self._speed, self._yaw_rate
            gp = self._global_path
            profile = self._speed_profile
            ext_local = self._external_local_xy
            ext_target_v = self._target_speed

        cte, heading_err, s_now = 0.0, 0.0, self.prev_s
        target_v = ext_target_v

        if gp is not None:
            idx, s_now, cte, heading_err = gp.project_frenet(cx, cy, yaw, hint_idx=self.hint_idx)
            self.hint_idx = idx
            if self.path_mode == "global" and profile is not None:
                target_v = float(profile[idx])

        if self.path_mode == "local" and ext_local is not None:
            local_world = ext_local
        elif gp is not None:
            path_yaw = float(gp.yaws[self.hint_idx or 0])
            local_world = self.local_gen.generate(
                global_path=gp,
                s_car=s_now,
                q_car=cte,
                car_yaw=yaw,
                path_yaw=path_yaw,
                speed=speed,
                v_max=self.v_max,
                lane_offset=0.0,
            )
        else:
            local_world = np.array([[cx, cy], [cx + 5.0 * math.cos(yaw), cy + 5.0 * math.sin(yaw)]])

        local_raw, sampled_wp, path_len = resample_local_path(
            local_world,
            cx=cx,
            cy=cy,
            yaw=yaw,
            num_samples=self.num_obs_waypoints,
        )
        self.current_local_xy = local_raw
        self.current_local_path_length = path_len

        obs = self.obs_builder.build(
            current_speed=speed,
            target_speed=target_v,
            yaw_rate=yaw_rate,
            local_path_length=path_len,
            prev_lfd=self.prev_lfd,
            sampled_local_waypoints=sampled_wp,
        )
        return obs, cte, heading_err, s_now, target_v

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[Dict[str, Any]] = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        try:
            self.reset_client(True)
        except rospy.ServiceException as exc:
            rospy.logerr("FSDS reset service failed: %s", exc)

        # Fully reset controller and episode state
        self.pid.reset()
        self.prev_lfd = 2.5
        self.prev_steering = 0.0
        self.hint_idx = None
        self.last_pid_time = time.perf_counter()

        # Publish zero command while simulator settles
        stop_cmd = ControlCommand()
        stop_cmd.header.stamp = rospy.Time.now()
        stop_cmd.header.frame_id = "FScar"
        self.cmd_pub.publish(stop_cmd)

        rospy.sleep(0.5)
        while not rospy.is_shutdown():
            with self._lock:
                ready = self._odom_ready and (self._global_path is not None or self._external_local_xy is not None)
            if ready:
                break
            rospy.sleep(0.05)

        obs, _, _, s0, _ = self._get_state_and_obs()
        self.prev_s = s0
        return obs, {}

    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        t0 = time.perf_counter()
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

        steering, _ = self.pp.compute_steering(self.current_local_xy, lfd)

        now = time.perf_counter()
        pid_dt = max(1e-3, now - self.last_pid_time)
        self.last_pid_time = now
        with self._lock:
            cur_v = self._speed
            gp = self._global_path
            profile = self._speed_profile
            target_v = self._target_speed
        if self.path_mode == "global" and gp is not None and profile is not None and self.hint_idx is not None:
            target_v = float(profile[self.hint_idx])

        throttle, brake = self.pid.compute(target_v, cur_v, pid_dt)

        cmd = ControlCommand()
        cmd.header.stamp = rospy.Time.now()
        cmd.header.frame_id = "FScar"
        cmd.throttle = throttle
        cmd.brake = brake
        cmd.steering = self.steering_sign * steering
        self.cmd_pub.publish(cmd)
        comp_time_ms = (time.perf_counter() - t0) * 1000.0

        # Wait one control period outside computation timer
        rospy.sleep(self.dt)

        obs, cte, heading_err, s_now, _ = self._get_state_and_obs()
        ds = s_now - self.prev_s
        if gp is not None:
            if ds < -0.5 * gp.total_length:
                ds += gp.total_length
            elif ds > 0.5 * gp.total_length:
                ds -= gp.total_length
        step_progress = max(0.0, float(ds))
        self.prev_s = s_now

        d_steer = steering - self.prev_steering
        d_lfd = lfd - self.prev_lfd
        reward = (
            self.w_cte * (cte ** 2)
            + self.w_heading * (heading_err ** 2)
            + self.w_steer_rate * (d_steer ** 2)
            + self.w_lfd_rate * (d_lfd ** 2)
            + self.w_progress * step_progress
            + self.w_alive
        )

        terminated = bool(not self.eval_mode and abs(cte) > self.max_cte_terminate)
        if terminated:
            reward += self.termination_penalty

        self.prev_lfd = lfd
        self.prev_steering = steering

        info = {
            "cte": cte,
            "heading_error": heading_err,
            "lfd": lfd,
            "steering": steering,
            "speed": cur_v,
            "target_speed": target_v,
            "comp_time_ms": comp_time_ms,
        }
        return obs, float(reward), terminated, False, info
