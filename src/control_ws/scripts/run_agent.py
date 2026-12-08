#!/usr/bin/env python3
"""Ultra-fast Pure-NumPy ROS deployment node for DRPP v2 (NO PyTorch / SB3 dependency).

Supports both:
  1. Competition local planner (`path_mode: "local"`): subscribes to `/local_path` + `/target_v`
  2. FSDS global track (`path_mode: "global"`): subscribes to `/trajectory`, generates matching
     4m~10m Frenet local path and curvature velocity profile internally.

Computation time is measured strictly around inference + Pure Pursuit + PID (outside `rate.sleep()`).
"""

from __future__ import annotations

import math
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import yaml

_PKG_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))

import rospy
from fs_msgs.msg import ControlCommand
from geometry_msgs.msg import PoseWithCovariance, TwistWithCovarianceStamped
from nav_msgs.msg import Odometry, Path as RosPath
from sensor_msgs.msg import Imu
from std_msgs.msg import Float32
from tf.transformations import euler_from_quaternion

from drpp.fast_policy import FastNumpyPolicy
from drpp.obs_builder import ObsBuilder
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


class FastDrppNode:
    def __init__(self) -> None:
        rospy.init_node("drpp_fast_agent_node", anonymous=False)

        pkg_root = Path(__file__).resolve().parents[1]
        cfg_path = Path(rospy.get_param("~vehicle_config", str(pkg_root / "config" / "vehicle.yaml")))
        policy_path = Path(rospy.get_param("~policy_path", str(pkg_root / "models" / "best_policy.npz")))
        odom_type = str(rospy.get_param("~odom_type", "odometry"))  # "odometry" | "pose_with_cov"

        with open(cfg_path, "r", encoding="utf-8") as f:
            cfg: Dict[str, Any] = yaml.safe_load(f) or {}

        veh = cfg.get("vehicle", {})
        sp_cfg = cfg.get("speed_profile", {})
        pid_cfg = cfg.get("pid", {})
        lp_cfg = cfg.get("local_path", {})
        ros_cfg = cfg.get("ros", {})
        topics = ros_cfg.get("topics", {})

        self.steering_sign = float(veh.get("steering_sign", -1.0))
        self.control_rate_hz = float(rospy.get_param("~control_rate_hz", ros_cfg.get("control_rate_hz", 20.0)))
        self.dt = 1.0 / max(self.control_rate_hz, 1.0)
        self.path_mode = str(rospy.get_param("~path_mode", ros_cfg.get("path_mode", "local")))

        self.v_min = float(sp_cfg.get("v_min", 1.5))
        self.v_max = float(sp_cfg.get("v_max", 10.0))
        self.a_lat_max = float(sp_cfg.get("a_lat_max", 5.0))
        self.a_accel_max = float(sp_cfg.get("a_accel_max", 2.5))
        self.a_brake_max = float(sp_cfg.get("a_brake_max", 4.0))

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

        self.policy = FastNumpyPolicy.load(policy_path)
        rospy.loginfo(
            "Loaded FastNumpyPolicy (%s, obs_dim=%d, path_mode=%s, %.1f Hz)",
            policy_path,
            self.policy.obs_dim,
            self.path_mode,
            self.control_rate_hz,
        )

        # Shared thread-safe state
        self._lock = threading.Lock()
        self._x = 0.0
        self._y = 0.0
        self._yaw = 0.0
        self._speed = 0.0
        self._yaw_rate = 0.0
        self._target_speed = self.v_min
        self._odom_ready = False
        self._local_path_xy: Optional[np.ndarray] = None
        self._global_path: Optional[GlobalPath] = None
        self._speed_profile: Optional[np.ndarray] = None

        self.prev_lfd = 2.5
        self.hint_idx: Optional[int] = None
        self.last_pid_time = time.perf_counter()

        # Metrics (pure computation time, excluding sleep)
        self.comp_times_ms: List[float] = []
        self.ctes: List[float] = []
        self.steerings: List[float] = []
        self.speeds: List[float] = []
        self.start_time: Optional[float] = None

        # Publishers & Subscribers
        self.cmd_pub = rospy.Publisher(
            rospy.get_param("~control_cmd_topic", topics.get("control_cmd", "/fsds/control_command")),
            ControlCommand,
            queue_size=1,
        )
        self.lfd_pub = rospy.Publisher("~lfd", Float32, queue_size=1)

        odom_topic = rospy.get_param("~odom_topic", topics.get("odom", "/fsds/testing_only/odom"))
        if odom_type == "pose_with_cov":
            rospy.Subscriber(odom_topic, PoseWithCovariance, self._pose_cov_cb, queue_size=1)
        else:
            rospy.Subscriber(odom_topic, Odometry, self._odom_cb, queue_size=1)

        rospy.Subscriber(
            rospy.get_param("~speed_topic", topics.get("speed", "/fsds/gss")),
            TwistWithCovarianceStamped,
            self._gss_cb,
            queue_size=1,
        )
        rospy.Subscriber(
            rospy.get_param("~imu_topic", topics.get("imu", "/fsds/imu")),
            Imu,
            self._imu_cb,
            queue_size=1,
        )
        rospy.Subscriber(
            rospy.get_param("~local_path_topic", topics.get("local_path", "/local_path")),
            RosPath,
            self._local_path_cb,
            queue_size=1,
        )
        rospy.Subscriber(
            rospy.get_param("~global_path_topic", topics.get("global_path", "/trajectory")),
            RosPath,
            self._global_path_cb,
            queue_size=1,
        )
        rospy.Subscriber(
            rospy.get_param("~target_speed_topic", topics.get("target_speed", "/target_v")),
            Float32,
            self._target_v_cb,
            queue_size=1,
        )

    def _odom_cb(self, msg: Odometry) -> None:
        q = msg.pose.pose.orientation
        _, _, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
        with self._lock:
            self._x = msg.pose.pose.position.x
            self._y = msg.pose.pose.position.y
            self._yaw = yaw
            self._odom_ready = True

    def _pose_cov_cb(self, msg: PoseWithCovariance) -> None:
        q = msg.pose.orientation
        _, _, yaw = euler_from_quaternion([q.x, q.y, q.z, q.w])
        with self._lock:
            self._x = msg.pose.position.x
            self._y = msg.pose.position.y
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

    def _local_path_cb(self, msg: RosPath) -> None:
        if len(msg.poses) < 2:
            return
        xy = np.array([[p.pose.position.x, p.pose.position.y] for p in msg.poses], dtype=np.float64)
        with self._lock:
            self._local_path_xy = xy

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

    def step_once(self) -> None:
        with self._lock:
            if not self._odom_ready:
                return
            cx, cy, yaw = self._x, self._y, self._yaw
            speed, yaw_rate = self._speed, self._yaw_rate
            target_v = self._target_speed
            local_xy = self._local_path_xy
            gp = self._global_path
            profile = self._speed_profile

        if self.path_mode == "local":
            if local_xy is None:
                return
            world_local_path = local_xy
            cte_for_log = 0.0
            if gp is not None:
                idx, _, cte_for_log, _ = gp.project_frenet(cx, cy, yaw, hint_idx=self.hint_idx)
                self.hint_idx = idx
        else:
            if gp is None or profile is None:
                return
            idx, s_car, cte_for_log, _ = gp.project_frenet(cx, cy, yaw, hint_idx=self.hint_idx)
            self.hint_idx = idx
            target_v = float(profile[idx])
            world_local_path = self.local_gen.generate(
                global_path=gp,
                s_car=s_car,
                q_car=cte_for_log,
                car_yaw=yaw,
                path_yaw=float(gp.yaws[idx]),
                speed=speed,
                v_max=self.v_max,
                lane_offset=0.0,
            )

        # ---- Pure computation timer starts here (excludes ROS sleep!) ----
        t0 = time.perf_counter()

        local_raw, sampled_wp, path_len = resample_local_path(
            world_local_path,
            cx=cx,
            cy=cy,
            yaw=yaw,
            num_samples=self.num_obs_waypoints,
        )
        obs = self.obs_builder.build(
            current_speed=speed,
            target_speed=target_v,
            yaw_rate=yaw_rate,
            local_path_length=path_len,
            prev_lfd=self.prev_lfd,
            sampled_local_waypoints=sampled_wp,
        )
        lfd = self.policy.predict_lfd(obs, local_path_length=path_len, prev_lfd=self.prev_lfd, dt=self.dt)
        self.prev_lfd = lfd

        steering, _ = self.pp.compute_steering(local_raw, lfd)
        now = time.perf_counter()
        pid_dt = max(1e-3, now - self.last_pid_time)
        self.last_pid_time = now
        throttle, brake = self.pid.compute(target_v, speed, pid_dt)

        comp_ms = (time.perf_counter() - t0) * 1000.0
        # ---- Pure computation timer ends here ----

        cmd = ControlCommand()
        cmd.header.stamp = rospy.Time.now()
        cmd.header.frame_id = "FScar"
        cmd.throttle = throttle
        cmd.brake = brake
        cmd.steering = self.steering_sign * steering
        self.cmd_pub.publish(cmd)
        self.lfd_pub.publish(Float32(data=lfd))

        self.comp_times_ms.append(comp_ms)
        self.ctes.append(abs(cte_for_log))
        self.steerings.append(steering)
        self.speeds.append(speed)

        rospy.loginfo_throttle(
            1.0,
            "DRPP | v=%.2f/%.2f m/s | LFD=%.2f m | steer=%.3f rad | comp=%.3f ms",
            speed,
            target_v,
            lfd,
            steering,
            float(np.mean(self.comp_times_ms[-50:])),
        )

    def spin(self) -> None:
        rate = rospy.Rate(self.control_rate_hz)
        while not rospy.is_shutdown():
            self.step_once()
            rate.sleep()

        if self.comp_times_ms:
            rospy.loginfo(
                "DRPP Summary | steps=%d | avg_v=%.2f m/s | avg_cte=%.3f m | steer_std=%.4f | avg_comp=%.4f ms",
                len(self.comp_times_ms),
                float(np.mean(self.speeds)),
                float(np.mean(self.ctes)),
                float(np.std(self.steerings)),
                float(np.mean(self.comp_times_ms)),
            )


if __name__ == "__main__":
    try:
        FastDrppNode().spin()
    except rospy.ROSInterruptException:
        pass
