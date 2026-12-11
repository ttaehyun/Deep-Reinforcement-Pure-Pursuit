#!/usr/bin/env python3
"""Publish a global track file to `/trajectory` (latched) via ROS parameter `~path_file`."""

from __future__ import annotations

import sys
from pathlib import Path

_PKG_SRC = Path(__file__).resolve().parents[1] / "src"
if str(_PKG_SRC) not in sys.path:
    sys.path.insert(0, str(_PKG_SRC))

import rospy
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Path as RosPath

from drpp.path_utils import load_waypoints_file


def build_path_msg(file_path: Path, frame_id: str = "map") -> RosPath:
    waypoints = load_waypoints_file(file_path)
    msg = RosPath()
    msg.header.frame_id = frame_id
    msg.header.stamp = rospy.Time.now()

    for x, y in waypoints:
        pose = PoseStamped()
        pose.header.frame_id = frame_id
        pose.header.stamp = msg.header.stamp
        pose.pose.position.x = float(x)
        pose.pose.position.y = float(y)
        pose.pose.position.z = 0.0
        pose.pose.orientation.w = 1.0
        msg.poses.append(pose)
    return msg


def main() -> None:
    rospy.init_node("global_path_publisher")
    pkg_root = Path(__file__).resolve().parents[1]
    default_file = str(pkg_root / "path" / "CompetitionTestMap2.txt")

    file_path = Path(rospy.get_param("~path_file", default_file))
    topic = str(rospy.get_param("~topic", "/trajectory"))
    frame_id = str(rospy.get_param("~frame_id", "map"))

    path_pub = rospy.Publisher(topic, RosPath, queue_size=1, latch=True)
    rospy.loginfo("Loading global path from '%s'", file_path)
    path_msg = build_path_msg(file_path, frame_id=frame_id)
    path_pub.publish(path_msg)
    rospy.loginfo("Published %d waypoints on '%s'", len(path_msg.poses), topic)
    rospy.spin()


if __name__ == "__main__":
    main()
