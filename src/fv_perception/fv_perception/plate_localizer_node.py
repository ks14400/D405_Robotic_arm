#!/usr/bin/env python3
"""Thin ROS 2 wrapper around plate_localizer — DRY-RUN ONLY.

Publishes, in the camera optical frame (frame_id of the color image):
  ~/plate_pose   geometry_msgs/PoseStamped    target plate pose
  ~/grasp_pose   geometry_msgs/PoseStamped    derived grasp pose
  ~/markers      visualization_msgs/MarkerArray   RViz visualisation
  ~/status       std_msgs/String              full localizer result as JSON

This node NEVER commands motion (repo rule: new nodes publish and
visualise only). The correction consumer is a separate, later component
that must apply its own sanity gates before any robot moves.

Frame conventions published here:
  plate frame: origin = plate centre on the TOP face;
               +X = long axis, +Y = short axis (finger travel),
               +Z = out of the top face, toward the camera.
  grasp frame: origin = TCP target (= plate centre);
               +Z = approach direction (INTO the plate top),
               +Y = finger travel axis, +X = Y x Z.
The mapping from the grasp frame to the actual AG-145 tool frame is
decided at integration time, after hand-eye calibration — do not bake it
in here.

Verify depth_scale on first use: realsense-ros publishes aligned depth as
16UC1 in millimetres (scale 0.001), while raw D405 SDK frames use 1e-4 m
units. The published z should match a ruler check; if it is off by 10x,
the scale is wrong.
"""

import json
import math

import numpy as np
import rclpy
from cv_bridge import CvBridge
from geometry_msgs.msg import Point, Pose, PoseStamped, Quaternion
from message_filters import ApproximateTimeSynchronizer, Subscriber
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from visualization_msgs.msg import Marker, MarkerArray

from fv_perception.plate_localizer import (Intrinsics, PlateSpec,
                                           localize_plate)


def _quat_from_matrix(m):
    """3x3 rotation matrix (columns = frame axes) -> Quaternion msg."""
    t = float(m[0, 0] + m[1, 1] + m[2, 2])
    if t > 0.0:
        s = math.sqrt(t + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    return Quaternion(x=float(x), y=float(y), z=float(z), w=float(w))


def _pose(origin, rot_cols):
    p = Pose()
    p.position = Point(x=float(origin[0]), y=float(origin[1]),
                       z=float(origin[2]))
    p.orientation = _quat_from_matrix(rot_cols)
    return p


def _frames_from_result(result):
    """(plate_pose, grasp_pose) as Pose msgs, camera frame, or None.

    Axes come from the measured geometry: plate up = -table normal,
    finger travel = the contact-to-contact direction.
    """
    g = result.get("grasp")
    if not g:
        return None
    centre = np.asarray(result["center_xyz_m"], np.float64)
    c0, c1 = (np.asarray(p, np.float64) for p in g["contacts_xyz_m"])

    n = np.asarray(result.get("plane_n", [0.0, 0.0, 1.0]), np.float64)
    z_up = -n / np.linalg.norm(n)          # out of the plate top
    y_s = c1 - c0                          # short axis / finger travel
    y_s -= y_s.dot(z_up) * z_up            # keep it in the plate plane
    norm = np.linalg.norm(y_s)
    if norm < 1e-9:
        return None
    y_s /= norm
    x_l = np.cross(y_s, z_up)              # long axis, right-handed

    plate_rot = np.column_stack([x_l, y_s, z_up])
    z_app = -z_up                          # approach INTO the plate top
    grasp_rot = np.column_stack([np.cross(y_s, z_app), y_s, z_app])
    return _pose(centre, plate_rot), _pose(centre, grasp_rot)


class PlateLocalizerNode(Node):

    def __init__(self):
        super().__init__("plate_localizer")
        self.declare_parameter("color_topic",
                               "/camera/camera/color/image_raw")
        self.declare_parameter("depth_topic",
                               "/camera/camera/aligned_depth_to_color/"
                               "image_raw")
        self.declare_parameter("info_topic",
                               "/camera/camera/color/camera_info")
        self.declare_parameter("depth_scale", 0.001)
        self.declare_parameter("tol_mm", 6.0)
        self.declare_parameter("expected_px", [0.0, 0.0])  # 0,0 = img centre
        self.declare_parameter("max_hz", 5.0)

        p = self.get_parameter
        self._depth_scale = float(p("depth_scale").value)
        self._spec = PlateSpec(tol_mm=float(p("tol_mm").value))
        exp = [float(v) for v in p("expected_px").value]
        self._expected = tuple(exp) if exp != [0.0, 0.0] else None
        self._min_period = 1.0 / max(float(p("max_hz").value), 0.1)

        self._bridge = CvBridge()
        self._intr = None
        self._last_t = 0.0

        self.pub_plate = self.create_publisher(PoseStamped, "~/plate_pose", 5)
        self.pub_grasp = self.create_publisher(PoseStamped, "~/grasp_pose", 5)
        self.pub_mark = self.create_publisher(MarkerArray, "~/markers", 5)
        self.pub_stat = self.create_publisher(String, "~/status", 5)

        self.create_subscription(CameraInfo, str(p("info_topic").value),
                                 self._on_info, qos_profile_sensor_data)
        subs = [Subscriber(self, Image, str(p("color_topic").value),
                           qos_profile=qos_profile_sensor_data),
                Subscriber(self, Image, str(p("depth_topic").value),
                           qos_profile=qos_profile_sensor_data)]
        self._sync = ApproximateTimeSynchronizer(subs, queue_size=5,
                                                 slop=0.05)
        self._sync.registerCallback(self._on_frames)
        self.get_logger().info(
            "plate_localizer up (DRY RUN: publishes poses/markers only, "
            "never commands motion)")

    def _on_info(self, msg: CameraInfo):
        if self._intr is None:
            self._intr = Intrinsics(fx=msg.k[0], fy=msg.k[4], ppx=msg.k[2],
                                    ppy=msg.k[5], width=msg.width,
                                    height=msg.height)
            self.get_logger().info(
                f"intrinsics: fx={msg.k[0]:.1f} fy={msg.k[4]:.1f} "
                f"{msg.width}x{msg.height}")

    def _on_frames(self, color_msg: Image, depth_msg: Image):
        if self._intr is None:
            self.get_logger().warning("waiting for CameraInfo",
                                      throttle_duration_sec=5.0)
            return
        now = self.get_clock().now().nanoseconds * 1e-9
        if now - self._last_t < self._min_period:
            return
        self._last_t = now

        color = self._bridge.imgmsg_to_cv2(color_msg,
                                           desired_encoding="bgr8")
        depth = self._bridge.imgmsg_to_cv2(depth_msg)
        if depth.dtype != np.uint16:
            depth = depth.astype(np.uint16)

        result = localize_plate(color, depth, self._depth_scale, self._intr,
                                self._spec, expected_px=self._expected)

        self.pub_stat.publish(String(data=json.dumps(result)))
        header = color_msg.header

        if not result.get("found"):
            wipe = Marker()
            wipe.header = header
            wipe.action = Marker.DELETEALL
            self.pub_mark.publish(MarkerArray(markers=[wipe]))
            self.get_logger().info(
                f"no plate: {result.get('reason')}",
                throttle_duration_sec=2.0)
            return

        frames = _frames_from_result(result)
        if frames is None:
            return
        plate_pose, grasp_pose = frames

        ps = PoseStamped()
        ps.header = header
        ps.pose = plate_pose
        self.pub_plate.publish(ps)
        gs = PoseStamped()
        gs.header = header
        gs.pose = grasp_pose
        self.pub_grasp.publish(gs)
        self.pub_mark.publish(self._markers(header, result, plate_pose,
                                            grasp_pose))
        g = result["grasp"]
        self.get_logger().info(
            f"plate {result['size_mm'][0]:.1f}x{result['size_mm'][1]:.1f} mm"
            f" z={result['center_xyz_m'][2]*1000:.0f} mm"
            f" yaw={result['yaw_deg']:+.1f} deg"
            f" grip={g['grip_width_mm']:.1f} mm"
            f" [{result['depth_source']}]",
            throttle_duration_sec=2.0)

    def _markers(self, header, result, plate_pose, grasp_pose):
        arr = MarkerArray()
        life = rclpy.duration.Duration(seconds=1.0).to_msg()

        def mk(mid, mtype):
            m = Marker()
            m.header = header
            m.ns = "plate_localizer"
            m.id = mid
            m.type = mtype
            m.action = Marker.ADD
            m.lifetime = life
            return m

        # plate volume (origin is the top face: shift half a height down)
        length, width = (s / 1000.0 for s in result["size_mm"])
        h = self._spec.height_mm / 1000.0
        box = mk(0, Marker.CUBE)
        box.pose = Pose()
        box.pose.orientation = plate_pose.orientation
        q = plate_pose.orientation
        # z column of the plate rotation = plate up
        zx = 2.0 * (q.x * q.z + q.w * q.y)
        zy = 2.0 * (q.y * q.z - q.w * q.x)
        zz = 1.0 - 2.0 * (q.x * q.x + q.y * q.y)
        box.pose.position.x = plate_pose.position.x - 0.5 * h * zx
        box.pose.position.y = plate_pose.position.y - 0.5 * h * zy
        box.pose.position.z = plate_pose.position.z - 0.5 * h * zz
        box.scale.x, box.scale.y, box.scale.z = length, width, h
        box.color.r, box.color.g, box.color.b, box.color.a = (
            0.3, 0.86, 0.3, 0.45)
        arr.markers.append(box)

        # TCP target
        tcp = mk(1, Marker.SPHERE)
        tcp.pose = grasp_pose
        tcp.scale.x = tcp.scale.y = tcp.scale.z = 0.012
        tcp.color.r, tcp.color.g, tcp.color.b, tcp.color.a = (
            1.0, 0.84, 0.0, 0.9)
        arr.markers.append(tcp)

        # finger contact points
        for i, c in enumerate(result["grasp"]["contacts_xyz_m"]):
            pad = mk(2 + i, Marker.SPHERE)
            pad.pose.position = Point(x=float(c[0]), y=float(c[1]),
                                      z=float(c[2]))
            pad.pose.orientation.w = 1.0
            pad.scale.x = pad.scale.y = pad.scale.z = 0.009
            pad.color.r, pad.color.g, pad.color.b, pad.color.a = (
                1.0, 0.84, 0.0, 0.9)
            arr.markers.append(pad)

        # approach arrow, pointing INTO the plate (grasp +Z)
        arrw = mk(4, Marker.ARROW)
        gq = grasp_pose.orientation
        ax = 2.0 * (gq.x * gq.z + gq.w * gq.y)
        ay = 2.0 * (gq.y * gq.z - gq.w * gq.x)
        az = 1.0 - 2.0 * (gq.x * gq.x + gq.y * gq.y)
        tip = grasp_pose.position
        arrw.points = [Point(x=tip.x - 0.08 * ax, y=tip.y - 0.08 * ay,
                             z=tip.z - 0.08 * az),
                       Point(x=tip.x, y=tip.y, z=tip.z)]
        arrw.scale.x, arrw.scale.y, arrw.scale.z = 0.004, 0.009, 0.015
        arrw.color.r, arrw.color.g, arrw.color.b, arrw.color.a = (
            1.0, 0.84, 0.0, 0.9)
        arr.markers.append(arrw)

        # floating label
        txt = mk(5, Marker.TEXT_VIEW_FACING)
        txt.pose.position = Point(
            x=plate_pose.position.x, y=plate_pose.position.y,
            z=plate_pose.position.z - 0.04)
        txt.pose.orientation.w = 1.0
        txt.scale.z = 0.015
        g = result["grasp"]
        txt.text = (f"{result['size_mm'][0]:.1f}x{result['size_mm'][1]:.1f}"
                    f" grip {g['grip_width_mm']:.0f} mm"
                    f" [{result['depth_source']}]")
        txt.color.r = txt.color.g = txt.color.b = 1.0
        txt.color.a = 0.9
        arr.markers.append(txt)
        return arr


def main(args=None):
    rclpy.init(args=args)
    node = PlateLocalizerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
