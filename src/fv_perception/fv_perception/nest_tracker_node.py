"""Nest tracker: ArUco markers on the instrument face -> camera-frame poses.

Dry-run perception node, same contract as plate_localizer_node: publishes
JSON status only, never commands motion. Consumers (pick_place --nest-track)
do the base-frame math, gating and correction on their side.

Markers: DICT_4X4_50, ids + physical size set by parameters. Default is the
vortex pos1 pair (ids 7 and 9, 50.0 mm) from calibration/vortex_marker_a4.png.
"""
import json

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String


class NestTracker(Node):
    def __init__(self):
        super().__init__("nest_tracker")
        self.declare_parameter("color_topic", "/camera/camera/color/image_raw")
        self.declare_parameter("info_topic", "/camera/camera/color/camera_info")
        self.declare_parameter("marker_ids", [7, 9])
        self.declare_parameter("marker_size_m", 0.050)
        self.declare_parameter("max_hz", 5.0)

        self.ids = [int(i) for i in self.get_parameter("marker_ids").value]
        self.size = float(self.get_parameter("marker_size_m").value)
        self.dict = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
        self.K = None
        self.D = None
        self.last = self.get_clock().now()
        self.period = 1.0 / float(self.get_parameter("max_hz").value)

        half = self.size / 2.0
        self.obj = np.array([[-half, half, 0], [half, half, 0],
                             [half, -half, 0], [-half, -half, 0]], np.float32)

        self.pub = self.create_publisher(String, "~/status", 10)
        self.create_subscription(
            Image, self.get_parameter("color_topic").value,
            self.on_image, qos_profile_sensor_data)
        self.create_subscription(
            CameraInfo, self.get_parameter("info_topic").value,
            self.on_info, qos_profile_sensor_data)
        self.get_logger().info(
            f"nest_tracker up: ids {self.ids}, {self.size*1000:.0f}mm markers")

    def on_info(self, m):
        self.K = np.array(m.k).reshape(3, 3)
        self.D = np.array(m.d)

    def on_image(self, m):
        now = self.get_clock().now()
        if (now - self.last).nanoseconds * 1e-9 < self.period or self.K is None:
            return
        self.last = now
        img = np.frombuffer(bytes(m.data), np.uint8).reshape(m.height, m.width, 3)
        gray = cv2.cvtColor(img, cv2.COLOR_RGB2GRAY)
        prm = cv2.aruco.DetectorParameters_create()
        # markers sit on dark glossy tape: the candidate quad locks onto
        # the white paper edge -> reads as inverted polarity (2026-12-25)
        prm.detectInvertedMarker = True
        corners, ids, _ = cv2.aruco.detectMarkers(gray, self.dict,
                                                  parameters=prm)
        out = {"found": False, "markers": {}, "frame_id": m.header.frame_id}
        if ids is not None:
            for c, mid in zip(corners, ids.ravel()):
                if int(mid) not in self.ids:
                    continue
                ok, rvec, tvec = cv2.solvePnP(
                    self.obj, c.reshape(4, 2).astype(np.float32),
                    self.K, self.D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                if not ok:
                    continue
                out["markers"][str(int(mid))] = {
                    "xyz": [float(v) for v in tvec.ravel()],
                    "rvec": [float(v) for v in rvec.ravel()],
                    "px": [float(v) for v in c.reshape(4, 2).mean(axis=0)]}
        out["found"] = len(out["markers"]) == len(self.ids)
        self.pub.publish(String(data=json.dumps(out)))


def main():
    rclpy.init()
    rclpy.spin(NestTracker())


if __name__ == "__main__":
    main()
