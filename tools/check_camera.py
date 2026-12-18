"""Quick D405 sanity check and frame capture (no ROS).

Usage:
  python tools/check_camera.py            # print device info, show live preview (q to quit)
  python tools/check_camera.py --save     # also save color/depth snapshots into data/captures/
"""

import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "captures"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--save", action="store_true", help="save snapshots to data/captures/")
    args = parser.parse_args()

    ctx = rs.context()
    devices = ctx.query_devices()
    if len(devices) == 0:
        print("No RealSense device found. Check USB connection (USB 3 port recommended).")
        return 1

    for dev in devices:
        print(f"Device:   {dev.get_info(rs.camera_info.name)}")
        print(f"Serial:   {dev.get_info(rs.camera_info.serial_number)}")
        print(f"Firmware: {dev.get_info(rs.camera_info.firmware_version)}")
        print(f"USB type: {dev.get_info(rs.camera_info.usb_type_descriptor)}")

    pipeline = rs.pipeline(ctx)
    config = rs.config()
    config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
    config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
    profile = pipeline.start(config)

    # On the D405 the color stream comes from the left depth imager, so color and
    # depth share intrinsics; align anyway so this script also works on other models.
    align = rs.align(rs.stream.color)

    intr = profile.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    print(f"Color intrinsics: fx={intr.fx:.2f} fy={intr.fy:.2f} "
          f"ppx={intr.ppx:.2f} ppy={intr.ppy:.2f} ({intr.width}x{intr.height})")

    depth_scale = profile.get_device().first_depth_sensor().get_depth_scale()
    print(f"Depth scale: {depth_scale} m/unit")

    if args.save:
        DATA_DIR.mkdir(parents=True, exist_ok=True)

    print("Streaming. Press q to quit" + (", s to save a snapshot" if args.save else "") + ".")
    try:
        while True:
            frames = align.process(pipeline.wait_for_frames())
            color = np.asanyarray(frames.get_color_frame().get_data())
            depth = np.asanyarray(frames.get_depth_frame().get_data())

            depth_vis = cv2.applyColorMap(
                cv2.convertScaleAbs(depth, alpha=0.06), cv2.COLORMAP_JET)
            cv2.imshow("D405 color | depth", np.hstack((color, depth_vis)))

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            if key == ord("s") and args.save:
                stamp = time.strftime("%Y%m%d_%H%M%S")
                cv2.imwrite(str(DATA_DIR / f"{stamp}_color.png"), color)
                # 16-bit PNG keeps raw depth units for offline use.
                cv2.imwrite(str(DATA_DIR / f"{stamp}_depth.png"), depth)
                print(f"Saved {stamp}_color.png / _depth.png to {DATA_DIR}")
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    sys.exit(main())
