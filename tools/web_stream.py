"""Stream the D405 to a browser page (no ROS, no GUI toolkit).

Usage:
  python tools/web_stream.py [--port 8080] [--tol-mm 6.0]

Then open http://localhost:8080 — live plate localizer (detected SBS plate
with center/yaw/size overlay), color, colorized depth, camera info, a /pose
JSON endpoint with the latest localizer result, and a Save snapshot button
that writes <stamp>_color.png and <stamp>_depth.png (raw 16-bit, 0.1 mm/unit
on the D405) into data/captures/.
"""

import argparse
import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np
import pyrealsense2 as rs

from plate_localizer import (Intrinsics, PlateSpec, draw_overlay,
                             localize_plate)

DATA_DIR = Path(__file__).resolve().parent.parent / "data" / "captures"

PAGE = """<!DOCTYPE html>
<html>
<head>
<title>D405 stream</title>
<style>
  body { font-family: system-ui, sans-serif; background: #1b1b1f; color: #ddd;
         margin: 0; padding: 16px; }
  h1 { font-size: 1.1rem; margin: 0 0 8px; }
  #info { color: #9a9aa5; font-size: 0.85rem; margin-bottom: 12px; }
  .streams { display: flex; gap: 12px; flex-wrap: wrap; }
  .streams figure { margin: 0; }
  .streams img { max-width: 30vw; border: 1px solid #333; border-radius: 4px; }
  .streams .main img { max-width: 62vw; }
  #pose { font-size: 1rem; font-family: ui-monospace, monospace;
          margin-bottom: 10px; color: #e0a050; }
  figcaption { font-size: 0.8rem; color: #9a9aa5; padding-top: 4px; }
  button { margin-top: 12px; padding: 8px 16px; font-size: 1rem; border: 0;
           border-radius: 4px; background: #3b82f6; color: white; cursor: pointer; }
  button:active { background: #2563eb; }
  #msg { margin-left: 10px; color: #7cc77c; font-size: 0.9rem; }
</style>
</head>
<body>
<h1>RealSense D405 — live plate localizer</h1>
<div id="info">loading camera info…</div>
<div id="pose">localizer starting…</div>
<div class="streams">
  <figure class="main"><img src="/localize" alt="localizer"><figcaption>Plate localizer (green = PASS, orange = rejected)</figcaption></figure>
  <figure><img src="/color" alt="color"><figcaption>Color (left imager)</figcaption></figure>
  <figure><img src="/depth" alt="depth"><figcaption>Depth (colorized)</figcaption></figure>
</div>
<button onclick="snap()">Save snapshot</button><span id="msg"></span>
<script>
fetch('/info').then(r => r.json()).then(i => {
  document.getElementById('info').textContent =
    `${i.name}  serial ${i.serial}  fw ${i.firmware}  USB ${i.usb}  ` +
    `fx=${i.fx.toFixed(1)} fy=${i.fy.toFixed(1)}  depth unit ${i.depth_scale} m`;
});
setInterval(() => fetch('/pose').then(r => r.json()).then(p => {
  const el = document.getElementById('pose');
  if (p.found) {
    el.textContent =
      `PLATE ${p.size_mm[0].toFixed(1)} x ${p.size_mm[1].toFixed(1)} mm   ` +
      `center [mm] x=${(p.center_xyz_m[0]*1000).toFixed(1)} ` +
      `y=${(p.center_xyz_m[1]*1000).toFixed(1)} ` +
      `z=${(p.center_xyz_m[2]*1000).toFixed(1)}   ` +
      `yaw ${p.yaw_deg.toFixed(1)}°   ${p.ms.toFixed(0)} ms (${p.depth_source})` +
      (p.n_plates > 1 ? `   TARGET of ${p.n_plates} plates in view` : '') +
      (p.grasp ? `   grip ${p.grasp.grip_width_mm.toFixed(1)} mm` : '');
    el.style.color = '#7cc77c';
  } else {
    el.textContent = 'no plate: ' + (p.reason || '…');
    el.style.color = '#e0a050';
  }
}).catch(() => {}), 250);
function snap() {
  fetch('/snapshot', {method: 'POST'}).then(r => r.json()).then(j => {
    const m = document.getElementById('msg');
    m.textContent = j.saved ? 'saved ' + j.stamp : 'failed: ' + j.error;
    setTimeout(() => m.textContent = '', 4000);
  });
}
</script>
</body>
</html>
"""


class Camera:
    """Grabs frames on one thread; serves the latest to any number of clients."""

    def __init__(self):
        self.ctx = rs.context()
        if len(self.ctx.query_devices()) == 0:
            raise RuntimeError("No RealSense device found. Is it plugged in?")
        self.pipeline = rs.pipeline(self.ctx)
        config = rs.config()
        config.enable_stream(rs.stream.color, 1280, 720, rs.format.bgr8, 30)
        config.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
        self.profile = self.pipeline.start(config)
        self.align = rs.align(rs.stream.color)

        # Post-processing for the *displayed* depth only; snapshots save raw.
        # Temporal filter only: averages flicker over time without blurring
        # spatial edges (spatial filter / decimation smeared object outlines).
        self.to_disparity = rs.disparity_transform(True)
        self.temporal = rs.temporal_filter()
        self.to_depth = rs.disparity_transform(False)
        self.colorizer = rs.colorizer()

        dev = self.profile.get_device()
        intr = (self.profile.get_stream(rs.stream.color)
                .as_video_stream_profile().get_intrinsics())
        self.info = {
            "name": dev.get_info(rs.camera_info.name),
            "serial": dev.get_info(rs.camera_info.serial_number),
            "firmware": dev.get_info(rs.camera_info.firmware_version),
            "usb": dev.get_info(rs.camera_info.usb_type_descriptor),
            "fx": intr.fx, "fy": intr.fy, "ppx": intr.ppx, "ppy": intr.ppy,
            "width": intr.width, "height": intr.height,
            "depth_scale": dev.first_depth_sensor().get_depth_scale(),
        }

        self.lock = threading.Lock()
        self.color = None       # BGR uint8
        self.depth_raw = None   # uint16, camera depth units
        self.depth_vis = None   # BGR uint8 colorized
        self.frame_id = 0
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        while self.running:
            frames = self.align.process(self.pipeline.wait_for_frames())
            color = np.asanyarray(frames.get_color_frame().get_data()).copy()
            depth_frame = frames.get_depth_frame()
            depth_raw = np.asanyarray(depth_frame.get_data()).copy()
            filtered = self.to_disparity.process(depth_frame)
            filtered = self.temporal.process(filtered)
            filtered = self.to_depth.process(filtered)
            depth_vis = np.asanyarray(
                self.colorizer.colorize(filtered).get_data()).copy()
            with self.lock:
                self.color, self.depth_raw, self.depth_vis = color, depth_raw, depth_vis
                self.frame_id += 1

    def latest(self):
        with self.lock:
            return self.frame_id, self.color, self.depth_raw, self.depth_vis

    def stop(self):
        self.running = False
        self.thread.join(timeout=2)
        self.pipeline.stop()


class Localizer:
    """Runs the plate localizer on the newest frame, on its own thread."""

    def __init__(self, camera: "Camera", spec: PlateSpec):
        self.camera = camera
        self.spec = spec
        i = camera.info
        self.intr = Intrinsics(fx=i["fx"], fy=i["fy"], ppx=i["ppx"],
                               ppy=i["ppy"], width=i["width"],
                               height=i["height"])
        self.depth_scale = i["depth_scale"]
        self.lock = threading.Lock()
        self.result = {"found": False, "reason": "starting", "ms": 0.0}
        self.vis = None
        self.frame_id = 0
        self.running = True
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    def _loop(self):
        last = -1
        while self.running:
            fid, color, depth_raw, _ = self.camera.latest()
            if color is None or fid == last:
                time.sleep(0.005)
                continue
            last = fid
            res = localize_plate(color, depth_raw, self.depth_scale,
                                 self.intr, self.spec)
            vis = draw_overlay(color, res)
            with self.lock:
                self.result, self.vis, self.frame_id = res, vis, fid

    def latest(self):
        with self.lock:
            return self.frame_id, self.vis, self.result


CAMERA: Camera = None      # set in main()
LOCALIZER: Localizer = None  # set in main()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):  # keep the console quiet
        pass

    def _send(self, code, ctype, body):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/":
            self._send(200, "text/html; charset=utf-8", PAGE.encode())
        elif self.path == "/info":
            self._send(200, "application/json", json.dumps(CAMERA.info).encode())
        elif self.path == "/pose":
            _, _, result = LOCALIZER.latest()
            self._send(200, "application/json", json.dumps(result).encode())
        elif self.path in ("/color", "/depth", "/localize"):
            self._mjpeg(self.path[1:])
        else:
            self._send(404, "text/plain", b"not found")

    def do_POST(self):
        if self.path != "/snapshot":
            self._send(404, "text/plain", b"not found")
            return
        fid, color, depth_raw, _ = CAMERA.latest()
        if color is None:
            self._send(503, "application/json",
                       json.dumps({"saved": False, "error": "no frame yet"}).encode())
            return
        DATA_DIR.mkdir(parents=True, exist_ok=True)
        stamp = time.strftime("%Y%m%d_%H%M%S")
        cv2.imwrite(str(DATA_DIR / f"{stamp}_color.png"), color)
        cv2.imwrite(str(DATA_DIR / f"{stamp}_depth.png"), depth_raw)
        print(f"saved {stamp}_color.png / _depth.png in {DATA_DIR}")
        self._send(200, "application/json",
                   json.dumps({"saved": True, "stamp": stamp}).encode())

    def _mjpeg(self, which):
        self.send_response(200)
        self.send_header("Content-Type",
                         "multipart/x-mixed-replace; boundary=frame")
        self.end_headers()
        last_id = -1
        try:
            while True:
                if which == "localize":
                    fid, img, _ = LOCALIZER.latest()
                else:
                    fid, color, _, depth_vis = CAMERA.latest()
                    img = color if which == "color" else depth_vis
                if img is None or fid == last_id:
                    time.sleep(0.005)
                    continue
                last_id = fid
                ok, jpg = cv2.imencode(".jpg", img,
                                       [cv2.IMWRITE_JPEG_QUALITY, 75])
                if not ok:
                    continue
                self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\n"
                                 b"Content-Length: " + str(len(jpg)).encode()
                                 + b"\r\n\r\n")
                self.wfile.write(jpg.tobytes())
                self.wfile.write(b"\r\n")
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass  # client closed the tab


def main():
    global CAMERA, LOCALIZER
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--tol-mm", type=float, default=6.0,
                        help="size acceptance window vs SBS footprint")
    args = parser.parse_args()

    CAMERA = Camera()
    LOCALIZER = Localizer(CAMERA, PlateSpec(tol_mm=args.tol_mm))
    print(f"Camera: {CAMERA.info['name']} serial {CAMERA.info['serial']}")
    server = ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    print(f"Open http://localhost:{args.port}  (Ctrl+C to stop)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        CAMERA.stop()


if __name__ == "__main__":
    main()
