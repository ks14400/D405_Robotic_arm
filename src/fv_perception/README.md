# fv_perception

SBS well-plate localizer. Two layers:

- `fv_perception/plate_localizer.py` — the pure-CV, ROS-free core
  (RANSAC table plane, height slices, fixed-size edge alignment, sub-pixel
  corners, ray-plane measurement, cap-symmetry path for tall vial racks,
  multi-plate target selection, derived grasp). Desk-tested on Windows via
  the repo's `tools/web_stream.py`.
- `fv_perception/plate_localizer_node.py` — a thin **dry-run** ROS 2 node.
  It only publishes poses and RViz markers. **It never commands motion**,
  and nothing that consumes its output may move the robot without its own
  sanity gates (both repos' rule).

## Running on the robot PC (ROS 2 Humble)

```bash
# 1. put this repo's src/ on the workspace (clone or symlink), then
colcon build --packages-select fv_perception
source install/setup.bash

# 2. camera (aligned depth ON)
ros2 launch realsense2_camera rs_launch.py align_depth.enable:=true

# 3. localizer, dry-run
ros2 launch fv_perception plate_localizer.launch.py
```

Check topic names first with `ros2 topic list` — realsense-ros 4.x uses
`/camera/camera/...`, older releases `/camera/...`; override the
`*_topic` launch args to match.

## Topics (camera optical frame, frame_id from the color image)

| Topic | Type | Meaning |
|---|---|---|
| `~/plate_pose` | PoseStamped | target plate: origin top-face centre, +X long axis, +Y short axis, +Z out of the plate toward the camera |
| `~/grasp_pose` | PoseStamped | derived grasp: origin = TCP target (plate centre), +Z = approach INTO the plate, +Y = finger travel |
| `~/markers` | MarkerArray | RViz: plate box, TCP sphere, contact points, approach arrow, label |
| `~/status` | String | full localizer result as JSON every processed frame (found or not) |

In RViz set Fixed Frame to the camera frame (or add the camera TF first),
then add the MarkerArray and Pose displays.

## Parameters

- `depth_scale` (default `0.001`): metres per depth unit. realsense-ros
  publishes aligned depth in millimetres; the raw D405 SDK uses 1e-4 m
  units. **Verify with a ruler on first run** — if published z is off by
  10x, this is why.
- `tol_mm` (6.0): size acceptance window around the SBS footprint.
- `expected_px` ([0,0] = image centre): where the target plate is
  expected in the image; on the robot, project the taught pocket pose.
- `max_hz` (5.0): processing rate cap.

## What is deliberately NOT here

- No TF lookups, no base_link transforms: poses are in the camera frame
  until hand-eye calibration exists (easy_handeye2 + ChArUco board in
  `calibration/`). The grasp-frame-to-AG-145-tool-frame mapping is decided
  at integration, not baked in.
- No deck_calib.yaml writer, no motion. That correction consumer is a
  separate component with its own gates (magnitude limits, abort on
  failure).
