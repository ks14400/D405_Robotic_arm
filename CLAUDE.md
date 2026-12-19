# Fairino Vision: RealSense D405 refinement for lab pick and place

## What this project is

Add a wrist camera to an existing Fairino + ROS 2 + MoveIt 2 pick-and-place setup so the
robot can correct its final grasp/place pose. The trained pick-and-place behaviour already
exists. This repo only adds the "look, correct, then grasp/place" step.

Keep it simple: reuse existing ROS 2 packages and write only thin glue code for our setup.

## Current state (update as the repo grows)

Pre-ROS phase: perception is being developed on a Windows machine with the camera on a
desk; no ROS packages exist yet (create them under `src/` as milestones are reached).
What works today:

- `src/fv_perception/fv_perception/plate_localizer.py` — pure-CV SBS plate localizer
  (no ROS, no ML): depth-slice coarse detection above a RANSAC-fitted table plane,
  fixed-size gradient alignment, sub-pixel edge refinement, ray-plane metric
  measurement, cap-symmetry path for tall vial racks (20 ml), multi-plate target
  selection (nearest to expected position), derived grasp pose, size sanity gate
  (reject, never guess). Verified live on sd + 20 ml racks: ~0.2–1 mm size error,
  correct yaw/center, ~10 fps. Keep it ROS-free; `tools/plate_localizer.py` is a
  compatibility shim so desk tools import it unchanged.
- `src/fv_perception/` — ament_python ROS 2 package: `plate_localizer_node.py`
  (dry-run only: publishes plate/grasp PoseStamped + RViz markers + JSON status in
  the camera frame, never commands motion), launch file, README with topics/params.
  Written on Windows, not yet built on the robot PC (no ROS here) — frame math is
  unit-tested, colcon build + live topics are the robot-PC agent's job.
- `calibration/charuco_a4.pdf` — print-ready hand-eye board (ChArUco 7x5, square
  30 mm, marker 22 mm, DICT_5X5_100; detection round-trip verified). Generator:
  `tools/make_charuco_board.py`; usage + print checks in `calibration/README.md`.
- `tools/web_stream.py` — browser live view at http://localhost:8080 (run:
  `python tools/web_stream.py`): localizer overlay + color + depth MJPEG streams,
  `/pose` JSON (latest localizer result), snapshot capture of raw color + 16-bit depth
  into `data/captures/` (git-ignored). Note: when started as a Claude Code background
  task it gets killed under system memory pressure — run it in a separate terminal.
- `tools/check_camera.py` — ROS-free device check/preview. Portable RealSense exes are
  git-ignored; re-download from github.com/realsenseai/librealsense releases.
- `hardware/` — the user's SolidWorks mount (Part9 + cam_mount asm, 15° bend, ISO
  50-4-M6) and bracket spec. The mount is modeled in the arm repo (Ks_FR, branch
  `d405-camera-mount`): URDF macro, TCP shift, collision SRDF — not yet sim-validated.

Camera: D405 serial 262122272710, fw 5.15.1.55, color intrinsics fx=652.19 fy=651.12
ppx=631.58 ppy=348.80 @1280x720, depth scale 1e-4 m.

## Hardware

- Arm: Fairino FR-series cobot, ISO 9409-1-50-4-M6 tool flange (confirm on drawing)
- Gripper: DH-Robotics AG-145 (AG-105-145), linkage-type adaptive, 145 mm stroke,
  roughly 204 x 212 x 67 mm body. Fingertip height changes with opening (linkage arc):
  measure it and set the TCP for the grasp width actually used.
- Camera: Intel RealSense D405, eye-in-hand (wrist). Ideal range 7-50 cm, 87 x 58 deg FOV,
  RGB comes from the left depth imager (pixel-aligned with depth).
- Mount: ISO 50 sandwich ring between the robot flange and the gripper, with an arm holding
  the D405 on the gripper's thin (67 mm) side. Camera landscape, wide axis parallel to finger
  travel, tilted ~10-20 deg toward the gripper axis. Starting points: razr/cad-parts
  `robotics/ur5-camera-mount` (OpenSCAD, ISO 50) + the UMN RPM Lab D405 plate geometry
  (M3 holes at +/-10 mm). Print in PETG/ASA, later aluminium.
- Calibration board: ChArUco, glued to a rigid flat backing.

## Objects and tasks

1. Pick SBS well plates (127.76 x 85.48 mm, ~14.35 mm tall for standard plates) from a
   fixed deck of 8 positions.
2. Pick vials (size TBD) from racks (likely SBS footprint).
3. Place plates onto an AMR whose docking position has up to ~5 cm error (+ some rotation).

## Key design decisions (do not change without discussion)

- Plates and vials are often clear/glossy plastic or glass: **do not rely on stereo depth
  on them.** Use the RGB image to find outlines, and get 3D by intersecting pixel rays with
  the known surface height (deck height + object height). Use depth only as a
  presence/seating sanity check.
- Grasps are **fixed in the object frame** (taught once per object type). The camera only
  estimates the object frame (x, y, yaw, and z from known heights). No GraspNet.
- **Fixed deck:** no fiducials needed. Use taught poses + object-based correction
  (plate rectangle, vial cap circle).
- **AMR:** 2 AprilTags beside the AMR nest (never under the plate). Teach the place pose
  relative to the tags (`T_tag_place`). At runtime: `T_base_place = T_base_tag * T_tag_place`.
  Take the AMR snapshot **before** picking the plate, since a held plate blocks the view.
  AMR nest should have chamfered guides for the final 1-3 mm.
- Always capture at a fixed snapshot pose and fixed gripper opening (fingers open; closed
  fingers block the view). Mask the finger regions of the image.
- Every correction goes through sanity checks: size match to known dimensions, rectangularity,
  correction magnitude limits, detection confidence. On failure: re-look or abort, never guess.

## Software stack

- ROS 2 (distro: TODO confirm, assumed Humble) + MoveIt 2
- `realsense-ros` (enable aligned depth)
- `easy_handeye2` for eye-in-hand calibration (publishes the camera -> tool transform to TF)
- `apriltag_ros` (or `aruco_ros`) for AMR tags
- `yolo_ros` (Ultralytics, supports OBB and segmentation) for plate/vial detection;
  Grounding DINO + SAM as a no-training fallback
- Fairino `frcobot_ros2` + MoveIt 2 config (already in use)
- OpenCV for edge/line fitting, numpy, tf2

## Planned repo layout

```
fairino_vision/
  CLAUDE.md
  hardware/                    # bracket CAD (OpenSCAD/CadQuery), STL/STEP, measurements
  src/
    fv_bringup/                # launch: camera, TF publish of hand-eye result, nodes
    fv_calibration/            # easy_handeye2 launch + config, touch-test script
    fv_perception/
      plate_localizer          # RGB -> plate rectangle -> object pose in base_link
      vial_localizer           # cap circles + cap-top depth -> vial poses
      amr_nest_localizer       # AprilTags -> nest pose
    fv_correction/             # marker/object-relative taught poses -> corrected grasp/place pose
    fv_description/            # URDF/xacro additions: camera + bracket collision geometry
  config/                      # object dimensions table, snapshot poses, thresholds, finger masks
  data/                        # recorded bags/images for offline testing (git-ignored)
  tests/                       # offline tests on recorded images
```

## Plate localization algorithm (core)

1. Coarse: YOLO-OBB (or SAM mask + `cv2.minAreaRect`) -> ROI + approximate yaw.
2. Fine: edges in ROI -> RANSAC line fit per side -> intersect for 4 corners (subpixel).
3. 3D: ray-plane intersection of corner pixels with plane `z = deck_z + plate_height`.
4. Validate: side lengths within ~1 mm of the type's footprint, corners ~90 deg, offset from
   taught nest pose within limits. Optional: A1 chamfer for orientation.
5. Grasp pose = plate frame * taught `T_plate_grasp`; publish in `base_link`.

## Milestones

1. Camera streaming in ROS 2, bracket printed, camera + bracket in URDF.
2. Hand-eye calibration + touch test (< ~2 mm error).
3. Plate localizer working offline on recorded images, then live (publishes pose only).
4. Integrate the correction into the existing MoveIt pick (low speed, operator supervised).
5. AMR tag-based placing.
6. Vial localizer.

## Conventions

- Python for ROS nodes unless performance requires C++.
- All poses in metres/radians in ROS. Convert Fairino SDK units (likely mm/deg) at the boundary.
- Thresholds, object dimensions and snapshot poses live in `config/` YAML, never hard-coded.
- Perception code is ROS-free where possible (pure functions taking images + intrinsics) so it can
  be unit-tested on recorded data without hardware.
- Never command robot motion from a new node without a dry-run mode that only publishes/visualises
  the target pose in RViz.

## The existing arm stack (answers from `C:\AIMATX GIT KS\Ks_FR`)

The trained pick-and-place lives in the **Ks_FR repo** (github.com/ks14400/Ks_FR) —
read its CLAUDE.md and `docs/unchained-refit-handoff.md` before integrating. Facts
confirmed from it (2026-12-14):

- **ROS 2 Humble** on Linux, one colcon workspace `ros2_ws/`, MoveIt 2, ROS domain 42
  for the target cell. This Windows machine is for development/capture only.
- Target cell = **unchained**: FR16 + DH AG-145, 8-pocket wellplate holder
  (`stand_pos1..8`, pockets 128.0 x 86.0 mm) = our "fixed deck of 8 positions".
  (The PXRD cell, FR10, is separate — not the vision target for now.)
- Arm is fixed on a pedestal (yaw -135 deg, base plane 945 mm); the "table" at
  world (-0.4, -1.7), top 756 mm, is an **AMR stand-in** — the AMR comes to the arm,
  so no deck fiducials needed, as assumed.
- Object types: `96` well plates and vial racks `8ml`, `20ml`, `sd`; all share footprint
  127.9 x 85.5 mm. Grip widths/heights are AUTO per deck and plate type (aperture
  cubic, grip_center per rack type) — the vision correction must not fight these.
- Pick trigger: `ros2 run unchained_cell pick_place --source <marker> --target <marker>
  --plate-type <type>` (same script + `--hardware` + fr_bridge on the real arm).
- **Key integration point:** corrections already flow through a taught ledger,
  `unchained_ui/deck_calib.yaml` (dx/dy + drpy per deck, dz per plate type), filled
  today by a manual teach UI (unchained_ui, port 8420, with sanity guards >50 mm /
  >15 deg). The camera's job is to produce those same corrections automatically —
  per-run for the AMR, re-teach-grade for decks. Respect Ks_FR rule 7: never modify
  hardware-proven YAML in place, duplicate it.

## Open questions (fill in)

- Fairino FR16 flange drawing (centering bore diameter) — model confirmed, drawing not.
- AG-145 fingertip height open vs closed; fingertip design (flat + pins for plates, V-groove for vials):
- Plate/rack colours (clear/opaque) per type; deck surface colour (dark matte preferred):
- Which PC runs the cell (specs, spare USB3 port for the D405) and whether perception
  runs there or on a second machine:
- Exact AMR model and nest design (chamfered guides?):
