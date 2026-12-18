# D405 wrist-mount bracket — design spec (for SolidWorks)

Owner: Kshithij (SolidWorks). This file is the interface spec + agreed geometry.
Items marked **VERIFY** must be checked against the named drawing before metal
(fine to print PETG from them as-is).

## Concept (agreed 2026-12-14)

Sandwich ring between the FR16 tool flange and the AG-145 gripper, with an arm
down the gripper's thin (67 mm) side carrying the D405:

- Camera **landscape**, wide (87°) axis parallel to **finger travel** (gripper X).
- Optical axis **pitched 15° toward the tool axis** (derivation below).
- Rigidity beats adjustability: fixed angle, re-print to change it. Any flex
  invalidates hand-eye calibration.

## Robot-side interface: FR16 tool flange, ISO 9409-1-50-4-M6

- 4× M6 on a Ø50 mm pitch circle, 90° apart.
- 1× Ø6 dowel/locating pin on the same Ø50 PCD.
- Centering spigot Ø31.5 H7 (typ. ~6 mm deep). **VERIFY** diameter/depth and
  dowel position against the Fairino FR16 flange drawing (still an open question).

## Gripper-side interface: AG-145 base

- Same ISO 9409-1-50-4-M6 pattern; gripper has 4× Ø6.5 through-holes with
  Ø12.5 counterbores 4.2 mm deep (per AG-105-145 datasheet — **VERIFY** against
  the DH drawing/STEP).
- Body envelope 203.9 × 212.3 × 67 mm; finger travel along the 203.9 axis.
- Full-open true pad gap = 148.7 mm (FK-calibrated, from Ks_FR).

## Ring design notes

- Thickness ~12 mm (enough for M6 thread engagement ≥ 8 mm or press-in inserts).
- Bottom face: 4× Ø6.5 counterbored through-holes to bolt ring onto the robot
  flange, **clocked 45°** from the top face's 4× M6 threaded holes for the gripper.
- Replicate the dowel: Ø6 hole in bottom face and Ø6 pin/hole top face at the
  SAME angular position, so gripper clocking vs the robot is unchanged
  (taught yaw conventions in Ks_FR depend on it).
- Gripper mounting screws: original length + ring thickness.
- **Consequence**: tool gets ~12 mm longer. Must be added to the URDF (gripper
  origin insert block in `dh_ag145_macro.xacro`) — not silently absorbed in the
  teach ledger. Follow Ks_FR rule 7 (duplicate hardware-proven configs).

## Camera-side interface: RealSense D405

- Body 42 × 42 × 23 mm. Mounting: 2× M3 at ±10 mm about center (the UMN RPM Lab
  mount uses these). **VERIFY** thread depth and face (rear vs bottom) + tripod
  boss location against the D405 datasheet mechanical drawing before modeling.
  Max screw penetration matters — short screws only.
- No official CAD from RealSense; datasheet drawings are authoritative.
  GrabCAD has unofficial models (check dims against datasheet).
- USB-C connector: leave ≥ 30 mm cable bend room; route the cable up the arm
  toward the wrist, service loop at the ring.
- Glass side: nothing may protrude into the FOV (87° × 58°) — check fingers at
  FULL OPEN in the SolidWorks assembly, both finger positions.

## Camera placement (drives the 15°)

Frame: gripper/flange frame, Z along tool axis toward fingers, X = finger travel.

- Optical center target: ~55 mm off tool axis on the thin side (±Y; pick the
  side away from cable/dress pack), ~60 mm from flange face along Z.
  (33.5 half-body + ~10 bracket/clearance + 11.5 half-camera ≈ 55.)
- Grasp point (TCP) is ~143 mm from the gripper base along Z (Ks_FR URDF).
- Snapshot standoff S (fingertips→target) planned 120–250 mm. Centering the
  target needs pitch = atan(55 / (83 + S)) ≈ 11–17° over that range → **15°**.
- At 0° the target leaves the 58° vertical FOV (plate at 230 mm spans past the
  edge) — the tilt is required, not cosmetic.
- If your modeled camera position differs from (55, 60), recompute:
  pitch = atan(offset_y / (143 − z_cam + S)) at your chosen S, and tell Claude
  the final optical-center pose — it goes in the URDF and seeds hand-eye calib.

## Reference geometry available

- AG-145 meshes (the exact sim model):
  `C:\AIMATX GIT KS\Ks_FR\ros2_ws\src\unchained_cell\meshes\dh_ag145\*.STL`
- Prior art for the camera plate: UMN RPM Lab d405_wrist_mount (CadQuery,
  station 37 mm, 30° pitch on a Robotiq 2F-85):
  https://rpm-lab-umn.github.io/spark-data-collection/d405-wrist-camera-mount/
- AG-105-145 datasheet (flange + envelope):
  https://cdn.robotshop.com/rbm/fa7958c3-1c24-4759-ab50-8fbc7f818297/0/0ac975f2-c501-4e67-bf43-cb6ef6f72704/34151134_ag-105-145-servo-electric-gripper_dh-robotics_en.2407.pdf

## Deliverables back into this repo

- `hardware/` ← SLDPRT/SLDASM source + exported STEP and STL (print file).
- Final as-modeled numbers for: ring thickness, optical center (x, y, z) and
  pitch in the flange frame → needed for URDF + hand-eye initial guess.
