"""Live SBS well-plate localizer (pure CV, no ROS, no ML).

Per frame:
  1. Coarse: Canny edges -> contours -> plate-like rotated rectangle
     (area, aspect ratio ~1.49, rectangularity).
  2. Fine: for each of the 4 sides, find the gradient maximum along the
     edge normal at ~36 sample points (parabolic sub-pixel), robust-fit a
     line, intersect adjacent lines -> sub-pixel corners.
  3. Depth: median plate-top depth inside the shrunk quad; falls back to
     the table ring around the plate minus the plate height.
  4. Scale + validate: convert side lengths to mm with the intrinsics and
     depth; accept only if they match the SBS footprint within tol_mm.
  5. Output: center (x, y, z) in the camera frame [m], in-image yaw [deg],
     measured footprint [mm], checks, timing.

Pure functions over (color, depth, intrinsics) so this file can become the
core of a ROS node unchanged (CLAUDE.md convention: perception is ROS-free).
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class PlateSpec:
    length_mm: float = 127.76   # SBS footprint
    width_mm: float = 85.48
    height_mm: float = 14.35    # standard plate; used for the table-ring fallback
    tol_mm: float = 6.0         # size acceptance window


@dataclass
class Intrinsics:
    fx: float
    fy: float
    ppx: float
    ppy: float
    width: int
    height: int


MIN_AREA_PX = 4000            # ignore small blobs
ASPECT_RANGE = (1.20, 1.85)   # SBS is 1.494; wide to tolerate perspective skew
RECT_FILL_MIN = 0.70          # contour area / minAreaRect area
EDGE_SEARCH_PX = 10           # +/- search along the edge normal
EDGE_INNER_FRAC = 0.40        # prefer innermost edge >= this frac of row max
                              # (skirt fix: oblique views reveal the plate's
                              # outer wall beyond the top rim; argmax snapped
                              # to it and fattened the far side)
MIN_EDGE_POINTS = 10          # per side, else keep the coarse corner
MIN_EDGE_GRAD = 25.0          # reject weak gradient peaks
DEPTH_RANGE_M = (0.07, 0.60)  # D405 ideal range

# Depth-slice coarse stage
DS = 4                        # depth downsample factor for plane/slices
PLANE_ITERS = 120             # RANSAC iterations for the table plane
PLANE_TOL_M = 0.004           # inlier distance to plane
SLICE_MM = np.arange(4.0, 48.1, 3.0)  # heights above the table to scan
SLICE_HALF_MM = 2.5           # half-thickness of each height slice
COARSE_TOL_MM = 14.0          # loose size gate before refinement
SLICE_FILL_MIN = 0.30         # plate top minus well/vial cutouts


def _candidate_rects(gray):
    """Plate-like rotated rects, biggest first."""
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edges = cv2.Canny(blur, 40, 120)
    edges = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    rects = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < MIN_AREA_PX:
            continue
        rect = cv2.minAreaRect(c)
        rw, rh = rect[1]
        if min(rw, rh) < 20:
            continue
        aspect = max(rw, rh) / min(rw, rh)
        if not (ASPECT_RANGE[0] <= aspect <= ASPECT_RANGE[1]):
            continue
        if area / (rw * rh) < RECT_FILL_MIN:
            continue
        rects.append(rect)
    rects.sort(key=lambda r: r[1][0] * r[1][1], reverse=True)
    return rects


def _table_plane(pts):
    """RANSAC the dominant plane from an N x 3 point array.

    Returns (n, d) with unit normal n, n . p = d, and d > 0 (normal points
    away from the camera), or None.
    """
    if len(pts) < 100:
        return None
    rng = np.random.default_rng(0)
    if len(pts) > 6000:
        pts = pts[rng.choice(len(pts), 6000, replace=False)]
    idx = rng.integers(0, len(pts), (PLANE_ITERS, 3))
    p0, p1, p2 = pts[idx[:, 0]], pts[idx[:, 1]], pts[idx[:, 2]]
    normals = np.cross(p1 - p0, p2 - p0)
    norms = np.linalg.norm(normals, axis=1)
    ok = norms > 1e-9
    normals, p0, norms = normals[ok], p0[ok], norms[ok]
    if len(normals) == 0:
        return None
    normals /= norms[:, None]
    ds = np.einsum("ij,ij->i", normals, p0)
    dist = np.abs(pts @ normals.T - ds[None, :])        # N x iters
    counts = (dist < PLANE_TOL_M).sum(axis=0)
    best = int(counts.argmax())
    n, d = normals[best], float(ds[best])
    if d < 0:
        n, d = -n, -d
    return n, d


def _height_field(depth_raw, depth_scale, intr):
    """Table plane + per-pixel height above it, on the downsampled grid.

    Returns dict(x, y, z, height, plane) or None when depth is too sparse
    or no dominant plane exists. height is -1 on invalid pixels.
    """
    z_ds = depth_raw[::DS, ::DS].astype(np.float32) * depth_scale
    valid = (z_ds > DEPTH_RANGE_M[0]) & (z_ds < DEPTH_RANGE_M[1] + 0.3)
    if valid.mean() < 0.25:
        return None
    h_ds, w_ds = z_ds.shape
    us, vs = np.meshgrid(np.arange(w_ds, dtype=np.float32) * DS,
                         np.arange(h_ds, dtype=np.float32) * DS)
    x = (us - intr.ppx) / intr.fx * z_ds
    y = (vs - intr.ppy) / intr.fy * z_ds
    pts = np.stack([x[valid], y[valid], z_ds[valid]], axis=1)
    plane = _table_plane(pts)
    if plane is None:
        return None
    n, d = plane
    height = d - (x * n[0] + y * n[1] + z_ds * n[2])    # m above the table
    height[~valid] = -1.0
    return {"x": x, "y": y, "z": z_ds, "height": height, "plane": plane}


def _depth_slice_candidates(hf, intr, spec):
    """Coarse plate candidates from height slices above the table plane.

    Returns a list of dicts: rect (full-res minAreaRect), z (median plate-top
    depth in m), err (coarse size error in mm).
    """
    (n, d) = hf["plane"]
    height, z_ds = hf["height"], hf["z"]
    f = 0.5 * (intr.fx + intr.fy)
    cands = []
    for h0 in SLICE_MM:
        lo = (h0 - SLICE_HALF_MM) / 1000.0
        hi = (h0 + SLICE_HALF_MM) / 1000.0
        mask = ((height > lo) & (height < hi)).astype(np.uint8)
        if mask.sum() < 300:
            continue
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                np.ones((3, 3), np.uint8))
        ncomp, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        for i in range(1, ncomp):
            if stats[i, cv2.CC_STAT_AREA] < 300:
                continue
            ys, xs = np.nonzero(labels == i)
            comp = np.column_stack([xs, ys]).astype(np.float32)
            (cx, cy), (rw, rh), ang = cv2.minAreaRect(comp)
            if min(rw, rh) < 8:
                continue
            if stats[i, cv2.CC_STAT_AREA] / (rw * rh) < SLICE_FILL_MIN:
                continue
            z_med = float(np.median(z_ds[ys, xs]))
            mm_per_px = z_med * 1000.0 / f * DS
            long_mm = max(rw, rh) * mm_per_px
            short_mm = min(rw, rh) * mm_per_px
            err = max(abs(long_mm - spec.length_mm),
                      abs(short_mm - spec.width_mm))
            if err > COARSE_TOL_MM:
                continue
            rect = ((cx * DS, cy * DS), (rw * DS, rh * DS), ang)
            cands.append({"rect": rect, "z": z_med, "err": err,
                          "h0_mm": float(h0), "plane": (n, d)})
    # dedup near-identical centers across adjacent slices, best first
    cands.sort(key=lambda c: c["err"])
    kept = []
    for c in cands:
        if all(np.hypot(c["rect"][0][0] - k["rect"][0][0],
                        c["rect"][0][1] - k["rect"][0][1]) > 40
               for k in kept):
            kept.append(c)
    return kept[:5]


def _cap_grid_plate(hf, intr, spec):
    """Rack pose from the vial caps, for racks whose tall vials hide the
    plate outline (e.g. 20 ml vials).

    Finds disc-shaped cap tops in height slices (union over slices, deduped,
    topmost wins — tilted racks spread cap tops over a few mm), then uses
    the one property every SBS rack layout has, staggered ones included:
    the cap pattern is 180-deg symmetric about the plate centre. Pair
    midpoints vote for the symmetry centre; that centre IS the plate
    centre, and the pattern's principal axis is the plate's long axis.
    Sanity gate: >= 6 caps with mirror partners, pairing residual small,
    pattern extent inside the footprint. Sizes reported are the nominal
    footprint. Returns None when no such pattern exists.
    """
    n, d = hf["plane"]
    height, z_ds = hf["height"], hf["z"]
    f = 0.5 * (intr.fx + intr.fy)

    all_caps = []   # (px, p3), deduped union across slices
    for h0 in np.arange(120.0, 39.0, -4.0):
        mask = (np.abs(height - h0 / 1000.0) < 0.004).astype(np.uint8)
        if int(mask.sum()) < 80:
            continue
        # neighbouring caps touch at this resolution; erode to split them
        mask = cv2.erode(mask, np.ones((3, 3), np.uint8))
        ncomp, labels, stats, cents = cv2.connectedComponentsWithStats(mask, 8)
        caps = []
        for i in range(1, ncomp):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < 15:
                continue
            bw = int(stats[i, cv2.CC_STAT_WIDTH])
            bh = int(stats[i, cv2.CC_STAT_HEIGHT])
            if not (0.7 <= bw / bh <= 1.43):
                continue
            if area / (bw * bh) < 0.55:          # roughly disc-shaped
                continue
            ys, xs = np.nonzero(labels == i)
            z_med = float(np.median(z_ds[ys, xs]))
            if not (DEPTH_RANGE_M[0] <= z_med <= DEPTH_RANGE_M[1]):
                continue
            mmpp = z_med * 1000.0 / f * DS
            # +2 px compensates the splitting erosion
            diam = (2.0 * math.sqrt(area / math.pi) + 2.0) * mmpp
            if not (16.0 <= diam <= 44.0):
                continue
            u_px, v_px = float(cents[i][0]) * DS, float(cents[i][1]) * DS
            p3 = np.array([(u_px - intr.ppx) / intr.fx * z_med,
                           (v_px - intr.ppy) / intr.fy * z_med, z_med])
            caps.append(((u_px, v_px), p3, float(h0)))
        for c in caps:
            if all(np.linalg.norm(c[1] - k[1]) > 0.015 for k in all_caps):
                all_caps.append(c)
    if len(all_caps) < 6:
        return None
    caps = all_caps
    h_cap = float(np.median([c[2] for c in caps]))

    # 2D coordinates in the table plane (mm)
    n = np.asarray(n, np.float64)
    e1 = np.cross(n, [0.0, 0.0, 1.0])
    if np.linalg.norm(e1) < 1e-6:
        e1 = np.array([1.0, 0.0, 0.0])
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    pts3 = np.array([c[1] for c in caps])
    q = np.stack([pts3 @ e1, pts3 @ e2], axis=1) * 1000.0

    # Vote for the 180-deg symmetry centre with pair midpoints, then keep
    # the caps whose mirror partner exists. The centre is the plate centre.
    m = len(q)
    mids = np.array([(q[i] + q[j]) / 2.0
                     for i in range(m) for j in range(i + 1, m)])
    votes = (np.linalg.norm(mids[:, None, :] - mids[None, :, :], axis=2)
             < 5.0).sum(axis=1)
    seed = mids[int(votes.argmax())]
    centre = mids[np.linalg.norm(mids - seed, axis=1) < 5.0].mean(axis=0)
    mirrored = 2.0 * centre - q
    dist = np.linalg.norm(q[:, None, :] - mirrored[None, :, :], axis=2)
    partner = dist.argmin(axis=1)
    res = dist[np.arange(m), partner]
    paired = (res < 8.0) & (partner != np.arange(m))
    if paired.sum() < 6:
        return None
    qp = q[paired]
    cq = qp.mean(axis=0)             # plate centre, plane coords (mm)
    rms = float(np.sqrt((res[paired] ** 2).mean()))
    qc2 = qp - cq
    _, _, vt = np.linalg.svd(qc2, full_matrices=False)
    a2 = vt[0]                       # plate long axis
    b2 = np.array([-a2[1], a2[0]])
    t_span = float((qc2 @ a2).max() - (qc2 @ a2).min())
    s_span = float((qc2 @ b2).max() - (qc2 @ b2).min())
    if not (55.0 <= t_span <= spec.length_mm - 8.0):
        return None
    if not (18.0 <= s_span <= spec.width_mm - 10.0):
        return None

    # plate-top height: modal height inside the footprint, below the caps
    q1g = (hf["x"] * e1[0] + hf["y"] * e1[1] + z_ds * e1[2]) * 1000.0
    q2g = (hf["x"] * e2[0] + hf["y"] * e2[1] + z_ds * e2[2]) * 1000.0
    lt = (q1g - cq[0]) * a2[0] + (q2g - cq[1]) * a2[1]
    ls = (q1g - cq[0]) * b2[0] + (q2g - cq[1]) * b2[1]
    inrect = ((np.abs(lt) < spec.length_mm / 2 - 6)
              & (np.abs(ls) < spec.width_mm / 2 - 6)
              & (height > 0.004) & (height < (h_cap - 8.0) / 1000.0))
    h_plate = None
    hv = height[inrect] * 1000.0
    if len(hv) > 150:
        hist, edges = np.histogram(hv, bins=np.arange(4.0, h_cap - 7.9, 2.0))
        if hist.size and hist.max() > 100:
            k = int(hist.argmax())
            h_plate = float(0.5 * (edges[k] + edges[k + 1]))
    h_ref = h_plate if h_plate is not None else h_cap

    def on_plane(q1, q2, h_mm):
        return (e1 * (q1 / 1000.0) + e2 * (q2 / 1000.0)
                + n * (d - h_mm / 1000.0))

    center3 = on_plane(cq[0], cq[1], h_ref)
    hl, hw = spec.length_mm / 2.0, spec.width_mm / 2.0
    # corner order: sides 0-1 and 2-3 are the LONG pair (matches pair_a)
    corner_q = [cq - a2 * hl - b2 * hw, cq + a2 * hl - b2 * hw,
                cq + a2 * hl + b2 * hw, cq - a2 * hl + b2 * hw]
    corners3d = np.array([on_plane(p[0], p[1], h_ref) for p in corner_q])

    def project(p):
        return [float(p[0] / p[2] * intr.fx + intr.ppx),
                float(p[1] / p[2] * intr.fy + intr.ppy)]

    corners = np.array([project(p) for p in corners3d], np.float32)
    center_px = corners.mean(axis=0)
    v = (corners[1] - corners[0]) + (corners[2] - corners[3])
    yaw = math.degrees(math.atan2(float(v[1]), float(v[0])))
    yaw = (yaw + 90.0) % 180.0 - 90.0

    contacts_3d = [center3 - (corners3d[3] - corners3d[0]) / 2.0,
                   center3 + (corners3d[3] - corners3d[0]) / 2.0]
    contacts_px = [(corners[0] + corners[1]) / 2.0,
                   (corners[3] + corners[2]) / 2.0]
    grip_width = float(np.linalg.norm(contacts_3d[1] - contacts_3d[0])
                       * 1000.0)

    return {
        "found": True,
        "reason": "ok (cap grid)",
        "corners": [[float(a_), float(b_)] for a_, b_ in corners],
        "center_px": [float(center_px[0]), float(center_px[1])],
        "center_xyz_m": [float(center3[0]), float(center3[1]),
                         float(center3[2])],
        "yaw_deg": float(yaw),
        "size_mm": [spec.length_mm, spec.width_mm],   # nominal, not measured
        "depth_source": "cap_grid",
        "plane_n": [float(v) for v in n],
        "plane_d": float(d),
        "caps_px": [[float(c[0][0]), float(c[0][1])] for c in caps],
        "checks": {"size_ok": True, "n_caps": int(paired.sum()),
                   "sym_rms_mm": rms, "cap_height_mm": h_cap,
                   "plate_height_mm": h_plate},
        "grasp": {
            "center_px": [float(center_px[0]), float(center_px[1])],
            "center_xyz_m": [float(center3[0]), float(center3[1]),
                             float(center3[2])],
            "contacts_px": [[float(p[0]), float(p[1])] for p in contacts_px],
            "contacts_xyz_m": [[float(x_) for x_ in p] for p in contacts_3d],
            "grip_width_mm": grip_width,
            "finger_axis_deg": float((yaw + 180.0) % 180.0 - 90.0),
            "approach": "top-down, normal to plate plane",
        },
    }


def _intersect(l1, l2, fallback):
    x1, y1, vx1, vy1 = l1
    x2, y2, vx2, vy2 = l2
    a = np.array([[vx1, -vx2], [vy1, -vy2]], np.float64)
    b = np.array([x2 - x1, y2 - y1], np.float64)
    if abs(np.linalg.det(a)) < 1e-9:
        return fallback
    t = np.linalg.solve(a, b)[0]
    return np.array([x1 + t * vx1, y1 + t * vy1], np.float32)


def _rect_perimeter(center, size, angle_deg, n_per_side=24):
    """Sample points along a rotated rectangle's perimeter, (4*n, 2)."""
    rect = ((float(center[0]), float(center[1])),
            (float(size[0]), float(size[1])), float(angle_deg))
    box = cv2.boxPoints(rect)
    ts = np.linspace(0.06, 0.94, n_per_side, dtype=np.float32)[:, None]
    pts = [box[i][None, :] * (1 - ts) + box[(i + 1) % 4][None, :] * ts
           for i in range(4)]
    return np.concatenate(pts, axis=0)


def _fit_fixed_rect(mag, rect0, size_px):
    """Align a rectangle of KNOWN pixel size to the gradient image.

    Searches translation and rotation around rect0 (size is fixed), scoring
    total gradient magnitude along the perimeter. Returns a minAreaRect-style
    tuple with the fixed size.
    """
    h, w = mag.shape
    (cx, cy), (rw0, rh0), ang = rect0
    # keep the long axis where the coarse rect put it
    if (rw0 >= rh0) != (size_px[0] >= size_px[1]):
        size_px = (size_px[1], size_px[0])

    def score_grid(center, angle, dxs, dys):
        base = _rect_perimeter(center, size_px, angle)
        gx, gy = np.meshgrid(dxs, dys)
        shifts = np.stack([gx.ravel(), gy.ravel()], axis=1)  # S x 2
        pts = base[None, :, :] + shifts[:, None, :]          # S x P x 2
        xi = np.clip(np.rint(pts[..., 0]).astype(int), 0, w - 1)
        yi = np.clip(np.rint(pts[..., 1]).astype(int), 0, h - 1)
        scores = mag[yi, xi].sum(axis=1)
        k = int(scores.argmax())
        return center[0] + shifts[k, 0], center[1] + shifts[k, 1]

    best = (cx, cy, ang)
    for _ in range(2):
        cx0, cy0, a0 = best
        # translation, coarse then fine
        cx1, cy1 = score_grid((cx0, cy0), a0,
                              np.arange(-14, 15, 2.0), np.arange(-14, 15, 2.0))
        cx1, cy1 = score_grid((cx1, cy1), a0,
                              np.arange(-2, 2.1, 0.5), np.arange(-2, 2.1, 0.5))
        # Stay anchored to the DEPTH-derived candidate: a parallel off-plate
        # boundary (pocket/holder edge) can out-score the true rim ~20px
        # away and make the fit flip between two attractors frame-to-frame
        # (+-9mm bimodal centre jitter, hardware 2026-12-25). Depth cannot
        # see RGB boundaries, so its centre referees; gradients only
        # fine-tune within this radius.
        cx1 = float(np.clip(cx1, cx - 7.0, cx + 7.0))
        cy1 = float(np.clip(cy1, cy - 7.0, cy + 7.0))
        # rotation
        angs = a0 + np.arange(-5.0, 5.01, 0.5)
        scs = []
        for a in angs:
            p = _rect_perimeter((cx1, cy1), size_px, a)
            xi = np.clip(np.rint(p[:, 0]).astype(int), 0, w - 1)
            yi = np.clip(np.rint(p[:, 1]).astype(int), 0, h - 1)
            scs.append(mag[yi, xi].sum())
        best = (cx1, cy1, float(angs[int(np.argmax(scs))]))
    return ((best[0], best[1]), (float(size_px[0]), float(size_px[1])),
            best[2])


def _refine_corners(mag, rect, search_px=EDGE_SEARCH_PX):
    """Sub-pixel corners from gradient line fits along each side of rect."""
    h, w = mag.shape
    box = cv2.boxPoints(rect)  # 4 x 2
    offs = np.arange(-search_px, search_px + 1, dtype=np.float32)
    lines = []
    for i in range(4):
        p0, p1 = box[i], box[(i + 1) % 4]
        ts = np.linspace(0.08, 0.92, 36, dtype=np.float32)[:, None]
        base = p0[None, :] * (1 - ts) + p1[None, :] * ts       # 36 x 2
        d = p1 - p0
        n = np.array([-d[1], d[0]], np.float32)
        n /= (np.linalg.norm(n) + 1e-9)
        pts = base[:, None, :] + offs[None, :, None] * n[None, None, :]
        xi = np.clip(np.rint(pts[..., 0]).astype(int), 0, w - 1)
        yi = np.clip(np.rint(pts[..., 1]).astype(int), 0, h - 1)
        prof = mag[yi, xi]                                     # 36 x K
        # Innermost-prominent edge selection (not argmax): walk from the
        # plate's inside outward, take the first edge that reaches
        # EDGE_INNER_FRAC of that row's max. Picks the TOP RIM over the
        # outer skirt silhouette that parallax reveals on far sides
        # (one-sided +4..6mm fat short edge, hardware 2026-12-25).
        ctr = np.asarray(rect[0], np.float32)
        outward = 1.0 if float((base.mean(axis=0) - ctr) @ n) >= 0 else -1.0
        order = np.argsort(outward * offs)              # inside -> outside
        prof_o = prof[:, order]
        row_max = prof_o.max(axis=1, keepdims=True)
        prominent = prof_o >= np.maximum(row_max * EDGE_INNER_FRAC,
                                         float(MIN_EDGE_GRAD))
        first = prominent.argmax(axis=1)                # first hit, in->out
        k = order[first]
        has_edge = prominent.any(axis=1)
        rows = np.arange(len(k))
        use = (has_edge & (k > 0) & (k < len(offs) - 1)
               & (prof[rows, k] > MIN_EDGE_GRAD))
        if use.sum() < MIN_EDGE_POINTS:
            lines.append(None)
            continue
        km, rowm = k[use], rows[use]
        p_m, p_0, p_p = prof[rowm, km - 1], prof[rowm, km], prof[rowm, km + 1]
        denom = p_m - 2.0 * p_0 + p_p
        sub = np.where(np.abs(denom) > 1e-6, 0.5 * (p_m - p_p) / denom, 0.0)
        off_sub = offs[km] + np.clip(sub, -1.0, 1.0)
        edge_pts = base[use] + off_sub[:, None] * n[None, :]
        vx, vy, x0, y0 = cv2.fitLine(edge_pts.astype(np.float32),
                                     cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
        lines.append((float(x0), float(y0), float(vx), float(vy)))
    corners = []
    for i in range(4):
        la, lb = lines[i - 1], lines[i]  # sides meeting at box[i]
        if la is None or lb is None:
            corners.append(box[i])
        else:
            corners.append(_intersect(la, lb, fallback=box[i]))
    return np.array(corners, np.float32)


def _plate_depth(depth_raw, depth_scale, corners, spec):
    """(z meters, source) from plate top, or table ring minus plate height."""
    h, w = depth_raw.shape
    center = corners.mean(axis=0)
    inner = np.rint(center + (corners - center) * 0.65).astype(np.int32)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [inner], 255)
    npx = int((mask > 0).sum())
    vals = depth_raw[mask > 0]
    vals = vals[vals > 0]
    if npx > 0 and len(vals) > 50 and len(vals) / npx > 0.2:
        return float(np.median(vals)) * depth_scale, "plate_top"
    outer = np.rint(center + (corners - center) * 1.45).astype(np.int32)
    ring_in = np.rint(center + (corners - center) * 1.12).astype(np.int32)
    ring = np.zeros((h, w), np.uint8)
    cv2.fillPoly(ring, [outer], 255)
    cv2.fillPoly(ring, [ring_in], 0)
    vals2 = depth_raw[ring > 0]
    vals2 = vals2[vals2 > 0]
    if len(vals2) > 200:
        z = float(np.median(vals2)) * depth_scale - spec.height_mm / 1000.0
        return z, "table_ring"
    return None, "none"


def _measure_on_plane(corners_px, intr, n, d, h0_mm):
    """Intersect the 4 corner pixel rays with the plate-top plane.

    Returns (pair_a_mm, pair_b_mm, center_xyz_m) with pair_a = sides 0/2 and
    pair_b = sides 1/3 (same convention as the pixel path), or None when the
    geometry is degenerate. Removes perspective foreshortening: lengths are
    true distances on the plane, not image-scaled guesses.
    """
    d_top = d - h0_mm / 1000.0
    if d_top <= 0:
        return None
    rays = np.stack([(corners_px[:, 0] - intr.ppx) / intr.fx,
                     (corners_px[:, 1] - intr.ppy) / intr.fy,
                     np.ones(len(corners_px), np.float32)], axis=1)
    denom = rays @ np.asarray(n, np.float64)
    if np.any(np.abs(denom) < 1e-6):
        return None
    t = d_top / denom
    if np.any(t <= 0):
        return None
    pts = rays * t[:, None]  # 4 x 3, metres, camera frame
    sides = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1) * 1000.0
    pair_a = float(0.5 * (sides[0] + sides[2]))
    pair_b = float(0.5 * (sides[1] + sides[3]))
    return pair_a, pair_b, pts.mean(axis=0), pts


def localize_plate(color_bgr, depth_raw, depth_scale, intr: Intrinsics,
                   spec: PlateSpec = PlateSpec(), expected_px=None):
    """One frame in -> result dict out. Never raises on bad frames.

    Detects ALL SBS-size plates in view, then selects the TARGET: the one
    whose center is nearest expected_px (pixel coords). expected_px defaults
    to the image center; on the robot it comes from the taught pocket pose,
    so a neighbouring plate (>= one pocket pitch away) can never be chosen.
    The returned dict describes the target; other accepted plates are in
    "others", and "n_plates" counts all of them.
    """
    t0 = time.perf_counter()
    gray = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY)
    gray_f = gray.astype(np.float32)
    mag = cv2.magnitude(cv2.Sobel(gray_f, cv2.CV_32F, 1, 0, ksize=3),
                        cv2.Sobel(gray_f, cv2.CV_32F, 0, 1, ksize=3))

    # Coarse candidates: depth slices first (clutter-proof, color-blind),
    # then RGB contours (for clear plates where depth is too sparse).
    hf = _height_field(depth_raw, depth_scale, intr)
    cands = ([dict(c, src="depth_slice")
              for c in _depth_slice_candidates(hf, intr, spec)]
             if hf is not None else [])
    if not cands:
        cands = [{"rect": r, "z": None, "src": "rgb_contour"}
                 for r in _candidate_rects(gray)[:3]]

    f = 0.5 * (intr.fx + intr.fy)
    plates = []
    fail = {"found": False, "reason": "no plate-like rectangle"}
    for cand in cands[:8]:
        if "plane" in cand:
            # Align a rectangle of the KNOWN size to the gradients, then let
            # the free per-side fit measure around it, then go metric via
            # ray-plane intersection with the plate-top plane.
            mmpp = cand["z"] * 1000.0 / f
            size_px = (spec.length_mm / mmpp, spec.width_mm / mmpp)
            rect = _fit_fixed_rect(mag, cand["rect"], size_px)
            # Pose (centre/yaw/grasp) comes from the SPEC-SIZE fit: a
            # fixed-size rectangle cannot be fattened by a parallel
            # off-plate edge (a holder boundary next to one short side
            # pulled the free fit ~3mm and made it flap frame-to-frame,
            # hardware 2026-12-25). The free per-side refinement is kept
            # ONLY as the size diagnostic / acceptance gate.
            corners_fx = cv2.boxPoints(rect).astype(np.float32)
            corners = _refine_corners(mag, rect, search_px=4)
            n, d = cand["plane"]
            meas_sz = _measure_on_plane(corners, intr, n, d, cand["h0_mm"])
            meas_fx = _measure_on_plane(corners_fx, intr, n, d, cand["h0_mm"])
            if meas_sz is None or meas_fx is None:
                fail = {"found": False, "reason": "degenerate plane geometry",
                        "corners": corners.tolist()}
                continue
            pair_a, pair_b = meas_sz[0], meas_sz[1]
            _, _, center3d, corners3d = meas_fx
            corners = corners_fx  # pose outputs use the spec-size corners
            z = float(center3d[2])
            zsrc = "plane_ray"
            x, y = float(center3d[0]), float(center3d[1])
            plane_nd = (n, d)
        else:
            corners = _refine_corners(mag, cand["rect"])
            z, zsrc = _plate_depth(depth_raw, depth_scale, corners, spec)
            if z is None:
                fail = {"found": False, "reason": "no usable depth",
                        "corners": corners.tolist()}
                continue
            mm_per_px = z * 1000.0 / f
            sides = np.array([np.linalg.norm(corners[(i + 1) % 4]
                                             - corners[i])
                              for i in range(4)])
            pair_a = 0.5 * (sides[0] + sides[2]) * mm_per_px
            pair_b = 0.5 * (sides[1] + sides[3]) * mm_per_px
            center_px = corners.mean(axis=0)
            x = (float(center_px[0]) - intr.ppx) / intr.fx * z
            y = (float(center_px[1]) - intr.ppy) / intr.fy * z
            corners3d = np.stack([(corners[:, 0] - intr.ppx) / intr.fx * z,
                                  (corners[:, 1] - intr.ppy) / intr.fy * z,
                                  np.full(4, z)], axis=1)
            plane_nd = None  # no table plane on the RGB fallback path

        if not (DEPTH_RANGE_M[0] <= z <= DEPTH_RANGE_M[1]):
            fail = {"found": False, "reason": f"depth {z:.3f} m out of range",
                    "corners": corners.tolist()}
            continue

        long_mm = max(pair_a, pair_b)
        short_mm = min(pair_a, pair_b)
        if pair_a >= pair_b:
            v = (corners[1] - corners[0]) + (corners[2] - corners[3])
        else:
            v = (corners[2] - corners[1]) + (corners[3] - corners[0])
        yaw = math.degrees(math.atan2(float(v[1]), float(v[0])))
        yaw = (yaw + 90.0) % 180.0 - 90.0  # long axis is 180-deg symmetric

        err_l = abs(long_mm - spec.length_mm)
        err_w = abs(short_mm - spec.width_mm)
        if not (err_l <= spec.tol_mm and err_w <= spec.tol_mm):
            fail = {"found": False,
                    "reason": f"size mismatch {long_mm:.1f} x {short_mm:.1f} mm",
                    "corners": corners.tolist()}
            continue
        center_px = corners.mean(axis=0)

        # Grasp pose, derived (not searched): the AG-145 fingers close across
        # the two LONG faces, centred. Contacts = long-side midpoints; TCP
        # target = plate centre; finger travel axis = the short axis.
        if pair_a >= pair_b:
            long_sides = ((0, 1), (2, 3))   # sides 0/2 are the long pair
        else:
            long_sides = ((1, 2), (3, 0))
        contacts_px = [(corners[i] + corners[j]) / 2.0 for i, j in long_sides]
        contacts_3d = [(corners3d[i] + corners3d[j]) / 2.0
                       for i, j in long_sides]
        grip_width = float(np.linalg.norm(contacts_3d[0] - contacts_3d[1])
                           * 1000.0)
        fa = math.degrees(math.atan2(
            float(contacts_px[1][1] - contacts_px[0][1]),
            float(contacts_px[1][0] - contacts_px[0][0])))
        fa = (fa + 90.0) % 180.0 - 90.0

        plate = {
            "found": True,
            "reason": "ok",
            "corners": [[float(a), float(b)] for a, b in corners],
            "center_px": [float(center_px[0]), float(center_px[1])],
            "center_xyz_m": [x, y, z],
            "yaw_deg": float(yaw),
            "size_mm": [float(long_mm), float(short_mm)],
            "depth_source": zsrc,
            "checks": {"size_ok": True,
                       "err_long_mm": float(err_l),
                       "err_short_mm": float(err_w)},
            "grasp": {
                "center_px": [float(center_px[0]), float(center_px[1])],
                "center_xyz_m": [x, y, z],
                "contacts_px": [[float(p[0]), float(p[1])]
                                for p in contacts_px],
                "contacts_xyz_m": [[float(v) for v in p]
                                   for p in contacts_3d],
                "grip_width_mm": grip_width,
                "finger_axis_deg": float(fa),
                "approach": "top-down, normal to plate plane",
            },
        }
        if plane_nd is not None:
            # camera-frame table plane (n . p = d, n away from camera), so a
            # consumer can build the full 3D orientation, not just the yaw
            plate["plane_n"] = [float(v) for v in plane_nd[0]]
            plate["plane_d"] = float(plane_nd[1])
        # the same physical plate can reach here via two coarse candidates
        if all(math.hypot(plate["center_px"][0] - p["center_px"][0],
                          plate["center_px"][1] - p["center_px"][1]) > 30
               for p in plates):
            plates.append(plate)

    # No visible plate outline: try the vial-cap grid (tall vials, e.g. 20 ml,
    # hide the plate edges but their caps give the rack pose).
    if not plates and hf is not None:
        rack = _cap_grid_plate(hf, intr, spec)
        if rack is not None:
            plates.append(rack)

    if not plates:
        out = fail
        out["n_plates"] = 0
    else:
        exp = expected_px if expected_px is not None else \
            (intr.width / 2.0, intr.height / 2.0)
        plates.sort(key=lambda p: math.hypot(p["center_px"][0] - exp[0],
                                             p["center_px"][1] - exp[1]))
        out = dict(plates[0])
        out["n_plates"] = len(plates)
        out["expected_px"] = [float(exp[0]), float(exp[1])]
        out["others"] = [{k: p[k] for k in
                          ("corners", "center_px", "center_xyz_m",
                           "yaw_deg", "size_mm")}
                         for p in plates[1:]]
    out["ms"] = (time.perf_counter() - t0) * 1000.0
    return out


def draw_overlay(color_bgr, result):
    """Annotate a copy of the color frame with the localizer result."""
    img = color_bgr.copy()
    ok = bool(result.get("found"))
    colr = (80, 220, 80) if ok else (60, 140, 250)  # BGR: green / orange

    # non-target plates: dimmed grey outlines
    for p in result.get("others", []):
        pts = np.rint(np.array(p["corners"], np.float32)).astype(np.int32)
        cv2.polylines(img, [pts], True, (150, 150, 150), 2, cv2.LINE_AA)
        c = p["center_px"]
        cv2.putText(img, "other", (int(c[0]) - 24, int(c[1])),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (150, 150, 150), 1,
                    cv2.LINE_AA)

    # where the target is expected (image center on the desk demo)
    if "expected_px" in result:
        e = (int(round(result["expected_px"][0])),
             int(round(result["expected_px"][1])))
        cv2.circle(img, e, 10, (220, 220, 220), 1, cv2.LINE_AA)
        cv2.drawMarker(img, e, (220, 220, 220), cv2.MARKER_CROSS, 8, 1)

    if "corners" in result:
        pts = np.array(result["corners"], np.float32)
        cv2.polylines(img, [np.rint(pts).astype(np.int32)], True, colr, 2,
                      cv2.LINE_AA)
        if "center_px" in result:
            c = result["center_px"]
            ci = (int(round(c[0])), int(round(c[1])))
            cv2.drawMarker(img, ci, colr, cv2.MARKER_CROSS, 18, 2)
            yaw = math.radians(result.get("yaw_deg", 0.0))
            tip = (int(round(c[0] + 70 * math.cos(yaw))),
                   int(round(c[1] + 70 * math.sin(yaw))))
            cv2.arrowedLine(img, ci, tip, colr, 2, cv2.LINE_AA, tipLength=0.25)

    # cap-grid path: mark each detected vial cap
    for c in result.get("caps_px", []):
        cv2.circle(img, (int(round(c[0])), int(round(c[1]))), 12,
                   (200, 200, 120), 1, cv2.LINE_AA)

    # grasp pose for the target plate: finger pads, travel axis, TCP point
    g = result.get("grasp")
    if ok and g:
        colg = (0, 215, 255)  # BGR amber
        c0 = np.array(g["contacts_px"][0], np.float32)
        c1 = np.array(g["contacts_px"][1], np.float32)
        gc = (c0 + c1) / 2.0
        axis = c1 - c0
        span = float(np.linalg.norm(axis))
        if span > 2.0:
            u = axis / span                      # finger travel direction
            t = np.array([-u[1], u[0]])          # pad lies along the long face
            pad = 0.20 * span
            for c in (c0, c1):
                p1 = np.rint(c - t * pad).astype(int)
                p2 = np.rint(c + t * pad).astype(int)
                cv2.line(img, tuple(p1), tuple(p2), colg, 4, cv2.LINE_AA)
            cv2.line(img, tuple(np.rint(c0).astype(int)),
                     tuple(np.rint(c1).astype(int)), colg, 1, cv2.LINE_AA)
            cv2.circle(img, tuple(np.rint(gc).astype(int)), 6, colg, -1,
                       cv2.LINE_AA)
            cv2.putText(img, "grasp", tuple(np.rint(c0 + t * (pad + 6))
                                            .astype(int)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, colg, 1, cv2.LINE_AA)

    if ok:
        x, y, z = result["center_xyz_m"]
        length, width = result["size_mm"]
        n = result.get("n_plates", 1)
        tag = f"TARGET (of {n} plates)" if n > 1 else "PLATE"
        lines = [
            f"{tag} {length:.1f} x {width:.1f} mm   "
            f"[{result['depth_source']}]",
            f"x={x*1000:+.1f}  y={y*1000:+.1f}  z={z*1000:.1f} mm   "
            f"yaw={result['yaw_deg']:+.1f} deg   {result.get('ms', 0):.0f} ms",
        ]
        if result.get("grasp"):
            gr = result["grasp"]
            lines.append(
                f"GRASP grip={gr['grip_width_mm']:.1f} mm   "
                f"finger axis={gr['finger_axis_deg']:+.1f} deg   "
                f"TCP=plate centre, approach top-down")
        bg = (40, 120, 40)
    else:
        lines = [f"NO PLATE: {result.get('reason', '?')}   "
                 f"{result.get('ms', 0):.0f} ms"]
        bg = (30, 60, 160)

    pad, lh = 8, 24
    wmax = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)[0][0]
               for t in lines)
    cv2.rectangle(img, (0, 0), (wmax + 2 * pad, lh * len(lines) + pad), bg, -1)
    for i, t in enumerate(lines):
        cv2.putText(img, t, (pad, lh * (i + 1) - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1,
                    cv2.LINE_AA)
    return img
