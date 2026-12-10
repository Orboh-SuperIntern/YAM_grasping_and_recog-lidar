"""Camera + LiDAR top-down grids of the work area for one capture (LiDAR plan P2/P3, 2026-12-10, Sun). **Moves nothing.**

Shared by grasp/tools/lidar_overlay.py (the merged view and its pictures) and the sheet ridge picker (P3). From a
stand-camera depth frame and a LiDAR snapshot (LiDAR frame, with the IMU's gravity):

  - the table plane from the camera, near the calibration's table height and within 2 deg of level (12-10: with a
    tarp over most of the table, the biggest plane within 10 deg came out 7.4 deg tilted);
  - the work area: the white tape frame (grasp/sheet_frame.py), else GRASP_BAND, minus the folded arm;
  - the LiDAR's pose for this capture (grasp/lidar_pose.py: room alignment, checked against the camera). When no pose
    passes, the LiDAR is left out of the grids (camera only) and `lidar_ok` is False;
  - the grids (grasp/lidar_fuse.py) and the summary numbers.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

import numpy as np

from grasp import lidar_fuse as lf
from grasp import lidar_pose as lp

HOUSING = 0.25      # LiDAR points closer than this are its own housing / fixture [m]
BAND = (-0.05, 0.6)  # heights kept in the grids [m]


@dataclass
class View:
    lo: np.ndarray
    shape: tuple[int, int]
    cell: float
    poly: np.ndarray            # work area outline (base x, y)
    area: np.ndarray            # work area cells (bool grid)
    n_t: np.ndarray             # table plane: height = p @ n_t + d_t
    d_t: float
    tilt_deg: float             # table plane vs base z
    Cb: np.ndarray              # camera points (base) and their pixels (v, u)
    v: np.ndarray
    u: np.ndarray
    L: np.ndarray               # LiDAR points (LiDAR frame, housing removed) and intensity
    intensity: np.ndarray
    pose: lp.Pose
    T_bl: np.ndarray            # the pose used (the calibration when refused)
    cam: lf.CellStats
    lid: lf.CellStats           # empty when the LiDAR is left out
    f: dict                     # lidar_fuse.fuse
    cam_med: np.ndarray
    lid_med: np.ndarray
    flat: np.ndarray            # lidar_pose.flat_cells
    min_dist: float
    s: dict                     # summary numbers

    @property
    def lidar_ok(self) -> bool:
        return self.pose.ok

    def heights(self, p_base: np.ndarray) -> np.ndarray:
        return p_base @ self.n_t + self.d_t


def camera_points(depth_m: np.ndarray, K: np.ndarray, T_bc: np.ndarray):
    """Camera pixels with depth → base-frame points, and their pixel rows / columns."""
    v, u = np.nonzero(depth_m > 0)
    z = depth_m[v, u]
    Pc = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
    return Pc @ T_bc[:3, :3].T + T_bc[:3, 3], v, u


def table_plane(Cb: np.ndarray, table_z: float) -> tuple[np.ndarray, float, bool]:
    """(n, d, found): the camera's table plane near table_z, within 2 deg of level; else z = table_z."""
    from grasp import lidar_calib as lc
    near_t = np.abs(Cb[:, 2] - table_z) < 0.03
    pl = (lc.horizontal_plane(Cb[near_t], np.array([0, 0, 1.0]), np.random.default_rng(0), below=False,
                              max_tilt_deg=2.0) if near_t.sum() > 2000 else None)
    if pl is None:
        return np.array([0, 0, 1.0]), -table_z, False
    return pl[0] / np.linalg.norm(pl[0]), float(pl[1] / np.linalg.norm(pl[0])), True


def work_area(K: np.ndarray, T_bc: np.ndarray, table_z: float, cell: float, arm_radius: float):
    """(poly, lo, shape, area): the tape frame (else GRASP_BAND) on the table, as a grid minus the folded arm."""
    import cv2

    from grasp import sheet_frame
    if os.path.exists(sheet_frame.CONFIG):
        poly = sheet_frame.polygon_on_table(K, T_bc, table_z)
    else:
        x0, x1, y0, y1 = (float(s) for s in os.environ.get("GRASP_BAND", "-0.30,0.40,-0.50,-0.12").split(","))
        poly = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    lo, shape = lf.grid_for(poly, cell)
    area = np.zeros(shape, np.uint8)
    cv2.fillPoly(area, [np.round((poly - lo) / cell).astype(np.int32)], 1)
    xs = lo[0] + (np.arange(shape[1]) + 0.5) * cell
    ys = lo[1] + (np.arange(shape[0]) + 0.5) * cell
    return poly, lo, shape, (area > 0) & (np.hypot(xs[None, :], ys[:, None]) > arm_radius)


def build(depth_m: np.ndarray, K: np.ndarray, T_bc: np.ndarray, lidar: dict | None, calib_doc: dict | None,
          ref: dict | None,
          last_good: dict | None = None, cell: float = lf.CELL, arm_radius: float = 0.22,
          min_dist: float | None = None, track_room: bool = True, lidar_after: np.ndarray | None = None) -> View:
    """The grids for one capture. lidar = {"points", "intensity", "gravity" (may be missing)} in the LiDAR frame, or
    None for the camera alone; ref = the calibration's scan {"points", "gravity"} or None; lidar_after = a second
    LiDAR scan taken after the camera frame (LiDAR frame) for the moving-scene check."""
    min_dist = lf.LIDAR_MIN_DIST if min_dist is None else min_dist
    Cb, v, u = camera_points(depth_m, K, T_bc)
    calib_doc = calib_doc or {"T_base_lidar": np.eye(4).tolist()}
    lidar = lidar if lidar is not None else {"points": np.zeros((0, 3)), "no_lidar": True}
    pts = np.asarray(lidar["points"])
    keepL = np.linalg.norm(pts, axis=1) > HOUSING
    L = pts[keepL]
    inten = np.asarray(lidar["intensity"])[keepL] if "intensity" in lidar else np.zeros(len(L))
    gravity = lidar.get("gravity")
    table_z = float(calib_doc.get("table_z", os.environ.get("GRASP_FLOOR_Z", "0")))
    n_t, d_t, found = table_plane(Cb, table_z)
    if not found:
        print(f"[lidar-view] no table plane in the camera's points: heights from z = {table_z}", flush=True)
    tilt = float(np.degrees(np.arccos(np.clip(n_t[2], -1, 1))))
    poly, lo, shape, area = work_area(K, T_bc, -d_t / max(n_t[2], 1e-6), cell, arm_radius)

    hc = Cb @ n_t + d_t
    inb = (hc > BAND[0]) & (hc < BAND[1])
    cam = lf.cell_stats(Cb[inb], hc[inb], lo, shape, cell)
    cam_med = lf.cell_median(Cb[inb], hc[inb], lo, shape, cell)
    flat = lp.flat_cells(cam_med, cam.n, area)
    T_calib = np.array(calib_doc["T_base_lidar"])
    if lidar.get("no_lidar"):
        pose = lp.Pose(T_calib, lp.REFUSED, "", tried=["no LiDAR scan"])
    else:
        pose = lp.estimate(L, gravity, T_calib, ref, cam_med, flat, lo, cell, n_t, d_t,
                           (poly.min(0) - 0.10, poly.max(0) + 0.10), last_good=last_good, track_room=track_room,
                           min_dist=min_dist)
    T_bl = pose.T_base_lidar
    Lb = L @ T_bl[:3, :3].T + T_bl[:3, 3]
    hl = Lb @ n_t + d_t
    keep = (hl > BAND[0]) & (hl < BAND[1]) & lf.far_from_lidar(Lb, T_bl[:3, 3], min_dist)
    if not pose.ok:
        keep[:] = False                                   # camera only
    Lg, hg = Lb[keep], hl[keep]
    lid = lf.cell_stats(Lg, hg, lo, shape, cell, values=inten[keep])
    f = lf.fuse(cam, lid, lid_low_n=lf.low_count(Lg, hg, lo, shape, cell))
    lid_med = lf.cell_median(Lg, hg, lo, shape, cell)
    s = lf.summary(cam, lid, f, area, cam_med=cam_med, lid_med=lid_med)
    s["lidar_min_dist_m"] = min_dist
    s["lidar_ok"] = pose.ok
    s["pose"] = pose.as_dict()
    if lidar_after is not None and pose.ok:
        La = np.asarray(lidar_after)
        La = La[np.linalg.norm(La, axis=1) > HOUSING] @ T_bl[:3, :3].T + T_bl[:3, 3]
        La = La[lf.far_from_lidar(La, T_bl[:3, 3], min_dist)]
        ha = La @ n_t + d_t
        ina = (ha > BAND[0]) & (ha < BAND[1])
        s["scene_motion"] = lf.scene_motion(lid_med, lf.cell_median(La[ina], ha[ina], lo, shape, cell), area)
    return View(lo, shape, cell, poly, area, n_t, d_t, tilt, Cb, v, u, L, inten, pose, T_bl, cam, lid, f, cam_med,
                lid_med, flat, min_dist, s)


def sheet_cells(view: View, mask: np.ndarray) -> np.ndarray:
    """Work-area cells covered by the sheet: the camera pixels in `mask` (image-sized bool) binned, closed and filled."""
    from scipy import ndimage
    on = mask[view.v, view.u]
    sg = np.zeros(view.shape, bool)
    idx, _ = lf.cell_index(view.Cb[on, :2], view.lo, view.shape, view.cell)
    sg.flat[idx] = True
    return view.area & ndimage.binary_fill_holes(ndimage.binary_closing(sg, iterations=3))
