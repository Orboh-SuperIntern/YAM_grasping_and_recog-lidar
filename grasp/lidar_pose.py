"""Where the LiDAR is for this capture, robust to small bumps of its box (LiDAR plan, 2026-12-10, Sun). **Moves nothing.**

Sun (12-10): the LiDAR stays in its low box at the near-right corner of the table, and the merged view must stay right
when the box is bumped by a few mm and 1-3 deg (on 12-10 it turned 3 deg within 15 min of the calibration and slid
4 mm at 13:10). Corrected automatically up to about 10 deg; anything it cannot confirm leaves the LiDAR out (camera
only) with a message to recalibrate (grasp/tools/lidar_calib.py). Candidates, in this order, the first that passes
the camera check is used:

  1. "calibration scan": this scan aligned with the scan saved with the calibration, over the room outside the work
     area (grasp/lidar_track.py: ICP from the IMU's tilt, checked by the IMU, a few headings when that fails).
  2. "last good scan": the same against the last scan that passed every check (LAST_GOOD, kept on this machine
     only), for when the room has changed for good (furniture moved) and the calibration's scan no longer lines up.
  3. "calibration as is" and "last good as is": not moved since (the room changed beyond lining up, but the LiDAR
     did not).

Camera check (camera_check): on cells where the stand camera sees a flat surface (flat_cells: table or flat sheet,
3x3 neighbourhood of per-cell medians within FLAT_RANGE), the LiDAR's per-cell median height must match the camera's:
median offset within CHECK_MAX_OFFSET, and at least CHECK_MIN_AGREE of the cells within CHECK_AGREE of that offset.
On 12-10 a right pose gave -0.2 to -6.5 mm, a LiDAR left uncorrected after a 3 deg turn -24 to -36 mm. The check
does not judge tilt: a plane fitted to the differences came out 0.15-3.8 deg for poses known to be right (the flat
cells cluster near the LiDAR, where it reads up to 1 cm high), so tilt is the IMU's job (the room alignment checks it,
and an "as is" candidate needs the IMU to show no tilt change since its scan, IMU_MAX_DEG; without the IMU it is not
tried: on 12-10 the camera check alone let a 4 deg turn through in 6 of 90 trials). A wrong heading shows in
neither, which is what the room alignment is for: the one case left unchecked is a pure heading bump while the room
cannot be aligned at all. With fewer than CHECK_MIN_CELLS flat cells the camera check is skipped, and only a room
alignment (1 or 2) is then accepted, as "ok_unchecked".
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field

import numpy as np

from grasp import lidar_fuse as lf

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
LAST_GOOD = os.environ.get("GRASP_LIDAR_LAST_GOOD", os.path.join(REPO, "grasp", "runs", "lidar_track", "last_good.npz"))
FLAT_RANGE = 0.006          # a flat cell: the camera's medians in its 3x3 neighbourhood span at most this [m]
FLAT_MIN_N = 5              # camera points per cell
CHECK_MIN_CELLS = 150       # flat cells with LiDAR points needed for the check
CHECK_MAX_OFFSET = 0.010    # median LiDAR - camera on flat cells [m] (12-10: -0.2 to -6.5 mm right, -24 to -36 wrong)
CHECK_AGREE = 0.015         # a flat cell agrees when within this of the median offset [m] ...
CHECK_MIN_AGREE = 0.7       # ... and at least this share of them must
IMU_MAX_DEG = 0.6           # an "as is" candidate: the IMU's tilt change since its scan (as lidar_track.MAX_IMU_DEG)
LAST_GOOD_VOXEL = 0.01      # the saved scan is thinned to one point per cell of this size [m]
LAST_GOOD_MAX_CHAIN = 20    # a last-good scan aligned to a last-good scan ... this many times: recalibrate soon
REFUSED = "refused"


@dataclass
class Pose:
    T_base_lidar: np.ndarray
    status: str                       # "ok", "ok_unchecked" or "refused"
    source: str                       # which candidate (module docstring), "" when refused
    track: dict | None = None         # grasp/lidar_track.track's numbers for a room alignment
    check: dict | None = None         # camera_check's numbers
    chain: int = 0                    # 0 = from the calibration's scan, n = n last-good scans in between
    tried: list[str] = field(default_factory=list)   # "<candidate>: <why not>" for the ones that failed

    @property
    def ok(self) -> bool:
        return self.status != REFUSED

    def lines(self) -> list[str]:
        """Two short lines for the console and the pictures."""
        if self.tried == ["no LiDAR scan"]:
            return ["no LiDAR scan: camera only"]
        if not self.ok:
            return ["LiDAR NOT USED (camera only): no pose passes,", "recalibrate: " + "; ".join(self.tried)[:60]]
        t, c = self.track or {}, self.check or {}
        moved = f"turned {t['turn_deg']:.2f} deg, {1000 * t['shift_m']:.0f} mm" if t else "as it is"
        chk = (f"camera check ok: {c['offset_mm']:+.1f} mm, {c['agree']:.0%} of {c['cells']} flat cells agree"
               if c.get("ok") else "camera check skipped: " + c.get("why", ""))
        old = f" ({self.chain} last-good scans in between: recalibrate soon)" if self.chain > LAST_GOOD_MAX_CHAIN else ""
        return [f"LiDAR pose: {self.source}, {moved}{old}", chk]

    def as_dict(self) -> dict:
        tr = None if self.track is None else {k: (round(v, 4) if isinstance(v, float) else v)
                                              for k, v in self.track.items() if k not in ("T_base_lidar", "T_ref_now")}
        return {"status": self.status, "source": self.source, "track": tr, "check": self.check, "chain": self.chain,
                "tried": self.tried, "T_base_lidar": np.asarray(self.T_base_lidar).round(6).tolist()}


def flat_cells(cam_med: np.ndarray, cam_n: np.ndarray, area: np.ndarray, span: float = FLAT_RANGE,
               min_n: int = FLAT_MIN_N) -> np.ndarray:
    """Cells of the work area where the camera sees a flat, level-enough surface (3x3 medians within `span`)."""
    from scipy import ndimage
    ok = np.isfinite(cam_med)
    hi = ndimage.maximum_filter(np.where(ok, cam_med, np.inf), size=3, mode="constant", cval=np.inf)
    lo = ndimage.minimum_filter(np.where(ok, cam_med, -np.inf), size=3, mode="constant", cval=-np.inf)
    with np.errstate(invalid="ignore"):
        return area & ok & (cam_n >= min_n) & ((hi - lo) <= span)


def camera_check(T_base_lidar: np.ndarray, L: np.ndarray, cam_med: np.ndarray, flat: np.ndarray, lo: np.ndarray,
                 cell: float, n_t: np.ndarray, d_t: float, min_dist: float = lf.LIDAR_MIN_DIST) -> dict:
    """Does the LiDAR (points L, LiDAR frame) placed with T_base_lidar match the camera's height on its flat cells?
    Returns {"cells", "offset_mm", "agree", "spread_mm" (90th percentile off the offset), "ok": True / False / None
    (too few cells), "why"}."""
    Lb = L @ T_base_lidar[:3, :3].T + T_base_lidar[:3, 3]
    h = Lb @ n_t + d_t
    keep = (h > -0.05) & (h < 0.6) & lf.far_from_lidar(Lb, T_base_lidar[:3, 3], min_dist)
    lm = lf.cell_median(Lb[keep], h[keep], lo, flat.shape, cell)
    m = flat & np.isfinite(lm)
    n = int(m.sum())
    if n < CHECK_MIN_CELLS:
        return {"cells": n, "offset_mm": None, "agree": None, "spread_mm": None, "ok": None,
                "why": f"{n} flat cells seen by both, need {CHECK_MIN_CELLS}"}
    dz = (lm - cam_med)[m]
    off = float(np.median(dz))
    dev = np.abs(dz - off)
    agree = float(np.mean(dev <= CHECK_AGREE))
    bad = [w for w, b in ((f"offset {1000 * off:+.1f} mm", abs(off) > CHECK_MAX_OFFSET),
                          (f"only {agree:.0%} of the cells agree", agree < CHECK_MIN_AGREE)) if b]
    return {"cells": n, "offset_mm": round(1000 * off, 1), "agree": round(agree, 3),
            "spread_mm": round(1000 * float(np.percentile(dev, 90)), 1), "ok": not bad, "why": ", ".join(bad)}


def load_last_good(path: str = LAST_GOOD) -> dict | None:
    """The last scan that passed every check: {"points", "gravity", "T_base_lidar", "chain", "capture", "time"}."""
    if not path or not os.path.isfile(path):
        return None
    try:
        z = np.load(path, allow_pickle=False)
        return {"points": z["points"], "gravity": z["gravity"], "T_base_lidar": z["T_base_lidar"],
                "chain": int(z["chain"]), "capture": str(z["capture"]), "time": str(z["time"])}
    except (OSError, KeyError, ValueError) as e:
        print(f"[lidar-pose] ignoring the last-good scan {path}: {e}", flush=True)
        return None


def save_last_good(pose: Pose, L: np.ndarray, gravity, capture: str, path: str = LAST_GOOD) -> bool:
    """Keep this scan as the next fallback reference, only when the pose passed the camera check AND a room
    alignment with at least lidar_track.MIN_FITNESS (so a reference never comes from a doubtful pose)."""
    from grasp.lidar_track import MIN_FITNESS
    if not (pose.status == "ok" and pose.track and pose.track["fitness"] >= MIN_FITNESS and (pose.check or {}).get("ok")):
        return False
    q = np.floor(L / LAST_GOOD_VOXEL).astype(np.int64)
    _, first = np.unique(q, axis=0, return_index=True)
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp.npz"
    np.savez_compressed(tmp, points=L[np.sort(first)].astype(np.float32),
                        gravity=np.asarray(gravity if gravity is not None else [np.nan] * 3, float),
                        T_base_lidar=pose.T_base_lidar, chain=pose.chain, capture=capture,
                        time=time.strftime("%Y-%m-%d %H:%M:%S"))
    os.replace(tmp, path)
    return True


def estimate(L: np.ndarray, gravity, T_calib: np.ndarray, ref: dict | None, cam_med: np.ndarray, flat: np.ndarray,
             lo: np.ndarray, cell: float, n_t: np.ndarray, d_t: float, work_xy, last_good: dict | None = None,
             track_room: bool = True, min_dist: float = lf.LIDAR_MIN_DIST) -> Pose:
    """The LiDAR's pose for scan L (LiDAR frame, IMU gravity or None): the first candidate (module docstring) that
    passes the camera check, else status "refused" (keep the LiDAR out). ref = {"points", "gravity"} of the
    calibration's scan or None; work_xy = (lo, hi) base x/y box left out of the room alignment."""
    from grasp.lidar_track import TrackError, track
    table_z = -d_t / max(float(n_t[2]), 1e-6)
    g = lambda z: None if z is None else z.get("gravity")  # noqa: E731
    cands = []                                              # (name, pose fn -> (T, track dict | None), chain)
    if track_room and ref is not None:
        cands.append(("calibration scan", lambda: _tracked(track(ref["points"], L, T_calib, work_xy, table_z,
                                                                 g(ref), gravity)), 0))
    if track_room and last_good is not None:
        cands.append(("last good scan", lambda: _tracked(track(last_good["points"], L, last_good["T_base_lidar"],
                                                               work_xy, table_z, g(last_good), gravity)),
                      last_good["chain"] + 1))
    cands.append(("calibration as is", lambda: (T_calib, None), 0))
    if last_good is not None:
        cands.append(("last good as is", lambda: (last_good["T_base_lidar"], None), last_good["chain"]))
    tried = []
    for name, fn, chain in cands:
        try:
            T, tr = fn()
        except TrackError as e:
            tried.append(f"{name}: {e}")
            continue
        if tr is None:                                      # "as is": the IMU must show no tilt since that scan
            from grasp.lidar_track import imu_tilt_error
            imu = imu_tilt_error(np.eye(4), g(ref if name.startswith("calibration") else last_good), gravity)
            if imu is None or imu > IMU_MAX_DEG:
                tried.append(f"{name}: " + ("no IMU to confirm it" if imu is None else f"the IMU tilted {imu:.2f} deg"))
                continue
        chk = camera_check(T, L, cam_med, flat, lo, cell, n_t, d_t, min_dist)
        if chk["ok"] or (chk["ok"] is None and tr is not None):
            return Pose(T, "ok" if chk["ok"] else "ok_unchecked", name, tr, chk, chain, tried)
        tried.append(f"{name}: camera check {'failed: ' + chk['why'] if chk['ok'] is False else 'skipped'}")
    return Pose(np.asarray(T_calib), REFUSED, "", None, None, 0, tried)


def _tracked(tr: dict) -> tuple[np.ndarray, dict]:
    return tr["T_base_lidar"], tr
