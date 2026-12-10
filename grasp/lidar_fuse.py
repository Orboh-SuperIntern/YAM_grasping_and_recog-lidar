"""Camera + LiDAR merged top-down view of the table (LiDAR plan step P2, 2026-12-10, Sun). **Moves nothing.**

Both clouds, in the arm's base frame (camera via T_base_cam.json, LiDAR via T_base_lidar.json), are binned into the
same top-down grid (rows = y, cols = x, like grasp/lidar_calib.grid). Heights are measured from the table plane fitted
to the camera's points, so a slightly tilted table doesn't show up as a slope. Per cell: the camera's top, the LiDAR's
top and bottom, the point counts and the mean LiDAR intensity. fuse() keeps the camera where it has data, fills its
holes from the LiDAR, and flags where the two disagree:
  - "higher": the LiDAR's top is more than `near` above the camera's (something the camera got wrong or missed);
  - "under":  the LiDAR has a point more than `under` below the camera's top (it sees under or beside a surface:
              a hollow fold, or simply an object's side);
  - "hollow": the camera sees only a raised surface in the cell, yet the LiDAR sees the table there: a layer over air
              (12-10 scene 4a3: a tarp roof open toward the LiDAR read as a solid 14 cm mound by the camera). Only
              cells at least `inset` cells inside the camera's raised region count, so the table beside an object's
              edge does not.
LiDAR points within LIDAR_MIN_DIST (horizontally) of the LiDAR are left out: there it reads 1-2 cm high even on the
bare table (12-10: +10..12 mm at 0.2-0.3 m, about 0 from 0.3 m).
Used by grasp/tools/lidar_overlay.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CELL = 0.01      # grid cell [m]; LiDAR points on the table are 1-2 cm apart
NEAR = 0.02      # camera and LiDAR tops agree within this [m] (LiDAR noise is about 1 cm)
UNDER = 0.03     # a LiDAR point this far below the camera's top counts as "under" [m]
RAISED = 0.01    # cells this high above the table count as sheet / object, not table [m]
LIDAR_MIN_DIST = 0.30     # LiDAR points closer than this to the LiDAR, horizontally, are left out [m]
TABLE_BAND = 0.015        # a LiDAR point this close to the table counts as "on the table" [m]
HOLLOW_TOP = 0.05         # "hollow": the camera's surface at least this high ...
HOLLOW_CAM_BOTTOM = 0.03  # ... nothing of the camera's lower than this in the cell ...
HOLLOW_MIN_N = 3          # ... and at least this many LiDAR points on the table there
HOLLOW_INSET = 1          # cells inside the camera's raised region

# fuse() source codes
NONE, CAMERA, LIDAR_FILL = 0, 1, 2


@dataclass
class CellStats:
    """Per-cell numbers of one cloud. top/bottom are NaN where n == 0."""
    n: np.ndarray
    top: np.ndarray
    bottom: np.ndarray
    value: np.ndarray    # mean of the per-point values (LiDAR intensity), NaN where n == 0 or no values


def grid_for(xy_poly: np.ndarray, cell: float = CELL, pad: float = 0.05) -> tuple[np.ndarray, tuple[int, int]]:
    """(lo, shape) of a grid covering a polygon / point set in base x, y [m] with `pad` around it."""
    lo = xy_poly.min(0) - pad
    shape = tuple(np.ceil((xy_poly.max(0) + pad - lo) / cell).astype(int)[::-1])
    return lo, shape


def cell_index(xy: np.ndarray, lo: np.ndarray, shape: tuple[int, int], cell: float = CELL):
    """(flat index into a rows=y, cols=x grid, mask of the points inside it)."""
    ij = np.floor((xy - lo) / cell).astype(int)
    ok = (ij[:, 0] >= 0) & (ij[:, 0] < shape[1]) & (ij[:, 1] >= 0) & (ij[:, 1] < shape[0])
    return ij[ok, 1] * shape[1] + ij[ok, 0], ok


def cell_stats(p: np.ndarray, h: np.ndarray, lo: np.ndarray, shape: tuple[int, int], cell: float = CELL,
               values: np.ndarray | None = None) -> CellStats:
    """Count, highest and lowest height and mean value of the points `p` (base, only x, y used) with heights `h`."""
    idx, ok = cell_index(p[:, :2], lo, shape, cell)
    h = h[ok]
    size = shape[0] * shape[1]
    n = np.bincount(idx, minlength=size)
    top = np.full(size, -np.inf)
    bottom = np.full(size, np.inf)
    np.maximum.at(top, idx, h)
    np.minimum.at(bottom, idx, h)
    empty = n == 0
    top[empty] = np.nan
    bottom[empty] = np.nan
    value = np.full(size, np.nan)
    if values is not None:
        s = np.bincount(idx, weights=values[ok].astype(float), minlength=size)
        value[~empty] = s[~empty] / n[~empty]
    r = lambda a: a.reshape(shape)  # noqa: E731
    return CellStats(r(n), r(top), r(bottom), r(value))


def far_from_lidar(p_base: np.ndarray, lidar_xyz: np.ndarray, min_dist: float = LIDAR_MIN_DIST) -> np.ndarray:
    """Mask of base-frame points at least min_dist from the LiDAR horizontally (module docstring)."""
    return np.hypot(p_base[:, 0] - lidar_xyz[0], p_base[:, 1] - lidar_xyz[1]) >= min_dist


def low_count(p: np.ndarray, h: np.ndarray, lo: np.ndarray, shape: tuple[int, int], cell: float = CELL,
              below: float = TABLE_BAND) -> np.ndarray:
    """Per cell, how many of the points have a height under `below` (on the table)."""
    m = h < below
    idx, _ = cell_index(p[m, :2], lo, shape, cell)
    return np.bincount(idx, minlength=shape[0] * shape[1]).reshape(shape)


def hollow(cam: CellStats, lid_low_n: np.ndarray, min_top: float = HOLLOW_TOP,
           min_cam_bottom: float = HOLLOW_CAM_BOTTOM, min_n: int = HOLLOW_MIN_N, inset: int = HOLLOW_INSET) -> np.ndarray:
    """Cells where the camera sees only a raised surface but the LiDAR sees the table under it (module docstring)."""
    from scipy import ndimage
    with np.errstate(invalid="ignore"):
        raised = (cam.n > 0) & (cam.top >= min_top) & (cam.bottom >= min_cam_bottom)
    if inset > 0:
        raised = ndimage.binary_erosion(raised, np.ones((3, 3), bool), iterations=inset)
    return raised & (lid_low_n >= min_n)


def cell_median(p: np.ndarray, h: np.ndarray, lo: np.ndarray, shape: tuple[int, int], cell: float = CELL,
                min_n: int = 3) -> np.ndarray:
    """Median height per cell (NaN with fewer than min_n points): unlike the top, not pushed up by the LiDAR's ~1 cm
    noise."""
    idx, ok = cell_index(p[:, :2], lo, shape, cell)
    h = h[ok]
    out = np.full(shape[0] * shape[1], np.nan)
    if len(idx):
        o = np.lexsort((h, idx))
        idx, h = idx[o], h[o]
        uk, st, cnt = np.unique(idx, return_index=True, return_counts=True)
        keep = cnt >= min_n
        out[uk[keep]] = h[st + cnt // 2][keep]
    return out.reshape(shape)


def scene_motion(before: np.ndarray, after: np.ndarray, area: np.ndarray, moved: float = 0.01) -> dict:
    """How much the scene changed between two per-cell median height grids of the same sensor (12-10: a freshly laid
    tarp was still sinking by ~3 cm during a capture): cells compared, share changed by more than `moved`, median
    change."""
    both = area & np.isfinite(before) & np.isfinite(after)
    d = np.abs(after - before)[both]
    return {"cells": int(both.sum()), "moved_pct": round(100.0 * float(np.mean(d > moved)), 1) if len(d) else None,
            "median_mm": round(1000.0 * float(np.median(d)), 1) if len(d) else None}


def fuse(cam: CellStats, lid: CellStats, near: float = NEAR, under: float = UNDER,
         lid_low_n: np.ndarray | None = None) -> dict:
    """Merged top height (camera first, LiDAR in the camera's holes) and the disagreement flags (module docstring);
    "hollow" needs lid_low_n (low_count of the LiDAR), else it is all False."""
    has_c, has_l = cam.n > 0, lid.n > 0
    fused = np.where(has_c, cam.top, np.where(has_l, lid.top, np.nan))
    source = np.where(has_c, CAMERA, np.where(has_l, LIDAR_FILL, NONE)).astype(np.uint8)
    both = has_c & has_l
    with np.errstate(invalid="ignore"):
        dtop = np.where(both, lid.top - cam.top, np.nan)
        higher = both & (dtop > near)
        below = both & (lid.bottom < cam.top - under)
    hol = hollow(cam, lid_low_n) if lid_low_n is not None else np.zeros(cam.n.shape, bool)
    return {"fused": fused, "source": source, "both": both, "dtop": dtop, "higher": higher, "under": below,
            "hollow": hol}


def summary(cam: CellStats, lid: CellStats, f: dict, area: np.ndarray, raised: float = RAISED,
            cam_med: np.ndarray | None = None, lid_med: np.ndarray | None = None) -> dict:
    """Numbers for the work area (bool grid): coverage, what the LiDAR adds, how well the two agree, intensity.
    With per-cell medians (cell_median) also the agreement of the medians, outside "under" and "hollow" cells: the
    tops-based number is pushed up by the LiDAR's ~1 cm noise."""
    a = area.astype(bool)
    n_area = int(a.sum())
    has_c, has_l = (cam.n > 0) & a, (lid.n > 0) & a
    holes = a & ~(cam.n > 0)
    both = f["both"] & a
    d = np.abs(f["dtop"][both])
    with np.errstate(invalid="ignore"):
        up = a & (f["fused"] > raised)
        flat = a & (f["fused"] <= raised)
    pct = lambda k: round(100.0 * k / max(n_area, 1), 1)  # noqa: E731
    out = {
        "area_cells": n_area,
        "camera_cover_pct": pct(has_c.sum()),
        "lidar_cover_pct": pct(has_l.sum()),
        "camera_holes_pct": pct(holes.sum()),
        "lidar_fills_pct": pct((holes & has_l).sum()),
        "lidar_fills_of_holes_pct": round(100.0 * (holes & has_l).sum() / max(holes.sum(), 1), 1),
        "both_cells": int(both.sum()),
        "agree_median_mm": round(1000 * float(np.median(d)), 1) if len(d) else None,
        "agree_p95_mm": round(1000 * float(np.percentile(d, 95)), 1) if len(d) else None,
        "lidar_higher_cells": int((f["higher"] & a).sum()),
        "lidar_under_cells": int((f["under"] & a).sum()),
        "lidar_hollow_cells": int((f.get("hollow", np.zeros_like(a)) & a).sum()),
        "raised_cells": int(up.sum()),
        "raised_filled_by_lidar_cells": int((up & (f["source"] == LIDAR_FILL)).sum()),
    }
    if cam_med is not None and lid_med is not None:
        same = a & np.isfinite(cam_med) & np.isfinite(lid_med) & ~f["under"] & ~f.get("hollow", np.zeros_like(a))
        dm = np.abs(lid_med - cam_med)[same]
        out["agree_cell_median_mm"] = round(1000 * float(np.median(dm)), 1) if len(dm) else None
        out["agree_cell_p95_mm"] = round(1000 * float(np.percentile(dm, 95)), 1) if len(dm) else None
    iv = lid.value
    for name, m in (("intensity_table", flat), ("intensity_raised", up)):
        v = iv[m & (lid.n > 0) & np.isfinite(iv)]
        out[name + "_median"] = round(float(np.median(v)), 1) if len(v) else None
    return out


def display_turn(T_base_cam: np.ndarray) -> int:
    """np.rot90 k for the top-down pictures so the camera's viewing direction points up the picture (then they look
    like the camera image). The unturned picture (to_display with k=0) has base +x up and +y to the left."""
    d = T_base_cam[:3, 2]                      # camera optical axis in base
    ang = np.degrees(np.arctan2(d[1], d[0]))   # 0 = +x, 90 = +y
    return {0: 0, 1: -1, 2: 2, -2: 2, -1: 1}[int(np.round(ang / 90.0))]


def to_display(g: np.ndarray, k: int = 0) -> np.ndarray:
    """rows=y, cols=x grid → picture with +x up and +y left, then turned by np.rot90 k."""
    return np.rot90(g.T[::-1, ::-1], k)
