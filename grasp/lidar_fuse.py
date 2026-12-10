"""Camera + LiDAR merged top-down view of the table (LiDAR plan step P2, 2026-12-10, Sun). **Moves nothing.**

Both clouds, in the arm's base frame (camera via T_base_cam.json, LiDAR via T_base_lidar.json), are binned into the
same top-down grid (rows = y, cols = x, like grasp/lidar_calib.grid). Heights are measured from the table plane fitted
to the camera's points, so a slightly tilted table doesn't show up as a slope. Per cell: the camera's top, the LiDAR's
top and bottom, the point counts and the mean LiDAR intensity. fuse() keeps the camera where it has data, fills its
holes from the LiDAR, and flags where the two disagree:
  - "higher": the LiDAR's top is more than `near` above the camera's (something the camera got wrong or missed);
  - "under":  the LiDAR has a point more than `under` below the camera's top (it sees under or beside a surface:
              a hollow fold, or simply an object's side; telling them apart is the ridge picker's job, step P3).
Used by grasp/tools/lidar_overlay.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CELL = 0.01      # grid cell [m]; LiDAR points on the table are 1-2 cm apart
NEAR = 0.02      # camera and LiDAR tops agree within this [m] (LiDAR noise is about 1 cm)
UNDER = 0.03     # a LiDAR point this far below the camera's top counts as "under" [m]
RAISED = 0.01    # cells this high above the table count as sheet / object, not table [m]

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


def fuse(cam: CellStats, lid: CellStats, near: float = NEAR, under: float = UNDER) -> dict:
    """Merged top height (camera first, LiDAR in the camera's holes) and the disagreement flags (module docstring)."""
    has_c, has_l = cam.n > 0, lid.n > 0
    fused = np.where(has_c, cam.top, np.where(has_l, lid.top, np.nan))
    source = np.where(has_c, CAMERA, np.where(has_l, LIDAR_FILL, NONE)).astype(np.uint8)
    both = has_c & has_l
    with np.errstate(invalid="ignore"):
        dtop = np.where(both, lid.top - cam.top, np.nan)
        higher = both & (dtop > near)
        below = both & (lid.bottom < cam.top - under)
    return {"fused": fused, "source": source, "both": both, "dtop": dtop, "higher": higher, "under": below}


def summary(cam: CellStats, lid: CellStats, f: dict, area: np.ndarray, raised: float = RAISED) -> dict:
    """Numbers for the work area (bool grid): coverage, what the LiDAR adds, how well the two agree, intensity."""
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
        "raised_cells": int(up.sum()),
        "raised_filled_by_lidar_cells": int((up & (f["source"] == LIDAR_FILL)).sum()),
    }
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
