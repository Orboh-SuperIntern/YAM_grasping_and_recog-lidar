"""Pinch a fold of the sheet across its ridge (LiDAR plan step P3, 2026-12-10, Sun). numpy + scipy; **moves nothing.**

Why: on 12-07 the sheet loop missed 3 of 3 (grasp/tools/sheet_snap.py + GraspGenX). The "fold" there is only "3 cm
above the table", so a sheet draped over clutter wins as often as a real fold, and GraspGenX does not know which way a
fold runs. Here a fold is found from the shape of the height map and the grasp is built from it:

  1. heights: the stand camera's per-cell median of the sheet's own pixels (mask eroded by ERODE_PX, cables out) and
     of points on the table, so the resting gripper, cables and clutter beside the sheet are not taken for folds
     (12-10: the first picks were a fingertip of the resting gripper and the sheet's outer edge); the LiDAR's where
     the camera saw nothing at all; a lone cell over SPIKE from all but one neighbour is dropped (depth edges);
  2. ridge cells: on the sheet, in reach, at least min_height high, curved across (Hessian of the smoothed map,
     CURV) and the highest point across;
  3. each one's cross-section (profile across the ridge), vetoed unless all of these hold:
     - the open jaws can straddle it: the fingertips at TIP_H above the table, or higher on a broad fold (up to the
       level where it is MAX_WIDTH wide), with at least MIN_GRIP of fold above them;
     - raised at most MAX_RAISE, unless the LiDAR sees the mound hollow: a mound that wide at the base may be the
       sheet over something (12-10 scenes: crests 10-20 cm up, tops 33-37 mm wide). The operator may say that
       nothing is under the sheet (nothing_under, tools --nothing-under, off by default): then a tall fold may be
       pinched high up, unless the LiDAR sees more solid than hollow under it. 12-10 scene A: the folds Sun lifted
       by hand stand 17-19 cm and only fit the jaws 12-13 cm up; the camera can't tell them from the sheet over
       clutter, and a rule that lets them through for every scene picks the 12-07 miss again (Sun chose the switch);
     - a fold, not a pin or a bump: at least MIN_THICK thick half-way up, at least MIN_LENGTH long along the ridge;
     - room for the gripper: nothing over LAND_TOL above the fingertips where the open fingers come down (LAND),
       nothing over BODY_UP where the gripper's body comes down (BODY): else it is the edge of something taller;
     - only sheet in the jaws' footprint: at most FOREIGN_N camera points there that are not sheet (or on a cable)
       yet stand above the table (12-10: the 12-07 picks sat where the arm's cable crosses a fold);
  4. drape test: a fold is two layers of sheet meeting at a peak; a sheet lying over an object has a flat top. A top
     wider than MAX_TOP_WIDTH at TOP_DROP under the peak is vetoed, unless the LiDAR sees the table under it (hollow);
  5. LiDAR hints (only with a confirmed pose, grasp/lidar_pose.py): hollow cells in the cross-section add to the
     score, a face the LiDAR sees under the sheet without the table under it (something solid there) takes away,
     and so do edges only the LiDAR sees (the camera lost them; the jaws could catch them);
  6. score: height, trailing edge against the pull (pulling there drags the whole sheet, as sheet_snap), narrowness,
     raised fingertips against it (not with nothing_under).

Grasp frame (grasp/plan.py, GraspGenX): flange origin, +Z approach = straight down, +X closing = across the ridge
(yaw in [0, 180) deg), +Y = Z x X. A few poses around the chosen ridge point (along it, small yaw changes, the tips a
little higher, and tilted back towards the arm's base: on 12-07 the grasps the arm could reach at x ~0.35 m were
tilted 37-44 deg) go to grasp/plan.py, which runs IK and its table, keep-out and jaw-clearance checks.
"""
from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np

TIP_H = 0.008          # fingertips this high above the table [m] (Shreyan's sheet grasps: the jaws close near the base)
MIN_HEIGHT = 0.03      # a ridge at least this high [m] (as sheet_snap --min-height)
MAX_WIDTH = 0.070      # the fold at the fingertips' level at most this wide (jaws open 94 mm, 8 mm clear each side) [m]
MIN_GRIP = 0.025       # at least this much fold above the fingertips [m]
MAX_RAISE = 0.04       # the fingertips raised at most this over TIP_H, unless the LiDAR sees the mound hollow
                       # (or nothing_under: the operator says nothing is under the sheet) [m]
TOP_DROP = 0.010       # the top's width is measured this far under the peak [m] ...
MAX_TOP_WIDTH = 0.040  # ... wider than this = flat top = something under the sheet (drape) [m]
CURV = 15.0            # curvature across the ridge at least this [1/m] (a 5 cm fold of half-width 3 cm: ~100)
SMOOTH = 1.0           # Gaussian smoothing of the height map [cells]
HALF = 0.08            # the cross-section reaches this far either side [m]
STEP = 0.005           # ... sampled every STEP [m]
SPACING = 0.04         # ranked ridges at least this far apart [m]
ERODE_PX = 3           # the sheet mask shrunk by this before its pixels make the heights [px]
TABLE_BAND = 0.015     # points this close to the table count as table, sheet or not [m]
CELL_MIN_N = 5         # camera points a cell needs for a height
SPIKE = 0.03           # a cell this far from its neighbours' median, with at most one neighbour this close, is noise [m]
MIN_THICK = 0.012      # the fold at least this thick half-way between the fingertips and the peak [m]
MIN_LENGTH = 0.03      # ... and at least MIN_GRIP above the fingertips along this much of the ridge [m] (pads 27 mm)
LAND = (0.042, 0.064)  # the open fingers come down this far either side of the ridge [m] (pads +-47..59 mm, +5 mm)
LAND_TOL = 0.015       # ... where the sheet may stand at most this above the fingertips [m] (it gives way)
BODY = (0.064, 0.076)  # the gripper's body comes down this far either side [m] (carriage +-71 mm, +5 mm) ...
BODY_UP = 0.05         # ... its underside this far above the fingertips [m] (57 mm, -7 mm)
FOOT_ALONG = 0.015     # the jaws' footprint: LAND[1] either side across, this either side along the ridge [m]
FOREIGN_N = 20         # camera points in the footprint that are not sheet yet above the table: at most this many


@dataclass
class Ridge:
    xy: np.ndarray             # ridge point (base x, y)
    across: np.ndarray         # unit vector across the ridge (= jaw closing direction), yaw in [0, 180)
    height: float              # peak above the table [m]
    tip_h: float               # fingertips above the table [m]
    width: float               # fold width at the fingertips' level [m]
    top_width: float           # width TOP_DROP under the peak [m]
    hollow: int = 0            # LiDAR cells in the cross-section: table seen under the sheet
    solid: int = 0             # ... a face seen under the sheet, no table under it
    higher: int = 0            # ... LiDAR over 2 cm higher than the camera (edges the camera lost)
    foreign: int = 0           # camera points in the jaws' footprint that are not sheet, above the table
    trailing: float = 0.0      # 0 = leading edge, 1 = trailing edge (against the pull)
    score: float = 0.0
    veto: str = ""             # why it cannot be pinched ("" = it can)
    notes: list[str] = field(default_factory=list)

    @property
    def yaw_deg(self) -> float:
        return float(np.degrees(np.arctan2(self.across[1], self.across[0])) % 180.0)


def smooth_nan(H: np.ndarray, sigma: float = SMOOTH) -> np.ndarray:
    """Gaussian smoothing that ignores NaN cells (NaN where too little data around)."""
    from scipy import ndimage
    ok = np.isfinite(H)
    num = ndimage.gaussian_filter(np.where(ok, H, 0.0), sigma, mode="nearest")
    den = ndimage.gaussian_filter(ok.astype(float), sigma, mode="nearest")
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(den > 0.3, num / den, np.nan)


def sheet_heights(h: np.ndarray, xy: np.ndarray, on_sheet: np.ndarray, lo: np.ndarray, shape: tuple[int, int],
                  cell: float) -> tuple[np.ndarray, np.ndarray]:
    """(per-cell median height of the camera points on the sheet or on the table (NaN with fewer than CELL_MIN_N),
    per-cell count of all camera points). h = heights above the table, xy = base x, y, on_sheet = the point's pixel
    is in the (eroded) sheet mask."""
    from grasp import lidar_fuse as lf
    keep = on_sheet | (h < TABLE_BAND)
    med = lf.cell_median(xy[keep], h[keep], lo, shape, cell, min_n=CELL_MIN_N)
    idx, _ = lf.cell_index(xy, lo, shape, cell)
    return med, np.bincount(idx, minlength=shape[0] * shape[1]).reshape(shape)


def erode_mask(mask: np.ndarray, px: int = ERODE_PX) -> np.ndarray:
    """The sheet mask shrunk by px (depth and colour do not line up exactly at the sheet's edge)."""
    from scipy import ndimage
    return ndimage.binary_erosion(mask, np.ones((3, 3), bool), iterations=px) if px > 0 else mask.astype(bool)


def height_map(cam_med: np.ndarray, lid_med: np.ndarray | None = None, cam_n: np.ndarray | None = None) -> np.ndarray:
    """The camera's per-cell median heights; the LiDAR's where the camera has none (pass None without a confirmed
    LiDAR pose). With cam_n (all camera points per cell), only where the camera saw nothing at all: a cell whose
    points were left out as not sheet (the gripper, clutter) stays unknown. Then despiked."""
    H = np.array(cam_med, float)
    if lid_med is not None:
        fill = ~np.isfinite(H) if cam_n is None else (~np.isfinite(H) & (cam_n == 0))
        H = np.where(fill, lid_med, H)
    return despike(H)


def despike(H: np.ndarray, jump: float = SPIKE) -> np.ndarray:
    """NaN where a cell is over `jump` from the median of its known 8 neighbours and at most one of them is within
    `jump` of it: a lone cell (flying pixels at a depth edge, a few pixels of something else). A fold's crest keeps
    its two neighbours along the crest, a steep side its neighbours along the slope."""
    from numpy.lib.stride_tricks import sliding_window_view
    P = np.pad(H, 1, constant_values=np.nan)
    W = sliding_window_view(P, (3, 3)).reshape(H.shape + (9,))
    nb = np.delete(W, 4, axis=-1)
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)          # all-NaN neighbourhoods
        med = np.nanmedian(nb, axis=-1)
        close = np.sum(np.abs(nb - H[..., None]) <= jump, axis=-1)
        lone = np.isfinite(H) & np.isfinite(med) & (np.abs(H - med) > jump) & (close <= 1)
    return np.where(lone, np.nan, H)


def across_dirs(Hs: np.ndarray, cell: float) -> tuple[np.ndarray, np.ndarray]:
    """(curvature across, unit direction across (rows, cols, 2) as base x, y): the Hessian's most negative eigenvalue
    and its eigenvector (grid rows = y, cols = x)."""
    gy, gx = np.gradient(Hs, cell)
    hxx = np.gradient(gx, cell, axis=1)
    hxy = np.gradient(gx, cell, axis=0)
    hyy = np.gradient(gy, cell, axis=0)
    disc = np.sqrt(((hxx - hyy) / 2) ** 2 + hxy ** 2)
    lam1 = (hxx + hyy) / 2 - disc
    v = np.stack([lam1 - hyy, hxy], -1)
    w = np.stack([hxy, lam1 - hxx], -1)
    use_w = np.linalg.norm(w, axis=-1) > np.linalg.norm(v, axis=-1)
    v = np.where(use_w[..., None], w, v)
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.where(n > 1e-9, v / n, np.array([1.0, 0.0]))
    return -lam1, v


def sample(G: np.ndarray, lo: np.ndarray, cell: float, xy: np.ndarray) -> np.ndarray:
    """Bilinear sample of grid G at base points xy (N, 2); NaN outside or next to a NaN cell."""
    c = (xy[:, 0] - lo[0]) / cell - 0.5
    r = (xy[:, 1] - lo[1]) / cell - 0.5
    c0, r0 = np.floor(c).astype(int), np.floor(r).astype(int)
    fc, fr = c - c0, r - r0
    out = np.full(len(xy), np.nan)
    ok = (c0 >= 0) & (r0 >= 0) & (c0 + 1 < G.shape[1]) & (r0 + 1 < G.shape[0])
    c0, r0, fc, fr = c0[ok], r0[ok], fc[ok], fr[ok]
    out[ok] = (G[r0, c0] * (1 - fc) * (1 - fr) + G[r0, c0 + 1] * fc * (1 - fr)
               + G[r0 + 1, c0] * (1 - fc) * fr + G[r0 + 1, c0 + 1] * fc * fr)
    return out


def width_at(s: np.ndarray, h: np.ndarray, z: float) -> float:
    """Width of the stretch around s = 0 where the profile h stays at or above z (inf when it does not come down
    within the profile, or the data runs out first)."""
    i0 = int(np.argmin(np.abs(s)))
    if not np.isfinite(h[i0]) or h[i0] < z:
        return 0.0
    ends = []
    for step in (1, -1):
        i = i0
        while 0 <= i + step < len(h) and np.isfinite(h[i + step]) and h[i + step] >= z:
            i += step
        nxt = i + step
        if not (0 <= nxt < len(h)) or not np.isfinite(h[nxt]):
            return float("inf")
        ends.append(s[i] + step * (STEP * (h[i] - z) / max(h[i] - h[nxt], 1e-9)))
    return float(abs(ends[0] - ends[1]))


def _mm(w: float, half: float = HALF) -> str:
    """A width for messages; over 2 * half when the profile does not come down within it."""
    return f"over {2000 * half:.0f} mm" if not np.isfinite(w) else f"{1000 * w:.0f} mm"


def _top(h: np.ndarray) -> float:
    """Highest known value (-inf when none is known)."""
    return float(np.nanmax(h)) if np.isfinite(h).any() else float("-inf")


def profile(H: np.ndarray, lo: np.ndarray, cell: float, p: np.ndarray, d: np.ndarray, half: float = HALF):
    """The cross-section through p along d: (s, heights)."""
    s = np.arange(-half, half + 1e-9, STEP)
    return s, sample(H, lo, cell, p[None, :] + s[:, None] * d[None, :])


def foreign_grid(xy: np.ndarray, h: np.ndarray, not_sheet: np.ndarray, lo: np.ndarray, shape: tuple[int, int],
                 cell: float) -> np.ndarray:
    """Per cell, how many camera points are not sheet (not_sheet: the pixel is outside the sheet mask, best dilated a
    little) yet stand TABLE_BAND or more above the table."""
    from grasp import lidar_fuse as lf
    m = not_sheet & (h >= TABLE_BAND)
    idx, _ = lf.cell_index(xy[m], lo, shape, cell)
    return np.bincount(idx, minlength=shape[0] * shape[1]).reshape(shape)


def footprint_sum(G: np.ndarray, lo: np.ndarray, cell: float, p: np.ndarray, d: np.ndarray) -> int:
    """Sum of grid G over the cells the open jaws' footprint at p (across d) touches."""
    e = np.array([-d[1], d[0]])
    a = np.arange(-LAND[1], LAND[1] + 1e-9, cell / 2)
    t = np.arange(-FOOT_ALONG, FOOT_ALONG + 1e-9, cell / 2)
    q = (p[None, None, :] + a[:, None, None] * d[None, None, :] + t[None, :, None] * e[None, None, :]).reshape(-1, 2)
    c = np.floor((q[:, 0] - lo[0]) / cell).astype(int)
    r = np.floor((q[:, 1] - lo[1]) / cell).astype(int)
    ok = (c >= 0) & (r >= 0) & (c < G.shape[1]) & (r < G.shape[0])
    cells = np.unique(r[ok] * G.shape[1] + c[ok])
    return int(G.flat[cells].sum())


def assess(H: np.ndarray, lo: np.ndarray, cell: float, p: np.ndarray, d: np.ndarray,
           hints: dict | None = None, foreign: np.ndarray | None = None, nothing_under: bool = False) -> Ridge:
    """The cross-section test (module docstring, steps 3-5) for the ridge point p across d. foreign = foreign_grid
    (or None); nothing_under = the operator says nothing is under the sheet (pinching high up is allowed)."""
    s, h = profile(H, lo, cell, p, d)
    mid = np.abs(s) <= 0.01
    peak = float(np.nanmax(h[mid])) if np.isfinite(h[mid]).any() else float("nan")
    r = Ridge(p.copy(), d.copy(), peak, TIP_H, float("inf"), float("inf"))
    if not np.isfinite(peak):
        r.veto = "no heights at the ridge"
        return r
    r.top_width = width_at(s, h, peak - TOP_DROP)
    tip = TIP_H
    while tip <= peak - MIN_GRIP + 1e-9:
        r.width = width_at(s, h, tip)
        if r.width <= MAX_WIDTH:
            break
        tip += STEP
    r.tip_h = tip
    if hints is not None:
        seg = p[None, :] + s[np.abs(s) <= min(max(r.width, 0.02), MAX_WIDTH) / 2][:, None] * d[None, :]
        for k in ("hollow", "solid", "higher"):
            if k in hints:
                v = sample(hints[k].astype(float), lo, cell, seg)
                setattr(r, k, int(np.sum(np.nan_to_num(v) > 0.5)))
    if foreign is not None:
        r.foreign = footprint_sum(foreign, lo, cell, p, d)
    thick = width_at(s, h, (peak + tip) / 2)
    sa, ha = profile(H, lo, cell, p, np.array([-d[1], d[0]]), MIN_LENGTH)
    length = width_at(sa, ha, tip + MIN_GRIP)
    land_h, body_h = (_top(h[(np.abs(s) >= z0 - 1e-9) & (np.abs(s) <= z1 + 1e-9)]) for z0, z1 in (LAND, BODY))
    r.notes += [f"thick {_mm(thick)}", f"long {_mm(length, MIN_LENGTH)}",
                f"land {100 * land_h:.1f} cm", f"body {100 * body_h:.1f} cm"]
    if r.foreign > FOREIGN_N:
        r.veto = f"not only sheet in the jaws: {r.foreign} camera points of something else (a cable, the gripper, clutter)"
    elif peak - MIN_GRIP < TIP_H:
        r.veto = f"only {100 * peak:.1f} cm high: no {100 * MIN_GRIP:.1f} cm of fold above the fingertips"
    elif r.width > MAX_WIDTH:
        r.veto = (f"too wide to straddle: {_mm(width_at(s, h, TIP_H))} at the base, still over "
                  f"{1000 * MAX_WIDTH:.0f} mm at {100 * (peak - MIN_GRIP):.1f} cm")
    elif tip - TIP_H > MAX_RAISE + 1e-9 and nothing_under and r.solid > r.hollow:
        r.veto = (f"a mound with something solid under it: the LiDAR sees {r.solid} solid, {r.hollow} hollow "
                  f"(--nothing-under does not override that)")
    elif tip - TIP_H > MAX_RAISE + 1e-9 and not nothing_under and r.hollow <= r.solid:
        r.veto = (f"a mound {_mm(width_at(s, h, TIP_H + MAX_RAISE))} wide at {100 * (TIP_H + MAX_RAISE):.1f} cm"
                  f": maybe the sheet over something (" + ("the LiDAR sees no hollow under it)" if hints is not None
                                                          else "no LiDAR to see under it)"))
    elif thick < MIN_THICK:
        r.veto = f"a pin, not a fold: {1000 * thick:.0f} mm thick half-way up"
    elif length < MIN_LENGTH:
        r.veto = f"a bump, not a fold: {1000 * length:.0f} mm long at {100 * (tip + MIN_GRIP):.1f} cm"
    elif land_h > tip + LAND_TOL:
        r.veto = (f"the fingers would land on {100 * land_h:.1f} cm of sheet (tips at {100 * tip:.1f} cm): an edge "
                  f"of something, not a fold")
    elif body_h > tip + BODY_UP:
        r.veto = f"the gripper's body would hit {100 * body_h:.1f} cm of sheet beside the fold (tips at {100 * tip:.1f} cm)"
    elif r.top_width > MAX_TOP_WIDTH and r.hollow == 0:
        r.veto = f"flat top {1000 * r.top_width:.0f} mm wide: the sheet lies over something (drape)"
    return r


def find(H: np.ndarray, lo: np.ndarray, cell: float, sheet: np.ndarray, reach: np.ndarray, pull: np.ndarray,
         min_height: float = MIN_HEIGHT, exclude: np.ndarray | None = None, exclude_r: float = 0.08,
         hints: dict | None = None, foreign: np.ndarray | None = None,
         nothing_under: bool = False) -> tuple[list[Ridge], list[Ridge]]:
    """(pinchable ridges best first, at least SPACING apart; vetoed ridges for the pictures). H = heights above the
    table (NaN unknown), sheet / reach = bool grids, pull = unit base x, y the sheet will be pulled towards,
    hints = LiDAR grids {"hollow", "solid", "higher"} or None, foreign = foreign_grid or None, nothing_under = the
    operator says nothing is under the sheet (assess)."""
    Hs = smooth_nan(H)
    curv, across = across_dirs(Hs, cell)
    Hf = np.where(np.isfinite(H), H, Hs)
    with np.errstate(invalid="ignore"):
        cand = sheet & reach & (Hs >= min_height) & (curv >= CURV)
    rows, cols = np.nonzero(cand)
    xy = np.stack([lo[0] + (cols + 0.5) * cell, lo[1] + (rows + 0.5) * cell], 1)
    if exclude is not None and len(exclude) and len(xy):
        far = np.linalg.norm(xy[:, None, :] - np.asarray(exclude)[None], axis=2).min(1) >= exclude_r
        rows, cols, xy = rows[far], cols[far], xy[far]
    if not len(xy):
        return [], []
    back = -(xy @ pull)
    span = max(float(np.ptp(back)), 1e-6)
    good, bad = [], []
    for k in range(len(xy)):
        d = across[rows[k], cols[k]]
        here = Hs[rows[k], cols[k]]
        side = sample(Hs, lo, cell, np.array([xy[k] + cell * d, xy[k] - cell * d]))
        if np.any(np.nan_to_num(side, nan=-1.0) > here + 1e-4):
            continue                                       # not the highest point across: not on the ridge line
        r = assess(Hf, lo, cell, xy[k], d if (d[1] > 0 or (d[1] == 0 and d[0] > 0)) else -d, hints, foreign,
                   nothing_under)
        r.trailing = float((back[k] - back.min()) / span)
        r.score = score(r, nothing_under)
        (bad if r.veto else good).append(r)
    return spaced(good), spaced(bad)


def score(r: Ridge, nothing_under: bool = False) -> float:
    """0.5-1 for a pinchable ridge (grasp/plan.py --min-score 0.5 keeps them all). Raised fingertips count against
    it (the sheet may be over something) unless the operator says nothing is under the sheet: 12-10 scene A, the
    first choice was then on the fold Sun lifted, not on a lower crest beside it."""
    raised = 0.0 if nothing_under else 0.10 * np.clip((r.tip_h - TIP_H) / 0.04, 0, 1)
    s = (0.55 + 0.15 * np.clip((r.height - MIN_HEIGHT) / 0.07, 0, 1) + 0.15 * r.trailing
         + 0.10 * np.clip(1 - r.width / MAX_WIDTH, 0, 1) - raised
         + (0.15 if r.hollow else 0.0) - (0.25 if r.solid and not r.hollow else 0.0) - (0.05 if r.higher else 0.0))
    return float(np.clip(s, 0.5, 1.0))


def spaced(rs: list[Ridge], spacing: float = SPACING) -> list[Ridge]:
    """Best first, skipping any within `spacing` of a better one."""
    out: list[Ridge] = []
    for r in sorted(rs, key=lambda r: -r.score):
        if all(np.linalg.norm(r.xy - o.xy) >= spacing for o in out):
            out.append(r)
    return out


def table_z(n_t: np.ndarray, d_t: float, xy: np.ndarray) -> float:
    """Base z of the table plane (height = p @ n_t + d_t = 0) under base x, y."""
    return float((-d_t - n_t[0] * xy[0] - n_t[1] * xy[1]) / n_t[2])


def flange_pose(xy: np.ndarray, across: np.ndarray, tip_z: float, tip: float, tilt_deg: float = 0.0,
                lean: np.ndarray | None = None, corners=None) -> np.ndarray:
    """4x4 flange pose (base): fingertips centred over xy, closing across the fold (`across`, projected square to
    the approach), the approach tilted tilt_deg from straight down towards the horizontal unit `lean` (the flange
    leans back the other way). When `corners` (a function giving the 4 fingertip corners of a pose) is given, the
    pose is raised until the lowest corner is at tip_z: a tilted gripper's corners dip under its tips' centre."""
    t = np.radians(tilt_deg)
    h = np.zeros(3) if lean is None else np.array([lean[0], lean[1], 0.0]) / np.linalg.norm(lean)
    z = np.cos(t) * np.array([0.0, 0.0, -1.0]) + np.sin(t) * h
    a = np.array([across[0], across[1], 0.0])
    x = a - (a @ z) * z
    x /= np.linalg.norm(x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = x, np.cross(z, x), z
    T[:3, 3] = np.array([xy[0], xy[1], tip_z]) - tip * z
    if corners is not None:
        T[2, 3] += max(0.0, tip_z - float(np.min(corners(T)[:, 2])))
    return T


TILTS = (0.0, 20.0, 35.0, 45.0)     # approach from straight down [deg]: 12-07, the grasps the arm reached at x ~0.35 m
LEANS = (0.0, -30.0, 30.0)          # ... tilted away from the arm's base, +- these [deg] (12-07: 21-47 deg off it)


def grasp_poses(r: Ridge, n_t: np.ndarray, d_t: float, tip: float, corners=None, along=(0.0, -0.015, 0.015),
                yaws=(0.0, -10.0, 10.0), tilts=TILTS, leans=LEANS) -> tuple[np.ndarray, np.ndarray]:
    """Flange poses (N, 4, 4, base) around ridge r and their scores, best first: the ridge point straight down
    first, then shifted along the ridge, turned a little, tilted back towards the arm's base (each costs a little
    score). Fingertips (their lowest corner, given `corners`) at r.tip_h above the table."""
    Ts, S = [], []
    along_dir = np.array([-r.across[1], r.across[0]])
    away = r.xy / max(float(np.linalg.norm(r.xy)), 1e-6)            # from the base (origin) out to the ridge
    for tl in tilts:
        for ln in (leans if tl > 0 else (0.0,)):
            c, s = np.cos(np.radians(ln)), np.sin(np.radians(ln))
            lean = np.array([c * away[0] - s * away[1], s * away[0] + c * away[1]])
            for da in along:
                for dy in yaws:
                    c2, s2 = np.cos(np.radians(dy)), np.sin(np.radians(dy))
                    d = np.array([c2 * r.across[0] - s2 * r.across[1], s2 * r.across[0] + c2 * r.across[1]])
                    xy = r.xy + da * along_dir
                    Ts.append(flange_pose(xy, d, table_z(n_t, d_t, xy) + r.tip_h, tip, tl, lean, corners))
                    S.append(r.score - 0.02 * (abs(da) > 0) - 0.02 * (abs(dy) > 0) - 0.05 * tl / 45.0
                             - 0.01 * (abs(ln) > 0))
    S = np.clip(np.array(S), 0.5, 1.0)
    o = np.argsort(-S, kind="stable")
    return np.array(Ts)[o], S[o]
