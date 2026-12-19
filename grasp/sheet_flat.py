"""Where to pinch tarp that lies flat (no fold to straddle), for the touch grasp only (grasp/touch_grasp.py; plan
step S5, 2026-12-10, Sun). numpy + scipy; **moves nothing.**

Why: the touch grasp finds the table under the tarp, presses lightly and closes slowly, so the pads gather the tarp
between them; 12-10 S3 step 5: two pinches of tarp lying flat (touch +0.2 / +0.3 mm) both held (gripper 0.0090,
0.0092). Without touch a flat pinch closes on air, so the ridge picker (grasp/sheet_ridge.py) needs a fold; with
touch, a flat spot is a fallback when no fold passes (grasp/tools/sheet_ridge.py --flat, station_clear.py
--touch --flat-pinch).

A spot (a cell of the height grid, as grasp/sheet_ridge.find) passes when:
  - the sheet reaches at least FLAT_R around it (the jaws gather only tarp, not the table's or the sheet's edge);
  - where the open fingers come down (within LAND[1]) nothing known stands over FLAT_MAX_H (lying flat; a wrinkle
    gives way), and at least FLAT_KNOWN of those cells have a height;
  - where the gripper's body comes down (within BODY[1]) nothing stands over BODY_UP (it would hit it first);
  - at most FOREIGN_N camera points of something else (a cable, clutter) in the fingers' reach.
Something solid under the flat tarp is not seen here: the touch stops on it ("high") and retreats.
Score 0.5-1: the trailing side against the pull (pulling there drags the whole sheet) and flatness. The jaws close
across the pull direction (grasp/tools/touch_plan.py also tries the other jaw lines for reach).

billow_spots (S6c, 2026-12-15): a heaped tarp has no flat spot and no fold narrow enough to straddle (dry run 12-15
17:15: 48 folds vetoed, the widest billows over 160 mm; offline 22 of 34 saved scenes had no bite). Only when the
operator says nothing is under the tarp (--nothing-under), the gripper may come down straight over a billow up to
BILLOW_MAX_H high with its jaws open: the fingers and the body squash the loose tarp down to the table, the touch finds
the table under it, and the slow close gathers the tarp between the pads. The descent starts above the highest tarp
under the fingers and the body (Ridge.height is set so grasp/touch_grasp.pre_height clears it). Something solid
under the tarp stops the descent early ("high", spot skipped); the force cap and the backstop stay as they are.
"""
from __future__ import annotations

import numpy as np

from grasp.sheet_ridge import BODY, BODY_UP, FOREIGN_N, LAND, Ridge

FLAT_R = 0.05         # the sheet reaches at least this far around the spot [m]
FLAT_MAX_H = 0.025    # nothing higher than this where the open fingers come down [m]
FLAT_KNOWN = 0.7      # ... and at least this fraction of those cells has a height
FLAT_SPACING = 0.06   # spots at least this far apart [m]
BILLOW_MAX_H = 0.15   # billow_spots: the tarp under the fingers and the body at most this high [m]
BILLOW_KNOWN = 0.5    # ... and at least this fraction of the fingers' cells with a height (billows shade each other)
PALM_H = 0.057        # the gripper's body stands this far above the fingertips (grasp/touch_grasp.PALM_H) [m]


def disk(r: float, cell: float) -> np.ndarray:
    k = int(np.ceil(r / cell))
    y, x = np.mgrid[-k:k + 1, -k:k + 1]
    return (x * x + y * y) * cell * cell <= r * r + 1e-12


def billow_spots(H: np.ndarray, lo: np.ndarray, cell: float, sheet: np.ndarray, reach: np.ndarray, pull: np.ndarray,
                 exclude: np.ndarray | None = None, exclude_r: float = 0.08, foreign: np.ndarray | None = None,
                 n: int = 12) -> list[Ridge]:
    """Press-down spots on a heaped tarp, lowest first (only with nothing under the tarp; see the module notes).
    Ridge records as flat_spots, notes ["flat", "billow", ...]; height = where the descent must start above."""
    return flat_spots(H, lo, cell, sheet, reach, pull, exclude, exclude_r, foreign, n, land_h=BILLOW_MAX_H,
                      body_h=BILLOW_MAX_H, known=BILLOW_KNOWN, billow=True)


def flat_spots(H: np.ndarray, lo: np.ndarray, cell: float, sheet: np.ndarray, reach: np.ndarray, pull: np.ndarray,
               exclude: np.ndarray | None = None, exclude_r: float = 0.08, foreign: np.ndarray | None = None,
               n: int = 12, land_h: float = FLAT_MAX_H, body_h: float = BODY_UP, known: float = FLAT_KNOWN,
               billow: bool = False) -> list[Ridge]:
    """Flat spots best first, at least FLAT_SPACING apart (Ridge records: xy, across = the jaws' closing line,
    height = the highest thing under the gripper's body, tip_h 0, notes ["flat", ...]). land_h / body_h / known:
    the limits (billow_spots raises them)."""
    from scipy import ndimage
    pull = np.asarray(pull, float)
    min_known = known
    known = np.isfinite(H)
    Hz = np.where(known, H, -np.inf)
    dl, db = disk(LAND[1], cell), disk(BODY[1], cell)
    inner = ndimage.binary_erosion(sheet, structure=disk(FLAT_R, cell), border_value=0)
    land_max = ndimage.maximum_filter(Hz, footprint=dl, mode="constant", cval=-np.inf)
    body_max = ndimage.maximum_filter(Hz, footprint=db, mode="constant", cval=-np.inf)
    frac = ndimage.convolve(known.astype(float), dl.astype(float), mode="constant") / dl.sum()
    fg = (ndimage.convolve(foreign.astype(float), dl.astype(float), mode="constant") if foreign is not None
          else np.zeros(H.shape))
    cand = inner & reach & (land_max <= land_h) & (body_max <= body_h) & (frac >= min_known) & (fg <= FOREIGN_N)
    if billow:
        cand &= land_max > FLAT_MAX_H                 # the flat ones are flat_spots' (they need no press-down)
    rows, cols = np.nonzero(cand)
    xy = np.stack([lo[0] + (cols + 0.5) * cell, lo[1] + (rows + 0.5) * cell], 1)
    if exclude is not None and len(exclude) and len(xy):
        far = np.linalg.norm(xy[:, None, :] - np.asarray(exclude)[None], axis=2).min(1) >= exclude_r
        rows, cols, xy = rows[far], cols[far], xy[far]
    if not len(xy):
        return []
    back = -(xy @ pull)
    trailing = (back - back.min()) / max(float(np.ptp(back)), 1e-6)
    d = np.array([-pull[1], pull[0]])
    d = d / max(float(np.linalg.norm(d)), 1e-9)
    if d[1] < 0 or (d[1] == 0 and d[0] < 0):
        d = -d
    out = []
    for k in np.argsort(-(trailing + 0.5 * (1 - np.clip(land_max[rows, cols] / land_h, 0, 1)))):
        if any(np.linalg.norm(xy[k] - o.xy) < FLAT_SPACING for o in out):
            continue
        lm, bm = float(max(land_max[rows[k], cols[k]], 0.0)), float(max(body_max[rows[k], cols[k]], 0.0))
        # a billow: start the descent above the tarp under the fingers too (pre_height clears height - PALM_H)
        h = max(bm, lm + PALM_H) if billow else bm
        r = Ridge(xy[k].copy(), d.copy(), h, 0.0, 0.0, 0.0, foreign=int(fg[rows[k], cols[k]]),
                  trailing=float(trailing[k]))
        r.score = float(np.clip(0.5 + 0.3 * r.trailing + 0.2 * (1 - np.clip(lm / land_h, 0, 1)), 0.5, 1.0))
        r.notes = ["flat"] + (["billow"] if billow else []) + [f"land {100 * lm:.1f} cm", f"body {100 * bm:.1f} cm"]
        out.append(r)
        if len(out) >= n:
            break
    return out
