#!/usr/bin/env python3
"""Find a place to grab a plastic sheet: capture (or reuse) → sheet mask (grasp/sheet_seg.py) → highest fold in reach →
object.npy (that fold's points, camera frame) + pick.json for grasp/plan.py. Also prints a drop point to pull it to.

2026-12-04 Shreyan: a crumpled tarp has folds 5–20 cm high; a fold is easy to pinch and GraspGenX finds grasps on it.
The sheet's whole cloud is too big for GraspGenX, so only a patch of radius --patch around the highest sheet point
(within GRASP_BAND and away from the image border) is passed on.

    python grasp/tools/sheet_snap.py --model seg.pt                         # capture now
    python grasp/tools/sheet_snap.py --model seg.pt --cap grasp/runs/cap_x  # reuse a capture
    python grasp/tools/sheet_snap.py --model seg.pt --exclude-xy 0.10,-0.30   # skip folds near a spot that failed
    → grasp/runs/<cap>/object.npy, pick.json, sheet_mask.png, sheet_snap.jpg; last lines "GRASP x,y", "DROP x,y" (base)

"--pull left" = towards the left of the fixed camera's image, projected on the table. The arm does not move.
2026-12-07: with the white tape frame known (grasp/config/sheet_frame.json, grasp/sheet_frame.py), "--pull auto" takes
the side (of --pull-choices) where the sheet's part in the frame has the shortest way out, and the pull distance is the
grasp point's way out of the frame on the table + --pull-margin (clamped to --pull-min..--pull-max; plan_place.py
shortens it if out of reach, and the next round of grasp/tools/sheet_loop.py pulls again).

Exit codes (grasp/tools/sheet_loop.py uses them): 0 = fold found, 1 = no sheet seen, 2 = sheet not in reach,
3 = no fold to pinch (flat, or every fold is excluded).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from grasp.capture import capture, load_capture, save_capture  # noqa: E402
from grasp.plan import t_base_cam  # noqa: E402

RUNS = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "runs"))


def pull_dir(T_bc: np.ndarray, side: str) -> np.ndarray:
    """Unit vector on the table (base x,y) pointing towards the image's left/right/up/down."""
    axis = {"left": -T_bc[:3, 0], "right": T_bc[:3, 0], "up": -T_bc[:3, 1], "down": T_bc[:3, 1]}[side]
    v = axis[:2]
    return v / np.linalg.norm(v)


NO_SHEET, NOT_IN_REACH, NO_FOLD = 1, 2, 3


def clear_border(mask: np.ndarray, b: int) -> np.ndarray:
    """Set the outer b pixels to False (b = 0 leaves the mask as it is: mask[-0:] would be the whole mask)."""
    if b > 0:
        mask[:b] = mask[-b:] = False
        mask[:, :b] = mask[:, -b:] = False
    return mask


def parse_xy_list(s: str | None) -> np.ndarray:
    """'x,y;x,y' → (N, 2) array; empty / None → (0, 2)."""
    pts = [[float(v) for v in p.split(",")[:2]] for p in (s or "").split(";") if p.strip()]
    return np.array(pts, float).reshape(-1, 2)


def choose_fold(Q: np.ndarray, floor: float, min_height: float, pull: np.ndarray,
                exclude: np.ndarray | None = None, exclude_r: float = 0.08) -> np.ndarray | None:
    """Grasp point among the sheet points Q (base frame, already in reach): a fold >= min_height above the table at
    the sheet's trailing edge (furthest against the pull, 98th percentile so one noisy pixel never wins), not within
    exclude_r of an excluded spot. None when no such fold."""
    folds = (Q[:, 2] - floor) >= min_height
    if exclude is not None and len(exclude):
        d = np.linalg.norm(Q[:, None, :2] - exclude[None], axis=2).min(1)
        folds &= d >= exclude_r
    if folds.sum() < 50:
        return None
    back = -(Q[folds, :2] @ pull)
    return Q[folds][np.argsort(back)[int(0.98 * (len(back) - 1))]]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--cap", default=None, help="reuse this capture folder instead of taking a new one")
    ap.add_argument("--band", default=os.environ.get("GRASP_BAND", "-0.30,0.40,-0.50,-0.12"), help="x0,x1,y0,y1 base [m]")
    ap.add_argument("--patch", type=float, default=0.05, help="radius of the fold patch given to the planner [m]")
    ap.add_argument("--border", type=int, default=15, help="ignore sheet pixels this close to the image border [px]")
    ap.add_argument("--min-height", type=float, default=0.03, help="the chosen fold must be this high above the table [m]")
    ap.add_argument("--pull", default="auto", choices=["auto", "left", "right", "up", "down"])
    ap.add_argument("--pull-choices", default="left,right", help="sides --pull auto may choose from")
    ap.add_argument("--pull-dist", type=float, default=None,
                    help="drop point this far from the grasp [m] (default: out of the frame + margin, or 0.25 without a frame)")
    ap.add_argument("--pull-margin", type=float, default=0.08, help="past the frame's edge by this much [m]")
    ap.add_argument("--pull-min", type=float, default=0.10)
    ap.add_argument("--pull-max", type=float, default=0.40)
    ap.add_argument("--exclude-xy", default="", help="'x,y;x,y' base [m]: spots where a grasp already failed")
    ap.add_argument("--exclude-r", type=float, default=0.08, help="no fold within this radius of an excluded spot [m]")
    a = ap.parse_args(argv)
    import cv2
    from grasp.sheet_seg import SheetSegmenter

    if a.cap:
        d = a.cap
        color, depth, K = load_capture(d)
    else:
        d = os.path.join(RUNS, f"cap_sheet_{time.strftime('%Y%m%d_%H%M%S')}")
        color, depth, K, intr = capture()
        save_capture(d, color, depth, K, intr)
    for stale in ("object.npy", "pick.json"):
        if os.path.exists(os.path.join(d, stale)):
            os.remove(os.path.join(d, stale))
    T = t_base_cam()
    mask = SheetSegmenter(a.model).mask(color)
    clear_border(mask, a.border)
    cv2.imwrite(os.path.join(d, "sheet_mask.png"), (mask * 255).astype(np.uint8))

    v, u = np.nonzero(mask & (depth > 0))
    if len(v) < 200:
        print(f"[sheet-snap] no sheet seen ({len(v)} px) → nothing to pick")
        return NO_SHEET
    z = depth[v, u]
    Pc = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
    Pb = Pc @ T[:3, :3].T + T[:3, 3]
    floor = float(os.environ.get("GRASP_FLOOR_Z", "0"))
    x0, x1, y0, y1 = (float(s) for s in a.band.split(","))
    inb = (Pb[:, 0] >= x0) & (Pb[:, 0] <= x1) & (Pb[:, 1] >= y0) & (Pb[:, 1] <= y1) & (Pb[:, 2] < floor + 0.35)
    if inb.sum() < 200:
        print(f"[sheet-snap] the sheet is not in reach (GRASP_BAND {a.band}) → nothing to pick")
        return NOT_IN_REACH
    Q = Pb[inb]
    # 2026-12-04: the highest fold was the tarp's corner nearest the camera stand, at the edge of reach, and pulling it
    # left put the drop point out of reach. Take the fold at the sheet's TRAILING edge instead: grabbing there and
    # pulling drags the whole sheet
    from grasp import sheet_frame
    has_frame = os.path.exists(sheet_frame.CONFIG)
    if a.pull == "auto":
        a.pull = sheet_frame.choose_pull(mask, tuple(a.pull_choices.split(","))) if has_frame else "left"
    excl = parse_xy_list(a.exclude_xy)
    c = choose_fold(Q, floor, a.min_height, pull_dir(T, a.pull), excl, a.exclude_r)
    if c is None:
        print(f"[sheet-snap] no fold >= {100*a.min_height:.0f} cm in reach"
              + (f" away from the {len(excl)} excluded spot(s)" if len(excl) else " (the sheet lies flat)") + ": no fold to pinch")
        return NO_FOLD
    near = np.linalg.norm(Pb[:, :2] - c[:2], axis=1) < a.patch
    obj = Pc[near].astype(np.float32)
    np.save(os.path.join(d, "object.npy"), obj)
    if a.pull_dist is None:
        if has_frame:
            out_d = sheet_frame.exit_distance(sheet_frame.polygon_on_table(K, T, floor), c[:2], pull_dir(T, a.pull))
            a.pull_dist = float(np.clip(out_d + a.pull_margin, a.pull_min, a.pull_max))
        else:
            a.pull_dist = 0.25
    drop = c[:2] + a.pull_dist * pull_dir(T, a.pull)
    qc = np.linalg.inv(T) @ np.append(c, 1.0)
    uvc = K @ qc[:3]
    pick = {"chosen": {"name": "sheet", "material": "composite", "conf": 1.0, "isolated": False,
                       "grasp_xyz_base": c.round(4).tolist(), "fold_height_m": round(float(c[2] - floor), 4),
                       "n_pts": int(len(obj)), "pull": a.pull, "drop_xy_base": drop.round(4).tolist(),
                       "grasp_uv": [round(float(uvc[0] / uvc[2]), 1), round(float(uvc[1] / uvc[2]), 1)]},
            "sheet_frac": round(float(mask.mean()), 4), "model": os.path.abspath(a.model)}
    json.dump(pick, open(os.path.join(d, "pick.json"), "w"), indent=1)

    vis = color.copy()
    vis[mask] = (0.5 * vis[mask] + 0.5 * np.array([0, 0, 255])).astype(np.uint8)
    for p, col in ((c, (0, 255, 0)), (np.array([*drop, c[2]]), (255, 0, 255))):
        q = np.linalg.inv(T) @ np.append(p, 1.0)
        uv = K @ q[:3]
        cv2.circle(vis, (int(uv[0] / uv[2]), int(uv[1] / uv[2])), 8, col, 3)
    cv2.imwrite(os.path.join(d, "sheet_snap.jpg"), vis)
    print(f"[sheet-snap] {d}: sheet {mask.mean()*100:.0f}% of the image, fold at base {c.round(3).tolist()} "
          f"({100*(c[2]-floor):.1f} cm high, {len(obj)} pts) → pull {a.pull} {a.pull_dist:.2f} m")
    print(f"PULL {a.pull} {a.pull_dist:.3f}")
    print(f"CAP {d}")
    print(f"GRASP {c[0]:.3f},{c[1]:.3f}")
    print(f"DROP {drop[0]:.3f},{drop[1]:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
