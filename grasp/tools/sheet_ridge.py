#!/usr/bin/env python3
"""Where to pinch the plastic sheet: a fold's ridge from the stand camera (+ the LiDAR), grasps built across it
(LiDAR plan step P3, 2026-12-10, Sun). **Moves nothing.** The same job and outputs as grasp/tools/sheet_snap.py, so
grasp/tools/sheet_loop.py can use either; the grasps come from grasp/sheet_ridge.py instead of GraspGenX:

  capture (stand camera, no hole filling: it paints table depth into the shadows; + a LiDAR snapshot unless
  --lidar off) → sheet mask (grasp/sheet_seg.py) and cables (thin dark lines: the mask counts a cable lying on the
  sheet as sheet) → grids (grasp/lidar_view.py) → ridges → the best pinchable one whose grasps clear the table, the
  keep-out boxes and the fold (jaw clearance) → in the capture folder:
    object.npy      the camera's points within --patch of the ridge point (camera frame)
    grasps_cam.npz  G (N, 4, 4) flange poses in the camera frame, S scores: grasp/plan.py uses them when run
                    without --reinfer (add --center-tol 0.05 --jaw-clear 0.008)
    pick.json       as sheet_snap (grasp point, pull side, drop point for plan_place.py --at) + "ridge"
    ridge.png       top-down: heights, the ridges (green = pinchable, red = vetoed with why), the chosen jaws;
                    ridge_snap.jpg the stand image with the grasp point, the jaws, the drop point and the
                    cables found (orange)

    PYTHONPATH=. $PY grasp/tools/sheet_ridge.py --model seg.pt                       # capture now
    PYTHONPATH=. $PY grasp/tools/sheet_ridge.py --model seg.pt --cap grasp/runs/X    # reuse a capture
    PYTHONPATH=. $PY grasp/plan.py grasp/runs/X --center-tol 0.05 --jaw-clear 0.008 --min-score 0.5 --no-render
  last lines "PULL side dist", "CAP dir", "GRASP x,y", "DROP x,y" (base), as sheet_snap.

--lidar auto (default): the LiDAR's hints when its pose is confirmed (grasp/lidar_pose.py), else the camera alone;
on: exit 4 when the LiDAR cannot be used; off: the camera alone (no LiDAR snapshot).
--nothing-under (off by default): the operator has checked that nothing is under the sheet, so a tall fold too wide
near the table may be pinched high up even when the LiDAR can't see under it (grasp/sheet_ridge.py, MAX_RAISE; 12-10
scene A: folds lifted by hand, 17-19 cm). Leave it off when the sheet may lie over clutter (12-07).
--flat (touch grasps only: station_clear.py --touch --flat-pinch): when no fold passes, a spot where the tarp lies
flat (grasp/sheet_flat.py) that the arm can touch straight down (grasp/touch_grasp.py), pick.json "picker": "flat"
(no grasps_cam.npz candidates: grasp/plan.py can't use it, grasp/tools/touch_plan.py can).
Exit codes: 0 = grasps written, 1 = no sheet seen, 2 = sheet not in reach, 3 = no fold to pinch, 4 = LiDAR failed.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO)

from grasp import path_check  # noqa: E402

RUNS = os.path.join(REPO, "grasp", "runs")
NO_SHEET, NOT_IN_REACH, NO_FOLD, LIDAR_FAILED = 1, 2, 3, 4
STALE = ("object.npy", "pick.json", "grasps_cam.npz", "plan.json", "floor_plane.json", path_check.GRID_FILE)
MAX_RIDGES = 6        # ridges tried in score order until one has grasps that pass the checks


MIN_KEPT = 0.6        # median capture: retake when fewer depth pixels than this are steady (12-10 19:11: 20 % kept
MEDIAN_TRIES = 3      # on a still tarp → "no fold"; the next two pictures kept 96 % and found the fold)


def median_kept(d: str) -> float | None:
    """The fraction of depth pixels the median capture kept (meta.json camera_stats), or None."""
    try:
        with open(os.path.join(d, "meta.json")) as f:
            return float((json.load(f).get("camera_stats") or {})["kept"])
    except (OSError, ValueError, KeyError, TypeError):
        return None


def capture_into(d: str, lidar: bool, serial: str | None, frames: int = 15) -> int:
    """A new capture into folder d: camera (per-pixel median of `frames` depth frames, flickering pixels dropped,
    no hole filling; frames 1 = one temporally filtered frame) + LiDAR snapshot, or the camera alone (one frame).
    12-10 19:07-19:08: three single-frame pictures of the same still tarp (no pixel changed by > 40) gave a 9.3 cm
    fold 69 mm wide at the tips once (pinchable, at the 70 mm limit) and a 5.4 cm mound twice: the dry check passed
    and the --go runs right after found no fold."""
    if lidar:
        from grasp.tools.lidar_calib import cmd_capture
        for k in range(MEDIAN_TRIES if frames > 1 else 1):
            rc = cmd_capture(argparse.Namespace(out=d, seconds=1.0, no_imu=True, tries=3, serial=serial,
                                                min_valid=0.93, frames=frames))
            kept = median_kept(d)
            if rc or kept is None or kept >= MIN_KEPT:
                return rc
            print(f"[sheet-ridge] the camera kept only {kept:.0%} of the depth (flickering; want {MIN_KEPT:.0%}): "
                  f"picture {k + 1}/{MEDIAN_TRIES}, taking it again", flush=True)
        return rc
    from grasp.capture import capture, save_capture
    serial = serial or os.environ.get("GRASP_CAMERA_SERIAL")
    color, depth, K, intr = capture(**({"serial": serial} if serial else {}), hole_fill=False)
    save_capture(d, color, depth, K, intr)
    return 0


def hint_grids(view) -> dict | None:
    """LiDAR hints for grasp/sheet_ridge.py (only with a confirmed pose)."""
    from grasp import lidar_fuse as lf
    if not view.lidar_ok:
        return None
    f = view.f
    with np.errstate(invalid="ignore"):
        solid = f["under"] & ~f["hollow"] & (view.lid.bottom > lf.TABLE_BAND)
    return {"hollow": f["hollow"], "solid": solid, "higher": f["higher"]}


FOREIGN_DILATE = 2    # the sheet mask grown by this before "not sheet" [px] (its own edge pixels are not foreign)
LINE_K = 13           # cables: thin dark lines, darker by LINE_JUMP than within LINE_K px (black-hat on brightness) ...
LINE_JUMP = 45
LINE_MAX_V = 115      # ... at most this bright (HSV V) ...
LINE_MIN_LEN = 50     # ... in pieces at least this long [px] ...
LINE_MAX_W = 9        # ... and on average at most this wide [px]


def thin_dark_lines(color: np.ndarray) -> np.ndarray:
    """Pixels of thin dark lines (cables): the sheet segmenter counts a cable lying on the sheet as sheet (12-07: the
    picks sat where the arm's cable crosses a fold). Long thin pieces only, so the sheet's creases mostly stay out."""
    import cv2
    v = cv2.cvtColor(color, cv2.COLOR_BGR2HSV)[..., 2]
    bh = cv2.morphologyEx(v, cv2.MORPH_BLACKHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (LINE_K, LINE_K)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(((bh > LINE_JUMP) & (v < LINE_MAX_V)).astype(np.uint8), 8)
    long_ = np.maximum(st[:, 2], st[:, 3])
    keep = (long_ >= LINE_MIN_LEN) & (st[:, 4] < LINE_MAX_W * long_)
    keep[0] = False
    return keep[lab]


def ridge_grids(view, mask: np.ndarray, lines: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """(heights, foreign) for the ridge search (grasp/sheet_ridge.py step 1 and the footprint check): heights above
    the table from the camera's points on the sheet (mask eroded, cables out) or on the table, the LiDAR's (when its
    pose is confirmed) where the camera saw nothing; foreign = per cell, camera points off the sheet or on a cable
    (lines = thin_dark_lines) yet above the table."""
    from scipy import ndimage

    from grasp import lidar_view as lv
    from grasp import sheet_ridge as sr
    h = view.heights(view.Cb)
    inb = (h > lv.BAND[0]) & (h < lv.BAND[1])
    lines = np.zeros(mask.shape, bool) if lines is None else lines
    on = sr.erode_mask(mask & ~lines)[view.v, view.u]
    cam, cam_n = sr.sheet_heights(h[inb], view.Cb[inb, :2], on[inb], view.lo, view.shape, view.cell)
    off = (~ndimage.binary_dilation(mask, iterations=FOREIGN_DILATE) | lines)[view.v, view.u]
    foreign = sr.foreign_grid(view.Cb[inb, :2], h[inb], off[inb], view.lo, view.shape, view.cell)
    return sr.height_map(cam, view.lid_med if view.lidar_ok else None, cam_n), foreign


def check_poses(Tb: np.ndarray, pts_b: np.ndarray, n_t: np.ndarray, d_t: float, jaw_clear: float) -> np.ndarray:
    """Which flange poses (base) keep the fingertip corners >= 6 mm over the table, stay out of the keep-out boxes and
    keep jaw_clear between the open jaws and the sheet (grasp/plan.py's own checks, run early)."""
    from grasp import arm as armcfg
    from grasp import gripper as grip
    from grasp.depth import jaw_clearance
    from grasp.plan import in_keepout, tip_corners
    boxes = armcfg.keepout_boxes()
    ok = np.zeros(len(Tb), bool)
    for i, T in enumerate(Tb):
        c = tip_corners(T)
        tcp = T[:3, 3] + grip.TCP * T[:3, 2]
        ok[i] = (float(np.min(c @ n_t + d_t)) >= 0.006 and not (boxes and in_keepout(np.vstack([c, T[:3, 3]]), boxes))
                 and jaw_clearance((pts_b - tcp) @ T[:3, :3], grip.MAX_OPEN / 2) >= jaw_clear)
    return ok


def pictures(d: str, color, K, T_bc, view, H, good, bad, chosen, drop, cables=None, nothing_under=False) -> None:
    """ridge.png (top-down) and ridge_snap.jpg (stand image; thin dark lines taken for cables in orange)."""
    import cv2

    from grasp import lidar_fuse as lf
    from grasp.tools.lidar_overlay import SCALE, heat
    k = lf.display_turn(T_bc)
    im = heat(H, 0, 0.15)
    im[~view.area] = (im[~view.area] * 0.35).astype(np.uint8)
    big = cv2.resize(im, (im.shape[1] * SCALE, im.shape[0] * SCALE), interpolation=cv2.INTER_NEAREST)

    def px(xy):
        return int(round((xy[0] - view.lo[0]) / view.cell * SCALE)), int(round((xy[1] - view.lo[1]) / view.cell * SCALE))
    for rs, col in ((bad, (0, 0, 255)), (good, (0, 255, 0))):
        for r in rs:
            a, b = r.xy - 0.02 * r.across, r.xy + 0.02 * r.across
            cv2.line(big, px(a), px(b), col, 1)
    if chosen is not None:
        h = 0.047
        a, b = chosen.xy - h * chosen.across, chosen.xy + h * chosen.across
        cv2.line(big, px(a), px(b), (255, 255, 255), 3)
        cv2.circle(big, px(chosen.xy), 6, (255, 255, 255), 2)
        cv2.circle(big, px(drop), 6, (255, 0, 255), 2)
    big = np.ascontiguousarray(np.rot90(big, k))
    lines = [f"ridges: {len(good)} pinchable (green), {len(bad)} vetoed (red)",
             "LiDAR hints: " + ("on" if view.lidar_ok else "off (" + "; ".join(view.pose.tried)[:50] + ")")
             + ("; --nothing-under: high pinches allowed" if nothing_under else "")]
    if chosen is not None:
        lines += [f"chosen: {100 * chosen.height:.1f} cm high, {1000 * chosen.width:.0f} mm wide at the tips "
                  f"({100 * chosen.tip_h:.1f} cm), top {1000 * chosen.top_width:.0f} mm",
                  f"yaw {chosen.yaw_deg:.0f} deg, score {chosen.score:.2f}, hollow {chosen.hollow}, "
                  f"solid {chosen.solid}, higher {chosen.higher}, not sheet {chosen.foreign}"]
    lines += [f"vetoed: {r.veto[:70]}" for r in bad[:3]]
    panel = np.zeros((22 + 19 * len(lines), max(big.shape[1], 620), 3), np.uint8)
    for i, s in enumerate(lines):
        cv2.putText(panel, s, (6, 18 + 19 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (230, 230, 230), 1, cv2.LINE_AA)
    out = np.zeros((big.shape[0] + panel.shape[0], panel.shape[1], 3), np.uint8)
    out[:big.shape[0], :big.shape[1]] = big
    out[big.shape[0]:] = panel
    cv2.imwrite(os.path.join(d, "ridge.png"), out)
    vis = color.copy()
    if cables is not None:
        vis[cables] = (0, 140, 255)
    if chosen is not None:
        z = sr_table_z(view, chosen.xy)
        for p, col, rad in (((chosen.xy - 0.047 * chosen.across), (255, 255, 255), 4),
                            ((chosen.xy + 0.047 * chosen.across), (255, 255, 255), 4),
                            (chosen.xy, (0, 255, 0), 8), (drop, (255, 0, 255), 8)):
            q = np.linalg.inv(T_bc) @ np.r_[p, z + chosen.height, 1.0]
            uv = K @ q[:3]
            cv2.circle(vis, (int(uv[0] / uv[2]), int(uv[1] / uv[2])), rad, col, 3)
    cv2.imwrite(os.path.join(d, "ridge_snap.jpg"), vis)


def first_touchable(spots: list, view, bad: list, flat: bool, max_try: int = 12):
    """The first spot the arm can touch straight down (grasp/touch_grasp.plan_touch) or None; the others tried go to
    `bad` with why. A fold: its jaw line (both flips), tilted about the jaw axis if needed, as touch_plan.py; a flat
    spot: straight down, the jaw line across the pull first, then the others."""
    from grasp import arm as armcfg
    from grasp import contact
    from grasp import touch_grasp as tg
    from ik.yam_ik import YamIK
    cfg = contact.load_config()
    t = contact.load_table()
    n, d = t if t is not None else (view.n_t, view.d_t)
    ik, q_rest, boxes = YamIK(), np.radians(armcfg.rest_deg()), armcfg.keepout_boxes()
    for r in spots[:max_try]:
        y = r.yaw_deg
        yaws = (y, y + 180.0, y + 90.0, y + 270.0) if flat else (y, y + 180.0)
        p, _ = tg.plan_touch(ik, r.xy, yaws, n, d, cfg, h_pre=tg.pre_height(r.height, cfg), q_rest=q_rest, boxes=boxes,
                             tilts=(0.0,) if flat else tg.TILTS)
        if p is not None:
            if flat:
                r.across = np.array([np.cos(np.radians(p["yaw"])), np.sin(np.radians(p["yaw"]))])
            return r
        r.veto = ("flat: " if flat else "") + "the arm can't touch straight down here"
        bad.append(r)
    return None


def sr_table_z(view, xy) -> float:
    from grasp.sheet_ridge import table_z
    return table_z(view.n_t, view.d_t, xy)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=os.environ.get("GRASP_SHEET_SEG", ""), help="sheet segmenter (GRASP_SHEET_SEG)")
    ap.add_argument("--cap", default=None, help="reuse this capture folder (its old outputs are replaced)")
    ap.add_argument("--serial", default=None)
    ap.add_argument("--lidar", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--band", default=os.environ.get("GRASP_BAND", "-0.30,0.40,-0.50,-0.12"), help="x0,x1,y0,y1 base [m]")
    ap.add_argument("--patch", type=float, default=0.05, help="object.npy: camera points within this of the ridge [m]")
    ap.add_argument("--border", type=int, default=15, help="ignore sheet pixels this close to the image border [px]")
    ap.add_argument("--min-height", type=float, default=0.03)
    ap.add_argument("--jaw-clear", type=float, default=0.008)
    ap.add_argument("--pull", default="auto", choices=["auto", "left", "right", "up", "down"])
    ap.add_argument("--pull-choices", default="left,right")
    ap.add_argument("--pull-dist", type=float, default=None)
    ap.add_argument("--pull-margin", type=float, default=0.08)
    ap.add_argument("--pull-min", type=float, default=0.10)
    ap.add_argument("--pull-max", type=float, default=0.40)
    ap.add_argument("--exclude-xy", default="", help="'x,y;x,y' base [m]: spots where a grasp already failed")
    ap.add_argument("--exclude-r", type=float, default=0.08)
    ap.add_argument("--frames", type=int, default=15,
                    help="camera depth = per-pixel median of this many frames, flickering pixels dropped (1 = a single "
                         "frame, as before 12-10 19:10)")
    ap.add_argument("--capture-to", default=None, help="only capture (camera + LiDAR unless --lidar off) into this new "
                    "folder and stop (grasp/tools/station_clear.py: one picture for the objects and the sheet)")
    ap.add_argument("--nothing-under", action="store_true",
                    help="the operator checked that nothing is under the sheet: allow pinching tall folds high up "
                         "(off by default; leave it off when the sheet may lie over clutter)")
    ap.add_argument("--touch", action="store_true",
                    help="for the touch grasp (station_clear.py --touch): keep the first pinchable fold the arm can "
                         "touch straight down (grasp/touch_grasp.py), instead of checking grasp/plan.py's poses")
    ap.add_argument("--flat", action="store_true",
                    help="touch grasps only: no fold → a spot where the tarp lies flat (grasp/sheet_flat.py)")
    ap.add_argument("--reel", action="store_true",
                    help="touch grasps only (S6c): the bite that drags the most tarp out of the frame "
                         "(grasp/sheet_reel.py), folds and, with --flat, flat spots ranked together; only tarp inside "
                         "the frame; the drop walks along the frame's edge away from --drops")
    ap.add_argument("--drops", default="", help="--reel: 'x,y;x,y' base [m]: where earlier bites were dropped")
    ap.add_argument("--reel-max", type=float, default=None, help="--reel: the longest drag [m] (sheet_reel.REEL_MAX)")
    ap.add_argument("--reel-margin", type=float, default=None,
                    help="--reel: drop this far past the frame's edge [m] (sheet_reel.REEL_MARGIN)")
    a = ap.parse_args(argv)
    if a.reel and not a.touch:
        ap.error("--reel needs --touch (the bites are touch grasps)")
    if a.capture_to:
        rc = capture_into(a.capture_to, a.lidar != "off", a.serial, a.frames)
        print(f"[sheet-ridge] captured into {a.capture_to} (rc {rc})", flush=True)
        return rc
    import cv2

    from grasp import gripper as grip
    from grasp import lidar_pose as lp
    from grasp import lidar_view as lv
    from grasp import sheet_frame
    from grasp import sheet_ridge as sr
    from grasp.capture import load_capture
    from grasp.plan import t_base_cam, tip_corners
    from grasp.sheet_seg import SheetSegmenter
    from grasp.tools.lidar_calib import T_BASE_LIDAR
    from grasp.tools.lidar_overlay import read_json, resolve_model
    from grasp.tools.sheet_snap import clear_border, parse_xy_list, pull_dir

    d = a.cap or os.path.join(RUNS, f"cap_ridge_{time.strftime('%Y%m%d_%H%M%S')}")
    if not a.cap:
        rc = capture_into(d, a.lidar != "off", a.serial, a.frames)
        if rc:
            return rc
    for stale in STALE:
        if os.path.exists(os.path.join(d, stale)):
            os.remove(os.path.join(d, stale))
    color, depth, K = load_capture(d)
    meta_p = os.path.join(d, "meta.json")
    T_bc = np.array(read_json(meta_p)["T_base_cam"]) if os.path.exists(meta_p) else t_base_cam()
    mask = clear_border(SheetSegmenter.cached(resolve_model(a.model)).mask(color), a.border)
    cv2.imwrite(os.path.join(d, "sheet_mask.png"), (mask * 255).astype(np.uint8))
    if int((mask & (depth > 0)).sum()) < 200:
        print("[sheet-ridge] no sheet seen → nothing to pick")
        return NO_SHEET

    lid_p = os.path.join(d, "lidar.npz")
    use_lidar = a.lidar != "off" and os.path.exists(lid_p)
    calib = read_json(T_BASE_LIDAR) if os.path.exists(T_BASE_LIDAR) else None
    lidar = ref = None
    if use_lidar and calib is not None:
        z = np.load(lid_p)
        lidar = {k: z[k] for k in z.files}
        rp = os.path.join(calib.get("capture", ""), "lidar.npz")
        if os.path.isfile(rp):
            rz = np.load(rp)
            ref = {"points": rz["points"], "gravity": rz["gravity"] if "gravity" in rz.files else None}
    view = lv.build(depth, K, T_bc, lidar, calib, ref, lp.load_last_good() if lidar is not None else None)
    print("[sheet-ridge] " + " / ".join(view.pose.lines()), flush=True)
    path_check.save(view, d, mask_arm=True)
    if a.lidar == "on" and not view.lidar_ok:
        print("[sheet-ridge] --lidar on, but the LiDAR cannot be used: " + "; ".join(view.pose.tried), flush=True)
        return LIDAR_FAILED

    sheet = lv.sheet_cells(view, mask)
    x0, x1, y0, y1 = (float(s) for s in a.band.split(","))
    xs = view.lo[0] + (np.arange(view.shape[1]) + 0.5) * view.cell
    ys = view.lo[1] + (np.arange(view.shape[0]) + 0.5) * view.cell
    reach = (xs[None, :] >= x0) & (xs[None, :] <= x1) & (ys[:, None] >= y0) & (ys[:, None] <= y1)
    if int((sheet & reach).sum()) < 20:
        print(f"[sheet-ridge] the sheet is not in reach (GRASP_BAND {a.band}) → nothing to pick")
        return NOT_IN_REACH
    has_frame = os.path.exists(sheet_frame.CONFIG)
    if a.pull == "auto":
        a.pull = sheet_frame.choose_pull(mask, tuple(a.pull_choices.split(","))) if has_frame else "left"
    pull = pull_dir(T_bc, a.pull)
    lines = thin_dark_lines(color)
    H, foreign = ridge_grids(view, mask, lines)
    if a.nothing_under:
        print("[sheet-ridge] --nothing-under: the operator says nothing is under the sheet → tall folds may be "
              "pinched high up", flush=True)
    good, bad = sr.find(H, view.lo, view.cell, sheet, reach & view.area, pull, a.min_height,
                        parse_xy_list(a.exclude_xy), a.exclude_r, hint_grids(view), foreign, a.nothing_under)

    Cb = view.Cb
    chosen, G, S = None, None, None
    flat, drop, reel_info = False, None, None
    if a.reel:  # S6c: rank folds and flat spots by how much tarp the drag takes out of the frame
        from grasp import sheet_reel
        from grasp.sheet_flat import flat_spots
        if not has_frame:
            print("[sheet-ridge] --reel needs the tape frame (grasp/config/sheet_frame.json)", flush=True)
            return NO_FOLD
        d_max = a.reel_max if a.reel_max is not None else sheet_reel.REEL_MAX
        margin = a.reel_margin if a.reel_margin is not None else sheet_reel.REEL_MARGIN
        cands = list(good[:MAX_RIDGES])
        if a.flat:
            cands += flat_spots(H, view.lo, view.cell, sheet, reach & view.area, pull, parse_xy_list(a.exclude_xy),
                                a.exclude_r, foreign)
        if a.flat and a.nothing_under:  # a heaped tarp: press down on a billow (only with nothing under the tarp)
            from grasp.sheet_flat import billow_spots
            bil = billow_spots(H, view.lo, view.cell, sheet, reach & view.area, pull, parse_xy_list(a.exclude_xy),
                               a.exclude_r, foreign)
            print(f"[sheet-ridge] --reel --nothing-under: {len(bil)} billows to press down on", flush=True)
            cands += bil
        poly = sheet_frame.polygon_on_table(K, T_bc, sr_table_z(view, np.mean([r.xy for r in cands], 0))
                                            if cands else 0.0)
        ranked, pull = sheet_reel.rank(cands, poly, pull, d_max, margin)   # drag straight out through the pile edge
        print(f"[sheet-ridge] --reel: {len(ranked)} of {len(cands)} folds / flat spots inside the frame", flush=True)
        for r in ranked[:12]:
            is_flat = bool(r.notes) and r.notes[0] == "flat"
            if first_touchable([r], view, bad, flat=is_flat) is not None:
                chosen, flat, G, S = r, is_flat, np.zeros((0, 4, 4)), np.zeros(0)
                break
        if chosen is not None:
            drop, outside = sheet_reel.drop_point(chosen.xy, pull, chosen.drag, chosen.exit_d, parse_xy_list(a.drops))
            a.pull_dist = float(np.linalg.norm(drop - chosen.xy))
            reel_info = {"exit_m": round(chosen.exit_d, 4), "drag_m": round(a.pull_dist, 4), "ends_outside": outside,
                         "candidates": len(ranked)}
            print(f"[sheet-ridge] --reel: {'flat spot' if flat else 'fold'} {chosen.exit_d:.2f} m inside the edge → "
                  f"drag {a.pull_dist:.2f} m, ends {'outside' if outside else 'INSIDE'} the frame", flush=True)
    elif a.touch:  # 12-10 19:14: plan.py's jaw-clearance check on its tilted poses flipped with a few mm of depth
        chosen = first_touchable(good[:MAX_RIDGES], view, bad, flat=False)
        if chosen is not None:
            G, S = np.zeros((0, 4, 4)), np.zeros(0)
    for r in ([] if a.touch or a.reel else good[:MAX_RIDGES]):
        Tb, Sb = sr.grasp_poses(r, view.n_t, view.d_t, grip.TIP, corners=tip_corners)
        near = Cb[np.linalg.norm(Cb[:, :2] - r.xy, axis=1) < 0.12]
        ok = check_poses(Tb, near, view.n_t, view.d_t, a.jaw_clear)
        if ok.any():
            chosen, G, S = r, np.einsum("ij,njk->nik", np.linalg.inv(T_bc), Tb[ok]), Sb[ok]
            break
        r.veto = "no grasp clears the table, the keep-out boxes and the fold"
        bad.append(r)
    if chosen is None and a.flat and not a.reel:
        from grasp.sheet_flat import flat_spots
        spots = flat_spots(H, view.lo, view.cell, sheet, reach & view.area, pull, parse_xy_list(a.exclude_xy),
                           a.exclude_r, foreign)
        chosen = first_touchable(spots, view, bad, flat=True)
        if chosen is not None:
            flat, G, S = True, np.zeros((0, 4, 4)), np.zeros(0)
            print(f"[sheet-ridge] --flat: no fold passes → tarp lying flat at {np.round(chosen.xy, 3).tolist()} "
                  f"({len(spots)} flat spots; {', '.join(chosen.notes[1:])})", flush=True)
        else:
            print(f"[sheet-ridge] --flat: {len(spots)} flat spots, none the arm can touch straight down", flush=True)
    if chosen is not None:
        Pc = (Cb - T_bc[:3, 3]) @ T_bc[:3, :3]                      # camera frame
        near = np.linalg.norm(Cb[:, :2] - chosen.xy, axis=1) < a.patch
        obj = Pc[near].astype(np.float32)
        if drop is None and a.pull_dist is None:
            out_d = (sheet_frame.exit_distance(sheet_frame.polygon_on_table(K, T_bc, sr_table_z(view, chosen.xy)),
                                               chosen.xy, pull) if has_frame else 0.15)
            a.pull_dist = float(np.clip(out_d + a.pull_margin, a.pull_min, a.pull_max))
        if drop is None:
            drop = chosen.xy + a.pull_dist * pull
        ob_b = Cb[near]
        centre = (ob_b[:, :2].min(0) + ob_b[:, :2].max(0)) / 2      # plan_place.py moves this to --at
        drop_at = drop + (centre - chosen.xy)
    pictures(d, color, K, T_bc, view, H, good, bad, chosen, drop if drop is not None else np.zeros(2), lines,
             a.nothing_under)
    for r in bad[:4]:
        print(f"[sheet-ridge] vetoed at {np.round(r.xy, 3).tolist()}: {r.veto}", flush=True)
    if chosen is None:
        print(f"[sheet-ridge] no fold to pinch: {len(good)} ridges, none with a grasp that passes; "
              f"{len(bad)} vetoed (see ridge.png)")
        return NO_FOLD
    np.save(os.path.join(d, "object.npy"), obj)
    np.savez(os.path.join(d, "grasps_cam.npz"), G=G, S=S)
    gz = sr_table_z(view, chosen.xy) + chosen.height
    q = np.linalg.inv(T_bc) @ np.r_[chosen.xy, gz, 1.0]
    uv = K @ q[:3]
    ridge = {k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in vars(chosen).items()
             if k not in ("xy", "across", "notes")}
    # the highest tarp under the open fingers and the gripper's body: a squash pinch (touch_plan.py --squash) is
    # allowed only below it (S6c-5)
    from grasp.sheet_ridge import BODY
    cx = view.lo[0] + (np.arange(H.shape[1]) + 0.5) * view.cell
    cy = view.lo[1] + (np.arange(H.shape[0]) + 0.5) * view.cell
    under = (cx[None, :] - chosen.xy[0]) ** 2 + (cy[:, None] - chosen.xy[1]) ** 2 <= BODY[1] ** 2
    hu = H[under & np.isfinite(H)]
    tarp_h = float(hu.max()) if hu.size else float(chosen.height)
    pick = {"chosen": {"name": "sheet", "material": "composite", "conf": 1.0, "isolated": False,
                       "tarp_h_m": round(tarp_h, 4),
                       "picker": "flat" if flat else "ridge",
                       "grasp_xyz_base": [round(float(chosen.xy[0]), 4), round(float(chosen.xy[1]), 4), round(gz, 4)],
                       "fold_height_m": round(chosen.height, 4), "n_pts": int(len(obj)), "pull": a.pull,
                       "drop_xy_base": drop_at.round(4).tolist(), "drop_grasp_xy_base": drop.round(4).tolist(),
                       "grasp_uv": [round(float(uv[0] / uv[2]), 1), round(float(uv[1] / uv[2]), 1)],
                       "ridge": {**ridge, "yaw_deg": round(chosen.yaw_deg, 1)}, "grasps": int(len(S))},
            "sheet_frac": round(float(mask.mean()), 4), "model": os.path.abspath(resolve_model(a.model)),
            "lidar": {"used": view.lidar_ok, "pose": view.pose.as_dict()}, "nothing_under": bool(a.nothing_under),
            "ridges": {"pinchable": len(good), "vetoed": len(bad)}, "reel": reel_info}
    json.dump(pick, open(os.path.join(d, "pick.json"), "w"), indent=1)
    print(f"[sheet-ridge] {d}: fold at base {np.round(chosen.xy, 3).tolist()}, {100 * chosen.height:.1f} cm high, "
          f"{1000 * chosen.width:.0f} mm wide at the tips ({100 * chosen.tip_h:.1f} cm), yaw {chosen.yaw_deg:.0f} deg, "
          f"score {chosen.score:.2f}; {len(S)} grasps → pull {a.pull} {a.pull_dist:.2f} m"
          + (f"; LiDAR: hollow {chosen.hollow}, solid {chosen.solid}" if view.lidar_ok else "; camera only"))
    print(f"PULL {a.pull} {a.pull_dist:.3f}")
    print(f"CAP {d}")
    print(f"GRASP {chosen.xy[0]:.3f},{chosen.xy[1]:.3f}")
    print(f"DROP {drop_at[0]:.3f},{drop_at[1]:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
