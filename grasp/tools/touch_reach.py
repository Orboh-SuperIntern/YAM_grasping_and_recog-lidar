#!/usr/bin/env python3
"""Where on the station can the arm do a touch-down (grasp/contact.py)? Offline: no robot, no camera.

For every cell of a grid over GRASP_BAND and every jaw line (yaw 0..150 deg, both flips), the touch-mode chain must
solve with the same rules as plan.py:
    above (pregrasp + 10 cm) → pregrasp (8 cm back along the approach) → start (lowest open fingertip corner at
    table + 3 cm) → bottom (table − 20 mm, the backstop) → lift (bottom + 12 cm),
all within the IK box, each pose within 45 deg of the start pose, the arm above the table and out of the keep-out
boxes from rest to above / above → pre → start. The approach tilts only about the jaw axis (both pads level): tilts
are tried in the order given (default 0, ±10, ±20 deg) and the smallest that works is kept.

Output (--out, default grasp/runs/touch_reach/<ts>/): reach.json (per cell and jaw line: the smallest tilt or null,
and which flip), reach.png on the stand camera picture of --cap (green = straight down for most jaw lines, yellow =
only some jaw lines or only tilted, red = none; the tape frame in white), and a summary on stdout.

    python grasp/tools/touch_reach.py --cap grasp/runs/cap_station_20261210_162832 [--step 0.04] [--jobs 10]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from grasp import arm as armcfg  # noqa: E402
from grasp import contact  # noqa: E402

YAWS = (0.0, 30.0, 60.0, 90.0, 120.0, 150.0)
_W = {}


def _init(n, d, tilts, arm_clear, floor_clear, max_branch, pre=0.08, above=0.10):
    from ik.yam_ik import YamIK
    ik = YamIK()
    rng = np.random.default_rng(0)
    seeds = [np.radians(armcfg.prefer_deg())] + [np.radians(s) for s in armcfg.ik_seeds_deg()] + \
            [np.radians(armcfg.rest_deg()), (ik.lo + ik.hi) / 2] + [ik.random_q(rng) for _ in range(2)]
    lo, hi = armcfg.ik_box_rad()
    _W.update(ik=ik, n=np.asarray(n, float), d=float(d), tilts=tilts, seeds=seeds, lo=lo, hi=hi,
              boxes=armcfg.keepout_boxes(), q_rest=np.radians(armcfg.rest_deg()), arm_clear=arm_clear,
              floor_clear=floor_clear, max_branch=np.radians(max_branch), pre=pre, above=above)


def _solve(T, first):
    import pinocchio as pin
    ik = _W["ik"]
    for sd in ([first] if first is not None else []) + _W["seeds"]:
        q, ok, _, _ = ik.solve(pin.SE3(T[:3, :3].copy(), T[:3, 3].copy()), sd, max_iter=150)
        if ok and ik.within_limits(q) and np.all(q >= _W["lo"]) and np.all(q <= _W["hi"]):
            return q
    return None


def chain_ok(xy, yaw, tilt):
    """Does the whole touch-mode chain solve for this spot / jaw line / tilt? Returns the start joints or None."""
    from grasp.plan import segment_clear
    ik, n, d = _W["ik"], _W["n"], _W["d"]
    Ts = contact.touch_pose(xy, yaw, n, d, contact.TouchConfig.start_above_mm / 1000, tilt)
    qs = _solve(Ts, None)
    if qs is None:
        return None
    Tb = contact.touch_pose(xy, yaw, n, d, -contact.TouchConfig.backstop_mm / 1000, tilt)
    Tp = Ts.copy(); Tp[:3, 3] -= _W["pre"] * Ts[:3, 2]
    Ta = Tp.copy(); Ta[2, 3] += _W["above"]
    Tl = Tb.copy(); Tl[2, 3] += 0.12
    qq = [_solve(T, qs) for T in (Tb, Tp, Ta, Tl)]
    if any(q is None for q in qq) or max(np.max(np.abs(q - qs)) for q in qq) > _W["max_branch"]:
        return None
    qb, qp, qa, _ = qq
    if not segment_clear(ik, _W["q_rest"], qa, n, d, _W["arm_clear"], _W["boxes"]):
        return None
    if not (segment_clear(ik, qa, qp, n, d, _W["floor_clear"], _W["boxes"])
            and segment_clear(ik, qp, qs, n, d, _W["floor_clear"], _W["boxes"])):
        return None
    if np.max(np.abs(np.rad2deg(qb - qs))) > 30:  # the 5 cm descent must not swing the wrist around
        return None
    return qs


def ceiling(xy, h0=0.03, h1=0.30, iters=7):
    """Highest lowest-corner height [m] from which a straight-down pose solves here (best jaw line / flip), or 0."""
    best = 0.0
    for yaw in YAWS:
        for flip in (0.0, 180.0):
            T = contact.touch_pose(np.asarray(xy), yaw + flip, _W["n"], _W["d"], h0)
            if _solve(T, None) is None:
                continue
            lo, hi = h0, h1
            for _ in range(iters):
                mid = (lo + hi) / 2
                if _solve(contact.touch_pose(np.asarray(xy), yaw + flip, _W["n"], _W["d"], mid), None) is None:
                    hi = mid
                else:
                    lo = mid
            best = max(best, lo)
    return best


def cell(xy):
    out = []
    for yaw in YAWS:
        best = None
        for tilt in _W["tilts"]:
            for flip in (0.0, 180.0):
                if chain_ok(np.asarray(xy), yaw + flip, tilt) is not None:
                    best = {"tilt": tilt, "flip": bool(flip)}
                    break
            if best:
                break
        out.append(best)
    return out, ceiling(xy)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cap", default=None, help="capture dir: its table plane and stand picture (else the plane z = GRASP_FLOOR_Z or 0)")
    ap.add_argument("--band", default=os.environ.get("GRASP_BAND", "-0.30,0.40,-0.50,-0.12"), help="x0,x1,y0,y1 [m, base]")
    ap.add_argument("--step", type=float, default=0.04)
    ap.add_argument("--tilts", default="0,10,-10,20,-20", help="tilts about the jaw axis to try, in order [deg]")
    ap.add_argument("--arm-clear", type=float, default=0.02)
    ap.add_argument("--floor-clear", type=float, default=0.006)
    ap.add_argument("--max-branch-deg", type=float, default=45.0)
    ap.add_argument("--pre", type=float, default=0.08, help="pregrasp: this far back along the approach from the start [m]")
    ap.add_argument("--above", type=float, default=0.10, help="above: the pregrasp raised this much [m]")
    ap.add_argument("--jobs", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)

    if a.cap:
        from grasp.plan import floor_plane_base, t_base_cam
        T_bc = t_base_cam()
        n, d = floor_plane_base(a.cap, T_bc)
    else:
        n, d = np.array([0.0, 0.0, 1.0]), -float(os.environ.get("GRASP_FLOOR_Z", "0") or 0)
    x0, x1, y0, y1 = (float(v) for v in a.band.split(","))
    xs, ys = np.arange(x0, x1 + 1e-9, a.step), np.arange(y0, y1 + 1e-9, a.step)
    cells = [(float(x), float(y)) for y in ys for x in xs]
    tilts = [float(t) for t in a.tilts.split(",")]
    out = a.out or os.path.join("grasp", "runs", "touch_reach", time.strftime("%Y%m%d_%H%M%S"))
    os.makedirs(out, exist_ok=True)
    print(f"[reach] {len(cells)} cells x {len(YAWS)} jaw lines x {len(tilts)} tilts x 2 flips, {a.jobs} jobs; "
          f"table n={np.round(n, 4).tolist()} d={d:+.4f}", flush=True)
    t0 = time.time()
    with Pool(a.jobs, initializer=_init, initargs=(n, d, tilts, a.arm_clear, a.floor_clear, a.max_branch_deg,
                                                   a.pre, a.above)) as p:
        both = p.map(cell, cells, chunksize=2)
    res = [b[0] for b in both]
    ceil = np.array([b[1] for b in both])
    print(f"[reach] {time.time() - t0:.0f} s", flush=True)

    straight = np.array([sum(1 for r in rr if r and r["tilt"] == 0) for rr in res])
    any_ = np.array([sum(1 for r in rr if r) for rr in res])
    nl = len(YAWS)
    print(f"[reach] straight down for at least one jaw line: {int(np.sum(straight > 0))}/{len(cells)} cells; "
          f"for every jaw line: {int(np.sum(straight == nl))}; with tilt <= {max(abs(t) for t in tilts):.0f} deg "
          f"for at least one: {int(np.sum(any_ > 0))}; nothing: {int(np.sum(any_ == 0))}")
    ok = ceil > 0
    print(f"[reach] straight-down ceiling (highest start of a descent, best jaw line): median "
          f"{np.median(ceil[ok]) * 100:.0f} cm, 10-90% {np.percentile(ceil[ok], 10) * 100:.0f}-"
          f"{np.percentile(ceil[ok], 90) * 100:.0f} cm over {int(ok.sum())} cells; none in {int((~ok).sum())}")
    for k, yaw in enumerate(YAWS):
        print(f"  jaw line {yaw:5.0f} deg: straight down {sum(1 for rr in res if rr[k] and rr[k]['tilt'] == 0):4d}, "
              f"tilted {sum(1 for rr in res if rr[k] and rr[k]['tilt'] != 0):4d}, none {sum(1 for rr in res if not rr[k]):4d}")
    with open(os.path.join(out, "reach.json"), "w") as f:
        json.dump({"n": np.asarray(n).tolist(), "d": float(d), "step": a.step, "band": [x0, x1, y0, y1],
                   "pre": a.pre, "above": a.above, "yaws": list(YAWS), "tilts": tilts,
                   "cells": [{"xy": c, "lines": r, "ceiling_m": float(h)} for c, r, h in zip(cells, res, ceil)]},
                  f, indent=0)
    if a.cap:
        picture(a.cap, T_bc, n, d, cells, straight, any_, nl, os.path.join(out, "reach.png"))
        picture(a.cap, T_bc, n, d, cells, straight, any_, nl, os.path.join(out, "ceiling.png"), ceil=ceil)
    print(f"[reach] wrote {out}/reach.json" + (" and reach.png" if a.cap else ""))
    return 0


def picture(cap, T_bc, n, d, cells, straight, any_, nl, path, ceil=None):
    import cv2
    img = cv2.imread(os.path.join(cap, "color.png"))
    with open(os.path.join(cap, "intrinsics.json")) as f:
        K = np.array(json.load(f)["K"])
    Tcb = np.linalg.inv(T_bc)
    for i, ((x, y), s, a_) in enumerate(zip(cells, straight, any_)):
        z = float((-d - n[0] * x - n[1] * y) / n[2])
        pc = Tcb[:3, :3] @ np.array([x, y, z]) + Tcb[:3, 3]
        if pc[2] <= 0:
            continue
        u, v = (K @ (pc / pc[2]))[:2]
        if ceil is None:
            col = (0, 200, 0) if s >= nl // 2 else (0, 220, 220) if a_ > 0 else (0, 0, 230)
            txt = str(int(s))
        else:
            h = ceil[i] * 100
            col = (0, 200, 0) if h >= 20 else (0, 220, 220) if h >= 10 else (0, 0, 230)
            txt = f"{h:.0f}"
        cv2.circle(img, (int(round(u)), int(round(v))), 8, col, -1)
        cv2.putText(img, txt, (int(u) - 6, int(v) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0, 0, 0), 1)
    try:
        with open(os.path.join(os.path.dirname(__file__), "..", "config", "sheet_frame.json")) as f:
            poly = np.array(json.load(f)["polygon_px"], np.int32)
        cv2.polylines(img, [poly], True, (255, 255, 255), 2)
    except Exception:  # noqa: BLE001  picture only
        pass
    title = (f"touch-down reach: number = jaw lines (of {nl}) straight down; green >= {nl // 2}, yellow = some or tilted "
             "only, red = none") if ceil is None else ("straight-down ceiling: highest fingertip start [cm] (best jaw line); "
                                                       "green >= 20, yellow >= 10, red < 10")
    cv2.putText(img, title, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1)
    cv2.imwrite(path, img)


if __name__ == "__main__":
    sys.exit(main())
