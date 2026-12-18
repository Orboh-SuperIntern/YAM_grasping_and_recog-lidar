#!/usr/bin/env python3
"""Plan where to put the object down after the lift (YAM). **Does not move the arm.**
Writes q_carry_deg / q_place_deg / place_* into <cap_dir>/plan.json.

The place pose is the grasp pose moved horizontally to the target spot and turned about the vertical axis through
the TCP, raised by --drop-h (the object is released that high above where it was grasped). The carry pose is
--carry-h above it. lift → carry → place must solve on one IK branch, keep the arm above the table and out of the
keep-out boxes.

Where to:
  --at x,y           base-frame spot
  --to dx,dy         offset from where the object is now
  --by-material      the material from pick.json (snap.py --yoloe):
                       GRASP_BINS="metal:x,y;wood:x,y;composite:x,y" (base frame, fixed bins), if set;
                       else grasp/classification.py ROUTE_OFFSET (offset from the object, as on OpenArm)
  (none)             a free spot on a small grid in front of the arm (self-reset tests)

    python grasp/tools/plan_place.py grasp/runs/cap_xxx --by-material
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, REPO)

from grasp import arm as armcfg  # noqa: E402
from grasp import gripper as grip  # noqa: E402
from grasp.plan import floor_plane_base, se3, segment_clear, t_base_cam, tip_corners  # noqa: E402
from ik.yam_ik import YamIK  # noqa: E402

SPOTS = [(x, y) for x in (0.30, 0.35, 0.40) for y in (-0.10, 0.0, 0.10)]
LIMIT_MARGIN_DEG = float(os.environ.get("GRASP_PLACE_LIMIT_MARGIN", "5.0"))


def bins() -> dict:
    """GRASP_BINS → {material: (x, y)}."""
    out = {}
    for part in (os.environ.get("GRASP_BINS") or "").split(";"):
        if part.strip():
            k, v = part.split(":")
            out[k.strip()] = tuple(float(x) for x in v.split(","))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cap_dir")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--min-move", type=float, default=0.06, help="grid mode: at least this far from the object [m]")
    ap.add_argument("--to", default=None, help="offset dx,dy [m] from the object (base frame, right is -y)")
    ap.add_argument("--at", default=None, help="base-frame x,y [m]")
    ap.add_argument("--by-material", action="store_true", help="choose the spot from the material in pick.json")
    ap.add_argument("--scale", type=float, default=1.0, help="--to / ROUTE_OFFSET scaled by this (pipeline retries 1, 0.75, 0.5)")
    ap.add_argument("--carry-h", type=float, default=0.08, help="carry pose this high above the place pose [m]")
    ap.add_argument("--drop-h", type=float, default=float(os.environ.get("GRASP_DROP_H", "0.01")),
                    help="release the object this much higher than where it was grasped [m] (bins with walls: raise it)")
    ap.add_argument("--yaw-auto", action="store_true", help="round/square objects: try every yaw; long objects: ±30° only")
    ap.add_argument("--any-yaw", action="store_true", help="try every yaw (15° steps)")
    ap.add_argument("--drag", action="store_true",
                    help="tarp reeling (S6c, grasp/sheet_reel.py): the held tarp is dragged low to the spot, so any "
                         "yaw will do; plan.json gets \"drag\": true and run_grasp.py drags at the near speed")
    a = ap.parse_args(argv)
    if a.drag:
        a.any_yaw = True

    plan = json.load(open(os.path.join(a.cap_dir, "plan.json")))
    T_bc = t_base_cam()
    ob = np.load(os.path.join(a.cap_dir, "object.npy")) @ T_bc[:3, :3].T + T_bc[:3, 3]
    cur = np.array([(ob[:, 0].min() + ob[:, 0].max()) / 2, (ob[:, 1].min() + ob[:, 1].max()) / 2])
    n_b, d_b = floor_plane_base(a.cap_dir, T_bc)
    ik = YamIK()
    boxes = armcfg.keepout_boxes()
    Tg = np.array(plan["T_grasp_base"])
    q_grasp, q_lift = np.deg2rad(plan["q_grasp_deg"]), np.deg2rad(plan["q_lift_deg"])
    rng = np.random.default_rng(a.seed)

    if a.by_material and not a.to and not a.at:
        pick_path = os.path.join(a.cap_dir, "pick.json")
        if not os.path.exists(pick_path):
            raise SystemExit(f"[place] --by-material: no {pick_path} (run snap.py --yoloe first)")
        material = json.load(open(pick_path))["chosen"]["material"]
        b = bins()
        if b:
            xy = b.get(material) or b.get("composite") or next(iter(b.values()))
            a.at = f"{xy[0]},{xy[1]}"
            print(f"[place] --by-material: {material} → bin at {a.at} (GRASP_BINS)")
        else:
            from grasp.classification import ROUTE_OFFSET
            dx, dy = ROUTE_OFFSET.get(material, ROUTE_OFFSET["composite"])
            a.to = f"{dx},{dy}"
            print(f"[place] --by-material: {material} → offset {a.to} (ROUTE_OFFSET × {a.scale})")
    if a.to:
        off = np.array([float(v) for v in a.to.split(",")]) * a.scale
        spots = [tuple(cur + off)]
    elif a.at:
        tgt = np.array([float(v) for v in a.at.split(",")])
        spots = [tuple(cur + (tgt - cur) * a.scale)] if a.scale != 1.0 else [tuple(tgt)]
    else:
        spots = [s for s in SPOTS if np.hypot(*(np.array(s) - cur)) >= a.min_move]
        spots = [spots[i] for i in rng.permutation(len(spots))]
    fixed = bool(a.to or a.at)
    if a.yaw_auto:
        from grasp.objects import footprint
        long_, short = footprint(ob, up=[0.0, 0.0, 1.0])
        a.any_yaw = long_ / max(short, 1e-3) < 1.6
        print(f"[place] object footprint {long_ * 1000:.0f}×{short * 1000:.0f} mm → "
              + ("any yaw" if a.any_yaw else "±30° only (keep the long object's direction)"))
    yaws = (tuple(range(0, 180, 15)) + tuple(range(-15, -180, -15)) + (180,)) if a.any_yaw else (0, 15, -15, 30, -30)

    tcp_g = Tg[:3, 3] + grip.TCP * Tg[:3, 2]
    seeds = [q_grasp, q_lift, np.deg2rad(armcfg.prefer_deg())] + [ik.random_q(rng) for _ in range(4)]

    def solve(T, seed):
        best = None
        for sd in [seed] + seeds:
            q, ok, _, _ = ik.solve(se3(T), sd, max_iter=200)
            if ok and ik.within_limits(q):
                dmax = float(np.max(np.abs(np.rad2deg(q - seed))))
                if best is None or dmax < best[0]:
                    best = (dmax, q)
        return best

    def place_T(tgt, yaw):
        c, s_ = np.cos(np.radians(yaw)), np.sin(np.radians(yaw))
        Rz = np.eye(4); Rz[:2, :2] = [[c, -s_], [s_, c]]
        Tc = np.eye(4); Tc[:3, 3] = -tcp_g
        Tb = np.eye(4); Tb[:3, 3] = tcp_g + np.r_[np.asarray(tgt) - cur, a.drop_h]
        Tp = Tb @ Rz @ Tc @ Tg
        Tcarry = Tp.copy(); Tcarry[2, 3] += a.carry_h
        return Tp, Tcarry

    def margin_deg(qs):
        return min(float(np.min(np.rad2deg(np.minimum(q - ik.lo, ik.hi - q)))) for q in qs)

    why, best = {}, None
    for tgt in spots:
        for yaw in (yaws if fixed else rng.permutation(yaws)):
            yaw = int(yaw)
            Tp, Tcarry = place_T(tgt, yaw)
            sp = solve(Tp, q_grasp)
            if sp is None or sp[0] > 90:
                why["place_ik"] = why.get("place_ik", 0) + 1; continue
            sc = solve(Tcarry, sp[1])
            if sc is None or sc[0] > 30:
                why["carry_ik"] = why.get("carry_ik", 0) + 1; continue
            qp, qc = sp[1], sc[1]
            if float(np.min(tip_corners(ik.fk_T(qp)) @ n_b + d_b)) < 0.006:
                why["tips_low"] = why.get("tips_low", 0) + 1; continue
            if not (segment_clear(ik, q_lift, qc, n_b, d_b, 0.03, boxes) and segment_clear(ik, qc, qp, n_b, d_b, 0.006, boxes)):
                why["path"] = why.get("path", 0) + 1; continue
            m = margin_deg((qc, qp))
            if m < LIMIT_MARGIN_DEG:
                why["limit_margin"] = why.get("limit_margin", 0) + 1; continue
            if best is None or m > best[0]:
                best = (m, qc, qp, np.asarray(tgt), yaw)
            if not fixed:
                break  # grid mode: first good spot
        if best is not None and not fixed:
            break
    if best is None:
        print(f"[place] skipped: {why}")
        print(f"[place] no reachable placement found (object at {np.round(cur, 3).tolist()})")
        return 1
    m, qc, qp, tgt, yaw = best
    plan.update(q_carry_deg=np.rad2deg(qc).tolist(), q_place_deg=np.rad2deg(qp).tolist(),
                place_target_xy=np.round(tgt, 4).tolist(), place_yaw_deg=int(yaw), place_from_xy=cur.round(3).tolist(),
                drag=bool(a.drag), carry_h=a.carry_h)
    json.dump(plan, open(os.path.join(a.cap_dir, "plan.json"), "w"), indent=2)
    print(f"[place] from {np.round(cur, 3).tolist()} to {np.round(tgt, 3).tolist()} yaw {yaw:+d} deg; "
          f"min joint-limit margin {m:.1f}°; q_place {np.round(np.rad2deg(qp), 1).tolist()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
