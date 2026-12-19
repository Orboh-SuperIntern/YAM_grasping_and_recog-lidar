#!/usr/bin/env python3
"""Touch-grasp plan for the tarp (plan step S5, 2026-12-10, Sun). **Moves nothing.** The same job as grasp/plan.py for
a fold of grasp/tools/sheet_ridge.py, but for the touch grasp (grasp/touch_grasp.py): straight down over the fold, the
jaws across it, tilted only about the jaw axis; the fingertips will find the table under the tarp by touch at run
time (grasp/run_grasp.py runs a plan with "mode": "touch" as the touch grasp).

In: <cap_dir>/pick.json "chosen" (sheet_ridge.py: grasp_xyz_base, ridge.yaw_deg, fold_height_m), or --at x,y and
--yaw / --crest for a spot of your own. The table plane: the touched one (grasp/config/table_touch.json, needed for
run_grasp.py --go), else the capture's camera plane (dry runs only). Out: <cap_dir>/plan.json (nothing on failure,
exit 1), as plan.py: q_above/pre/grasp/lift_deg, T_grasp_base, tcp_base, floor + "mode": "touch" and "touch".

    PYTHONPATH=. $PY grasp/tools/touch_plan.py grasp/runs/cap_station_X --q=0,0,0,0,0,0
    PYTHONPATH=. $PY grasp/tools/touch_plan.py grasp/runs/X --at 0.12,-0.25 --yaw 90 --crest 0.06
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from grasp import arm as armcfg  # noqa: E402
from grasp import contact  # noqa: E402
from grasp import touch_grasp as tg  # noqa: E402


def table_plane(cap_dir: str, which: str):
    """(n, d, source): the touched plane, or the capture's camera plane."""
    t = contact.load_table() if which in ("auto", "touch") else None
    if t is not None:
        return t[0], t[1], "touch"
    if which == "touch":
        raise SystemExit("[touch-plan] --plane touch: no grasp/config/table_touch.json (touch_test.py touch --save-plane)")
    from grasp.plan import floor_plane_base, t_base_cam
    n, d = floor_plane_base(cap_dir, t_base_cam())
    return np.asarray(n, float), float(d), "camera"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cap_dir")
    ap.add_argument("--q", default=None, help="current joint angles [deg, 6] (default GRASP_REST)")
    ap.add_argument("--at", default=None, help="spot x,y [m, base] instead of pick.json")
    ap.add_argument("--yaw", type=float, default=None, help="jaw line [deg, base] (default: across the fold; with --at 0)")
    ap.add_argument("--crest", type=float, default=None, help="fold crest above the table [m] (default pick.json)")
    ap.add_argument("--plane", choices=("auto", "touch", "camera"), default="auto")
    ap.add_argument("--tilts", default=",".join(f"{t:g}" for t in tg.TILTS), help="tilts about the jaw axis [deg]")
    ap.add_argument("--above", type=float, default=tg.ABOVE)
    ap.add_argument("--lift", type=float, default=tg.LIFT)
    ap.add_argument("--arm-clear", type=float, default=0.02)
    ap.add_argument("--floor-clear", type=float, default=0.006)
    ap.add_argument("--squash", action="store_true",
                    help="nothing under the tarp (S6c-5): the descent may stop where the tarp pushes back and pinch "
                         "there (contact.TouchMonitor 'squash'), below the tarp surface from pick.json tarp_h_m")
    a = ap.parse_args(argv)

    out_p = os.path.join(a.cap_dir, "plan.json")
    if os.path.exists(out_p):
        os.remove(out_p)  # never leave an older plan behind a failed one
    pick = {}
    pj = os.path.join(a.cap_dir, "pick.json")
    if os.path.exists(pj):
        pick = json.load(open(pj)).get("chosen", {})
    if a.at:
        xy = np.array([float(v) for v in a.at.split(",")])
        yaw = 0.0 if a.yaw is None else a.yaw
        crest = a.crest
    else:
        if not pick:
            raise SystemExit(f"[touch-plan] no {pj} (grasp/tools/sheet_ridge.py) and no --at")
        xy = np.array(pick["grasp_xyz_base"][:2], float)
        yaw = a.yaw if a.yaw is not None else float(pick.get("ridge", {}).get("yaw_deg", 0.0))
        crest = a.crest if a.crest is not None else pick.get("fold_height_m")

    from ik.yam_ik import YamIK
    cfg = contact.load_config()
    ik = YamIK()
    n, d, src = table_plane(a.cap_dir, a.plane)
    q0 = np.radians(armcfg.parse_q(a.q) or armcfg.rest_deg())
    h_pre = tg.pre_height(crest, cfg)
    tilts = [float(t) for t in a.tilts.split(",") if t.strip()]
    # a fold: the jaws across it (both flips); tarp lying flat (sheet_ridge.py --flat): any jaw line will do
    yaws = (yaw, yaw + 180.0) + ((yaw + 90.0, yaw + 270.0) if pick.get("picker") == "flat" and not a.at else ())
    p, why = tg.plan_touch(ik, xy, tuple(y % 360.0 for y in yaws), n, d, cfg, h_pre=h_pre, q_rest=q0,
                           boxes=armcfg.keepout_boxes(), above=a.above, lift=a.lift, tilts=tilts,
                           arm_clear=a.arm_clear, floor_clear=a.floor_clear)
    print(f"[touch-plan] spot {np.round(xy, 3).tolist()}, jaw line {yaw:.0f} deg, crest "
          f"{'?' if crest is None else f'{crest * 100:.1f} cm'} → descent from {h_pre * 1000:.0f} mm; table plane from "
          f"{src}" + ("" if src == "touch" else " (dry runs only: run_grasp.py --go needs the touched plane)"), flush=True)
    if p is None:
        print(f"[touch-plan] no touch approach the arm can do here: {'; '.join(why[:8])}")
        return 1
    extra = {"material": pick.get("material", "composite"), "mat_conf": pick.get("mat_conf", pick.get("conf")),
             "score": pick.get("ridge", {}).get("score"), "picker": pick.get("picker"),
             "crest_m": None if crest is None else float(crest)}
    plan = tg.plan_json(p, q0, n, d, src, cfg, **extra)
    if a.squash:
        tarp_h = pick.get("tarp_h_m", crest)
        if tarp_h is None:
            print("[touch-plan] --squash: no tarp height (pick.json tarp_h_m or the crest): squash off", flush=True)
        else:
            plan["touch"]["squash_below_h"] = float(tarp_h) - cfg.squash_margin_mm / 1000
            print(f"[touch-plan] --squash: pinch where the tarp pushes back ({cfg.squash_mm:.0f} mm lag) below "
                  f"{plan['touch']['squash_below_h'] * 1000:.0f} mm (tarp {float(tarp_h) * 1000:.0f} mm)", flush=True)
    with open(out_p, "w") as f:
        json.dump(plan, f, indent=2)
    print(f"[touch-plan] jaw line {p['yaw']:.0f} deg, tilt {p['tilt']:+.0f} deg, descent {p['path_s']:.1f} s"
          + (f" (skipped: {'; '.join(why[:4])})" if why else ""))
    for k in ("q_above_deg", "q_pre_deg", "q_grasp_deg", "q_lift_deg"):
        print(f"  {k:12s} " + " ".join(f"{v:+7.1f}" for v in plan[k]))
    print(f"  TCP {np.round(plan['tcp_base'], 3).tolist()} (nominal: the fingertips on the table; the press commands "
          f"{cfg.press_mm:.0f} mm deeper)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
