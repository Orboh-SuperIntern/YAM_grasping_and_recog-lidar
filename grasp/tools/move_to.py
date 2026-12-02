#!/usr/bin/env python3
"""Read the YAM's joint angles, or move it to a pose. **With --go the arm moves.**

    python grasp/tools/move_to.py --read                 # print joint angles [deg] (motors hold the current pose)
    python grasp/tools/move_to.py --teach                # gravity comp: move the arm by hand, angles printed live (Ctrl-C ends)
    python grasp/tools/move_to.py rest --go              # go to GRASP_REST and release the motors there
    python grasp/tools/move_to.py 0,60,60,-30,0,0 --go   # go to a pose [deg] and hold it until Enter, then go to rest

--teach is how to find GRASP_REST, GRASP_PREFER, IK seeds and the bin positions (GRASP_BINS: the TCP x,y it prints).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
from grasp import arm as armcfg  # noqa: E402
from grasp.yam_robot import YamArm  # noqa: E402
from ik.yam_ik import YamIK  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("pose", nargs="?", default=None, help="'rest' or 6 joint angles [deg]")
    ap.add_argument("--read", action="store_true")
    ap.add_argument("--teach", action="store_true")
    ap.add_argument("--go", action="store_true")
    ap.add_argument("--dps", type=float, default=30.0)
    ap.add_argument("--channel", default=None)
    a = ap.parse_args(argv)
    ik = YamIK()
    q_rest = np.deg2rad(armcfg.rest_deg())

    def show(q):
        tcp = ik.fk(q, "tcp").translation
        return f"q [deg] {','.join(f'{v:.1f}' for v in np.rad2deg(q))}   TCP [m] {np.round(tcp, 3).tolist()}"

    if a.read or a.teach:
        arm = YamArm.connect(a.channel, gravity_comp=a.teach)
        try:
            if a.read:
                print(show(arm.q()))
            else:
                print("[teach] gravity compensation: move the arm by hand. Ctrl-C ends (put the arm at rest first).")
                while True:
                    print("\r" + show(arm.q()) + f"  gripper {arm.gripper():.2f}   ", end="", flush=True)
                    time.sleep(0.2)
        except KeyboardInterrupt:
            print()
        finally:
            if a.read:
                arm.gravity_comp()
                print("[move_to] gravity comp on; releasing in 1 s — the arm must be resting", flush=True)
                time.sleep(1.0)
            arm.close()
        return 0
    if a.pose is None:
        ap.error("give a pose, --read or --teach")
    q_t = q_rest if a.pose == "rest" else np.deg2rad(armcfg.parse_q(a.pose))
    if not ik.within_limits(q_t):
        raise SystemExit("[move_to] the pose is outside the joint limits")
    print(f"[move_to] target {show(q_t)}")
    if not a.go:
        print("[move_to] DRY RUN (no --go)"); return 0
    arm = YamArm.connect(a.channel)
    try:
        arm.move_to(q_t, a.dps, label="move")
        if a.pose != "rest":
            input("[move_to] holding. Press Enter to go back to rest and release.")
            arm.move_to(q_rest, a.dps, label="→rest")
    finally:
        arm.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
