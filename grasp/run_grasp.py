#!/usr/bin/env python3
"""Execute plan.json on the YAM arm. **With --go the arm moves.** Without --go it only checks the plan (dry run).

Sequence (joint-space, minimum-jerk moves; transit speed far from the objects, near speed close to them):
  start/rest → above (transit) → pregrasp → grasp (near) → close gripper → lift (near)
  → [if placing: carry (transit) → place (near) → open → carry (near)] → rest (transit)

Before anything moves, every segment is checked: joint limits, the arm above the table (fingertips may go down to
--floor-clear only next to the grasp / place), and the keep-out boxes (GRASP_KEEPOUT_BOXES). If the gripper closes
all the way (nothing between the jaws) the object is reported as missed and the arm goes back to rest without placing.

Exit codes: 0 = done (placed, or lifted with --no-place), 3 = error / blocked / aborted, 4 = missed (empty grasp).

    python grasp/run_grasp.py grasp/runs/cap_xxx                 # dry run (checks only)
    python grasp/run_grasp.py grasp/runs/cap_xxx --go            # moves the arm
Stop: Ctrl-C, or touch ~/grasp_runs/STOP (the current move stops and the arm holds).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from grasp import arm as armcfg  # noqa: E402
from grasp import gripper as grip  # noqa: E402
from grasp.plan import arm_points, in_keepout  # noqa: E402
from ik.yam_ik import YamIK  # noqa: E402


class Blocked(SystemExit):
    pass


def check_segment(ik, qa, qb, n_b, d_b, min_h, boxes, name, n=20):
    for s in np.linspace(0, 1, n):
        q = qa + (qb - qa) * s
        if not ik.within_limits(q):
            raise Blocked(f"[run] Blocked: {name} leaves the joint limits")
        P = arm_points(ik, q)
        h = float(np.min(P @ n_b + d_b))
        if h < min_h:
            raise Blocked(f"[run] Blocked: {name} brings the arm {h * 1000:.0f} mm above the table (min {min_h * 1000:.0f} mm)")
        if boxes and in_keepout(P, boxes):
            raise Blocked(f"[run] Blocked: {name} enters a keep-out box (GRASP_KEEPOUT_BOXES)")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cap_dir")
    ap.add_argument("--go", action="store_true", help="actually move the arm")
    ap.add_argument("--start", default=None, help="dry run: start pose [deg, 6] (default GRASP_REST). With --go the robot is read")
    ap.add_argument("--transit-dps", type=float, default=float(os.environ.get("GRASP_TRANSIT_DPS", "45")),
                    help="peak joint speed away from the objects [deg/s]")
    ap.add_argument("--near-dps", type=float, default=float(os.environ.get("GRASP_NEAR_DPS", "15")),
                    help="peak joint speed near the objects [deg/s]")
    ap.add_argument("--gripper-s", type=float, default=0.8, help="time to open / close the gripper [s]")
    ap.add_argument("--hold-s", type=float, default=0.3, help="wait after closing before lifting [s]")
    ap.add_argument("--floor-clear", type=float, default=0.004, help="min fingertip height above the table next to the object [m]")
    ap.add_argument("--arm-clear", type=float, default=0.02, help="min arm height above the table during transits [m]")
    ap.add_argument("--empty-below", type=float, default=float(os.environ.get("GRASP_EMPTY_BELOW", "0.03")),
                    help="gripper reading (normalised, 0 = closed) below which the grasp counts as empty")
    ap.add_argument("--no-place", action="store_true", help="lift and come back without placing (hold the object at rest)")
    ap.add_argument("--channel", default=None, help="CAN channel (default GRASP_CAN_CHANNEL or can0)")
    ap.add_argument("--sim", action="store_true", help="run against i2rt's MuJoCo SimRobot instead of the real arm")
    ap.add_argument("--no-record", action="store_true", help="do not record cameras / motor log (grasp/recorder.py)")
    a = ap.parse_args(argv)

    plan = json.load(open(os.path.join(a.cap_dir, "plan.json")))
    ik = YamIK()
    boxes = armcfg.keepout_boxes()
    fl = plan.get("floor") or {"n": [0, 0, 1], "d": -float(os.environ.get("GRASP_FLOOR_Z", "0"))}
    n_b, d_b = np.array(fl["n"]), float(fl["d"])
    rad = lambda k: np.deg2rad(plan[k])  # noqa: E731
    q_rest = np.deg2rad(armcfg.rest_deg())
    place = not a.no_place and "q_place_deg" in plan
    if not a.no_place and not place:
        print("[run] plan.json has no place pose (grasp/tools/plan_place.py): the object will be lifted and brought back")

    arm = None
    rec_dir, cams = None, []
    if a.go and not a.sim and not a.no_record:
        # dataset: cameras record in their own processes, started BEFORE the robot so their start-up load never
        # overlaps i2rt's control loop (2026-12-02: in-process recording stalled it and tripped the motor watchdog)
        from grasp import recorder
        rec_dir = os.path.join(a.cap_dir, "exec")
        k = 2
        while os.path.exists(rec_dir):
            rec_dir = os.path.join(a.cap_dir, f"exec_{k}"); k += 1
        cams = recorder.start_cameras(rec_dir)
        t_w = time.time()
        while time.time() - t_w < 15 and not all(c.n > 0 or c.error for c in cams):
            time.sleep(0.2)
        print(f"[run] recording to {rec_dir}: " + ", ".join(f"{c.name} {'streaming' if c.n else 'NOT streaming'}" for c in cams),
              flush=True)
    if a.go or a.sim:
        from grasp.yam_robot import YamArm
        try:
            arm = YamArm.connect(a.channel, sim=a.sim)
        except BaseException:
            for c in cams:
                c.stop()
            raise
        q_start = arm.q()
    else:
        q_start = np.deg2rad(armcfg.parse_q(a.start) or armcfg.rest_deg())

    # (name, q, speed, min height of the arm along the segment)
    T, N = a.transit_dps, a.near_dps
    steps = [("start→above", rad("q_above_deg"), T, a.arm_clear),
             ("above→pregrasp", rad("q_pre_deg"), N, a.floor_clear),
             ("pregrasp→grasp", rad("q_grasp_deg"), N, a.floor_clear),
             ("CLOSE", None, None, None),
             ("grasp→lift", rad("q_lift_deg"), N, a.floor_clear)]
    if place:
        steps += [("lift→carry", rad("q_carry_deg"), T, a.arm_clear),
                  ("carry→place", rad("q_place_deg"), N, a.floor_clear),
                  ("OPEN", None, None, None),
                  ("place→carry", rad("q_carry_deg"), N, a.floor_clear),
                  ("carry→rest", q_rest, T, a.arm_clear)]
    else:
        steps += [("lift→rest", q_rest, T, a.arm_clear)]

    # ---- check everything before moving ----
    q = q_start
    try:
        for name, qt, _, h in steps:
            if qt is None:
                continue
            check_segment(ik, q, qt, n_b, d_b, h, boxes, name)
            q = qt
    except Blocked as e:
        print(e)
        for c in cams:
            c.stop()
        if arm is not None:
            shutdown(arm, q_rest, sim=a.sim)
        return 3
    print(f"[run] check ok: {sum(s[1] is not None for s in steps)} segments clear the table / limits / keep-out boxes")
    if arm is None:
        print("[run] DRY RUN (no --go): the arm did not move")
        for name, qt, spd, _ in steps:
            if qt is not None:
                print(f"  {name:16s} @ {spd:4.0f} deg/s  " + " ".join(f"{v:+7.1f}" for v in np.rad2deg(qt)))
            else:
                print(f"  {name}")
        return 0

    from grasp.yam_robot import MotionAborted
    if rec_dir is not None:
        arm.start_mcap()
    t0 = time.time()
    rc = 0
    g_hold = None
    try:
        arm.set_gripper(grip.OPEN, a.gripper_s, "open")
        for name, qt, spd, _ in steps:
            if name == "CLOSE":
                g = arm.set_gripper(grip.CLOSE, a.gripper_s, "close")
                time.sleep(a.hold_s)
                g = arm.gripper()
                if g < a.empty_below:
                    print(f"[run] gripper closed to {g:.3f} (< {a.empty_below}): nothing between the jaws — missed")
                    arm.set_gripper(grip.OPEN, a.gripper_s, "open")
                    arm.move_to(rad("q_lift_deg"), N, label="grasp→lift (empty)")
                    arm.move_to(q_rest, T, label="lift→rest")
                    rc = 4
                    break
                g_hold = g
                print(f"[run] holding (gripper {g:.3f})")
                continue
            if name == "OPEN":
                arm.set_gripper(grip.OPEN, a.gripper_s, "release")
                continue
            arm.move_to(qt, spd, label=name)
        if rc == 0:
            print(f"[run] done ({time.time() - t0:.1f} s){' — placed' if place else ''}; back at rest")
    except MotionAborted as e:
        print(f"[run] Blocked: {e}. The arm holds where it is; move it to rest by hand / grasp/tools/move_to.py")
        rc = 3
    except KeyboardInterrupt:
        arm.hold()
        print("[run] Ctrl-C: holding")
        rc = 3
    finally:
        if rec_dir is not None:
            try:
                time.sleep(0.5)
                for c in cams:
                    c.stop()
                n_cmd = arm.save_commands(os.path.join(rec_dir, "commands.npz"))
                mcap = arm.stop_mcap(rec_dir)
                result = {0: "placed" if place else "lifted", 4: "missed"}.get(rc, "error")
                recorder.write_meta(a.cap_dir, rec_dir, plan, result, t0, time.time(), {
                    "gripper_holding": g_hold, "command_samples": n_cmd, "mcap": mcap,
                    "cameras": {c.name: {"frames": c.n, "error": c.error} for c in cams}})
                print(f"[run] recorded {rec_dir}: " + ", ".join(f"{c.name} {c.n} frames" + (f" ({c.error})" if c.error else "")
                                                             for c in cams) + f", {n_cmd} command samples"
                      + (", robot.mcap" if mcap else ""), flush=True)
            except Exception as e:  # noqa: BLE001  never let logging block the safe shutdown
                print(f"[run] recording failed: {e}", flush=True)
        shutdown(arm, q_rest, sim=a.sim)
    return rc


def shutdown(arm, q_rest, sim: bool = False, tol_deg: float = 4.0) -> None:
    """Release the motors safely. i2rt drops the torque on close, so only release at the rest pose (GRASP_REST must be a
    pose the arm can rest in unpowered, e.g. YAM's folded all-zero pose). Anywhere else: gravity compensation, and the
    operator guides the arm to rest by hand before the motors are released."""
    if not sim and not arm.alive():
        print("[run] i2rt's control loop is not running (motor lost communication): the motors are not holding the arm. "
              "Check the arm, support it, and check the motor wiring before the next run.", file=sys.stderr, flush=True)
    elif not sim and np.max(np.abs(np.rad2deg(arm.q() - q_rest))) > tol_deg:
        arm.gravity_comp()
        print("[run] The arm is NOT at the rest pose. Gravity compensation is on: guide the arm to the rest pose by hand, "
              "then press Enter to release the motors.", file=sys.stderr, flush=True)
        try:
            input()
        except EOFError:
            print("[run] no terminal to confirm: keeping gravity compensation for 60 s, then releasing", file=sys.stderr, flush=True)
            time.sleep(60)
    elif not sim:
        # leave the gripper closed: a fully open gripper (-5 rad) starts the next run in a 2-pi-shifted frame
        try:
            arm.set_gripper(grip.CLOSE, 0.8, "close before release")
        except Exception as e:  # noqa: BLE001
            print(f"[run] could not close the gripper before release: {e}", flush=True)
    arm.close()


if __name__ == "__main__":
    raise SystemExit(main())
