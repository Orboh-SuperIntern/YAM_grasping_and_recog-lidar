#!/usr/bin/env python3
"""Execute plan.json on the YAM arm. **With --go the arm moves.** Without --go it only checks the plan (dry run).

Sequence (joint-space, minimum-jerk moves; transit speed far from the objects, near speed close to them):
  start/rest → above (transit) → pregrasp → grasp (near) → close gripper → lift (near)
  → [if placing: carry (transit) → place (near) → open → carry (near)] → rest (transit)
A drag plan (plan.json "drag": true, grasp/tools/plan_place.py --drag; tarp reeling S6c, 2026-12-15) moves lift → carry
at the near speed: the held tarp slides over the table, and a fast pull could tear a thin bite out of the jaws.

Before anything moves, every segment is checked: joint limits, the arm above the table (fingertips may go down to
--floor-clear only next to the grasp / place), the keep-out boxes (GRASP_KEEPOUT_BOXES), and, when the capture has
one, a live obstacle in grasp/path_check.py's merged camera + LiDAR height grid (grasp/tools/sheet_ridge.py's
capture; --no-path-check turns this off). If the gripper closes all the way (nothing between the jaws) the object
is reported as missed and the arm goes back to rest without placing.

Touch plans (plan.json "mode": "touch", grasp/tools/touch_plan.py; grasp/touch_grasp.py, 2026-12-10 Sun) replace
pregrasp → grasp → close with the touch grasp: from the pregrasp the fingertips go straight down slowly, watched
(grasp/contact.py), until the table under the tarp pushes back; then a light press, a slow close keeping the press, and
the gripper's settled reading says whether tarp is held (grasp/config/contact.json hold_min). A stop that is not the
table (something solid under the tarp, the table not where it was touched, no table, the force cap) retreats and
goes back to rest without closing. A touch plan never runs blind: the plan's mode decides, not a flag; with --go it
needs the touch-calibrated table plane and a contact.json measured on this arm.

Exit codes: 0 = done (placed, or lifted with --no-place), 3 = error / blocked / aborted, 4 = missed (empty grasp),
5 = touch refused (the descent stopped on something that is not the table, or found none: <cap_dir>/touch.json).

    python grasp/run_grasp.py grasp/runs/cap_xxx                 # dry run (checks only)
    python grasp/run_grasp.py grasp/runs/cap_xxx --go            # moves the arm
    python grasp/run_grasp.py grasp/runs/cap_xxx --fake --fake-grip 0.009   # a touch plan on a virtual table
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
from grasp import contact  # noqa: E402
from grasp import gripper as grip  # noqa: E402
from grasp import path_check  # noqa: E402
from grasp import touch_grasp  # noqa: E402
from grasp.plan import arm_points, in_keepout  # noqa: E402
from ik.yam_ik import YamIK  # noqa: E402


class Blocked(SystemExit):
    pass


def check_segment(ik, qa, qb, n_b, d_b, min_h, boxes, name, n=20, grid=None):
    ignore = path_check.footprint(grid, arm_points(ik, qb), path_check.IGNORE_CELLS) if grid is not None else None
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
        if grid is not None:
            hit = path_check.obstacle_near(grid, P, min_h, ignore)
            if hit is not None:
                xy, h_obs, h_pt = hit
                raise Blocked(f"[run] Blocked: {name} passes within {min_h * 1000:.0f} mm of a live obstacle "
                              f"{h_obs * 1000:.0f} mm high near ({xy[0]:.2f}, {xy[1]:.2f}) that was not planned "
                              "around (camera + LiDAR; recapture to clear it)")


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
    ap.add_argument("--fake", action="store_true", help="run against grasp/fake_robot.py: a virtual table, no motors")
    ap.add_argument("--fake-floor", type=float, default=0.0, help="--fake: the surface under the fingertips [m above the table]")
    ap.add_argument("--fake-grip", type=float, default=0.0, help="--fake: the gripper's reading when closed (tarp ~0.009)")
    ap.add_argument("--fake-soft", default=None, help="--fake: a heaped tarp 'h,k' [m, -]: below h the fingertips lag k of "
                                                      "the depth (12-15 17:34: about 0.05,0.37)")
    ap.add_argument("--fake-slip", type=float, default=None, help="--fake: the closed jaws lose the tarp above this [m]")
    ap.add_argument("--no-path-check", action="store_true",
                    help="skip the live camera+LiDAR obstacle check (grasp/path_check.py) even if the capture has one")
    a = ap.parse_args(argv)
    if a.fake and (a.go or a.sim):
        raise SystemExit("[run] --fake excludes --go and --sim")

    with open(os.path.join(a.cap_dir, "plan.json")) as f:
        plan = json.load(f)
    ik = YamIK()
    boxes = armcfg.keepout_boxes()
    grid = None if a.no_path_check or os.environ.get("GRASP_PATH_CHECK") == "off" else path_check.load(a.cap_dir)
    if grid is not None:
        print(f"[run] path check: {a.cap_dir}/{path_check.GRID_FILE} loaded "
              f"({'camera + LiDAR' if grid.lidar_ok else 'camera only'})", flush=True)
    fl = plan.get("floor") or {"n": [0, 0, 1], "d": -float(os.environ.get("GRASP_FLOOR_Z", "0"))}
    n_b, d_b = np.array(fl["n"]), float(fl["d"])
    rad = lambda k: np.deg2rad(plan[k])  # noqa: E731
    q_rest = np.deg2rad(armcfg.rest_deg())
    touch = plan.get("mode") == "touch"
    cfg = contact.load_config() if touch else None
    if touch:
        why = touch_refusal(plan, cfg, a.go)
        if why:
            print(f"[run] Blocked: {why}")
            return 3
        print(f"[run] touch plan: watched descent from the pregrasp ({plan['touch']['h_pre_m'] * 1000:.0f} mm above the "
              f"table, plane from {plan['touch']['plane']}) at {cfg.speed * 1000:.0f} mm/s, press {cfg.press_mm:.0f} mm, "
              f"pinch over {cfg.grip_s:.1f} s, held if the gripper reads > {cfg.hold_min}; thresholds "
              f"{'measured: ' + cfg.measured if cfg.measured else 'DEFAULTS (not measured on the arm)'}", flush=True)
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
    elif a.fake:
        from grasp.fake_robot import FakeTableRobot
        from grasp.yam_robot import YamArm
        q_start = np.deg2rad(armcfg.parse_q(a.start) or armcfg.rest_deg())
        soft_h, soft_k = (float(v) for v in a.fake_soft.split(",")) if a.fake_soft else (0.0, 0.0)
        arm = YamArm(FakeTableRobot(ik, q_start, n_b, d_b, floor_h=a.fake_floor, grip_closed=a.fake_grip,
                                    soft_h=soft_h, soft_k=soft_k, slip_h=a.fake_slip), sim=True)
        arm.realtime = False
    else:
        q_start = np.deg2rad(armcfg.parse_q(a.start) or armcfg.rest_deg())

    # (name, q, speed, min height of the arm along the segment)
    T, N = a.transit_dps, a.near_dps
    steps = [("start→above", rad("q_above_deg"), T, a.arm_clear),
             ("above→pregrasp", rad("q_pre_deg"), N, a.floor_clear)]
    if touch:  # the fingertips go below the table plane by design (press, backstop): checked by the descent path
        h_end = -cfg.backstop_mm / 1000 - 0.002
        steps += [("TOUCH", None, None, None), ("grasp→lift", rad("q_lift_deg"), N, h_end)]
    else:
        steps += [("pregrasp→grasp", rad("q_grasp_deg"), N, a.floor_clear),
                  ("CLOSE", None, None, None),
                  ("grasp→lift", rad("q_lift_deg"), N, a.floor_clear)]
    if place:
        steps += [("lift→carry (drag)" if plan.get("drag") else "lift→carry", rad("q_carry_deg"),
                   N if plan.get("drag") else T, a.arm_clear),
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
            if name == "TOUCH":
                try:
                    path = contact.descend_path(ik, q, n_b, d_b, -cfg.backstop_mm / 1000, cfg.speed, cfg.ramp_s)
                except ValueError as e:
                    raise Blocked(f"[run] Blocked: the touch descent: {e}")
                check_segment(ik, q, path.Q[-1], n_b, d_b, -cfg.backstop_mm / 1000 - 0.002, boxes, "touch descent",
                              grid=grid)
                print(f"[run] touch descent: {len(path.Q) / contact.RATE_HZ:.1f} s, fingertips {path.h[0] * 1000:.0f} → "
                      f"{path.h[-1] * 1000:.0f} mm (the backstop)")
                q = rad("q_grasp_deg")
                continue
            if qt is None:
                continue
            check_segment(ik, q, qt, n_b, d_b, h, boxes, name, grid=grid)
            q = qt
    except Blocked as e:
        print(e)
        for c in cams:
            c.stop()
        if arm is not None:
            shutdown(arm, q_rest, sim=a.sim or a.fake)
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
    if touch:
        why = contact.check_gains(cfg, arm.gains())
        if why:
            print(f"[run] Blocked: {why}")
            for c in cams:
                c.stop()
            shutdown(arm, q_rest, sim=a.sim or a.fake)
            return 3
    if rec_dir is not None:
        arm.start_mcap()
    t0 = time.time()
    rc = 0
    g_hold = None
    touch_res = None
    try:
        arm.set_gripper(grip.OPEN, a.gripper_s, "open")
        for name, qt, spd, _ in steps:
            if name == "TOUCH":
                touch_res = touch_step(arm, ik, plan, cfg, n_b, d_b, a.cap_dir, rec_dir, rad, q_rest, T, N)
                rc = touch_res["rc"]
                if rc:
                    break
                g_hold = touch_res["grip"]
                continue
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
                if touch and touch_res is not None:   # the claw at the end of the drag, before letting go
                    touch_res["grip_drag"] = round(float(arm.gripper()), 5)
                    touch_res["layers_drag"] = touch_grasp.layers(touch_res["grip_drag"], cfg)
                    save_touch(a.cap_dir, touch_res)
                    print(f"[run] after the drag: gripper {touch_res['grip_drag']:.4f} "
                          f"({touch_res['layers_drag']})", flush=True)
                arm.set_gripper(grip.OPEN, a.gripper_s, "release")
                continue
            arm.move_to(qt, spd, label=name)
            if touch and touch_res is not None and name == "grasp→lift":
                # S6c-5: the claw after the lift — the tarp's weight can pull a thin bite out before the drag
                g = round(float(arm.gripper()), 5)
                touch_res.update(grip_lift=g, layers_lift=touch_grasp.layers(g, cfg))
                save_touch(a.cap_dir, touch_res)
                if g <= cfg.hold_min:
                    print(f"[run] the tarp slipped out at the lift (gripper {g:.4f} ≤ {cfg.hold_min}): missed",
                          flush=True)
                    touch_res.update(held=False, slipped="lift")
                    save_touch(a.cap_dir, touch_res)
                    arm.set_gripper(grip.OPEN, 0.8, "open")
                    arm.move_to(q_rest, T, label="lift→rest")
                    rc = 4
                    break
                print(f"[run] after the lift: gripper {g:.4f} ({touch_res['layers_lift']})", flush=True)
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
                result = {0: "placed" if place else "lifted", 4: "missed",
                          5: f"touch {touch_res['kind'] if touch_res else ''}"}.get(rc, "error")
                recorder.write_meta(a.cap_dir, rec_dir, plan, result, t0, time.time(), {
                    "gripper_holding": g_hold, "command_samples": n_cmd, "mcap": mcap,
                    "touch": {k: v for k, v in (touch_res or {}).items() if k != "rc"} or None,
                    "cameras": {c.name: {"frames": c.n, "error": c.error} for c in cams}})
                print(f"[run] recorded {rec_dir}: " + ", ".join(f"{c.name} {c.n} frames" + (f" ({c.error})" if c.error else "")
                                                             for c in cams) + f", {n_cmd} command samples"
                      + (", robot.mcap" if mcap else ""), flush=True)
            except Exception as e:  # noqa: BLE001  never let logging block the safe shutdown
                print(f"[run] recording failed: {e}", flush=True)
        shutdown(arm, q_rest, sim=a.sim or a.fake)
    return rc


def touch_refusal(plan: dict, cfg, go: bool) -> str | None:
    """Why a touch plan must not run (None = it may). With --go it needs the touched table plane and thresholds
    measured on this arm; a dry run / --fake only warns."""
    t = plan.get("touch") or {}
    if not t:
        return "plan.json says mode touch but has no touch section (grasp/tools/touch_plan.py)"
    if go and t.get("plane") != "touch":
        return (f"the touch plan uses the table plane from {t.get('plane')}; with --go it needs the touched one "
                "(grasp/tools/touch_test.py touch --save-plane), the camera's can be off by about 5 mm")
    if go and not cfg.measured:
        return "grasp/config/contact.json was not measured on this arm (grasp/tools/touch_test.py free --save-config)"
    if abs(t.get("backstop_mm", cfg.backstop_mm) - cfg.backstop_mm) > 1e-6 or \
            abs(t.get("press_mm", cfg.press_mm) - cfg.press_mm) > 1e-6:
        return "contact.json changed since the plan was made (press / backstop): plan again"
    return None


def touch_step(arm, ik, plan, cfg, n_b, d_b, cap_dir, rec_dir, rad, q_rest, T, N) -> dict:
    """The touch grasp from the pregrasp: touch_down → pinch → hold check. Returns {"rc": 0 held / 4 missed /
    5 refused / 3 blocked, "kind", "h_touch_mm", "grip", "held"} and writes it to <cap_dir>/touch.json (the descent's
    per-tick log to touch_descent.npz next to the recording)."""
    from grasp import touch_grasp
    out = {"rc": 0, "kind": None, "h_touch_mm": None, "grip": None, "held": None, "t": time.strftime("%Y-%m-%d %H:%M:%S")}

    def back(label):
        arm.move_to(rad("q_pre_deg"), N, label=f"{label} → pre")
        arm.move_to(rad("q_above_deg"), N, label="pre → above")
        arm.move_to(q_rest, T, label="above → rest")

    try:
        try:
            r = contact.touch_down(arm, ik, n_b, d_b, cfg, press=True,
                                   squash_below_h=(plan.get("touch") or {}).get("squash_below_h"))
        except ValueError as e:  # the descent can't be followed from where the arm is (checked again before moving)
            print(f"[run] Blocked: the touch descent: {e}")
            out.update(rc=3, kind="blocked")
            back("blocked")
            return out
        out.update(kind=r.kind, h_touch_mm=None if r.h_touch is None else round(r.h_touch * 1000, 2))
        np.savez_compressed(os.path.join(rec_dir or cap_dir, "touch_descent.npz"),
                            **{k: np.asarray(v) for k, v in r.log.items() if v is not None})
        print(f"[run] touch: {r.kind}" + (f" at {r.h_touch * 1000:+.1f} mm" if r.h_touch is not None else ""), flush=True)
        squash = r.kind == "squash"   # S6c-5: the tarp pushed back before the table: pinch where it is
        if not ((r.kind == "touch" and r.pressed) or squash):
            print({"high": "[run] something solid under the tarp: not pinched, back to rest",
                   "low": "[run] the table is lower than where it was touched: not pinched, back to rest",
                   "no_table": "[run] no table found down to the backstop: not pinched, back to rest",
                   "cap": "[run] the force cap stopped the descent: not pinched, back to rest"}.get(
                       r.kind, f"[run] {r.kind}: not pinched, back to rest"), flush=True)
            out["rc"] = 5
            back("touch")
            return out
        g, held = touch_grasp.pinch(arm, cfg)
        out["grip_pinch"] = round(g, 5)
        if cfg.repinch_on and held and g < cfg.thin_max:  # S6b/S6c thin bite: open, press deeper, close (off: 12-18)
            g1 = g
            # after a squash the tarp already pushes back: close again in place (deeper would reach the force cap)
            g, held, how = touch_grasp.repinch(arm, ik, n_b, d_b, cfg, deeper_mm=0.0 if squash else None)
            out["repinch"] = {"grip_before": round(g1, 5), "how": how}
            print(f"[run] thin bite (gripper {g1:.4f} < {cfg.thin_max}): re-pinch, {how} → {g:.4f}", flush=True)
        out.update(grip=round(g, 5), held=bool(held), layers=touch_grasp.layers(g, cfg))
        if not held:
            print(f"[run] the gripper closed to {g:.4f} (≤ {cfg.hold_min}): no tarp between the jaws — missed", flush=True)
            arm.set_gripper(grip.OPEN, 0.8, "open")
            arm.move_to(rad("q_lift_deg"), N, label="grasp→lift (empty)")
            arm.move_to(q_rest, T, label="lift→rest")
            out["rc"] = 4
            return out
        print(f"[run] holding tarp (gripper {g:.4f} > {cfg.hold_min}: {out['layers']})", flush=True)
        return out
    finally:
        save_touch(cap_dir, out)


def save_touch(cap_dir: str, out: dict) -> None:
    """<cap_dir>/touch.json: the touch, the pinch and the claw readings (pinch, lift, drag) of this bite."""
    with open(os.path.join(cap_dir, "touch.json"), "w") as f:
        json.dump(out, f, indent=1)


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
