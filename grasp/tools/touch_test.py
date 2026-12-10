#!/usr/bin/env python3
"""Touch test for the touch-down grasp (grasp/contact.py). **Moves the arm with --go** (slowly, a few cm, Enter before
every move; a person at the e-stop). Without --go it only plans and checks; --fake runs against a virtual table.

Modes (one per check of the plan, S3):
  free   descents in free air (fingertips 11 → 3 cm above the table): nothing may trigger. Reports the touch rule's
         margin (the longest stall streak vs hold_ticks, replayed) and the lag noise. --save-config writes the arm's
         gains to grasp/config/contact.json (needs >= 3 descents that ended without a stop and a margin of half
         hold_ticks).
  touch  touches on bare table spots (camera plane, wide band ±25 mm, no press): the touch heights, and with
         --save-plane and >= 3 spots the touched table plane → grasp/config/table_touch.json.
  press  touch then press --press-mm on a kitchen scale (jaws closed; --surface-mm = the scale's height) and hold
         --hold-s; type the grams it shows: force vs lag (and the sign of the press). The arm first waits straight
         above the spot (fingertips about 7 cm above the scale) so the scale can be slid under them.
  pinch  touch, press, close slowly (--grip-s, keeping the press), lift 10 cm; you type whether the tarp is held.
  grip   no arm motion: hold tarp layers between the jaws, the gripper closes slowly; its final position, effort and
         stall (velocity → 0 with effort > 0.3 Nm) per layer count.

Spots: --at x,y (base frame, m) or --at-px u,v (a pixel of --cap's stand picture, on the table). Yaw: the first jaw
line (0..330 deg) whose low approach (above → pregrasp → start, 4 + 4 cm, as grasp/tools/touch_reach.py --pre 0.04
--above 0.04) solves straight down, unless --yaw. Everything goes to grasp/runs/touch_test/<mode>_<ts>/: attempts.csv,
touch_<k>.npz (the monitor's per-tick lag), commands.npz (all ticks, with efforts), robot.mcap, summary.json.

    python grasp/tools/touch_test.py free  --at 0.10,-0.25 --n 3            # plan only
    python grasp/tools/touch_test.py free  --at 0.10,-0.25 --n 3 --go       # Sun at the e-stop
    python grasp/tools/touch_test.py touch --at 0.0,-0.2 --at 0.25,-0.2 --at 0.1,-0.4 --save-plane --go
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from dataclasses import asdict

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from grasp import arm as armcfg  # noqa: E402
from grasp import contact  # noqa: E402
from grasp import gripper as grip  # noqa: E402
from grasp.run_grasp import Blocked, check_segment, shutdown  # noqa: E402
from ik.yam_ik import YamIK  # noqa: E402

MODES = ("free", "touch", "press", "pinch", "grip")


def table_plane(a):
    """(n, d, source): the touched plane if there is one (and --plane allows), else the camera's / GRASP_FLOOR_Z."""
    t = contact.load_table() if a.plane in ("auto", "touch") else None
    if t is not None:
        return t[0], t[1], "touch"
    if a.plane == "touch":
        raise SystemExit("[touch] --plane touch: no grasp/config/table_touch.json yet (run the touch mode with --save-plane)")
    if a.cap:
        from grasp.plan import floor_plane_base, t_base_cam
        n, d = floor_plane_base(a.cap, t_base_cam())
        return n, d, f"camera ({a.cap})"
    return np.array([0.0, 0.0, 1.0]), -float(os.environ.get("GRASP_FLOOR_Z", "0") or 0), "GRASP_FLOOR_Z"


def spots(a, n, d) -> list:
    out = [np.array([float(v) for v in s.split(",")]) for s in a.at]
    if a.at_px:
        if not a.cap:
            raise SystemExit("[touch] --at-px needs --cap (its intrinsics and the stand camera pose)")
        from grasp.plan import t_base_cam
        with open(os.path.join(a.cap, "intrinsics.json")) as f:
            K = np.array(json.load(f)["K"])
        T = t_base_cam()
        for s in a.at_px:
            u, v = (float(x) for x in s.split(","))
            r = T[:3, :3] @ (np.linalg.inv(K) @ np.array([u, v, 1.0]))
            o = T[:3, 3]
            t = -(n @ o + d) / (n @ r)
            out.append((o + t * r)[:2])
    if not out:
        raise SystemExit("[touch] give at least one spot: --at x,y or --at-px u,v")
    return out


def plan_spot(ik, xy, n, d, a, cfg, h_start, h_end, q_rest, boxes):
    """Joints for above → pre → start at xy (straight down) and a check that the descent path solves. The watched
    descent starts at pre (12-10 18:25: a fast pre → start move hit a 58 mm scale given as 1 mm, about 20 N)."""
    import pinocchio as pin
    rng = np.random.default_rng(0)
    seeds = [np.radians(armcfg.prefer_deg())] + [np.radians(s) for s in armcfg.ik_seeds_deg()] + \
            [q_rest, (ik.lo + ik.hi) / 2] + [ik.random_q(rng) for _ in range(3)]
    lo, hi = armcfg.ik_box_rad()

    def solve(T, first=None):
        for sd in ([first] if first is not None else []) + seeds:
            q, ok, _, _ = ik.solve(pin.SE3(T[:3, :3].copy(), T[:3, 3].copy()), sd, max_iter=200)
            if ok and ik.within_limits(q) and np.all(q >= lo) and np.all(q <= hi):
                return q
        return None

    yaws = [float(a.yaw)] if a.yaw != "auto" else [float(y) for y in range(0, 360, 30)]
    why = []
    for yaw in yaws:
        Ts = contact.touch_pose(xy, yaw, n, d, h_start)
        qs = solve(Ts)
        if qs is None:
            why.append(f"{yaw:.0f}: start"); continue
        Tp = Ts.copy(); Tp[:3, 3] -= a.pre * Ts[:3, 2]
        Ta = Tp.copy(); Ta[2, 3] += a.above
        qp, qa = solve(Tp, qs), solve(Ta, qs)
        if qp is None or qa is None:
            why.append(f"{yaw:.0f}: pre/above"); continue
        try:
            check_segment(ik, q_rest, qa, n, d, a.arm_clear, boxes, "rest→above")
            check_segment(ik, qa, qp, n, d, a.floor_clear, boxes, "above→pre")
            check_segment(ik, qp, qs, n, d, a.floor_clear, boxes, "pre→start")
            path = contact.descend_path(ik, qp, n, d, h_end, cfg.speed, cfg.ramp_s)  # watched from pre on
        except (Blocked, ValueError) as e:
            why.append(f"{yaw:.0f}: {str(e).replace('[run] ', '')}"); continue
        return {"xy": np.asarray(xy, float), "yaw": yaw, "q_above": qa, "q_pre": qp, "q_start": qs,
                "path_s": len(path.Q) / contact.RATE_HZ}
    raise Blocked(f"[touch] spot {np.round(xy, 3).tolist()}: no straight-down approach ({'; '.join(why[:6])})")


def ask(a, msg: str) -> str:
    print(msg, flush=True)
    if a.fake:
        return ""
    try:
        return input().strip()
    except EOFError:
        raise KeyboardInterrupt


def connect(a, ik, q_start):
    from grasp.yam_robot import YamArm
    if a.fake:
        from grasp.fake_robot import FakeTableRobot
        n, d = a._plane
        arm = YamArm(FakeTableRobot(ik, q_start, n, d, floor_h=a.fake_floor), sim=True)
        arm.realtime = False
        return arm
    return YamArm.connect(a.channel)


def free_mode_summary(a, cfg, rows, out, gains, s: dict) -> None:
    """Free air: replay every descent for the touch rule's margin; --save-config writes the gains it holds for."""
    logs = []
    for r in rows:
        f = os.path.join(out, f"touch_{r['attempt']}.npz")
        if os.path.exists(f):
            with np.load(f, allow_pickle=True) as z:
                logs.append({k: z[k] for k in ("h_cmd", "h_meas", "j4_deg")})
    lag_max = max([r["lag_max_mm"] for r in rows if "lag_max_mm" in r], default=0.0)
    false = sum(1 for r in rows if r["kind"] != "no_table")
    streak = contact.max_stall_run(logs, cfg) if logs else 0
    s["false_stops"], s["max_stall_run"], s["lag_max_mm"] = false, streak, lag_max
    ok = false == 0 and streak <= cfg.hold_ticks // 2
    print(f"[touch] free air: {len(logs)} descents, {false} false stops; longest stall streak {streak} of the "
          f"{cfg.hold_ticks} ticks a touch needs ({'margin OK' if ok else 'margin TOO SMALL: tell Sun'}); largest lag "
          f"{lag_max:.1f} mm (friction)", flush=True)
    if not a.save_config:
        return
    clean = sum(1 for r in rows if r["kind"] == "no_table")
    if a.fake or gains is None:
        print("[touch] contact.json NOT saved: needs the real arm (its gains)")
    elif clean < 3 or not ok:
        print(f"[touch] contact.json NOT saved: {clean} descents without a stop (need 3), margin "
              f"{'OK' if ok else 'too small'}")
    else:
        saved = contact.load_config()  # not cfg: this run widened the touch band
        saved.kp, saved.kd = [float(v) for v in gains[0]], [float(v) for v in gains[1]]
        saved.measured = f"free air {os.path.basename(out)}: {len(logs)} descents, longest stall streak {streak} ticks"
        contact.save_config(saved)
        print(f"[touch] wrote {contact.CONTACT_JSON}: gains kp {saved.kp}")


def lag_stats(log: dict, cfg) -> dict:
    t = np.asarray(log["t"])
    m = t >= cfg.baseline_from_s + cfg.baseline_s
    if log.get("kind") not in (None, "no_table") and log.get("k_stop") is not None:
        m &= np.arange(len(t)) < int(log["k_stop"]) - cfg.hold_ticks - 20  # free motion only: before the touch
    lag = np.asarray(log["lag_mm"])[m]
    j4 = np.asarray(log["j4_deg"])[m]
    if not len(lag):
        return {}
    return {"lag_std_mm": float(np.std(lag)), "lag_p99_mm": float(np.percentile(np.abs(lag), 99)),
            "lag_max_mm": float(np.max(np.abs(lag))), "j4_max_deg": float(np.max(np.abs(j4))),
            "lag0_mm": float(log["lag0_mm"])}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("mode", choices=MODES)
    ap.add_argument("--at", action="append", default=[], help="spot x,y [m, base]; repeat for more spots")
    ap.add_argument("--at-px", action="append", default=[], help="spot as a pixel u,v of --cap's stand picture")
    ap.add_argument("--cap", default=None, help="capture dir (camera table plane, pixels → base)")
    ap.add_argument("--plane", choices=("auto", "touch", "camera"), default="auto")
    ap.add_argument("--yaw", default="auto", help="jaw line [deg, base] or auto")
    ap.add_argument("--n", type=int, default=1, help="attempts per spot")
    ap.add_argument("--jaws", choices=("open", "closed"), default=None, help="default: closed for free/press, open else")
    ap.add_argument("--speed", type=float, default=None, help="descent speed [m/s] (default contact.json)")
    ap.add_argument("--press-mm", type=float, default=None)
    ap.add_argument("--start-mm", type=float, default=None, help="descent start: lowest corner this high [mm]")
    ap.add_argument("--surface-mm", type=float, default=0.0,
                    help="the surface under the fingertips is this high above the table (e.g. a kitchen scale) [mm]: "
                         "the start and the accepted touch band move up with it")
    ap.add_argument("--grip-s", type=float, default=2.5)
    ap.add_argument("--hold-s", type=float, default=8.0, help="press: hold this long [s]")
    ap.add_argument("--lift", type=float, default=0.10)
    ap.add_argument("--pre", type=float, default=0.04)
    ap.add_argument("--above", type=float, default=0.04)
    ap.add_argument("--arm-clear", type=float, default=0.02)
    ap.add_argument("--floor-clear", type=float, default=0.006)
    ap.add_argument("--save-plane", action="store_true", help="touch: fit and write grasp/config/table_touch.json")
    ap.add_argument("--save-config", action="store_true",
                    help="free: write the arm's gains to grasp/config/contact.json (with the default touch rule)")
    ap.add_argument("--transit-dps", type=float, default=float(os.environ.get("GRASP_TRANSIT_DPS", "45")))
    ap.add_argument("--near-dps", type=float, default=float(os.environ.get("GRASP_NEAR_DPS", "15")))
    ap.add_argument("--channel", default=None)
    ap.add_argument("--go", action="store_true", help="move the real arm")
    ap.add_argument("--fake", action="store_true", help="run against grasp/fake_robot.py (no motors)")
    ap.add_argument("--fake-floor", type=float, default=0.0, help="--fake: the surface's height above the plane [m]")
    ap.add_argument("--out", default=None)
    a = ap.parse_args(argv)
    if a.go and a.fake:
        raise SystemExit("[touch] --go and --fake exclude each other")

    cfg = contact.load_config()
    if a.speed:
        cfg.speed = a.speed
    if a.press_mm is not None:
        cfg.press_mm = a.press_mm
    ik = YamIK()
    q_rest = np.radians(armcfg.rest_deg())
    n, d, src = table_plane(a)
    a._plane = (n, d)
    if a.mode == "touch" or src != "touch":
        cfg.band_lo_mm, cfg.band_hi_mm = -25.0, 25.0  # the camera plane can be off by about ±5 mm, more at the edges
    if a.surface_mm:
        cfg.band_lo_mm, cfg.band_hi_mm = a.surface_mm - 10.0, a.surface_mm + 15.0
    h_start = (a.start_mm if a.start_mm is not None else
               (70.0 if a.mode == "free" else cfg.start_above_mm) + a.surface_mm) / 1000
    h_end = 0.03 if a.mode == "free" else -cfg.backstop_mm / 1000  # past the table: met at cruise speed
    jaws = a.jaws or ("closed" if a.mode in ("free", "press") else "open")
    print(f"[touch] {a.mode}: table plane from {src} (n={np.round(n, 4).tolist()}, d={d:+.4f}); descent "
          f"{(h_start + a.pre) * 1000:.0f} → {h_end * 1000:.0f} mm at {cfg.speed * 1000:.0f} mm/s, jaws {jaws}; thresholds "
          f"{'measured: ' + cfg.measured if cfg.measured else 'DEFAULTS (not yet measured on the arm)'}", flush=True)

    plans = []
    if a.mode != "grip":
        boxes = armcfg.keepout_boxes()
        try:
            for xy in spots(a, n, d):
                p = plan_spot(ik, xy, n, d, a, cfg, h_start, h_end, q_rest, boxes)
                plans.append(p)
                print(f"[touch] spot {np.round(p['xy'], 3).tolist()}: jaw line {p['yaw']:.0f} deg, descent {p['path_s']:.1f} s; "
                      f"start " + " ".join(f"{v:+.1f}" for v in np.rad2deg(p["q_start"])), flush=True)
        except Blocked as e:
            print(e)
            return 3
    if not (a.go or a.fake):
        print("[touch] DRY RUN (no --go): the arm did not move")
        return 0

    out = a.out or os.path.join("grasp", "runs", "touch_test", f"{a.mode}_{time.strftime('%Y%m%d_%H%M%S')}")
    os.makedirs(out, exist_ok=True)
    arm = connect(a, ik, q_rest)
    from grasp.yam_robot import MotionAborted
    gains = arm.gains()
    if gains is not None:
        print(f"[touch] gains kp {np.round(gains[0], 1).tolist()} kd {np.round(gains[1], 2).tolist()}", flush=True)
    why = contact.check_gains(cfg, gains)
    if why:
        print(f"[touch] {why}")
        shutdown(arm, q_rest, sim=a.fake)
        return 3
    if not a.fake:
        arm.start_mcap()
    rows, rc, k_att = [], 0, 0
    T, N = a.transit_dps, a.near_dps
    try:
        if a.mode == "grip":
            rows = grip_mode(a, arm)
        done = False
        for p in plans:
            if done:
                break
            for i in range(a.n):
                k_att += 1
                if ask(a, f"[touch] attempt {k_att}: spot {np.round(p['xy'], 3).tolist()} ({i + 1}/{a.n}). "
                          "Clear the arm's way, hand on the e-stop; Enter to move, q + Enter to end (the arm goes "
                          "back to rest)").lower().startswith("q"):
                    done = True  # a planned end: back to rest as after the last attempt (Ctrl-C holds instead)
                    break
                arm.set_gripper(grip.CLOSE if jaws == "closed" else grip.OPEN, 0.8, jaws)
                arm.move_to(p["q_above"], T if k_att == 1 or i == 0 else N, label="→ above")
                arm.move_to(p["q_pre"], N, label="above → pre")
                if a.mode == "press" and ask(a, "[touch] press: the fingertips are straight above the spot now. Slide the "
                                                "scale so its plate's centre is right under them, hands away; Enter to "
                                                "come down, q + Enter to end").lower().startswith("q"):
                    arm.move_to(p["q_above"], N, label="pre → above")
                    done = True
                    break
                # no fast move below pre: the watched descent starts here (a surface taller than given is met slowly)
                r = contact.touch_down(arm, ik, n, d, cfg, h_end=h_end, press=a.mode in ("press", "pinch"))
                row = {"attempt": k_att, "x": p["xy"][0], "y": p["xy"][1], "yaw": p["yaw"], "kind": r.kind,
                       "h_touch_mm": None if r.h_touch is None else r.h_touch * 1000, **lag_stats(r.log, cfg)}
                if r.log.get("p_touch") is not None:
                    row["p_touch"] = json.dumps(np.round(r.log["p_touch"], 5).tolist())
                np.savez_compressed(os.path.join(out, f"touch_{k_att}.npz"),
                                    **{k: np.asarray(v) for k, v in r.log.items() if v is not None})
                print(f"[touch] attempt {k_att}: {r.kind}" + (f", table at {r.h_touch * 1000:+.1f} mm" if r.h_touch is not None else "")
                      + (f"; lag noise p99 {row['lag_p99_mm']:.2f} mm" if "lag_p99_mm" in row else ""), flush=True)
                if a.mode == "press" and r.pressed:
                    row.update(press_hold(a, arm, ik, n, d, r))
                if a.mode == "pinch" and r.pressed:
                    row.update(pinch(a, arm, ik))
                if r.kind == "touch":
                    contact.retreat(arm, ik, cfg.retreat_mm)
                arm.move_to(p["q_pre"], N, label="→ pre")
                arm.move_to(p["q_above"], N, label="pre → above")
                rows.append(row)
        if plans:
            arm.move_to(q_rest, T, label="→ rest")
    except MotionAborted as e:
        print(f"[touch] Blocked: {e}. The arm holds where it is")
        rc = 3
    except KeyboardInterrupt:
        arm.hold()
        print("[touch] stopped: holding")
        rc = 3
    finally:
        try:
            arm.save_commands(os.path.join(out, "commands.npz"))
            if not a.fake:
                arm.stop_mcap(out)
        except Exception as e:  # noqa: BLE001
            print(f"[touch] saving the logs failed: {e}")
        shutdown(arm, q_rest, sim=a.fake)
    summarise(a, cfg, rows, out, src, gains)
    return rc


def press_hold(a, arm, ik, n, d, r) -> dict:
    """Hold the press, print the lag twice a second, ask for the scale reading."""
    lags = []
    t0 = time.time()
    while time.time() - t0 < (a.hold_s if not a.fake else 0.05):
        hm = contact.lowest_height(ik.fk_T(arm.q()), n, d)
        hc = contact.lowest_height(ik.fk_T(arm._q_cmd), n, d)
        lags.append((hm - hc) * 1000)
        print(f"  pressing: fingertips {hm * 1000:+.1f} mm, command {hc * 1000:+.1f} mm, lag {lags[-1]:.1f} mm", flush=True)
        time.sleep(0.5)
    g = ask(a, "[touch] what does the scale read (grams; empty = skip)?")
    return {"press_lag_mm": float(np.median(lags)) if lags else None, "scale_g": float(g) if g else None}


def pinch(a, arm, ik) -> dict:
    """Close slowly keeping the press, lift, ask whether the tarp is held, open."""
    k0 = len(arm._rows)
    g = arm.set_gripper(grip.CLOSE, a.grip_s, "pinch", hold="cmd")
    rows = arm._rows[k0:]
    geff = np.array([r[9] for r in rows], float)
    gvel = np.array([r[8] for r in rows], float)
    stall = bool(np.any((np.abs(gvel) < 0.05) & (np.abs(geff) > 0.3) & (np.array([r[5] for r in rows]) > 0.02)))
    q = arm.q()
    ql = contact.shifted_q(ik, q, ik.fk_T(q), a.lift)
    if ql is not None:
        arm.move_to(ql, a.near_dps, label="pinch: lift")
    held = ask(a, "[touch] is the tarp held between the jaws? y / n")
    arm.set_gripper(grip.OPEN, 0.8, "release")
    return {"grip_pos": g, "grip_eff_max": float(np.nanmax(np.abs(geff))) if len(geff) else None, "grip_stall": stall,
            "held": held.lower().startswith("y") if held else None}


def grip_mode(a, arm) -> list:
    rows = []
    while True:
        arm.set_gripper(grip.OPEN, 0.8, "open")
        s = ask(a, "[touch] grip: hold the tarp between the jaws (pads' middle), type the number of layers + Enter "
                   "(0 = empty; q = stop)")
        if s.lower().startswith("q") or (a.fake and rows):
            return rows
        k0 = len(arm._rows)
        g = arm.set_gripper(grip.CLOSE, a.grip_s, "grip test")
        rr = arm._rows[k0:]
        geff = np.array([r[9] for r in rr], float)
        gvel = np.array([r[8] for r in rr], float)
        gpos = np.array([r[5] for r in rr], float)
        stall = bool(np.any((np.abs(gvel) < 0.05) & (np.abs(geff) > 0.3) & (gpos > 0.02)))
        rows.append({"layers": s or "0", "grip_pos": g, "grip_eff_max": float(np.nanmax(np.abs(geff))) if len(geff) else None,
                     "grip_stall": stall})
        print(f"[touch] layers {s or 0}: closed to {g:.4f}, effort max {rows[-1]['grip_eff_max']}, stall {stall}", flush=True)


def summarise(a, cfg, rows, out, src, gains=None) -> None:
    if rows:
        keys = sorted({k for r in rows for k in r})
        with open(os.path.join(out, "attempts.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            w.writerows(rows)
    s = {"mode": a.mode, "plane": src, "config": asdict(cfg), "attempts": len(rows)}
    if a.mode == "free" and rows:
        free_mode_summary(a, cfg, rows, out, gains, s)
    if a.mode == "touch":
        P = [json.loads(r["p_touch"]) for r in rows if r.get("kind") == "touch" and r.get("p_touch")]
        hs = [r["h_touch_mm"] for r in rows if r.get("kind") == "touch"]
        if hs:
            print(f"[touch] touch heights vs the {src} plane: " + ", ".join(f"{h:+.1f}" for h in hs) + " mm")
        if len(P) >= 3:
            nn, dd, rms = contact.fit_plane(np.array(P))
            s["plane"] = {"n": nn.tolist(), "d": dd, "rms_mm": rms * 1000, "points": P}
            print(f"[touch] touched plane: n={np.round(nn, 4).tolist()} d={dd:+.4f}, rms {rms * 1000:.1f} mm over {len(P)} touches")
            if a.save_plane and not a.fake:
                if rms > 0.002:
                    print("[touch] NOT saved: rms > 2 mm (a touch on something other than the table?)")
                else:
                    contact.save_table(nn, dd, P, rms, out)
                    print(f"[touch] wrote {contact.TABLE_TOUCH_JSON}")
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(s, f, indent=1, default=float)
    print(f"[touch] logs in {out}")


if __name__ == "__main__":
    sys.exit(main())
