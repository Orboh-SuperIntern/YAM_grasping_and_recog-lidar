#!/usr/bin/env python3
"""Clear the station: sort the wood / metal objects into their bins and move the tarp off, until nothing is left inside
the white tape frame. **With --go the arm moves**: only with a person at the robot, e-stop in hand. Without --go: one
round of checks (perception, grasp plan, place plan, run_grasp.py dry check), no motion.

2026-12-10 Sun: every move changes the tarp (it deforms) and can move the things on it, so nothing is planned ahead:
every round starts from a fresh picture and decides only the next move.

  capture: stand camera (no hole filling) + LiDAR snapshot (grasp/tools/sheet_ridge.py --capture-to)
  → sheet mask (grasp/sheet_seg.py)
  → objects on the station? grasp/tools/snap.py --yoloe --in-frame --not-sheet: YOLOE masks mostly on the sheet are
    the tarp, not objects; masks outside the tape frame and at a bin are already off the station
  → nothing (no object, sheet pixels in the frame < --min-inside-px), --confirm pictures in a row → done
  → an object: OBJECTS FIRST (pulling the tarp would drag or tip what lies on it, and the ridge picker refuses folds
    with something else in the jaws): grasp/plan.py (GraspGenX) → grasp/tools/plan_place.py --by-material (bins:
    GRASP_BINS) → grasp/run_grasp.py. The tarp is never pulled while an object is seen on the station.
  → else the tarp: grasp/tools/sheet_ridge.py (camera + LiDAR; --nothing-under only when the operator says so) →
    grasp/plan.py (the ridge grasps, no GraspGenX) → grasp/tools/plan_place.py --at=<--sheet-to> → run_grasp.py
  → the next picture judges a tarp pull (the sheet around the grasp did not change and no less sheet is in the frame =
    missed, as grasp/tools/sheet_loop.py); an object grasp is judged by run_grasp.py (exit 4 = closed on nothing)
  --touch (plan step S5, 12-10 Sun): the tarp by touch instead (grasp/touch_grasp.py): grasp/tools/touch_plan.py in
    place of grasp/plan.py, straight down at the fold until the table under the tarp pushes back, a light press, a
    slow close; the gripper's reading says at once whether tarp is held (exit 4 = pinched nothing: the same fold is
    tried again next round). Something solid under the tarp (touch "high") → that spot is skipped from then on; the
    table not where it was touched, no table or the force cap → stop, a person checks (exit 2). --flat-pinch: when
    no fold passes, pinch where the tarp lies flat (grasp/sheet_flat.py) instead of stopping for a person.
  --reel (plan step S6c, 2026-12-15; Sun's recursive pull): the tarp is larger than the frame, so it is reeled out
    bite by bite (= --touch --tarp-only --flat-pinch): the bite that drags the most tarp toward the left pile
    (grasp/sheet_reel.py: inside the frame, straight out through the pile edge, as far as the arm reaches), a low drag
    (4 cm lift, 3 cm carry, 15 deg/s: plan_place.py --drag), the drop walking along the edge away from earlier drops,
    shorter drags if the full one is out of reach. A pull is judged by the surface around the bite (sheet_loop.
    surface_change: depth / colour changed, or less tarp in the frame), not the mask's outline, which can't change
    while the tarp fills the view (12-10 19:17 read "missed" although it moved). --max-bites caps the moves.

Stops (exit code): 0 the station is clear (or the dry round was fine); 1 --max-fails failures in a row or
--max-attempts moves used; 2 a person is needed (no fold to pinch: Sun's decision 12-10, stop and report, a person
reshapes the tarp; the sheet out of reach; the LiDAR failed with --lidar on); 3 arm error or the STOP file.

    PYTHONPATH=. $PY grasp/tools/station_clear.py                         # dry: one round, no motion
    PYTHONPATH=. $PY grasp/tools/station_clear.py --go                    # MOVES the arm
    PYTHONPATH=. $PY grasp/tools/station_clear.py --go --nothing-under    # the tarp has nothing under it
    PYTHONPATH=. $PY grasp/tools/station_clear.py --tarp-only --touch     # dry: the tarp by touch
    PYTHONPATH=. $PY grasp/tools/station_clear.py --tarp-only --touch --flat-pinch   # ... and flat tarp if no fold
    PYTHONPATH=. $PY grasp/tools/station_clear.py --reel                  # dry: one reeling bite
    PYTHONPATH=. $PY grasp/tools/station_clear.py --reel --max-bites 3 --go   # MOVES: reel the tarp out, 3 bites
Needs: the GraspGenX server for objects (README), the LiDAR snapshot server (grasp/tools/lidar_server.sh) unless
--lidar off, GRASP_SHEET_SEG. Stop: Ctrl-C, or touch ~/grasp_runs/STOP (run_grasp.py also stops the current move).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO)

from grasp.tools.sheet_loop import (RetryState, load_site_env, local_iou, pull_moved, run, run_inproc,  # noqa: E402
                                    surface_change)

RUNS = os.path.join(REPO, "grasp", "runs")
STOP_FILE = os.path.expanduser("~/grasp_runs/STOP")
DONE, GAVE_UP, NEED_PERSON, ARM_ERROR = 0, 1, 2, 3
RIDGE_NO_SHEET, RIDGE_NOT_IN_REACH, RIDGE_NO_FOLD, RIDGE_LIDAR_FAILED = 1, 2, 3, 4  # grasp/tools/sheet_ridge.py
GRASP_MISSED, TOUCH_REFUSED = 4, 5                                                 # grasp/run_grasp.py
# objects: as run_pipeline.sh (GraspGenX, the other objects as obstacles); the tarp: the ridge grasps (sheet_ridge.py)
# objects on a heaped tarp stand higher than on the table (--hmax); --band none: an object out of reach still blocks
# the tarp (a person is called) instead of being overlooked; --exclude-r: objects this close to a bin are sorted
OBJ_SNAP_ARGS = "--isolation-gap 0.05 --hmax 0.30 --band none --self-r 0.03 --self-drop 0.04 --exclude-r 0.10"
OBJ_PLAN_ARGS = ("--obstacle-objects --max-tilt 45 --rounds 1 --per-call 600 --min-score 0.5 --max-try 200 "
                 "--floor-clear 0.006 --raise-to-clear 0.03 --jaw-clear 0.008")
OBJ_PLACE_ARGS = "--yaw-auto --carry-h 0.08"
SHEET_PLAN_ARGS = "--center-tol 0.05 --jaw-clear 0.008 --min-score 0.5 --max-tilt 45 --floor-clear 0.006"
SHEET_PLACE_ARGS = "--carry-h 0.08"
PLACE_SCALES = (1.0, 0.75, 0.5)
REEL_SCALES = (1.0, 0.85, 0.7, 0.55, 0.4)   # a drag the arm can't reach is shortened in finer steps


def parse_bins(s: str) -> dict[str, tuple[float, float]]:
    """GRASP_BINS "metal:x,y;wood:x,y" → {"metal": (x, y), ...}."""
    out = {}
    for part in (s or "").split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            x, y = (float(t) for t in v.split(","))
            out[k.strip()] = (x, y)
    return out


def sheet_target(spec: str, bins: dict) -> tuple[float, float] | None:
    """--sheet-to: "left" / "right" = pull out of the frame on that side (sheet_ridge.py's own drop point) → None;
    a bin name or "x,y" (base frame) = that fixed spot."""
    if spec in ("left", "right"):
        return None
    if spec in bins:
        return bins[spec]
    try:
        x, y = (float(t) for t in spec.split(","))
    except ValueError:
        raise ValueError(f"--sheet-to {spec!r}: left, right, a bin name ({', '.join(bins) or 'none set'}) or x,y")
    return x, y


def place_at(target: tuple[float, float] | None, pick: dict) -> tuple[float, float]:
    """plan_place.py --at moves the grasped patch's centre there; sheet_ridge.py writes both its drop for the patch
    centre (drop_xy_base) and for the grasp point (drop_grasp_xy_base). A fixed target is for the grasp point."""
    if target is None:
        return tuple(pick["drop_xy_base"])
    off = np.subtract(pick["drop_xy_base"], pick.get("drop_grasp_xy_base", pick["drop_xy_base"]))
    return float(target[0] + off[0]), float(target[1] + off[1])


def next_action(n_objects: int, sheet_px: int, min_inside_px: int) -> str:
    """"object" (objects first), "sheet" or "clear"."""
    if n_objects > 0:
        return "object"
    return "sheet" if sheet_px >= min_inside_px else "clear"


def touch_outcome(cap: str, rc: int) -> tuple[str, bool]:
    """A touch grasp that did not hold (run_grasp.py exit 4 / 5): (what happened, stop for a person?). "high" =
    something solid under the tarp: skip the spot; "low" / "no_table" / "cap" = the table is not where it was touched
    or something unexpected: a person checks before the arm touches again."""
    try:
        with open(os.path.join(cap, "touch.json")) as f:
            t = json.load(f)
    except (OSError, ValueError):
        t = {}
    if rc == GRASP_MISSED:
        if t.get("slipped"):   # S6c-5: held at the pinch, lost by the lift
            return (f"the tarp slipped out at the {t['slipped']} (gripper {t.get('grip_pinch')} → "
                    f"{t.get('grip_lift')})"), False
        return f"pinched nothing (gripper {t.get('grip')})", False
    kind = t.get("kind")
    if kind == "high":
        return f"touch: something solid under the tarp ({t.get('h_touch_mm')} mm above the table): spot skipped", False
    return {"low": "touch: the table is lower than where it was touched: check the table / grasp/config/table_touch.json",
            "no_table": "touch: no table down to the backstop: check the table / grasp/config/table_touch.json",
            "cap": "touch: the force cap stopped the descent: check what is under the gripper"}.get(
                kind, f"touch: {kind}"), True


def judge_reel(last: dict, cap: str, mask: np.ndarray, n_in: int) -> tuple[bool, dict]:
    """--reel: did the last pull move the tarp? The surface around its bite (grasp/tools/sheet_loop.surface_change)
    or less tarp in the frame, between the last pull's picture and this one (same fixed camera)."""
    from grasp.capture import load_capture
    c0, d0, K = load_capture(last["cap"])
    c1, d1, _ = load_capture(cap)
    ch = surface_change(c0, d0, c1, d1, last["mask"] | mask, last["uv"], float(K[0, 0]))
    return pull_moved(ch, last["inside"], n_in), ch


def gripper_limits_from(out: str) -> str | None:
    """The gripper limits i2rt calibrated, from run_grasp.py's output ("... set GRASP_GRIPPER_LIMITS="a,b" ...")."""
    import re
    m = re.search(r'GRASP_GRIPPER_LIMITS="(-?[0-9.]+,-?[0-9.]+)"', out or "")
    return m.group(1) if m else None


def xy_list(pts) -> str:
    return ";".join(f"{x:.3f},{y:.3f}" for x, y in pts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--go", action="store_true", help="MOVE the arm")
    ap.add_argument("--site", default="yam-lab")
    ap.add_argument("--seg-model", default=None, help="sheet segmenter (GRASP_SHEET_SEG)")
    ap.add_argument("--lidar", choices=["auto", "on", "off"], default="auto")
    ap.add_argument("--nothing-under", action="store_true",
                    help="the operator checked that nothing is under the tarp (sheet_ridge.py --nothing-under)")
    ap.add_argument("--tarp-only", action="store_true",
                    help="skip the object step: only the tarp (12-10 Sun: tarp first; objects on it are NOT checked)")
    ap.add_argument("--sheet-to", default="left",
                    help="where the tarp goes: left / right (out of the frame on that side, default left = the "
                         "metal bin's side), a bin name from GRASP_BINS, or x,y (base frame)")
    ap.add_argument("--pull", default=None, choices=["left", "right", "up", "down"],
                    help="side the ridge picker pulls towards (default: --sheet-to's side, else left)")
    ap.add_argument("--min-inside-px", type=int, default=500, help="fewer sheet pixels in the frame = no sheet")
    ap.add_argument("--confirm", type=int, default=2, help="'clear' this many pictures in a row to finish")
    ap.add_argument("--max-attempts", type=int, default=20, help="arm moves at most")
    ap.add_argument("--max-fails", type=int, default=3, help="stop after this many failures in a row")
    ap.add_argument("--same-iou", type=float, default=0.90, help="tarp pull missed: sheet around the grasp this similar")
    ap.add_argument("--judge-r", type=int, default=60, help="half size of the window around the grasp point [px]")
    ap.add_argument("--plan-tries", type=int, default=4, help="GraspGenX calls per object (samples differ)")
    ap.add_argument("--ridge-tries", type=int, default=4, help="tarp folds tried per picture when the arm can't reach one")
    ap.add_argument("--touch", action="store_true",
                    help="the tarp by touch (grasp/touch_grasp.py): straight down at the fold, the table found by "
                         "touch, a light press, a slow close; the gripper says whether tarp is held")
    ap.add_argument("--flat-pinch", action="store_true",
                    help="with --touch: when no fold passes, pinch where the tarp lies flat (grasp/sheet_flat.py; "
                         "12-10 S3: flat pinches by touch held 2 of 2)")
    ap.add_argument("--reel", action="store_true",
                    help="reel a tarp larger than the frame out to the left pile, bite by bite (S6c; = --touch "
                         "--tarp-only --flat-pinch, grasp/sheet_reel.py, a low slow drag, the surface judge)")
    ap.add_argument("--max-bites", type=int, default=None, help="--reel: arm moves at most (default 15)")
    ap.add_argument("--run-args", default="", help="extra run_grasp.py arguments")
    ap.add_argument("--calibrate-first", action="store_true",
                    help="before round 1: grasp/tools/station_calib.py (clock, camera marker, LiDAR from the arm; with "
                         "--go the arm visits its calibration poses and accepted updates are installed)")
    a = ap.parse_args(argv)
    if a.reel:
        a.touch = a.tarp_only = a.flat_pinch = True
        a.max_attempts = a.max_bites if a.max_bites is not None else 15
    elif a.max_bites is not None:
        ap.error("--max-bites goes with --reel (else --max-attempts)")
    if a.flat_pinch and not a.touch:
        ap.error("--flat-pinch needs --touch (without touch a flat pinch closes on air)")

    env = load_site_env(a.site)
    a.seg_model = a.seg_model or env.get("GRASP_SHEET_SEG")
    if not a.seg_model:
        ap.error("--seg-model (or GRASP_SHEET_SEG) is needed")
    if not os.path.isabs(a.seg_model):
        a.seg_model = os.path.join(REPO, a.seg_model)
    bins = parse_bins(env.get("GRASP_BINS", ""))
    target = sheet_target(a.sheet_to, bins)
    pull = a.pull or (a.sheet_to if a.sheet_to in ("left", "right") else "left")

    import cv2

    from grasp import sheet_frame, sheet_reel
    from grasp.sheet_seg import SheetSegmenter
    from grasp.tools.sheet_snap import clear_border

    py, rest = sys.executable, env.get("GRASP_REST", "0,0,0,0,0,0")
    seg = SheetSegmenter.cached(a.seg_model)
    from grasp.tools import sheet_ridge as ridge_tool   # runs in this process (run_inproc): models stay loaded
    sheet_frame.load()
    st = RetryState(max_fails=a.max_fails, max_attempts=a.max_attempts)
    os.makedirs(os.path.dirname(STOP_FILE), exist_ok=True)
    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)
    os.makedirs(RUNS, exist_ok=True)
    csv_path = os.path.join(RUNS, f"station_clear_{time.strftime('%Y%m%d_%H%M%S')}.csv")
    rows: list[dict] = []
    sheet_fails: list = []          # tarp spots that did not move the sheet: the ridge picker skips them
    drops: list = []                # --reel: where earlier bites were dropped (the next drop steps away from them)

    def record(**kw):
        rows.append(kw)
        keys = ["round", "cap", "objects", "sheet_px", "action", "what", "grasp_xy", "to_xy", "judged_last", "change",
                "result", "seconds"]
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    rnd, streak, t_all = 0, 0, time.time()
    last = None   # the last tarp pull: {"mask", "uv", "xy", "inside"}
    print(f"[station] {'GO: the arm moves' if a.go else 'dry run: one round, no motion'}; tarp → {a.sheet_to}"
          f"{' (nothing under it)' if a.nothing_under else ''}{' by touch' if a.touch else ''}; "
          + (f"; REEL, at most {a.max_attempts} bites" if a.reel else "")
          + "; " + ("objects NOT checked (--tarp-only)" if a.tarp_only else f"objects → bins {bins}") + f"; log {csv_path}",
          flush=True)

    def finish(code: int, why: str) -> int:
        print(f"[station] {'DONE' if code == DONE else 'STOP'}: {why} ({rnd} rounds, {st.attempts} moves, "
              f"{time.time() - t_all:.0f} s). Log {csv_path}", flush=True)
        return code

    if a.calibrate_first:
        t_c = time.time()
        print("[station] pre-run check: clock, camera, LiDAR (grasp/tools/station_calib.py"
              + (", the arm visits its calibration poses)" if a.go else ", dry)"), flush=True)
        crc, cout = run([py, "-u", "grasp/tools/station_calib.py"] + (["--go", "--install"] if a.go else []), env)
        verdict = [ln.split("[calib] ", 1)[1] for ln in cout.splitlines()
                   if ln.startswith("[calib] ") and ln.split("[calib] ", 1)[1].split(":")[0] in
                   ("clock", "camera", "LiDAR", "Blocked")]
        record(round=0, action="pre-run check", what=" | ".join(verdict), result=f"rc {crc}",
               seconds=round(time.time() - t_c, 1))
        if crc == 4:
            return finish(ARM_ERROR, "the camera check FAILED (the marker is not where the arm says): redo the "
                                     "hand-eye calibration before running")
        if crc == 1:
            return finish(ARM_ERROR, "the pre-run check stopped (STOP file or an arm error)")
        if crc == 3:
            print("[station] the pre-run check could not move (see above): running with the calibration as it is",
                  flush=True)

    while True:
        if not a.go and rnd >= 1:
            return finish(GAVE_UP, "dry run: the round failed (see above)")
        rnd += 1
        t0 = time.time()
        if os.path.exists(STOP_FILE):
            return finish(ARM_ERROR, "STOP file")
        if last is None and st.gave_up():
            return finish(GAVE_UP, st.gave_up())
        cap = os.path.join(RUNS, f"cap_station_{time.strftime('%Y%m%d_%H%M%S')}")
        rc, _ = run_inproc(ridge_tool.main, ["--capture-to", cap, "--lidar", a.lidar], env, show=False,
                           name="sheet_ridge.py")
        if rc != 0:
            return finish(ARM_ERROR, f"capture failed (rc {rc})")
        log = os.path.join(cap, "station.log")
        color = cv2.imread(os.path.join(cap, "color.png"))
        mask = clear_border(seg.mask(color), 15)
        cv2.imwrite(os.path.join(cap, "sheet_mask.png"), (mask * 255).astype(np.uint8))
        n_in = sheet_frame.sheet_inside(mask)

        # 1. objects on the station (not the tarp, not what is already at a bin)
        obj = None
        if not a.tarp_only:
            exclude = xy_list(bins.values())
            snap = [py, "grasp/tools/snap.py", "--cap", cap, "--no-view", "--yoloe", "--in-frame",
                    "--not-sheet", os.path.join(cap, "sheet_mask.png"), f"--self-q={rest}",
                    *OBJ_SNAP_ARGS.split(), f"--exclude-xy={exclude}"]
            run(snap, env, log, show=False)
        if not a.tarp_only and os.path.exists(os.path.join(cap, "object.npy")):
            obj = json.load(open(os.path.join(cap, "pick.json")))["chosen"]
        n_obj = 0 if obj is None else 1 + sum(1 for f in os.listdir(cap) if f.startswith("object_alt_"))

        # 2. judge the last tarp pull with this picture (as sheet_loop.py)
        judged, liou, change = "", None, ""
        if last is not None and a.reel:
            moved, ch = judge_reel(last, cap, mask, n_in)
            change = f"{ch['changed']:.2f} (depth {ch['depth']:.2f}, colour {ch['colour']:.2f})"
            why = (f"surface changed {ch['changed']:.0%} around the bite (depth {ch['depth']:.0%}, colour "
                   f"{ch['colour']:.0%}), in the frame {last['inside']} → {n_in} px")
            if moved:
                judged = "moved"
                st.progress()
                print(f"[station] the last pull moved the tarp: {why}", flush=True)
            else:
                judged = "missed"
                sheet_fails.append(tuple(last["xy"]))
                st.failed(last["xy"], f"the tarp did not move around the last bite: {why}")
            last = None
        elif last is not None:
            liou = local_iou(last["mask"], mask, last["uv"], a.judge_r)
            if liou >= a.same_iou and last["inside"] - n_in < 0.10 * max(last["inside"], 1):
                judged = "missed"
                sheet_fails.append(tuple(last["xy"]))
                st.failed(last["xy"], f"the tarp did not move around the last grasp (local IoU {liou:.2f}, "
                                      f"in the frame {last['inside']} → {n_in} px)")
            else:
                judged = "moved"
                st.progress()
                print(f"[station] the last pull moved the tarp (local IoU {liou:.2f}, in the frame {last['inside']} → "
                      f"{n_in} px)", flush=True)
            last = None

        action = next_action(n_obj, n_in, a.min_inside_px)
        what = f"{obj['material']} ({obj['mat_conf']:.2f})" if obj else ("tarp" if action == "sheet" else "")
        print(f"=== [station] round {rnd}: objects {n_obj}, tarp px in the frame {n_in} → {action} {what}", flush=True)
        base = dict(round=rnd, cap=cap, objects=n_obj, sheet_px=n_in, action=action, what=what, judged_last=judged,
                    change=change)
        if action == "clear":
            streak += 1
            record(**base, result=f"clear {streak}/{a.confirm}", seconds=round(time.time() - t0, 1))
            if streak >= a.confirm or not a.go:
                return finish(DONE, "the station is clear" if streak >= a.confirm else "dry run: the station looks clear")
            continue
        streak = 0
        if st.gave_up():
            record(**base, result="gave up", seconds=round(time.time() - t0, 1))
            return finish(GAVE_UP, st.gave_up())

        def fail(xy, res):
            st.failed(xy, res)
            record(**base, grasp_xy=xy, result=res, seconds=round(time.time() - t0, 1))

        plan_p = os.path.join(cap, "plan.json")
        if action == "object":
            # 3a. an object → its material's bin (as run_pipeline.sh)
            gxy = [round(float(v), 3) for v in obj["centroid"][:2]]
            for i in range(a.plan_tries):
                run([py, "grasp/plan.py", cap, f"--q={rest}", "--reinfer", "--no-render", *OBJ_PLAN_ARGS.split()],
                    env, log, show=False)
                if os.path.exists(plan_p):
                    break
                print(f"[station] object plan try {i + 1}: nothing", flush=True)
            if not os.path.exists(plan_p):
                fail(gxy, f"no grasp plan for the {what} object")
                continue
            place = [py, "grasp/tools/plan_place.py", cap, "--by-material", *OBJ_PLACE_ARGS.split()]
            empty_below = []
        else:
            # 3b. the tarp: a fold's ridge (camera + LiDAR) → pulled to --sheet-to. A fold the arm can't reach (IK)
            # → the next fold in the same picture (nothing moved), up to --ridge-tries
            unreachable: list = []
            src = 0
            for k in range(a.ridge_tries):
                ridge = [py, "grasp/tools/sheet_ridge.py", "--model", a.seg_model, "--cap", cap, "--lidar", a.lidar,
                         "--pull", pull, f"--exclude-xy={xy_list(sheet_fails + unreachable)}"]
                if a.nothing_under:
                    ridge.append("--nothing-under")
                if a.touch:
                    ridge.append("--touch")
                if a.flat_pinch:
                    ridge.append("--flat")
                if a.reel:
                    ridge += ["--reel", f"--drops={xy_list(drops)}"]
                src, _ = run_inproc(ridge_tool.main, ridge[2:], env, log, name="sheet_ridge.py")
                if src != 0:
                    break
                pick = json.load(open(os.path.join(cap, "pick.json")))["chosen"]
                if a.touch:
                    lift = ["--lift", str(sheet_reel.DRAG_LIFT)] if a.reel else []
                    if a.reel and a.nothing_under:   # S6c-5: pinch where a heaped tarp pushes back
                        lift.append("--squash")
                    run([py, "grasp/tools/touch_plan.py", cap, f"--q={rest}", *lift], env, log, show=False)
                else:
                    run([py, "grasp/plan.py", cap, f"--q={rest}", "--no-render", *SHEET_PLAN_ARGS.split()], env, log,
                        show=False)
                if os.path.exists(plan_p):
                    break
                unreachable.append(tuple(pick["grasp_xyz_base"][:2]))
                print(f"[station] fold {k + 1} at {unreachable[-1]}: no grasp the arm can reach → the next fold",
                      flush=True)
            if src == RIDGE_NO_FOLD and unreachable:
                fail(unreachable[0], f"no fold the arm can reach ({len(unreachable)} tried)")
                continue
            if src != 0:
                msg = {RIDGE_NO_FOLD: "no fold to pinch: a person reshapes the tarp (Sun 12-10: stop and report)",
                       RIDGE_NOT_IN_REACH: "the tarp is out of the arm's reach",
                       RIDGE_NO_SHEET: "the ridge picker sees no tarp, but the frame check does",
                       RIDGE_LIDAR_FAILED: "--lidar on, but the LiDAR cannot be used"}.get(src, f"sheet_ridge rc {src}")
                record(**base, result=msg, seconds=round(time.time() - t0, 1))
                return finish(NEED_PERSON, f"{msg} (see {cap}/ridge.png)")
            if not os.path.exists(plan_p):
                fail(unreachable[0], f"no fold the arm can reach ({len(unreachable)} tried)")
                continue
            gxy = [round(float(v), 3) for v in json.load(open(plan_p)).get("tcp_base", pick["grasp_xyz_base"])[:2]]
            at = place_at(target, pick)
            place = [py, "grasp/tools/plan_place.py", cap, f"--at={at[0]:.4f},{at[1]:.4f}",
                     *(["--carry-h", str(sheet_reel.DRAG_CARRY), "--drag"] if a.reel else SHEET_PLACE_ARGS.split())]
            # thin film: the gripper closes almost fully while holding it; a touch plan checks it with contact.json
            empty_below = [] if a.touch else ["--empty-below", "0"]

        # 4. place: the bin / target, or a shorter move towards it if out of reach
        placed = False
        for s in (REEL_SCALES if a.reel and action == "sheet" else PLACE_SCALES):
            run(place + ["--scale", str(s)], env, log, show=False)
            if "q_place_deg" in json.load(open(plan_p)):
                placed = True
                if s < 1.0:
                    print(f"[station] move shortened to {s:.0%} (the full one was out of reach)", flush=True)
                break
        if not placed:
            fail(gxy, "no place pose")
            continue
        to_xy = json.load(open(plan_p)).get("place_target_xy")

        # 5. check every segment before anything moves (the arm is at rest)
        rc, out = run([py, "grasp/run_grasp.py", cap, f"--start={rest}", *a.run_args.split()], env, log, show=False)
        if rc != 0:
            fail(gxy, "dry check blocked: " + next((ln for ln in out.splitlines() if "Blocked" in ln), f"rc {rc}"))
            continue
        if not a.go:
            record(**base, grasp_xy=gxy, to_xy=to_xy, result="dry ok", seconds=round(time.time() - t0, 1))
            print(f"[station] dry run ok: {action} {what} at {gxy} → {to_xy}. Add --go to move the arm.", flush=True)
            return finish(DONE, "dry run")

        # 6. move
        if os.path.exists(STOP_FILE):
            return finish(ARM_ERROR, "STOP file")
        st.attempts += 1
        print(f"=== [station] move {st.attempts}/{a.max_attempts}: {action} {what} at {gxy} → {to_xy} (ARM MOVES)",
              flush=True)
        rc, out = run([py, "-u", "grasp/run_grasp.py", cap, "--go", *empty_below, *a.run_args.split()], env, log)
        lim = gripper_limits_from(out)
        if lim and not env.get("GRASP_GRIPPER_LIMITS"):
            # i2rt calibrated the gripper on this connect (it opens and closes, ~5-10 s): reuse its limits for the
            # rest of the session. The motor's frame stays while it is powered; if it does not match, connect()
            # refuses (gripper reading out of 0..1) and the station stops as an arm error.
            env["GRASP_GRIPPER_LIMITS"] = lim
            print(f"[station] gripper limits {lim}: reused for the next bites (no calibration)", flush=True)
        if rc not in (0, GRASP_MISSED, TOUCH_REFUSED):
            # 3 = arm error; anything else = run_grasp.py crashed (12-15 17:26: "CAN interface can2 does not exist",
            # exit 1, was judged as a pull that did not move the tarp and the loop went on to the next bite)
            record(**base, grasp_xy=gxy, to_xy=to_xy, result=f"arm error (rc {rc})", seconds=round(time.time() - t0, 1))
            return finish(ARM_ERROR, f"run_grasp.py stopped with an arm error (rc {rc}): see {log}")
        if action == "object":
            if rc == GRASP_MISSED:
                fail(gxy, f"the gripper closed on nothing ({what})")
                continue
            st.progress()
            record(**base, grasp_xy=gxy, to_xy=to_xy, result="placed", seconds=round(time.time() - t0, 1))
        else:
            if a.touch and rc in (GRASP_MISSED, TOUCH_REFUSED):
                why, stop = touch_outcome(cap, rc)
                if stop:
                    record(**base, grasp_xy=gxy, to_xy=to_xy, result=why, seconds=round(time.time() - t0, 1))
                    return finish(NEED_PERSON, why)
                if rc == TOUCH_REFUSED:
                    sheet_fails.append(tuple(gxy))  # something solid under the tarp there: skip the spot from now on
                fail(gxy, why)
                continue
            last = {"mask": mask, "uv": pick["grasp_uv"], "xy": gxy, "inside": n_in, "cap": cap}
            if a.reel and to_xy is not None:   # the grasp point's drop (plan_place moves the patch centre to to_xy)
                off = np.subtract(pick["drop_xy_base"], pick.get("drop_grasp_xy_base", pick["drop_xy_base"]))
                drops.append((float(to_xy[0] - off[0]), float(to_xy[1] - off[1])))
            record(**base, grasp_xy=gxy, to_xy=to_xy, result="pulled", seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    raise SystemExit(main())
