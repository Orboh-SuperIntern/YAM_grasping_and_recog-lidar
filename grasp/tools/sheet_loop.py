#!/usr/bin/env python3
"""Pull the blue sheet out of the white tape frame and keep retrying until the camera says it is outside.
**With --go the arm moves**: only with a person at the robot. Without --go: one round of checks, no motion.

2026-12-07 Shreyan: one grasp seldom gets the whole sheet out (12-04: a fold was grasped but the sheet barely moved),
and a grasp on thin film cannot be judged by the gripper (it closed to 0.005 while holding the sheet). So every round
starts from a fresh picture and the camera judges the last attempt:

  capture → outside (--confirm times in a row)? → done
            (default: no sheet pixel of the segmenter on / inside the tape frame, grasp/sheet_frame.py;
             with --cls-model: the outside / not_outside classifier, grasp/sheet_cls.py)
          → sheet_snap: fold to grab, skipping the spots that already failed; pull side and distance from the frame
            (--pull auto: the side chosen in the first round is kept, so the sheet is not pulled back and forth)
          → judge the LAST attempt: the sheet mask around its grasp point did not change and no less sheet is in the
            frame → it missed: that spot is excluded and counts as a failure; otherwise progress, the count is reset
          → plan.py → plan_place.py --at DROP (shorter pulls if out of reach) → run_grasp.py dry check → --go
  The arm goes back to rest after every attempt (run_grasp.py), so the next picture is taken with the arm out of the way.

Stops (exit code):
  0  sheet outside (or the dry round was fine without --go)
  1  --max-fails failures in a row, or --max-attempts grasps used up
  2  a person is needed: no sheet seen / not in reach / no fold to pinch, but the check says "not outside"
  3  arm error (run_grasp.py exit 3: blocked during motion, tracking error, Ctrl-C) or the STOP file

    python grasp/tools/sheet_loop.py --seg-model seg.pt              # dry: one round, no motion
    python grasp/tools/sheet_loop.py --seg-model seg.pt --go         # MOVES the arm
    (--seg-model defaults to GRASP_SHEET_SEG; the frame is grasp/config/sheet_frame.json)
Stop: Ctrl-C, or touch ~/grasp_runs/STOP (checked before every capture; run_grasp.py also stops the current move).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from dataclasses import dataclass, field

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, REPO)

RUNS = os.path.join(REPO, "grasp", "runs")
STOP_FILE = os.path.expanduser("~/grasp_runs/STOP")
# same as run_pipeline.sh without --obstacle-objects (sheet_snap writes no neighbour objects)
PLAN_ARGS = "--max-tilt 45 --rounds 1 --per-call 600 --min-score 0.5 --max-try 200 --floor-clear 0.006 --raise-to-clear 0.03 --jaw-clear 0.008"
PLACE_ARGS = "--carry-h 0.08"
DONE, GAVE_UP, NEED_PERSON, ARM_ERROR = 0, 1, 2, 3
SNAP_NO_SHEET, SNAP_NOT_IN_REACH, SNAP_NO_FOLD = 1, 2, 3  # grasp/tools/sheet_snap.py


def local_iou(prev: np.ndarray, now: np.ndarray, uv: tuple[float, float], r: int) -> float:
    """IoU of two sheet masks in the (2r+1)² window around pixel uv (1.0 when both are empty there)."""
    from grasp.sheet_seg import iou
    u, v = int(round(uv[0])), int(round(uv[1]))
    H, W = prev.shape
    y0, y1, x0, x1 = max(0, v - r), min(H, v + r + 1), max(0, u - r), min(W, u + r + 1)
    return iou(prev[y0:y1, x0:x1], now[y0:y1, x0:x1])


# surface_change / pull_moved (S6c, 2026-12-15): a tarp larger than the camera's view keeps its mask outline when it
# is pulled (12-10 19:17: local IoU 0.95 → "missed" although it moved), so the judge looks at the surface instead.
# Measured on 12-10 in the 15 cm window around the bite: the 19:17 → 19:19 pull changed depth > 1 cm on 93 % of the
# tarp pixels and colour > 60 on 24 %; four picture pairs with no arm move between them changed 0.2–1.7 % and 0 %.
CHANGE_HALF_M = 0.075   # half the window around the bite [m]
CHANGE_DZ = 0.01        # a depth change counted as a change [m]
CHANGE_DC = 60          # a colour change counted as a change (largest of B, G, R; 0–255)
MOVED_FRAC = 0.20       # this share of the window's tarp pixels changed = the tarp moved
MOVED_SHRINK = 0.03     # or the tarp inside the frame shrank by this share


def surface_change(prev_color: np.ndarray, prev_depth: np.ndarray, now_color: np.ndarray, now_depth: np.ndarray,
                   sheet: np.ndarray, uv: tuple[float, float], fx: float, half_m: float = CHANGE_HALF_M,
                   dz: float = CHANGE_DZ, dc: int = CHANGE_DC) -> dict:
    """How much of the tarp around pixel uv changed between two pictures from the fixed camera. Depth in metres
    (0 = no reading), colour BGR uint8, sheet = tarp mask (either picture's, OR-ed by the caller). The window is
    ±half_m on the table, sized from the median depth near uv. Returns {"depth", "colour", "changed"} as shares of
    the window's tarp pixels (depth: of those with a reading in both pictures) and the window half size "r_px"."""
    H, W = sheet.shape
    u, v = int(round(uv[0])), int(round(uv[1]))
    near = prev_depth[max(0, v - 15):v + 16, max(0, u - 15):u + 16]
    near = near[near > 0]
    z = float(np.median(near)) if near.size else 0.85
    r = max(5, int(round(half_m * fx / max(z, 0.2))))
    sl = (slice(max(0, v - r), min(H, v + r + 1)), slice(max(0, u - r), min(W, u + r + 1)))
    m = sheet[sl].astype(bool)
    n = int(m.sum())
    if n == 0:
        return {"depth": 0.0, "colour": 0.0, "changed": 0.0, "r_px": r}
    pd, nd = prev_depth[sl], now_depth[sl]
    both = m & (pd > 0) & (nd > 0)
    moved_d = both & (np.abs(pd - nd) > dz)
    moved_c = m & (np.abs(prev_color[sl].astype(np.int16) - now_color[sl].astype(np.int16)).max(axis=-1) > dc)
    return {"depth": float(moved_d.sum() / max(int(both.sum()), 1)), "colour": float(moved_c.sum() / n),
            "changed": float((moved_d | moved_c).sum() / n), "r_px": r}


def pull_moved(change: dict, inside_before: int, inside_now: int, frac: float = MOVED_FRAC,
               shrink: float = MOVED_SHRINK) -> bool:
    """The last pull moved the tarp: enough of the surface around the bite changed, or less tarp is in the frame."""
    return change["changed"] >= frac or inside_before - inside_now >= shrink * max(inside_before, 1)


@dataclass
class RetryState:
    """Failed spots and the run of failures. A failure = a grasp that did not move the sheet, or a fold that could not
    be planned / placed / checked. Progress (the sheet moved) resets the run, the excluded spots stay."""
    max_fails: int = 3
    max_attempts: int = 10
    excluded: list = field(default_factory=list)
    fails: int = 0
    attempts: int = 0

    def failed(self, xy, why: str) -> None:
        if xy is not None:
            self.excluded.append((round(float(xy[0]), 3), round(float(xy[1]), 3)))
        self.fails += 1
        print(f"[sheet-loop] failure {self.fails}/{self.max_fails}: {why}"
              + (f" → spot {self.excluded[-1]} excluded" if xy is not None else ""), flush=True)

    def progress(self) -> None:
        self.fails = 0

    def exclude_arg(self) -> str:
        return ";".join(f"{x},{y}" for x, y in self.excluded)

    def gave_up(self) -> str | None:
        if self.fails >= self.max_fails:
            return f"{self.fails} failures in a row"
        if self.attempts >= self.max_attempts:
            return f"{self.attempts} grasps used (--max-attempts)"
        return None


def load_site_env(site: str) -> dict:
    """KEY=VALUE lines of grasp/config/sites/<site>.env (quotes stripped), on top of the current environment.
    LD_LIBRARY_PATH without /opt/ros (pinocchio loads the wrong boost otherwise), PYTHONPATH = repo."""
    env = dict(os.environ)
    p = os.path.join(REPO, "grasp", "config", "sites", f"{site}.env")
    if os.path.exists(p):
        for line in open(p):
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                env.setdefault(k.strip(), v.strip().strip('"').strip("'"))
    env["LD_LIBRARY_PATH"] = ":".join(x for x in env.get("LD_LIBRARY_PATH", "").split(":") if x and "/opt/ros" not in x)
    env["PYTHONPATH"] = REPO + (":" + env["GRASPGENX_DIR"] if env.get("GRASPGENX_DIR") else "")
    return env


def run(cmd: list[str], env: dict, log: str | None = None, show: bool = True) -> tuple[int, str]:
    """Run a child (stdin stays on the terminal: run_grasp.py may ask for Enter), echo + keep its output."""
    p = subprocess.Popen(cmd, env=env, cwd=REPO, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
    out = []
    for line in p.stdout:
        out.append(line)
        if show:
            print("    " + line, end="", flush=True)
    rc = p.wait()
    if log:
        with open(log, "a") as f:
            f.write(f"$ {' '.join(cmd)}\n{''.join(out)}[rc {rc}]\n")
    return rc, "".join(out)


class _Tee:
    def __init__(self, show: bool):
        self.parts, self.show, self.buf = [], show, ""

    def write(self, s: str) -> int:
        self.parts.append(s)
        if self.show:
            self.buf += s
            while "\n" in self.buf:
                line, self.buf = self.buf.split("\n", 1)
                sys.__stdout__.write("    " + line + "\n")
            sys.__stdout__.flush()
        return len(s)

    def flush(self) -> None:
        pass


def run_inproc(main_fn, argv: list[str], env: dict, log: str | None = None, show: bool = True,
               name: str = "") -> tuple[int, str]:
    """Like run() but calls main_fn(argv) in THIS process (2026-12-18: a new python per step reloaded torch, the
    segmenter and open3d every round). The site environment is applied to os.environ for the call and restored, the
    output is captured (and echoed with show), SystemExit gives the exit code, any other exception exit code 1."""
    import contextlib
    import traceback
    old_env, old_cwd = dict(os.environ), os.getcwd()
    tee = _Tee(show)
    rc = 0
    try:
        os.environ.update({k: v for k, v in env.items() if k not in ("LD_LIBRARY_PATH", "PYTHONPATH")})
        os.chdir(REPO)
        with contextlib.redirect_stdout(tee), contextlib.redirect_stderr(tee):
            try:
                r = main_fn(argv)
                rc = int(r or 0)
            except SystemExit as e:
                rc = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
                if not isinstance(e.code, int) and e.code is not None:
                    print(e.code)
            except Exception:  # noqa: BLE001  a crash in a step is a failed step, as with a child process
                traceback.print_exc()
                rc = 1
    finally:
        os.environ.clear()
        os.environ.update(old_env)
        os.chdir(old_cwd)
    out = "".join(tee.parts)
    if show and tee.buf:
        sys.__stdout__.write("    " + tee.buf + "\n")
    if log:
        with open(log, "a") as f:
            f.write(f"$ (in process) {name} {' '.join(argv)}\n{out}[rc {rc}]\n")
    return rc, out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seg-model", default=os.environ.get("GRASP_SHEET_SEG"),
                    help="sheet segmenter (grasp/tools/sheet_seg_train.py; default GRASP_SHEET_SEG)")
    ap.add_argument("--cls-model", default=None,
                    help="outside / not_outside classifier (grasp/tools/sheet_train.py) instead of the frame check")
    ap.add_argument("--min-inside-px", type=int, default=500,
                    help="frame check: fewer sheet pixels than this on / inside the tape = outside")
    ap.add_argument("--go", action="store_true", help="MOVE the arm")
    ap.add_argument("--site", default="yam-lab")
    ap.add_argument("--max-attempts", type=int, default=10, help="grasps at most (motion rounds)")
    ap.add_argument("--max-fails", type=int, default=3, help="stop after this many failures in a row")
    ap.add_argument("--confirm", type=int, default=2, help="'outside' this many captures in a row to finish")
    ap.add_argument("--pull", default="auto", choices=["auto", "left", "right", "up", "down"])
    ap.add_argument("--pull-choices", default="left,right", help="sides --pull auto may choose from")
    ap.add_argument("--pull-dist", type=float, default=None,
                    help="[m] default: out of the frame + 8 cm (sheet_snap.py); 12-04: 0.15 moved the sheet only a little")
    ap.add_argument("--min-height", type=float, default=0.03, help="fold height for sheet_snap [m]")
    ap.add_argument("--min-height-low", type=float, default=0.015, help="second try when no fold is that high [m]")
    ap.add_argument("--same-iou", type=float, default=0.90,
                    help="mask IoU around the last grasp point at or above which the sheet 'did not move' (missed)")
    ap.add_argument("--judge-r", type=int, default=60, help="half size of the window around the grasp point [px]")
    ap.add_argument("--empty-below", type=float, default=0.0,
                    help="run_grasp.py empty-grasp threshold. 0 = off: on thin film the gripper reads ~0 even when "
                         "holding (12-04: 0.005), so the camera judges instead")
    ap.add_argument("--plan-tries", type=int, default=4)
    ap.add_argument("--plan-args", default=PLAN_ARGS)
    ap.add_argument("--place-args", default=PLACE_ARGS)
    ap.add_argument("--run-args", default="")
    a = ap.parse_args(argv)
    env = load_site_env(a.site)
    a.seg_model = a.seg_model or env.get("GRASP_SHEET_SEG")
    if not a.seg_model:
        ap.error("--seg-model (or GRASP_SHEET_SEG) is needed")
    if not os.path.isabs(a.seg_model):
        a.seg_model = os.path.join(REPO, a.seg_model)  # the site env gives it relative to the repo

    import cv2
    from grasp import sheet_frame
    from grasp.sheet_seg import SheetSegmenter

    py = sys.executable
    rest = env.get("GRASP_REST", "0,0,0,0,0,0")
    seg = SheetSegmenter(a.seg_model)
    clf = None
    if a.cls_model:
        from grasp.sheet_cls import SheetClassifier
        clf = SheetClassifier(a.cls_model)
    else:
        sheet_frame.load()  # stop now, not after the first capture, when the frame is missing

    def check(color) -> tuple[bool, str, int | None]:
        """(outside, text for the log, sheet pixels on / inside the frame)."""
        n = sheet_frame.sheet_inside(seg.mask(color))
        if clf is not None:
            ok, p = clf.is_outside(color)
            return ok, f"classifier p_outside={p:.2f}", n
        return n < a.min_inside_px, f"sheet px in the frame={n}", n

    pull_side = a.pull
    st = RetryState(max_fails=a.max_fails, max_attempts=a.max_attempts)
    os.makedirs(os.path.dirname(STOP_FILE), exist_ok=True)
    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)
    ts = time.strftime("%Y%m%d_%H%M%S")
    csv_path = os.path.join(RUNS, f"sheet_loop_{ts}.csv")
    os.makedirs(RUNS, exist_ok=True)
    rows = []

    def record(**kw):
        rows.append(kw)
        keys = ["round", "cap", "check", "judged_last", "local_iou", "grasp_xy", "pull", "result", "seconds"]
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, keys, extrasaction="ignore")
            w.writeheader()
            w.writerows(rows)

    last = None  # {"mask": bool HxW, "uv": (u, v), "xy": (x, y), "inside": px} of the last grasp that moved the arm
    streak, rnd, t_all = 0, 0, time.time()
    print(f"[sheet-loop] {'GO: the arm moves' if a.go else 'dry run: one round, no motion'}; log {csv_path}", flush=True)

    def finish(code: int, why: str) -> int:
        print(f"[sheet-loop] {'DONE' if code == DONE else 'STOP'}: {why} ({rnd} rounds, {st.attempts} grasps, "
              f"{time.time() - t_all:.0f} s). Log {csv_path}", flush=True)
        return code

    while True:
        rnd += 1
        t0 = time.time()
        if os.path.exists(STOP_FILE):
            return finish(ARM_ERROR, "STOP file")
        if last is None and st.gave_up():  # failures without motion: nothing new to judge
            return finish(GAVE_UP, st.gave_up())
        cap = os.path.join(RUNS, f"cap_sheet_{time.strftime('%Y%m%d_%H%M%S')}")
        rc, _ = run([py, "grasp/capture.py", "--out", cap, "--warmup", "8", "--temporal", "4"], env, show=False)
        if rc != 0:
            return finish(ARM_ERROR, f"capture failed (rc {rc})")
        log = os.path.join(cap, "sheet_loop.log")
        color = cv2.imread(os.path.join(cap, "color.png"))

        # 1. done?
        ok, p, n_in = check(color)
        print(f"=== [sheet-loop] round {rnd}: {p} → {'OUTSIDE' if ok else 'not outside'}", flush=True)
        if ok:
            streak += 1
            record(round=rnd, cap=cap, check=p, result=f"outside {streak}/{a.confirm}",
                   seconds=round(time.time() - t0, 1))
            if streak >= a.confirm:
                return finish(DONE, "the sheet is outside the frame")
            continue
        streak = 0

        # 2. where to grab (skipping failed spots); a lower fold once if nothing is high enough
        snap = [py, "grasp/tools/sheet_snap.py", "--model", a.seg_model, "--cap", cap, "--pull", pull_side,
                "--pull-choices", a.pull_choices, "--exclude-xy", st.exclude_arg()]
        if a.pull_dist is not None:
            snap += ["--pull-dist", str(a.pull_dist)]
        src, _ = run(snap + ["--min-height", str(a.min_height)], env, log)
        if src == SNAP_NO_FOLD and a.min_height_low < a.min_height:
            print(f"[sheet-loop] no fold >= {a.min_height*100:.0f} cm: trying {a.min_height_low*100:.1f} cm", flush=True)
            src, _ = run(snap + ["--min-height", str(a.min_height_low)], env, log)

        # 3. judge the last grasp with this picture: did the sheet change around where it was grabbed?
        judged, liou = "", None
        mpath = os.path.join(cap, "sheet_mask.png")
        if last is not None and os.path.exists(mpath):
            mask = cv2.imread(mpath, 0) > 127
            liou = local_iou(last["mask"], mask, last["uv"], a.judge_r)
            less_in = last["inside"] - n_in  # sheet pixels that left the frame
            if liou >= a.same_iou and less_in < 0.10 * max(last["inside"], 1):
                judged = "missed"
                st.failed(last["xy"], f"the sheet did not move around the last grasp (local IoU {liou:.2f}, "
                                      f"in the frame {last['inside']} → {n_in} px)")
            else:
                judged = "moved"
                st.progress()
                print(f"[sheet-loop] last grasp moved the sheet (local IoU {liou:.2f}, in the frame "
                      f"{last['inside']} → {n_in} px): progress", flush=True)
            last = None
        why = st.gave_up()
        if why:
            record(round=rnd, cap=cap, check=p, judged_last=judged, local_iou=liou, result="gave up",
                   seconds=round(time.time() - t0, 1))
            return finish(GAVE_UP, why)

        if src != 0:
            msg = {SNAP_NO_SHEET: "no sheet seen", SNAP_NOT_IN_REACH: "the sheet is out of the arm's reach",
                   SNAP_NO_FOLD: "no fold to pinch (flat, or every fold already failed)"}.get(src, f"sheet_snap rc {src}")
            record(round=rnd, cap=cap, check=p, judged_last=judged, local_iou=liou, result=msg,
                   seconds=round(time.time() - t0, 1))
            return finish(NEED_PERSON, f"{msg}, but the check says not outside: a person is needed")
        pick = json.load(open(os.path.join(cap, "pick.json")))["chosen"]
        gxy, drop, guv = pick["grasp_xyz_base"][:2], pick["drop_xy_base"], pick["grasp_uv"]
        if pull_side == "auto":
            pull_side = pick["pull"]
            print(f"[sheet-loop] pulling {pull_side} (kept for the next rounds)", flush=True)

        def fail_here(res: str):
            st.failed(gxy, res)
            record(round=rnd, cap=cap, check=p, judged_last=judged, local_iou=liou,
                   grasp_xy=gxy, result=res, seconds=round(time.time() - t0, 1))

        # 4. grasp plan (GraspGenX samples differ every call)
        for i in range(a.plan_tries):
            run([py, "grasp/plan.py", cap, f"--q={rest}", "--reinfer", "--no-render", *a.plan_args.split()], env, log,
                show=False)
            if os.path.exists(os.path.join(cap, "plan.json")):
                break
            print(f"[sheet-loop] plan try {i + 1}: nothing", flush=True)
        if not os.path.exists(os.path.join(cap, "plan.json")):
            fail_here("no grasp plan")
            continue

        # 5. place: the drop point, or a shorter pull towards it
        placed = False
        for s in (1.0, 0.75, 0.5):
            run([py, "grasp/tools/plan_place.py", cap, "--at", f"{drop[0]},{drop[1]}", "--scale", str(s),
                 *a.place_args.split()], env, log, show=False)
            if "q_place_deg" in json.load(open(os.path.join(cap, "plan.json"))):
                placed = True
                if s < 1.0:
                    print(f"[sheet-loop] pull shortened to {s:.0%} (the full pull was out of reach)", flush=True)
                break
        if not placed:
            fail_here("no place pose")
            continue

        # 6. check every segment before anything moves (the arm is at rest)
        rc, out = run([py, "grasp/run_grasp.py", cap, f"--start={rest}", *a.run_args.split()], env, log, show=False)
        if rc != 0:
            fail_here("dry check blocked: " + next((l for l in out.splitlines() if "Blocked" in l), f"rc {rc}"))
            continue
        if not a.go:
            record(round=rnd, cap=cap, check=p, grasp_xy=gxy, result="dry ok",
                   seconds=round(time.time() - t0, 1))
            print(f"[sheet-loop] dry run ok: grasp {gxy} → drop {drop}. Add --go to move the arm.", flush=True)
            return finish(DONE, "dry run")

        # 7. move
        if os.path.exists(STOP_FILE):
            return finish(ARM_ERROR, "STOP file")
        st.attempts += 1
        print(f"=== [sheet-loop] grasp {st.attempts}/{a.max_attempts} at {gxy} → pull to {drop} (ARM MOVES)", flush=True)
        rc, _ = run([py, "-u", "grasp/run_grasp.py", cap, "--go", "--empty-below", str(a.empty_below),
                     *a.run_args.split()], env, log)
        if rc == 3:
            record(round=rnd, cap=cap, check=p, grasp_xy=gxy, result="arm error",
                   seconds=round(time.time() - t0, 1))
            return finish(ARM_ERROR, f"run_grasp.py stopped with an arm error: see {log}")
        if rc == 4:  # only when --empty-below > 0
            fail_here("gripper closed on nothing")
            continue
        last = {"mask": cv2.imread(mpath, 0) > 127, "uv": guv, "xy": gxy, "inside": n_in}
        record(round=rnd, cap=cap, check=p, judged_last=judged, local_iou=liou, grasp_xy=gxy, pull=pull_side,
               result="pulled", seconds=round(time.time() - t0, 1))


if __name__ == "__main__":
    raise SystemExit(main())
