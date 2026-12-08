#!/usr/bin/env python3
"""Control-loop timing check for the YAM (2026-12-08, Sun, LiDAR plan step O6): does other work on the same Orin
(the LiDAR driver + snapshot server) slow i2rt's loops? **Moves the arm a little**: connecting calibrates the gripper
(it opens and closes once) and switches the torque on; after that the arm holds the pose it is in
(zero_gravity_mode=False) and nothing else is commanded. Start with the arm resting: i2rt drops the torque on close.

It times every iteration of both i2rt loops in this process:
- the gravity-compensation loop (MotorChainRobot.update; i2rt logs its rate as 'Grav Comp Control Frequency' every
  10 s and warns below 100 Hz);
- the CAN loop (DMChainCanInterface._set_commands: one command + feedback round over the bus; when it stalls the
  motors' own communication watchdog trips, 'loss communication' on 2026-12-02).
Each sample is tagged with the phase named in --phase-file (default ~/grasp_runs/loop_phase), so one connection can
compare conditions (one gripper calibration instead of one per condition):

    set -a; . grasp/config/sites/yam-lab.env; set +a
    echo lidar-off > ~/grasp_runs/loop_phase
    python grasp/tools/loop_check.py --seconds 150 --out ~/grasp_runs/loop_check.json
    # meanwhile in another shell: start the LiDAR stack, then   echo lidar-on > ~/grasp_runs/loop_phase

Stops after --seconds, on Ctrl-C / SIGTERM, on the STOP file, or when i2rt's loop dies. Pass mark (plan O6): the
grav-comp loop >= 250 Hz and no gap > 20 ms in either loop, in every phase. Exit code 0 = pass, 1 = fail, 2 = error.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import signal
import sys
import threading
import time
from typing import Callable

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))

GAP_LIMIT_S = 0.020    # plan O6: no loop iteration may start more than 20 ms after the previous one
RATE_MIN_HZ = 250.0    # plan O6: grav-comp loop rate (259 Hz with jetson_clocks on 2026-12-02)
CAN_PERIOD_S = 0.007   # i2rt dm_driver.EXPECTED_CONTROL_PERIOD: its own "step_time >" report threshold
DEFAULT_PHASE_FILE = os.path.expanduser("~/grasp_runs/loop_phase")


class Stamps:
    """Append-only time.perf_counter() stamps of one loop's iterations (list.append is atomic under the GIL)."""

    def __init__(self) -> None:
        self.t: list[float] = []

    def wrap(self, fn: Callable) -> Callable:
        """Return fn with a stamp taken at the start of every call."""
        t, now = self.t, time.perf_counter

        def wrapped(*args, **kwargs):
            t.append(now())
            return fn(*args, **kwargs)

        return wrapped


def read_phase(path: str) -> str:
    """First line of the phase file (at most 40 characters), or 'default' when it is missing or empty."""
    try:
        with open(path) as f:
            s = f.readline().strip()[:40]
    except OSError:
        return "default"
    return s or "default"


def _loop_stats(gaps: np.ndarray, iterations: int, seconds: float, slow_s: float | None) -> dict:
    """Rate and gap statistics of one loop from its within-window gaps [s]."""
    out = {"iterations": int(iterations), "seconds": round(float(seconds), 2),
           "rate_hz": round(iterations / seconds, 1) if seconds > 0 and iterations > 1 else None}
    if gaps.size == 0:
        out.update(gap_p50_ms=None, gap_p99_ms=None, gap_max_ms=None, gaps_over_limit=0)
        return out
    out.update(gap_p50_ms=round(float(np.percentile(gaps, 50)) * 1e3, 2),
               gap_p99_ms=round(float(np.percentile(gaps, 99)) * 1e3, 2),
               gap_max_ms=round(float(gaps.max()) * 1e3, 2),
               gaps_over_limit=int((gaps > GAP_LIMIT_S).sum()))
    if slow_s is not None:
        out["gaps_over_period"] = int((gaps > slow_s).sum())
    return out


def summarize(srv: np.ndarray, can: np.ndarray, changes: list[tuple[float, str]], t_end: float) -> dict:
    """Per-phase statistics of both loops. changes = [(t_start, label), ...] in time order; a label that comes back
    (off -> on -> off) has its windows pooled. Gaps that span a phase change are not counted in either phase."""
    srv, can = np.asarray(srv, float), np.asarray(can, float)
    pooled: dict[str, dict] = {}
    for i, (t0, label) in enumerate(changes):
        t1 = changes[i + 1][0] if i + 1 < len(changes) else t_end
        p = pooled.setdefault(label, {"seconds": 0.0, "srv": [], "can": [], "srv_n": 0, "can_n": 0})
        p["seconds"] += max(0.0, t1 - t0)
        for key, arr in (("srv", srv), ("can", can)):
            w = arr[(arr >= t0) & (arr < t1)]
            p[f"{key}_n"] += w.size
            p[key].append(np.diff(w))
    out = {}
    for label, p in pooled.items():
        s = _loop_stats(np.concatenate(p["srv"]), p["srv_n"], p["seconds"], None)
        c = _loop_stats(np.concatenate(p["can"]), p["can_n"], p["seconds"], CAN_PERIOD_S)
        ok = (s["rate_hz"] is not None and s["rate_hz"] >= RATE_MIN_HZ
              and s["gaps_over_limit"] == 0 and c["gaps_over_limit"] == 0)
        out[label] = {"seconds": round(p["seconds"], 1), "grav_comp": s, "can": c, "pass": bool(ok)}
    return out


def cpu_info() -> dict:
    """cpu0's governor and frequencies: jetson_clocks pins min = max = cur."""
    d = "/sys/devices/system/cpu/cpu0/cpufreq/"
    info = {}
    for k in ("scaling_governor", "scaling_min_freq", "scaling_max_freq", "scaling_cur_freq"):
        try:
            with open(d + k) as f:
                info[k] = f.read().strip()
        except OSError:
            info[k] = None
    info["clocks_locked"] = (info["scaling_min_freq"] is not None
                             and info["scaling_min_freq"] == info["scaling_max_freq"])
    return info


class _Capture(logging.Handler):
    """Keeps i2rt's rate lines and its warnings/errors (time-stamped) and echoes them."""

    def __init__(self) -> None:
        super().__init__(level=logging.INFO)
        self.lines: list[tuple[float, str, str]] = []

    def emit(self, record: logging.LogRecord) -> None:
        msg = record.getMessage()
        if record.levelno >= logging.WARNING or "Frequency" in msg or "step_time" in msg:
            self.lines.append((time.perf_counter(), record.levelname, msg))
            print(f"[i2rt {record.levelname.lower()}] {msg}", flush=True)


def _fmt(label: str, r: dict) -> str:
    s, c = r["grav_comp"], r["can"]
    return (f"  {label:<12} {r['seconds']:6.1f} s | grav-comp {s['rate_hz']} Hz, gap p99 {s['gap_p99_ms']} / max "
            f"{s['gap_max_ms']} ms, >20 ms: {s['gaps_over_limit']} | CAN {c['rate_hz']} Hz, gap p99 {c['gap_p99_ms']} / "
            f"max {c['gap_max_ms']} ms, >7 ms: {c.get('gaps_over_period', 0)}, >20 ms: {c['gaps_over_limit']} | "
            f"{'PASS' if r['pass'] else 'FAIL'}")


def main() -> int:
    """Connect, hold, time both loops per phase until told to stop, release, print and save the summary."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--channel", default=os.environ.get("GRASP_CAN_CHANNEL", "can0"))
    ap.add_argument("--seconds", type=float, default=150.0, help="how long to hold and measure (default 150)")
    ap.add_argument("--phase-file", default=DEFAULT_PHASE_FILE)
    ap.add_argument("--out", default=None, help="write the summary JSON here")
    a = ap.parse_args()

    from grasp.yam_robot import STOP_FILE, YamArm

    cap = _Capture()
    lg = logging.getLogger("i2rt")
    lg.setLevel(logging.INFO)
    lg.addHandler(cap)
    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    if os.path.exists(STOP_FILE):
        print(f"[loop] STOP file {STOP_FILE} exists: not connecting", flush=True)
        return 2

    cpu = cpu_info()
    if not cpu["clocks_locked"]:
        print("[loop] warning: CPU clocks are not locked (run sudo jetson_clocks first; on 2026-12-02 the loop ran "
              "at ~90 Hz without it)", flush=True)
    print(f"[loop] connecting on {a.channel}: the gripper opens and closes once, then the arm holds its pose", flush=True)
    arm = YamArm.connect(channel=a.channel, gravity_comp=False)
    robot = arm.robot
    srv, can = Stamps(), Stamps()
    robot.update = srv.wrap(robot.update)  # start_server calls self.update() every iteration
    robot.motor_chain._set_commands = can.wrap(robot.motor_chain._set_commands)

    t0 = time.perf_counter()
    changes = [(t0, read_phase(a.phase_file))]
    end_reason = "time"
    last, i_srv, i_can = t0, 0, 0
    q0 = arm.q()
    drift_deg = None
    print(f"[loop] holding; phase '{changes[0][1]}' (write a new name into {a.phase_file} to switch)", flush=True)
    try:
        while time.perf_counter() - t0 < a.seconds:
            if stop.is_set():
                end_reason = "signal"
                break
            if os.path.exists(STOP_FILE):
                end_reason = "STOP file"
                break
            if not arm.alive():
                end_reason = "i2rt loop died"
                break
            now = time.perf_counter()
            ph = read_phase(a.phase_file)
            if ph != changes[-1][1]:
                changes.append((now, ph))
                print(f"[loop] {now - t0:6.1f} s  phase -> '{ph}'", flush=True)
            if now - last >= 5.0:
                ts, tc = srv.t[max(i_srv - 1, 0):], can.t[max(i_can - 1, 0):]
                gs, gc = np.diff(ts) if len(ts) > 1 else np.zeros(0), np.diff(tc) if len(tc) > 1 else np.zeros(0)
                print(f"[loop] {now - t0:6.1f} s  {changes[-1][1]:<10} grav-comp {(len(srv.t) - i_srv) / (now - last):5.0f} Hz "
                      f"max gap {gs.max() * 1e3 if gs.size else float('nan'):5.1f} ms | CAN "
                      f"{(len(can.t) - i_can) / (now - last):5.0f} Hz max gap "
                      f"{gc.max() * 1e3 if gc.size else float('nan'):5.1f} ms", flush=True)
                last, i_srv, i_can = now, len(srv.t), len(can.t)
            stop.wait(0.2)
    finally:
        t_end = time.perf_counter()
        try:
            drift_deg = float(np.max(np.abs(np.rad2deg(arm.q() - q0))))
        except Exception:  # noqa: BLE001  report only
            pass
        arm.close()
        print("[loop] released the motors", flush=True)

    result = summarize(np.asarray(srv.t), np.asarray(can.t), changes, t_end)
    ok = bool(result) and all(r["pass"] for r in result.values()) and end_reason == "time"
    print(f"[loop] ended by {end_reason}; hold drift {drift_deg if drift_deg is None else round(drift_deg, 2)} deg; "
          f"CPU {cpu['scaling_governor']} {cpu['scaling_cur_freq']} kHz (locked {cpu['clocks_locked']})", flush=True)
    for label, r in result.items():
        print(_fmt(label, r), flush=True)
    print(f"[loop] {'PASS' if ok else 'FAIL'} (grav-comp >= {RATE_MIN_HZ:.0f} Hz, no gap > {GAP_LIMIT_S * 1e3:.0f} ms)",
          flush=True)
    if a.out:
        doc = {"when": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "channel": a.channel, "seconds": round(t_end - t0, 1),
               "end_reason": end_reason, "pass": ok, "hold_drift_deg": drift_deg, "cpu": cpu,
               "phases": [{"t": round(t - t0, 2), "label": lb} for t, lb in changes], "summary": result,
               "i2rt_log": [{"t": round(t - t0, 2), "level": lv, "msg": m} for t, lv, m in cap.lines]}
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        with open(a.out, "w") as f:
            json.dump(doc, f, indent=1)
        print(f"[loop] wrote {a.out}", flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
