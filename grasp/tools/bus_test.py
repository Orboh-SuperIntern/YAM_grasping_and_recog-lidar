#!/usr/bin/env python3
"""CAN bus test for the YAM: poll every motor for its status, again and again, and count the ones that do not answer.
**No torque is commanded**: each motor is switched on and straight off just to read its feedback (as i2rt's
ping_motors.py does), so the arm stays limp. Move the joints by hand meanwhile to find a loose connector: dropouts
that line up with a joint position point at that joint's wiring.

    python grasp/tools/bus_test.py --seconds 60            # channel from GRASP_CAN_CHANNEL (default can0)
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))


def main() -> int:
    from i2rt.motor_drivers.dm_driver import ControlMode, DMSingleMotorCanInterface, MotorType, ReceiveMode
    from grasp.yam_robot import ensure_can_up

    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--channel", default=os.environ.get("GRASP_CAN_CHANNEL", "can0"))
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--motors", default="1,2,3,4,5,6,7")
    a = ap.parse_args()
    ensure_can_up(a.channel)
    ids = [int(v) for v in a.motors.split(",")]
    types = {1: MotorType.DM4340, 2: MotorType.DM4340, 3: MotorType.DM4340}
    bus = DMSingleMotorCanInterface(channel=a.channel, bustype="socketcan", control_mode=ControlMode.MIT,
                                    receive_mode=ReceiveMode.p16)
    ok = {m: 0 for m in ids}; bad = {m: 0 for m in ids}; last = {m: None for m in ids}
    events = []
    t0 = t_print = time.time()
    print(f"[bus] polling motors {ids} on {a.channel} for {a.seconds:.0f} s — move the joints by hand now", flush=True)
    try:
        while time.time() - t0 < a.seconds:
            sec_bad = []
            for m in ids:
                try:
                    info = bus.motor_on(m, types.get(m, MotorType.DM4310))
                    bus.motor_off(m)
                    ok[m] += 1
                    last[m] = info.position
                    if info.error_code not in ("0x1", "0x0"):
                        sec_bad.append(f"m{m}:{info.error_message}")
                except Exception as e:  # noqa: BLE001  a dropout is what we are counting
                    bad[m] += 1
                    sec_bad.append(f"m{m}:no answer")
                    events.append((round(time.time() - t0, 1), m, str(e).splitlines()[0][:60]))
            if time.time() - t_print >= 1.0 or sec_bad:
                pos = " ".join(f"{np.degrees(last[m]):7.1f}" if last[m] is not None else "    n/a" for m in ids)
                print(f"[bus] t={time.time() - t0:5.1f}s  pos[deg] {pos}  " + ("DROPOUT " + ", ".join(sec_bad) if sec_bad else "ok"),
                      flush=True)
                t_print = time.time()
    except KeyboardInterrupt:
        pass
    finally:
        for m in ids:
            try:
                bus.motor_off(m)
            except Exception:  # noqa: BLE001
                pass
        bus.close()
    print("[bus] summary (answered / failed): " + "  ".join(f"m{m} {ok[m]}/{bad[m]}" for m in ids), flush=True)
    for t, m, e in events[:30]:
        print(f"[bus]   t={t}s motor {m}: {e}", flush=True)
    return 0 if not any(bad.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
