"""The touch grasp for the tarp (plan step S5, 2026-12-10, Sun: "as soon as it finds the resistance the end effector
will not go that much inside and then the gripper will grip slowly and then try to clear the work station of the
tarp"). **Moves nothing by itself**: grasp/run_grasp.py runs a plan made here (plan.json "mode": "touch").

Plan (no motion; grasp/tools/touch_plan.py for a fold of grasp/tools/sheet_ridge.py, grasp/tools/touch_test.py for
bare spots):
  - straight down over the spot, the jaws closing along `yaw` (across the fold), tilted only about the jaw axis so
    both pads stay level (contact.touch_pose); tilts are tried in the order given, the smallest that works is kept;
  - pre: the watched descent starts here, the lowest open fingertip corner h_pre above the table: high enough that
    the gripper's body (PALM_H above the fingertips) clears the fold's crest by PALM_CLEAR, and at least PRE_MIN
    (12-10 18:25: a fast move below pre hit a 58 mm scale given as 1 mm; nothing fast below pre since);
  - above: pre raised `above`; rest → above (arm_clear) and above → pre (floor_clear) clear the table and the
    keep-out boxes;
  - the descent path pre → table − backstop solves smoothly (contact.descend_path) and stays out of the boxes;
  - a nominal grasp (the fingertips on the table, where the press holds them: the command goes press_mm deeper;
    taken from the descent path) and lift (+lift) for grasp/tools/plan_place.py, which lets the tarp go 1 cm above
    the grasp height; at run time the grasp is wherever the touch is.

Run (grasp/run_grasp.py on a touch plan): contact.touch_down (touch → press; anything else → retreat) → pinch: close
over grip_s keeping the press → the gripper's settled reading > hold_min = held (TouchConfig) → lift.
"""
from __future__ import annotations

import numpy as np

from grasp import contact
from grasp import gripper as grip

PALM_H = 0.057       # the gripper's body (between the fingers) stands this far above the fingertips [m]
PALM_CLEAR = 0.03    # ... and starts the watched descent this far above the fold's crest [m]
PRE_MIN = 0.07       # the watched descent starts with the lowest fingertip corner at least this high [m]
ABOVE = 0.04         # above = pre raised this much [m]
LIFT = 0.10          # nominal lift after the pinch [m]
TILTS = (0.0, 10.0, -10.0, 20.0, -20.0)   # tilts about the jaw axis to try, in order [deg]


def pre_height(crest_h: float | None, cfg: contact.TouchConfig | None = None) -> float:
    """Lowest-corner height [m] where the watched descent starts over a fold crest_h high (None = bare table)."""
    h = PRE_MIN if cfg is None else max(PRE_MIN, cfg.start_above_mm / 1000 + 0.04)
    if crest_h is not None:
        h = max(h, float(crest_h) - PALM_H + PALM_CLEAR)
    return h


def ik_seeds(ik, q_rest) -> list:
    from grasp import arm as armcfg
    rng = np.random.default_rng(0)
    return [np.radians(armcfg.prefer_deg())] + [np.radians(s) for s in armcfg.ik_seeds_deg()] + \
        [np.asarray(q_rest, float), (ik.lo + ik.hi) / 2] + [ik.random_q(rng) for _ in range(3)]


def plan_touch(ik, xy, yaws, n, d, cfg: contact.TouchConfig, *, h_pre: float, q_rest, boxes, above: float = ABOVE,
               lift: float = LIFT, tilts=(0.0,), arm_clear: float = 0.02, floor_clear: float = 0.006,
               max_branch_deg: float = 45.0) -> tuple[dict | None, list[str]]:
    """The first (tilt, yaw) whose whole touch chain solves at xy: (plan, []) or (None, why per try). The plan holds
    joints [rad] q_above, q_pre, q_grasp, q_lift, the nominal grasp pose T_grasp, xy, yaw, tilt, h_pre and the descent
    length path_s [s]. See the module docstring."""
    import pinocchio as pin
    from grasp import arm as armcfg
    from grasp.run_grasp import Blocked, check_segment
    n = np.asarray(n, float)
    xy = np.asarray(xy, float)
    seeds = ik_seeds(ik, q_rest)
    lo, hi = armcfg.ik_box_rad()
    h_end = -cfg.backstop_mm / 1000
    branch = np.radians(max_branch_deg)

    def solve(T, first=None):
        for sd in ([first] if first is not None else []) + seeds:
            q, ok, _, _ = ik.solve(pin.SE3(T[:3, :3].copy(), T[:3, 3].copy()), sd, max_iter=200)
            if ok and ik.within_limits(q) and np.all(q >= lo) and np.all(q <= hi):
                return q
        return None

    why = []
    for tilt in tilts:
        for yaw in yaws:
            tag = f"yaw {yaw:.0f} tilt {tilt:+.0f}"
            Tp = contact.touch_pose(xy, yaw, n, d, h_pre, tilt)
            qp = solve(Tp)
            if qp is None:
                why.append(f"{tag}: pre"); continue
            Ta = Tp.copy(); Ta[2, 3] += above
            qa = solve(Ta, qp)
            if qa is None:
                why.append(f"{tag}: above"); continue
            try:
                path = contact.descend_path(ik, qp, n, d, h_end, cfg.speed, cfg.ramp_s)
            except ValueError as e:
                why.append(f"{tag}: {e}"); continue
            qg = path.Q[int(np.argmin(np.abs(path.h)))]  # the fingertips on the table
            Tg = ik.fk_T(qg)
            Tl = Tg.copy(); Tl[2, 3] += lift
            ql = solve(Tl, qg)
            if ql is None:
                why.append(f"{tag}: lift"); continue
            if max(np.max(np.abs(q - qp)) for q in (qa, qg, ql)) > branch:
                why.append(f"{tag}: the arm would swing over {max_branch_deg:.0f} deg"); continue
            try:
                check_segment(ik, q_rest, qa, n, d, arm_clear, boxes, "rest→above")
                check_segment(ik, qa, qp, n, d, floor_clear, boxes, "above→pre")
                check_segment(ik, qp, path.Q[-1], n, d, h_end - 0.002, boxes, "touch descent")
                check_segment(ik, qg, ql, n, d, h_end - 0.002, boxes, "grasp→lift")
            except Blocked as e:
                why.append(f"{tag}: {str(e).replace('[run] Blocked: ', '')}"); continue
            return {"xy": xy, "yaw": float(yaw), "tilt": float(tilt), "h_pre": float(h_pre), "q_above": qa,
                    "q_pre": qp, "q_grasp": qg, "q_lift": ql, "T_grasp": Tg, "path_s": len(path.Q) / contact.RATE_HZ}, why
    return None, why


def plan_json(p: dict, q_start, n, d, plane_source: str, cfg: contact.TouchConfig, **extra) -> dict:
    """plan.json for grasp/run_grasp.py (and plan_place.py) from a plan_touch result."""
    deg = lambda q: np.rad2deg(q).tolist()  # noqa: E731
    Tg = np.asarray(p["T_grasp"])
    out = {"mode": "touch", "arm": "yam", "tilt_deg": p["tilt"], "T_grasp_base": Tg.tolist(),
           "q_start_deg": deg(q_start), "q_above_deg": deg(p["q_above"]), "q_pre_deg": deg(p["q_pre"]),
           "q_grasp_deg": deg(p["q_grasp"]), "q_lift_deg": deg(p["q_lift"]),
           "tcp_base": (Tg @ np.r_[0.0, 0.0, grip.TCP, 1.0])[:3].tolist(),
           "floor": {"n": np.asarray(n, float).tolist(), "d": float(d)},
           "touch": {"xy": np.asarray(p["xy"], float).tolist(), "yaw_deg": p["yaw"], "tilt_deg": p["tilt"],
                     "h_pre_m": p["h_pre"], "descent_s": p["path_s"], "plane": plane_source,
                     "press_mm": cfg.press_mm, "backstop_mm": cfg.backstop_mm, "speed": cfg.speed,
                     "contact_measured": cfg.measured}}
    out.update(extra)
    return out


# -- the skill at run time -----------------------------------------------------------------------------------------
def pinch(arm, cfg: contact.TouchConfig, settle_s: float = 0.3) -> tuple[float, bool]:
    """Close slowly keeping the press (the last arm command), let it settle; (gripper reading, held)."""
    import time
    arm.set_gripper(grip.CLOSE, cfg.grip_s, "pinch", hold="cmd")
    if arm.realtime:
        time.sleep(settle_s)
    g = float(arm.gripper())
    return g, g > cfg.hold_min


def layers(g: float | None, cfg: contact.TouchConfig | None = None) -> str:
    """What the claw's reading says is between the pads (12-10 S3 step 4, tarp held by hand: empty 0.0041, 1-4 layers
    0.0070-0.0078, 8 layers 0.012-0.015)."""
    cfg = cfg or contact.TouchConfig()
    if g is None:
        return "?"
    if g <= cfg.hold_min:
        return "empty"
    if g < cfg.thin_max:
        return "thin bite"
    return "1-4 layers" if g < 0.010 else "many layers"


def repinch(arm, ik, n: np.ndarray, d: float, cfg: contact.TouchConfig, settle_s: float = 0.3,
            deeper_mm: float | None = None) -> tuple[float, bool, str]:
    """A thin bite (hold_min < reading < thin_max): open, press cfg.repinch_mm deeper than the last command (never
    past the backstop), close slowly again. Returns (gripper reading, held, what was done). The press stays below the
    force cap: 8 + 4 mm is about 9 N straight down (0.77 N/mm, 12-10 S3)."""
    q_now = arm._q_cmd if arm._q_cmd is not None else arm.q()
    T_now = ik.fk_T(q_now)
    h_now = contact.lowest_height(T_now, n, d)
    deeper = cfg.repinch_mm if deeper_mm is None else deeper_mm
    h_target = max(h_now - deeper / 1000, -cfg.backstop_mm / 1000)
    if h_target >= h_now - 1e-4:   # no deeper (a squash bite, or at the backstop): open and close again in place
        arm.set_gripper(grip.OPEN, 0.8, "open for the re-pinch", hold="cmd")
        g, held = pinch(arm, cfg, settle_s)
        return g, held, "closed again in place"
    qp = contact.shifted_q(ik, q_now, T_now, (h_target - h_now) / max(float(n[2]), 1e-6))
    if qp is None:
        g, held = pinch(arm, cfg, settle_s)
        return g, held, "no IK deeper: closed again in place"
    arm.set_gripper(grip.OPEN, 0.8, "open for the re-pinch", hold="cmd")
    arm.move_to(qp, 3.0, label="re-pinch: press deeper", from_cmd=True, settle_s=0.2, min_time_s=0.3)
    g, held = pinch(arm, cfg, settle_s)
    return g, held, f"pressed {1000 * (h_now - h_target):.0f} mm deeper"
