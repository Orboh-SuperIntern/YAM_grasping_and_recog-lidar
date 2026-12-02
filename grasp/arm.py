"""Single YAM arm: joint conventions and the per-site values read from the environment (numpy only).

Joint angles: 6 arm joints. i2rt and the URDF use radians; plan.json and the CLI use **degrees** (easier to read
and to type). The gripper is a separate normalised command (grasp/gripper.py: 1 = open, 0 = closed).

Environment (put them in grasp/config/sites/<site>.env, see yam-lab.env):
  GRASP_CAN_CHANNEL   CAN interface of the arm (default can0)
  GRASP_REST          rest / park pose [deg, 6 values]: the arm sits here while the camera captures, and goes back
                      here before the motors are released. Default = all zeros (YAM's folded pose).
  GRASP_PREFER        preferred posture for IK branch choice [deg]
  GRASP_IK_SEEDS      extra IK seeds "j1,...,j6;..." [deg]
  GRASP_IK_LIMITS     narrower joint ranges for planning "joint:lo:hi;..." [deg, joint numbered from 1]
  GRASP_FLOOR_Z       table height in the arm base frame [m] (default: fitted from the capture)
  GRASP_KEEPOUT_BOXES boxes the arm must not enter "x0,x1,y0,y1,z0,z1;..." [m, base frame] (e.g. the camera stand)
"""
from __future__ import annotations

import os
from typing import Optional

import numpy as np

N_DOF = 6
# Folded pose, all joints at zero: how YAM rests when powered off (i2rt's home). Check it is out of the camera's view.
DEFAULT_REST = [0.0] * N_DOF
# Posture the IK prefers among branches (elbow up, gripper pointing down in front of the arm). Tune per site.
DEFAULT_PREFER = [0.0, 60.0, 60.0, -30.0, 0.0, 0.0]


def env(name: str, default: Optional[str] = None) -> Optional[str]:
    return os.environ.get(name, default)


def parse_q(s: Optional[str], n: int = N_DOF) -> Optional[list]:
    """'a,b,c,...' [deg] -> list of floats (n values), or None."""
    if s is None or not str(s).strip():
        return None
    v = [float(x) for x in str(s).split(",")]
    if len(v) != n:
        raise SystemExit(f"[arm] expected {n} joint values, got {len(v)}: {s!r}")
    return v


def rest_deg() -> list:
    return parse_q(env("GRASP_REST")) or list(DEFAULT_REST)


def prefer_deg() -> list:
    return parse_q(env("GRASP_PREFER")) or list(DEFAULT_PREFER)


def ik_seeds_deg() -> list:
    return [parse_q(v) for v in (env("GRASP_IK_SEEDS") or "").split(";") if v.strip()]


def ik_box_rad() -> tuple[np.ndarray, np.ndarray]:
    """Joint ranges the planner may use (GRASP_IK_LIMITS). Unlimited where not given (the URDF limits still apply)."""
    lo, hi = np.full(N_DOF, -np.inf), np.full(N_DOF, np.inf)
    for part in (env("GRASP_IK_LIMITS") or "").split(";"):
        if part.strip():
            j, a, b = part.split(":")
            lo[int(j) - 1], hi[int(j) - 1] = np.radians(float(a)), np.radians(float(b))
    return lo, hi


def keepout_boxes() -> list:
    return [np.array([float(v) for v in b.split(",")]) for b in (env("GRASP_KEEPOUT_BOXES") or "").split(";") if b.strip()]
