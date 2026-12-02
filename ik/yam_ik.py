#!/usr/bin/env python3
"""IK / FK for the 6-DOF I2RT YAM arm (Pinocchio, damped-least-squares CLIK).

Model: urdf/yam/yam.urdf (copied from i2rt, + a fixed `tcp` frame at the fingertips). The two finger slides
(joint7/joint8) are locked, so the model has the 6 arm joints only, in radians, in the same order and sign as
i2rt's `robot.get_joint_pos()[:6]` (i2rt builds its MuJoCo model from the same description).

Frames (base = `base` link, +x forward, +y left, +z up, at the arm's mounting face):
  - `gripper`: the flange. +Z = approach, +X = along the jaw stroke, +Y = jaw thickness ("down" at home).
    This is exactly the GraspGenX gripper convention, so a GraspGenX grasp pose whose origin is the flange
    is a flange target with no extra rotation.
  - `tcp`: fingertips = flange + 0.1468 m along +Z.

    from ik.yam_ik import YamIK
    ik = YamIK()                       # ee = flange ("gripper")
    q, ok, iters, err = ik.solve(pin.SE3(R, p), q_seed)
"""
from __future__ import annotations

import os

import numpy as np
import pinocchio as pin
from numpy.linalg import norm, solve

DEFAULT_URDF = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "urdf", "yam", "yam.urdf"))
ARM_JOINTS = [f"joint{i}" for i in range(1, 7)]
FLANGE_FRAME = "gripper"
TCP_FRAME = "tcp"
N_DOF = 6


class YamIK:
    """6-DOF IK for the YAM arm. Finger joints are locked at 0 (closed)."""

    def __init__(self, urdf_path: str = DEFAULT_URDF, ee_frame: str = FLANGE_FRAME):
        full = pin.buildModelFromUrdf(urdf_path)
        lock = [j for j in range(1, full.njoints) if full.names[j] not in ARM_JOINTS]
        self.model = pin.buildReducedModel(full, lock, pin.neutral(full))
        self.data = self.model.createData()
        if self.model.nq != N_DOF:
            raise RuntimeError(f"expected {N_DOF} arm joints in {urdf_path}, got nq={self.model.nq}")
        self.ee_name = ee_frame
        self.ee_fid = self.model.getFrameId(ee_frame)
        self.lo = np.array(self.model.lowerPositionLimit, float)
        self.hi = np.array(self.model.upperPositionLimit, float)

    # -- kinematics -------------------------------------------------------------------------------------
    def fk(self, q, frame: str | None = None) -> pin.SE3:
        q = np.asarray(q, dtype=float)
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        fid = self.ee_fid if frame is None else self.model.getFrameId(frame)
        return self.data.oMf[fid].copy()

    def fk_T(self, q, frame: str | None = None) -> np.ndarray:
        """FK as a 4x4 matrix."""
        return self.fk(q, frame).homogeneous

    def frame_positions(self, q, frames) -> np.ndarray:
        """(len(frames), 3) positions of the named frames (base frame)."""
        q = np.asarray(q, dtype=float)
        pin.forwardKinematics(self.model, self.data, q)
        pin.updateFramePlacements(self.model, self.data)
        return np.array([self.data.oMf[self.model.getFrameId(f)].translation.copy() for f in frames])

    def _jac(self, q):
        return pin.computeFrameJacobian(self.model, self.data, q, self.ee_fid)

    def _jac_world_pos(self, q):
        J = pin.computeFrameJacobian(self.model, self.data, q, self.ee_fid, pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        return J[:3, :]

    def solve(self, target: pin.SE3, q_seed, position_only: bool = False,
              max_iter: int = 300, eps: float = 1e-4, damp: float = 1e-4, dt: float = 1.0):
        """Bring the EE frame to `target`. Returns (q, converged, iters, err6).

        Joints are clamped to their limits every step (YAM's joint2/joint3 ranges are one-sided, 0..210 / 0..180 deg,
        so an unclamped solver often converges to an unreachable mirror branch)."""
        q = self.clamp(q_seed)
        p_tgt = np.asarray(target.translation, dtype=float)
        err6 = np.zeros(6)
        for i in range(max_iter):
            M = self.fk(q)
            if position_only:
                e = M.translation - p_tgt
                err6[:3] = e
                if norm(e) < eps:
                    return q, True, i, err6
                Jp = self._jac_world_pos(q)
                v = -Jp.T @ solve(Jp @ Jp.T + damp * np.eye(3), e)
            else:
                iMd = M.actInv(target)
                err6 = pin.log(iMd).vector
                if norm(err6) < eps:
                    return q, True, i, err6
                J = -pin.Jlog6(iMd.inverse()) @ self._jac(q)
                v = -J.T @ solve(J @ J.T + damp * np.eye(6), err6)
            q = self.clamp(pin.integrate(self.model, q, v * dt))
        return q, False, max_iter, err6

    def solve_position(self, xyz, q_seed, **kw):
        return self.solve(pin.SE3(np.eye(3), np.asarray(xyz, dtype=float)), q_seed, position_only=True, **kw)

    def clamp(self, q):
        return np.clip(np.asarray(q, float), self.lo, self.hi)

    def within_limits(self, q) -> bool:
        q = np.asarray(q, float)
        return bool(np.all(q >= self.lo - 1e-6) and np.all(q <= self.hi + 1e-6))

    def random_q(self, rng) -> np.ndarray:
        return self.lo + (self.hi - self.lo) * rng.random(N_DOF)


def max_joint_delta_deg(q1_rad, q2_rad) -> float:
    return float(np.max(np.abs(np.rad2deg(np.asarray(q1_rad, float) - np.asarray(q2_rad, float)))))


if __name__ == "__main__":
    ik = YamIK()
    print("pinocchio", pin.__version__, "| nq =", ik.model.nq, "| EE =", ik.ee_name)
    print("limits deg lo", np.round(np.rad2deg(ik.lo), 1), "hi", np.round(np.rad2deg(ik.hi), 1))
    print("flange at home\n", np.round(ik.fk_T(np.zeros(6)), 4))
    rng = np.random.default_rng(0)
    errs, fails = [], 0
    for _ in range(50):
        q_true = ik.random_q(rng)
        tgt = ik.fk(q_true)
        best = None
        for s in range(6):
            q, ok, _, _ = ik.solve(tgt, ik.random_q(rng) if s else (ik.lo + ik.hi) / 2)
            if ok:
                best = q
                break
        fails += best is None
        if best is not None:
            errs.append(norm(ik.fk(best).translation - tgt.translation) * 1000)
    print(f"[6-DOF] fails={fails}/50  pos err mm median={np.median(errs):.4f} max={np.max(errs):.4f}")
