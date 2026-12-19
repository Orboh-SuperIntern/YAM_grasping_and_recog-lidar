"""A stand-in for i2rt's YAM robot with a virtual table, for tests and dry runs of the touch-down. Moves no motor.

The arm follows its commands a few ticks late with a little noise, like i2rt's PD loop at speed. A hard surface
`floor_h` above the table plane stops the fingertips: when the (delayed) command would put the lowest open fingertip
corner below it, the measured pose is that command raised straight up until the corner sits on the surface. So the lag
grows as the command goes deeper, as on the real (soft) arm against the real (hard) table. grip_closed: the gripper
reads at least this when closed (tarp between the jaws: about 0.009; empty 0).
soft_h, soft_k (S6c-5): a heaped tarp, soft_h deep over the table: below soft_h the fingertips lag soft_k of the depth
(12-15 17:34 on the real tarp: about 13 mm over 35 mm, k ~0.37), so the push-back grows gradually as it did.
slip_h: once the jaws have closed, the gripper reads empty when the fingertips rise above this (the tarp slipped out).

    from grasp.fake_robot import FakeTableRobot
    arm = YamArm(FakeTableRobot(ik, q0, n, d, floor_h=0.0)); arm.realtime = False
"""
from __future__ import annotations

from collections import deque

import numpy as np

from grasp.contact import lowest_height

YAM_KP = [80.0, 80.0, 80.0, 10.0, 10.0, 10.0, 20.0]  # i2rt yam_v1.yml + linear_4310 gripper (Orin, v1.4.9)
YAM_KD = [5.0, 5.0, 5.0, 1.5, 1.5, 1.5, 0.5]


class FakeTableRobot:
    def __init__(self, ik, q0, n=(0.0, 0.0, 1.0), d: float = 0.0, floor_h: float = 0.0, delay_ticks: int = 2,
                 noise_deg: float = 0.005, kp=YAM_KP, kd=YAM_KD, seed: int = 0, grip_closed: float = 0.0,
                 soft_h: float = 0.0, soft_k: float = 0.0, slip_h: float | None = None):
        self.ik = ik
        self.n, self.d, self.floor_h = np.asarray(n, float), float(d), float(floor_h)
        q0 = np.asarray(q0, float)
        self._hist = deque([q0.copy() for _ in range(delay_ticks + 1)])
        self.q_meas = q0.copy()
        self.g = 1.0
        self.grip_closed = float(grip_closed)  # the gripper reads at least this when closed (something held)
        self.kp, self.kd = list(kp), list(kd)
        self.noise = np.radians(noise_deg)
        self.rng = np.random.default_rng(seed)
        self.in_contact = False
        self.commands = 0
        self.soft_h, self.soft_k, self.slip_h = float(soft_h), float(soft_k), slip_h
        self.h_now = None

    def _on_surface(self, q_cmd: np.ndarray) -> np.ndarray:
        import pinocchio as pin
        T = self.ik.fk_T(q_cmd)
        h = lowest_height(T, self.n, self.d)
        h_to = h + self.soft_k * (self.soft_h - h) if h < self.soft_h else h   # squashed tarp pushes back
        self.in_contact = h_to < self.floor_h
        h_to = max(h_to, self.floor_h)
        self.h_now = h_to
        if h_to <= h + 1e-9:
            return q_cmd
        T[2, 3] += (h_to - h) / float(self.n[2])
        q, _, _, _ = self.ik.solve(pin.SE3(T[:3, :3].copy(), T[:3, 3].copy()), q_cmd, max_iter=50)
        return q

    # -- the i2rt robot interface used by grasp/yam_robot.py ---------------------------------------------------
    def command_joint_pos(self, x) -> None:
        x = np.asarray(x, float)
        self.g = max(float(np.clip(x[6], 0.0, 1.0)), self.grip_closed) if len(x) > 6 else self.g
        if self.slip_h is not None and self.g < 0.5 and self.h_now is not None and self.h_now > self.slip_h:
            self.grip_closed = 0.0   # the tarp slipped out of the closed jaws
            self.g = min(self.g, 0.0041)
        self._hist.append(x[:6].copy())
        q = self._on_surface(self._hist.popleft())
        self.q_meas = q + self.rng.normal(0.0, self.noise, 6)
        self.commands += 1

    def command_joint_state(self, joint_state) -> None:
        self.command_joint_pos(joint_state["pos"])

    def get_joint_pos(self) -> np.ndarray:
        return np.r_[self.q_meas, self.g]

    def get_observations(self) -> dict:
        z = np.zeros(6)
        return {"joint_pos": self.q_meas.copy(), "joint_vel": z.copy(), "joint_eff": z.copy(),
                "gripper_pos": np.array([self.g]), "gripper_vel": np.zeros(1), "gripper_eff": np.zeros(1)}

    def get_motor_torques(self) -> np.ndarray:
        return np.zeros(7)

    def get_robot_info(self) -> dict:
        return {"kp": np.array(self.kp), "kd": np.array(self.kd), "gripper_limits": None}

    def enter_gravity_comp_idle(self) -> None:
        pass

    def close(self) -> None:
        pass
