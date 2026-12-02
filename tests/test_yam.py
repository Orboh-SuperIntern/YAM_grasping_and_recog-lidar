"""YAM port: kinematics and the plan → place → execute chain on a synthetic scene (no robot, camera or GraspGenX).

    LD_LIBRARY_PATH= PYTHONPATH=. .venv/bin/python -m unittest tests.test_yam -v
"""
from __future__ import annotations

import io
import json
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from unittest import mock

import numpy as np

from ik.yam_ik import YamIK

# camera 1.0 m above the table, looking straight down over x = 0.35 (optical +z = base -z, +x = base -y, +y = base -x)
T_BC = np.array([[0, -1, 0, 0.35], [-1, 0, 0, 0.0], [0, 0, -1, 1.0], [0, 0, 0, 1.0]], float)


def box_points(c, size, n=3000, seed=0):
    """Top and side surface points of a box standing on the table (base frame)."""
    rng = np.random.default_rng(seed)
    lo, hi = np.array(c) - np.array(size) / 2, np.array(c) + np.array(size) / 2
    P = rng.uniform(lo, hi, (n, 3))
    face = rng.integers(0, 5, n)
    P[face == 0, 2] = hi[2]
    P[face == 1, 0] = lo[0]; P[face == 2, 0] = hi[0]
    P[face == 3, 1] = lo[1]; P[face == 4, 1] = hi[1]
    return P


def top_down_grasps(center, tip_z, yaws, tip):
    """Flange poses (base frame) of top-down grasps with the fingertips at tip_z over `center`."""
    G = []
    for yaw in yaws:
        x = np.array([np.cos(yaw), np.sin(yaw), 0.0]); z = np.array([0, 0, -1.0]); y = np.cross(z, x)
        T = np.eye(4); T[:3, :3] = np.c_[x, y, z]; T[:3, 3] = [center[0], center[1], tip_z + tip]
        G.append(T)
    return np.array(G)


class Kinematics(unittest.TestCase):
    def test_home_matches_i2rt_readme(self):
        M = YamIK().fk_T(np.zeros(6))
        want = np.array([[0, 0, 1, 0.110598], [-1, 0, 0, 0], [0, -1, 0, 0.173501], [0, 0, 0, 1]])
        np.testing.assert_allclose(M, want, atol=2e-4)

    def test_matches_i2rt_mujoco_model(self):
        """Same flange pose as i2rt's composed MuJoCo model (the one its robot driver uses) for random joint angles:
        confirms joint order, signs and zeros of our Pinocchio model match what get_joint_pos() reports."""
        try:
            import mujoco
            from i2rt.robots.utils import ArmType, GripperType, combine_arm_and_gripper_xml
        except ImportError as e:
            self.skipTest(f"i2rt / mujoco not installed: {e}")
        m = mujoco.MjModel.from_xml_path(combine_arm_and_gripper_xml(ArmType.YAM, GripperType.LINEAR_4310))
        d = mujoco.MjData(m)
        ik = YamIK()
        bid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "gripper")
        base = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base")
        rng = np.random.default_rng(1)
        for _ in range(10):
            q = ik.random_q(rng)
            d.qpos[:] = 0; d.qpos[:6] = q
            mujoco.mj_kinematics(m, d)
            Tb = np.eye(4); Tb[:3, :3] = d.xmat[base].reshape(3, 3); Tb[:3, 3] = d.xpos[base]
            Tg = np.eye(4); Tg[:3, :3] = d.xmat[bid].reshape(3, 3); Tg[:3, 3] = d.xpos[bid]
            T = np.linalg.inv(Tb) @ Tg
            P = ik.fk_T(q)
            np.testing.assert_allclose(T[:3, 3], P[:3, 3], atol=2e-3)
            # the approach axis (+Z) must agree; the mount body may differ from the URDF flange by a roll about it
            self.assertGreater(float(T[:3, 2] @ P[:3, 2]), 0.999)

    def test_ik_roundtrip(self):
        ik = YamIK()
        rng = np.random.default_rng(0)
        ok = 0
        for _ in range(20):
            tgt = ik.fk(ik.random_q(rng))
            for s in range(6):
                q, conv, _, _ = ik.solve(tgt, ik.random_q(rng) if s else (ik.lo + ik.hi) / 2)
                if conv:
                    ok += 1
                    self.assertLess(np.linalg.norm(ik.fk(q).translation - tgt.translation), 1e-3)
                    break
        self.assertGreaterEqual(ok, 18)


class Pipeline(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        d = self.d = self.tmp.name
        json.dump({"T_base_cam": T_BC.tolist()}, open(os.path.join(d, "T_base_cam.json"), "w"))
        self.center = np.array([0.32, 0.08, 0.03])
        ob_b = box_points(self.center, [0.04, 0.04, 0.06])
        Tcb = np.linalg.inv(T_BC)
        np.save(os.path.join(d, "object.npy"), (ob_b @ Tcb[:3, :3].T + Tcb[:3, 3]).astype(np.float32))
        json.dump({"chosen": {"material": "wood", "mat_conf": 0.9, "centroid": self.center[:2].tolist()}},
                  open(os.path.join(d, "pick.json"), "w"))
        self.env = mock.patch.dict(os.environ, {"GRASP_T_BASE_CAM": os.path.join(d, "T_base_cam.json"), "GRASP_FLOOR_Z": "0.0",
                                                "GRASP_BINS": "metal:0.25,-0.25;wood:0.25,0.25;composite:0.40,0.0"})
        self.env.start()

    def tearDown(self):
        self.env.stop()
        self.tmp.cleanup()

    def fake_infer(self, *a, **k):
        from grasp import gripper as grip
        Gb = top_down_grasps(self.center, 0.012, np.radians(np.arange(0, 180, 15)), grip.TIP)
        Tcb = np.linalg.inv(T_BC)
        return np.einsum("ij,njk->nik", Tcb, Gb), np.linspace(0.9, 0.6, len(Gb))

    def run_quiet(self, fn, argv):
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = fn(argv)
        return rc, buf.getvalue()

    def test_plan_place_execute(self):
        from grasp import plan, run_grasp
        from grasp.tools import plan_place
        with mock.patch.object(plan, "infer_grasps", self.fake_infer):
            rc, out = self.run_quiet(plan.main, [self.d, "--q", "0,0,0,0,0,0", "--no-render", "--min-score", "0.5"])
        self.assertEqual(rc, 0, out)
        p = json.load(open(os.path.join(self.d, "plan.json")))
        for k in ("q_above_deg", "q_pre_deg", "q_grasp_deg", "q_lift_deg"):
            self.assertEqual(len(p[k]), 6)
        self.assertLess(p["tcp_to_object_m"], 0.03, out)
        self.assertLess(p["tilt_deg"], 1.0)
        ik = YamIK()
        tcp = ik.fk(np.deg2rad(p["q_grasp_deg"]), "tcp").translation
        self.assertLess(np.linalg.norm(tcp[:2] - self.center[:2]), 0.01)

        rc, out = self.run_quiet(plan_place.main, [self.d, "--by-material"])
        self.assertEqual(rc, 0, out)
        p = json.load(open(os.path.join(self.d, "plan.json")))
        np.testing.assert_allclose(p["place_target_xy"], [0.25, 0.25], atol=1e-3)  # wood bin

        rc, out = self.run_quiet(run_grasp.main, [self.d])  # dry run
        self.assertEqual(rc, 0, out)
        self.assertIn("check ok", out)

    def test_execute_in_i2rt_sim(self):
        """The executor drives i2rt's MuJoCo SimRobot through the whole plan."""
        try:
            import i2rt  # noqa: F401
        except ImportError as e:
            self.skipTest(f"i2rt not installed: {e}")
        from grasp import plan, run_grasp
        from grasp.tools import plan_place
        with mock.patch.object(plan, "infer_grasps", self.fake_infer):
            self.assertEqual(self.run_quiet(plan.main, [self.d, "--q", "0,0,0,0,0,0", "--no-render"])[0], 0)
        self.assertEqual(self.run_quiet(plan_place.main, [self.d, "--by-material"])[0], 0)
        with mock.patch.dict(os.environ, {"GRASP_TRANSIT_DPS": "400", "GRASP_NEAR_DPS": "400", "GRASP_EMPTY_BELOW": "-1"}):
            rc, out = self.run_quiet(run_grasp.main, [self.d, "--sim", "--gripper-s", "0.05", "--hold-s", "0"])
        self.assertEqual(rc, 0, out)
        self.assertIn("placed", out)


if __name__ == "__main__":
    unittest.main()
