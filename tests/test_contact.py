"""Touch-down (grasp/contact.py) against a fake arm with a virtual table (grasp/fake_robot.py). Moves no motor.

    PYTHONPATH=. python -m unittest tests.test_contact -v
"""
from __future__ import annotations

import io
import os
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from unittest import mock

import numpy as np

try:
    import pinocchio  # noqa: F401
    HAVE_PIN = True
except ImportError:
    HAVE_PIN = False

from grasp import contact

N, D = np.array([0.0, 0.0, 1.0]), 0.0   # table plane z = 0 in the base frame
XY, YAW = np.array([0.127, -0.249]), 90.0   # 12-10 16:28 fold position; straight down solves there
FREE = os.path.join(os.path.dirname(__file__), "data", "touch_free_20261210")  # real descents, see RealFreeAir


def free_logs() -> list[dict]:
    out = []
    for f in sorted(os.listdir(FREE)):
        with np.load(os.path.join(FREE, f), allow_pickle=True) as z:
            out.append({k: z[k] for k in ("h_cmd", "h_meas", "j4_deg")})
    return out


class RealFreeAir(unittest.TestCase):
    """The real free-air descents of 12-10 17:33 (touch_test.py free, 10 mm/s, fingertips 70 → 30 mm, nothing below).
    The joints stick and slip: the fingertips stall about 0.25 s, then jump 2-3 mm."""

    @classmethod
    def setUpClass(cls):
        cls.logs = free_logs()

    def test_the_old_rule_stopped_two_in_mid_air(self):
        old = replace(contact.TouchConfig(), lag_mm=3.0, speed_window=5, hold_ticks=5, baseline_from_s=0.3,
                      baseline_s=0.3)
        ms = [contact.replay(lg, old) for lg in self.logs]
        self.assertEqual([m.kind for m in ms], [None, "high", "high"])  # as on the arm (attempts.csv)
        self.assertAlmostEqual(ms[1].h_touch, 0.0620, delta=0.0005)

    def test_the_default_rule_stays_quiet(self):
        cfg = contact.TouchConfig()
        for lg in self.logs:
            self.assertIsNone(contact.replay(lg, cfg).kind)
        self.assertLessEqual(contact.quiet_lag_mm(self.logs, cfg), cfg.lag_mm - 2.0)

    def test_a_start_offset_is_not_a_cap(self):
        lg = dict(self.logs[0])
        lg["h_meas"] = lg["h_meas"] + 0.012  # the arm sat 7 mm above its command at the start (friction); 19 mm here
        self.assertIsNone(contact.replay(lg, contact.TouchConfig()).kind)

    def test_a_stall_on_the_real_noise_is_still_found(self):
        lg = dict(self.logs[0])
        h = lg["h_meas"].copy()
        k0 = 250
        h[k0:] = h[k0]  # something solid from tick 250 on
        lg["h_meas"] = h
        m = contact.replay(lg, contact.TouchConfig())
        self.assertEqual(m.kind, "high")  # 56 mm above the table: outside the touch band
        self.assertAlmostEqual(m.h_touch, h[k0], delta=0.001)
        self.assertLess(m.k_stop - k0, 80)  # within 0.8 s: at most 8 mm of command past the stall (about 1.4 N)
        m = contact.replay(lg, replace(contact.TouchConfig(), lag_mm=100.0))
        self.assertEqual(m.kind, "cap")


class Profile(unittest.TestCase):
    def test_trapezoid_reaches_the_distance_at_the_set_speed(self):
        s = contact.speed_profile(0.04, 0.01, 0.3)
        self.assertAlmostEqual(s[-1], 0.04, places=9)
        self.assertTrue(np.all(np.diff(s) >= -1e-12))
        self.assertAlmostEqual(np.max(np.diff(s)) * 100, 0.01, places=4)
        self.assertAlmostEqual(len(s) / 100, 0.04 / 0.01 + 0.3, delta=0.03)

    def test_short_distance_is_a_triangle(self):
        s = contact.speed_profile(0.001, 0.01, 0.3)
        self.assertAlmostEqual(s[-1], 0.001, places=9)
        self.assertLess(np.max(np.diff(s)) * 100, 0.01)

    def test_plane_fit_and_config_round_trip(self):
        P = np.array([[0, 0, 0.01], [0.3, 0, 0.013], [0, -0.3, 0.007], [0.3, -0.3, 0.010]])
        n, d, rms = contact.fit_plane(P)
        self.assertGreater(n[2], 0.99)
        self.assertLess(rms, 1e-9)
        np.testing.assert_allclose(P @ n + d, 0.0, atol=1e-9)
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "c.json")
            cfg = contact.TouchConfig(lag_mm=2.5, kp=[1.0])
            contact.save_config(cfg, p)
            self.assertEqual(contact.load_config(p), cfg)
            self.assertEqual(contact.load_config(os.path.join(t, "none.json")), contact.TouchConfig())


@unittest.skipUnless(HAVE_PIN, "pinocchio not installed")
class TouchDown(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import pinocchio as pin
        from ik.yam_ik import YamIK
        cls.ik = YamIK()
        cls.T_start = contact.touch_pose(XY, YAW, N, D, 0.03)
        rng = np.random.default_rng(0)
        for seed in [np.radians([0, 60, 60, -30, 0, 0])] + [cls.ik.random_q(rng) for _ in range(20)]:
            q, ok, _, _ = cls.ik.solve(pin.SE3(cls.T_start[:3, :3].copy(), cls.T_start[:3, 3].copy()), seed)
            if ok and cls.ik.within_limits(q):
                cls.q_start = q
                break
        else:
            raise unittest.SkipTest("no IK for the start pose")

    def arm(self, floor_h=0.0, **kw):
        from grasp.fake_robot import FakeTableRobot
        from grasp.yam_robot import YamArm
        a = YamArm(FakeTableRobot(self.ik, self.q_start, N, D, floor_h=floor_h, **kw), verbose=False)
        a.realtime = False
        return a

    def h_meas(self, a):
        return contact.lowest_height(self.ik.fk_T(a.q()), N, D)

    def test_touch_pose_keeps_both_pads_level_and_the_corner_at_h(self):
        for tilt in (0.0, 20.0, -20.0):
            T = contact.touch_pose(XY, 30.0, N, D, 0.03, tilt)
            C = contact.tip_corners(T)
            self.assertAlmostEqual(float(np.min(C[:, 2])), 0.03, places=9)
            self.assertAlmostEqual(abs(float(T[2, 0])), 0.0, places=9)  # jaw axis horizontal

    def test_descent_path_is_vertical(self):
        p = contact.descend_path(self.ik, self.q_start, N, D, -0.008, 0.01)
        tips = np.array([self.ik.fk_T(q)[:3, 3] + 0.1468 * self.ik.fk_T(q)[:3, 2] for q in p.Q[::10]])
        self.assertLess(float(np.max(np.linalg.norm(tips[:, :2] - tips[0, :2], axis=1))), 0.001)
        h = np.array([contact.lowest_height(self.ik.fk_T(q), N, D) for q in p.Q[::10]])
        np.testing.assert_allclose(h, p.h[::10], atol=5e-4)
        self.assertAlmostEqual(p.h[-1], -0.008, places=6)
        self.assertAlmostEqual(float(np.min(p.v)), -0.01, delta=1e-3)

    def test_table_found_then_pressed(self):
        a = self.arm()
        r = contact.touch_down(a, self.ik, N, D, contact.TouchConfig())
        self.assertEqual(r.kind, "touch")
        self.assertTrue(r.pressed)
        self.assertLess(abs(r.h_touch), 0.002)
        h_cmd = contact.lowest_height(self.ik.fk_T(a._q_cmd), N, D)
        self.assertAlmostEqual(h_cmd, r.h_touch - 0.008, delta=0.001)
        self.assertGreater(self.h_meas(a), -0.001)  # the fingertips sit on the table, pressed

    def test_something_solid_under_the_tarp_is_not_pinched(self):
        a = self.arm(floor_h=0.020)
        r = contact.touch_down(a, self.ik, N, D, contact.TouchConfig())
        self.assertEqual(r.kind, "high")
        self.assertFalse(r.pressed)
        self.assertGreater(self.h_meas(a), 0.020 + 0.02)  # retreated

    def test_no_table_means_no_pinch_in_the_air(self):
        a = self.arm(floor_h=-0.05)
        r = contact.touch_down(a, self.ik, N, D, contact.TouchConfig())
        self.assertEqual(r.kind, "no_table")
        self.assertGreater(self.h_meas(a), 0.015)

    def test_cap_stops_when_the_touch_rule_does_not(self):
        a = self.arm()
        cfg = contact.TouchConfig(lag_mm=100.0)
        r = contact.touch_down(a, self.ik, N, D, cfg, h_end=-0.020)
        self.assertEqual(r.kind, "cap")
        self.assertLessEqual(float(np.max(r.log["lag_mm"])), cfg.cap_lag_mm + 2.0)

    def test_no_false_touch_in_free_air_with_noise(self):
        a = self.arm(floor_h=-0.10, noise_deg=0.02, delay_ticks=4)
        r = contact.touch_down(a, self.ik, N, D, contact.TouchConfig())
        self.assertEqual(r.kind, "no_table")

    def test_stop_file_aborts_and_does_not_move_on(self):
        from grasp import yam_robot
        a = self.arm()
        with tempfile.TemporaryDirectory() as t:
            stop = os.path.join(t, "STOP")
            open(stop, "w").close()
            with mock.patch.object(yam_robot, "STOP_FILE", stop):
                with self.assertRaises(yam_robot.MotionAborted):
                    contact.touch_down(a, self.ik, N, D, contact.TouchConfig())

    def test_wrong_gains_and_backstop_refuse_before_moving(self):
        a = self.arm(kp=[80, 80, 80, 40, 10, 10, 20])
        with self.assertRaises(ValueError):
            contact.touch_down(a, self.ik, N, D, contact.TouchConfig(kp=[80, 80, 80, 10, 10, 10]))
        a = self.arm()
        with self.assertRaises(ValueError):
            contact.touch_down(a, self.ik, N, D, contact.TouchConfig(), h_end=-0.030)
        self.assertEqual(a.robot.commands, 0)

    def test_grip_keeps_the_press_and_the_log_has_efforts(self):
        a = self.arm()
        r = contact.touch_down(a, self.ik, N, D, contact.TouchConfig())
        self.assertTrue(r.pressed)
        q_press = a._q_cmd.copy()
        a.set_gripper(0.0, 0.2, "close", hold="cmd")
        np.testing.assert_allclose(a._q_cmd, q_press)
        with tempfile.TemporaryDirectory() as t:
            p = os.path.join(t, "commands.npz")
            with redirect_stdout(io.StringIO()):
                n = a.save_commands(p)
            z = np.load(p)
            self.assertEqual(len(z["t"]), n)
            for k in ("eff_meas", "qd_meas", "tau_ff", "gripper_eff", "gripper_vel"):
                self.assertIn(k, z.files)
            self.assertEqual(z["eff_meas"].shape, (n, 6))


if __name__ == "__main__":
    unittest.main()
