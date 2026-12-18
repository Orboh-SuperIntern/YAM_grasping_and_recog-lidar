"""Touch-down (grasp/contact.py) against a fake arm with a virtual table (grasp/fake_robot.py). Moves no motor.

    PYTHONPATH=. python -m unittest tests.test_contact -v
"""
from __future__ import annotations

import io
import json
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
FREE = [os.path.join(os.path.dirname(__file__), "data", d) for d in ("touch_free_20261210", "touch_free_20261210_1750")]


def free_logs() -> list[dict]:
    out = []
    for d in FREE:
        for f in sorted(os.listdir(d)):
            with np.load(os.path.join(d, f), allow_pickle=True) as z:
                out.append({k: z[k] for k in ("h_cmd", "h_meas", "j4_deg")})
    return out


class RealFreeAir(unittest.TestCase):
    """The 9 real free-air descents of 12-10 (touch_test.py free, 10 mm/s, fingertips 70 → 30 mm, nothing below).
    17:33: the joints stick and slip (stalls of about 0.25 s, then 2-3 mm jumps); a 3 mm lag threshold stopped 2 of 3.
    17:50: friction holds the arm up to 12 mm above its command and the lag creeps up 2-3 mm/s; a 6 mm lag threshold
    plus the end-of-path check stopped 3 of 6 (all at the last tick)."""

    @classmethod
    def setUpClass(cls):
        cls.logs = free_logs()

    def test_nine_real_descents(self):
        self.assertEqual(len(self.logs), 9)

    def test_the_rule_stays_quiet_with_margin(self):
        cfg = contact.TouchConfig()
        for lg in self.logs:
            self.assertEqual(contact.replay(lg, cfg).kind, "no_table")
        self.assertLessEqual(contact.max_stall_run(self.logs, cfg), cfg.hold_ticks // 2)

    def test_the_lag_left_at_the_end_is_not_a_touch(self):
        lg = self.logs[3 + 5]  # 17:50 attempt 6: 9 mm above the baseline at the end, stopped as "high" on the arm
        m = contact.replay(lg, contact.TouchConfig())
        self.assertGreater(float(m.log()["lag_mm"][-1]), 6.0)
        self.assertEqual(m.kind, "no_table")

    def test_squash_never_fires_in_free_air(self):
        # S6c-5: even allowed everywhere, the push-back rule stays quiet on the 9 free-air descents (lag up to 9.3 mm)
        for lg in self.logs:
            self.assertEqual(contact.replay(lg, contact.TouchConfig(), squash_below_h=1.0).kind, "no_table")

    def test_a_start_offset_is_not_a_cap(self):
        lg = dict(self.logs[0])
        lg["h_meas"] = lg["h_meas"] + 0.012  # the arm sat 7-12 mm above its command at the start (friction)
        self.assertEqual(contact.replay(lg, contact.TouchConfig()).kind, "no_table")

    def test_a_stall_on_the_real_noise_is_found(self):
        cfg = contact.TouchConfig()
        for i, lg in enumerate(self.logs):
            if len(lg["h_cmd"]) < 400:
                continue
            for k0 in (150, 250, 350):
                h = lg["h_meas"].copy()
                h[k0:] = h[k0]  # something solid from tick k0 on
                m = contact.replay({**lg, "h_meas": h}, cfg)
                self.assertIn(m.kind, ("high", "touch"), (i, k0))
                self.assertAlmostEqual(m.h_touch, h[k0], delta=0.001)
                self.assertLess(m.k_stop - k0, 60, (i, k0))  # within 0.6 s: at most 6 mm of command past it
        h = self.logs[0]["h_meas"].copy()
        h[150:] = h[150]
        m = contact.replay({**self.logs[0], "h_meas": h}, replace(cfg, speed_ratio=-1.0))  # the rule never fires
        self.assertEqual(m.kind, "cap")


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
        cfg = contact.TouchConfig()
        r = contact.touch_down(a, self.ik, N, D, cfg)
        self.assertEqual(r.kind, "no_table")
        # the descent ran on to the backstop, then backed up retreat_mm
        self.assertGreater(self.h_meas(a), (cfg.retreat_mm - cfg.backstop_mm - 3.0) / 1000)

    def test_cap_stops_when_the_touch_rule_does_not(self):
        a = self.arm()
        cfg = contact.TouchConfig(speed_ratio=-1.0)  # the touch rule never fires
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


class RealSquash(unittest.TestCase):
    """12-15 17:34, run 2 bite 1 (grasp/runs/cap_station_20261215_173431): the touch descent over a 14.6 cm fold of a
    heaped tarp. The squashed tarp pushed back more and more (lag 1 → 6 → 10 → 14 mm from 50 to 17 mm above the
    table) and the force cap stopped it at +17.4 mm, before any pinch."""

    @classmethod
    def setUpClass(cls):
        d = os.path.join(os.path.dirname(__file__), "data", "touch_squash_20261215")
        with np.load(os.path.join(d, "touch_descent.npz"), allow_pickle=True) as z:
            cls.log = {k: z[k] for k in ("h_cmd", "h_meas", "j4_deg")}
        with open(os.path.join(d, "pick.json")) as f:
            cls.tarp_h = json.load(f)["chosen"]["fold_height_m"]

    def test_without_squash_it_is_the_cap_as_on_the_arm(self):
        m = contact.replay(self.log, contact.TouchConfig())
        self.assertEqual(m.kind, "cap")
        self.assertAlmostEqual(m.h_touch * 1000, 17.4, delta=0.5)

    def test_with_squash_it_pinches_before_the_cap(self):
        cfg = contact.TouchConfig()
        m = contact.replay(self.log, cfg, squash_below_h=self.tarp_h - cfg.squash_margin_mm / 1000)
        self.assertEqual(m.kind, "squash")
        self.assertTrue(18.0 < m.h_touch * 1000 < 25.0, m.h_touch)
        self.assertLess(m.k_stop, contact.replay(self.log, cfg).k_stop)

    def test_squash_is_only_inside_the_tarp(self):
        # the fingertips must be below the tarp's surface: a limit under the push-back height = no squash (the cap)
        m = contact.replay(self.log, contact.TouchConfig(), squash_below_h=0.015)
        self.assertEqual(m.kind, "cap")


class RealEndTable(unittest.TestCase):
    """12-18 14:27, full-clearing run bite 1 (grasp/runs/cap_station_20261218_142730): a pose that sags 10 mm in free
    air (lag0 9.8 mm, earlier bites −11 to +2) over a soft heap that pushed back only 4-5 mm. The fingertips reached
    the table (0.8 mm) as the command stopped at the backstop: no stall while cruising, no 11 mm squash → "no_table"
    on the arm, and the station stopped. The tarp was pressed onto the table: with squash allowed, pinch there."""

    @classmethod
    def setUpClass(cls):
        f = os.path.join(os.path.dirname(__file__), "data", "touch_endtable_20261218", "touch_descent_142730.npz")
        with np.load(f, allow_pickle=True) as z:
            cls.log = {k: z[k] for k in ("h_cmd", "h_meas", "j4_deg")}

    def test_without_squash_it_is_no_table_as_on_the_arm(self):
        m = contact.replay(self.log, contact.TouchConfig())
        self.assertEqual(m.kind, "no_table")
        self.assertFalse(m.end_table)

    def test_with_squash_the_tarp_pressed_onto_the_table_is_pinched(self):
        m = contact.replay(self.log, contact.TouchConfig(), squash_below_h=0.0543)   # as planned on the arm
        self.assertEqual(m.kind, "squash")
        self.assertTrue(m.end_table)
        self.assertLess(abs(m.h_touch * 1000 - 0.8), 1.0)

    def test_free_air_ends_far_above_the_table(self):
        # the 9 free-air descents end 35-42 mm up: the end-of-path rule can't pinch in the air
        for lg in free_logs():
            m = contact.replay(lg, contact.TouchConfig(), squash_below_h=1.0)
            self.assertEqual(m.kind, "no_table")
            self.assertFalse(m.end_table)

    def test_not_pushed_back_is_not_a_squash(self):
        lg = dict(self.log)
        lg["h_meas"] = np.minimum(lg["h_meas"], lg["h_cmd"] + 0.0098)   # the fingertips follow at the baseline lag
        m = contact.replay(lg, contact.TouchConfig(), squash_below_h=0.0543)
        self.assertEqual(m.kind, "no_table")


class SquashOnlyNearTheTable(unittest.TestCase):
    def test_high_push_back_is_not_pinched(self):
        # a heap that pushes back 12 mm from 45 mm down to the table (12-18 14:40: squash at +45.8 mm, closed empty):
        # now it goes on, and a heap this soft reaches the table, where it squashes
        n = 1300
        h_cmd = np.linspace(0.09, -0.02, n)
        lag = np.clip((0.06 - h_cmd) * 0.4, 0.0, 0.012)      # the heap pushes back more and more, then levels off
        lg = {"h_cmd": h_cmd, "h_meas": np.maximum(h_cmd + lag, 0.0005), "j4_deg": np.zeros(n)}
        m = contact.replay(lg, contact.TouchConfig(), squash_below_h=0.10)
        self.assertEqual(m.kind, "squash")
        self.assertLessEqual(m.h_touch * 1000, contact.TouchConfig().squash_max_mm)
