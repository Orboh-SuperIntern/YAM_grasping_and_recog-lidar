"""The touch grasp (grasp/touch_grasp.py, grasp/tools/touch_plan.py, grasp/run_grasp.py on a touch plan) against a
fake arm with a virtual table (grasp/fake_robot.py). Moves no motor.

    PYTHONPATH=. python -m unittest tests.test_touch_grasp -v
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
from grasp import touch_grasp as tg

N, D = np.array([0.0, 0.0, 1.0]), 0.0   # table plane z = 0 in the base frame
XY, YAW = np.array([0.127, -0.249]), 90.0   # 12-10 16:28 fold position; straight down solves there


def dump(obj, path: str) -> None:
    with open(path, "w") as f:
        json.dump(obj, f)


def load(path: str):
    with open(path) as f:
        return json.load(f)


class PreHeight(unittest.TestCase):
    def test_low_fold_starts_at_the_minimum(self):
        self.assertAlmostEqual(tg.pre_height(None), tg.PRE_MIN)
        self.assertAlmostEqual(tg.pre_height(0.05), tg.PRE_MIN)

    def test_tall_fold_keeps_the_gripper_body_above_the_crest(self):
        h = tg.pre_height(0.142)   # the 16:28 crest
        self.assertAlmostEqual(h, 0.142 - tg.PALM_H + tg.PALM_CLEAR)
        self.assertGreater(h + tg.PALM_H, 0.142)


class StationOutcome(unittest.TestCase):
    def test_high_skips_the_spot_others_call_a_person(self):
        from grasp.tools import station_clear as sc
        with tempfile.TemporaryDirectory() as d:
            for kind, stop in (("high", False), ("low", True), ("no_table", True), ("cap", True)):
                dump({"kind": kind, "h_touch_mm": 36.7}, os.path.join(d, "touch.json"))
                why, s = sc.touch_outcome(d, sc.TOUCH_REFUSED)
                self.assertEqual(s, stop, kind)
            dump({"kind": "touch", "grip": 0.0041}, os.path.join(d, "touch.json"))
            why, s = sc.touch_outcome(d, sc.GRASP_MISSED)
            self.assertFalse(s)
            self.assertIn("0.0041", why)


@unittest.skipUnless(HAVE_PIN, "needs pinocchio (ik/yam_ik.py)")
class TouchPlan(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from grasp import arm as armcfg
        from ik.yam_ik import YamIK
        cls.ik = YamIK()
        cls.cfg = contact.TouchConfig()
        cls.q_rest = np.radians(armcfg.rest_deg())
        cls.boxes = armcfg.keepout_boxes()
        cls.p, cls.why = tg.plan_touch(cls.ik, XY, (YAW, YAW + 180.0), N, D, cls.cfg, h_pre=tg.pre_height(0.06),
                                       q_rest=cls.q_rest, boxes=cls.boxes, tilts=tg.TILTS)
        if cls.p is None:
            raise unittest.SkipTest(f"no touch plan at the 16:28 fold: {cls.why}")

    def h(self, q):
        return contact.lowest_height(self.ik.fk_T(q), N, D)

    def test_pre_grasp_and_lift_heights(self):
        p = self.p
        self.assertAlmostEqual(self.h(p["q_pre"]), tg.pre_height(0.06), delta=1e-3)
        self.assertAlmostEqual(self.h(p["q_above"]), tg.pre_height(0.06) + tg.ABOVE, delta=2e-3)
        self.assertAlmostEqual(self.h(p["q_grasp"]), 0.0, delta=1e-3)   # nominal: the fingertips on the table
        self.assertAlmostEqual(self.h(p["q_lift"]), tg.LIFT, delta=2e-3)

    def test_straight_down_over_the_spot_with_level_pads(self):
        T = self.ik.fk_T(self.p["q_grasp"])
        tip = T[:3, 3] + 0.1468 * T[:3, 2]
        self.assertLess(float(np.linalg.norm(tip[:2] - XY)), 0.002 + 0.1468 * np.sin(np.radians(abs(self.p["tilt"]))))
        self.assertAlmostEqual(float(T[2, 0]), 0.0, delta=1e-3)  # jaw axis horizontal: both pads at one height

    def test_out_of_reach_gives_reasons(self):
        p, why = tg.plan_touch(self.ik, np.array([0.9, 0.0]), (0.0, 180.0), N, D, self.cfg, h_pre=0.07,
                               q_rest=self.q_rest, boxes=self.boxes)
        self.assertIsNone(p)
        self.assertEqual(len(why), 2)

    def test_plan_json_round_trip(self):
        pj = tg.plan_json(self.p, self.q_rest, N, D, "touch", self.cfg, material="composite")
        self.assertEqual(pj["mode"], "touch")
        self.assertEqual(pj["touch"]["plane"], "touch")
        for k in ("q_above_deg", "q_pre_deg", "q_grasp_deg", "q_lift_deg", "T_grasp_base", "tcp_base", "floor"):
            self.assertIn(k, pj)
        json.dumps(pj)


@unittest.skipUnless(HAVE_PIN, "needs pinocchio (ik/yam_ik.py)")
class RunGraspTouch(unittest.TestCase):
    """grasp/run_grasp.py on a touch plan with --fake (virtual table at the plan's plane)."""

    @classmethod
    def setUpClass(cls):
        from grasp import arm as armcfg
        from ik.yam_ik import YamIK
        cls.ik = YamIK()
        cls.cfg = contact.TouchConfig()
        cls.q_rest = np.radians(armcfg.rest_deg())
        p, why = tg.plan_touch(cls.ik, XY, (YAW, YAW + 180.0), N, D, cls.cfg, h_pre=tg.pre_height(0.06),
                               q_rest=cls.q_rest, boxes=armcfg.keepout_boxes(), tilts=tg.TILTS)
        if p is None:
            raise unittest.SkipTest(f"no touch plan at the 16:28 fold: {why}")
        cls.plan = tg.plan_json(p, cls.q_rest, N, D, "touch", cls.cfg)

    def run_grasp(self, *args, plan=None, cfg=None):
        from grasp import run_grasp
        d = tempfile.mkdtemp()
        dump(plan or self.plan, os.path.join(d, "plan.json"))
        out = io.StringIO()
        with mock.patch.object(contact, "load_config", return_value=cfg or self.cfg), \
                mock.patch("grasp.yam_robot.YamArm.connect", side_effect=AssertionError("must not connect")), \
                redirect_stdout(out):
            rc = run_grasp.main([d, "--no-place", *args])
        t = os.path.join(d, "touch.json")
        return rc, out.getvalue(), (load(t) if os.path.exists(t) else None)

    def test_dry_run_checks_the_descent(self):
        rc, out, t = self.run_grasp()
        self.assertEqual(rc, 0, out)
        self.assertIn("touch descent", out)
        self.assertIn("DRY RUN", out)
        self.assertIsNone(t)

    def test_table_found_tarp_held(self):
        rc, out, t = self.run_grasp("--fake", "--fake-grip", "0.009")
        self.assertEqual(rc, 0, out)
        self.assertEqual(t["kind"], "touch")
        self.assertTrue(t["held"])
        self.assertLess(abs(t["h_touch_mm"]), 2.0)

    def test_closed_on_nothing_is_missed(self):
        rc, out, t = self.run_grasp("--fake", "--fake-grip", "0.0041")
        self.assertEqual(rc, 4, out)
        self.assertFalse(t["held"])

    def test_something_solid_under_the_tarp_is_not_pinched(self):
        rc, out, t = self.run_grasp("--fake", "--fake-floor", "0.04", "--fake-grip", "0.009")
        self.assertEqual(rc, 5, out)
        self.assertEqual(t["kind"], "high")
        self.assertIsNone(t["held"])
        self.assertIsNone(t["grip"])   # the jaws never closed

    def test_go_refuses_a_camera_plane_or_unmeasured_thresholds(self):
        cam = json.loads(json.dumps(self.plan))
        cam["touch"]["plane"] = "camera"
        rc, out, _ = self.run_grasp("--go", "--no-record", plan=cam, cfg=replace(self.cfg, measured="x"))
        self.assertEqual(rc, 3, out)
        self.assertIn("touched one", out)
        rc, out, _ = self.run_grasp("--go", "--no-record", cfg=replace(self.cfg, measured=""))
        self.assertEqual(rc, 3, out)
        self.assertIn("not measured", out)

    def test_a_changed_press_means_plan_again(self):
        rc, out, _ = self.run_grasp(cfg=replace(self.cfg, press_mm=12.0))
        self.assertEqual(rc, 3, out)
        self.assertIn("plan again", out)

    def test_a_touch_plan_never_runs_blind(self):
        plain = {k: v for k, v in self.plan.items() if k != "mode"}  # an ordinary plan with the pressed grasp pose
        rc, out, _ = self.run_grasp(plan=plain)
        self.assertEqual(rc, 3, out)  # pregrasp → grasp would put the fingertips below the table


if __name__ == "__main__":
    unittest.main()
