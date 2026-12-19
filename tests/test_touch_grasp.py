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


class FlatSpots(unittest.TestCase):
    """grasp/sheet_flat.py on a synthetic height grid: a 40 x 40 cm sheet lying flat (3 mm) on the table."""

    def grids(self):
        cell = 0.01
        lo = np.array([-0.30, -0.60])
        H = np.zeros((60, 60))
        sheet = np.zeros((60, 60), bool)
        sheet[10:50, 10:50] = True
        H[sheet] = 0.003
        return H, lo, cell, sheet, np.ones_like(sheet)

    def xy_of(self, lo, cell, r, c):
        return np.array([lo[0] + (c + 0.5) * cell, lo[1] + (r + 0.5) * cell])

    def test_inside_the_sheet_trailing_side_first_jaws_across_the_pull(self):
        from grasp import sheet_flat as sf
        H, lo, cell, sheet, reach = self.grids()
        spots = sf.flat_spots(H, lo, cell, sheet, reach, np.array([-1.0, 0.0]))   # pulled towards -x
        self.assertTrue(spots)
        x0, x1 = lo[0] + 0.10, lo[0] + 0.50                                     # the sheet's x extent
        for r in spots:
            self.assertGreaterEqual(r.xy[0] - x0, sf.FLAT_R - 1e-6)
            self.assertGreaterEqual(x1 - r.xy[0], sf.FLAT_R - 1e-6)
            self.assertIn("flat", r.notes)
        self.assertGreater(spots[0].xy[0], lo[0] + 0.40)                        # the trailing side (+x)
        self.assertAlmostEqual(spots[0].yaw_deg, 90.0)                          # jaws close across the pull
        d = [np.linalg.norm(a.xy - b.xy) for i, a in enumerate(spots) for b in spots[i + 1:]]
        self.assertGreaterEqual(min(d), sf.FLAT_SPACING - 1e-6)

    def test_a_block_and_a_cable_keep_the_fingers_away(self):
        from grasp import sheet_flat as sf
        from grasp.sheet_ridge import LAND
        H, lo, cell, sheet, reach = self.grids()
        H[28:32, 40:44] = 0.06                      # a block under / on the tarp near the trailing side
        foreign = np.zeros(H.shape)
        foreign[20, 25] = 40                        # a cable crossing the sheet
        spots = sf.flat_spots(H, lo, cell, sheet, reach, np.array([-1.0, 0.0]), foreign=foreign)
        self.assertTrue(spots)
        block = np.array([self.xy_of(lo, cell, r, c) for r in range(28, 32) for c in range(40, 44)])
        cable = self.xy_of(lo, cell, 20, 25)
        for r in spots:
            self.assertGreater(float(np.min(np.linalg.norm(block - r.xy, axis=1))), LAND[1] - cell)
            self.assertGreater(float(np.linalg.norm(cable - r.xy)), LAND[1] - cell)

    def test_unknown_heights_and_excluded_spots_are_skipped(self):
        from grasp import sheet_flat as sf
        H, lo, cell, sheet, reach = self.grids()
        H[10:50, 30:50] = np.nan                    # the camera saw nothing on the right half
        spots = sf.flat_spots(H, lo, cell, sheet, reach, np.array([-1.0, 0.0]))
        self.assertTrue(all(r.xy[0] < lo[0] + 0.30 + 0.03 for r in spots))
        ex = np.array([s.xy for s in spots])
        again = sf.flat_spots(H, lo, cell, sheet, reach, np.array([-1.0, 0.0]), exclude=ex, exclude_r=0.08)
        for r in again:
            self.assertGreaterEqual(float(np.min(np.linalg.norm(ex - r.xy, axis=1))), 0.08 - 1e-6)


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

    def test_a_thin_bite_is_pinched_again_deeper(self):
        # 12-10 19:17: 0.0061, just over hold_min 0.0055, a small bite → open, press 4 mm deeper, close again
        on = replace(self.cfg, repinch_on=True)
        rc, out, t = self.run_grasp("--fake", "--fake-grip", "0.0061", cfg=on)
        self.assertEqual(rc, 0, out)
        self.assertIn("thin bite", out)
        self.assertIn("pressed 4 mm deeper", t["repinch"]["how"])
        self.assertAlmostEqual(t["repinch"]["grip_before"], 0.0061, places=4)
        rc, out, t = self.run_grasp("--fake", "--fake-grip", "0.009", cfg=on)   # a full bite: no re-pinch
        self.assertEqual(rc, 0, out)
        self.assertNotIn("repinch", t)

    def squash_plan(self, below=0.05):
        return {**self.plan, "touch": {**self.plan["touch"], "squash_below_h": below}}

    def test_a_heaped_tarp_is_pinched_where_it_pushes_back(self):
        # S6c-5, 12-15 17:34: the push-back of squashed tarp reached the force cap 17 mm above the table. With
        # --squash the descent stops where it pushes back (11 mm lag) and pinches there; the claw's readings are logged
        rc, out, t = self.run_grasp("--fake", "--fake-grip", "0.009", "--fake-soft", "0.035,0.37", plan=self.squash_plan())
        self.assertEqual(rc, 0, out)
        self.assertEqual(t["kind"], "squash")
        self.assertGreater(t["h_touch_mm"], 15.0)   # stopped in the tarp, above the table and the cap
        self.assertTrue(t["held"])
        self.assertEqual(t["layers"], "1-4 layers")
        self.assertAlmostEqual(t["grip_lift"], 0.009, places=3)
        self.assertIn("pushes back", out)
        # the same heap without --squash: the force cap, as on the arm
        rc, out, t = self.run_grasp("--fake", "--fake-grip", "0.009", "--fake-soft", "0.035,0.37")
        self.assertEqual(rc, 5, out)
        self.assertEqual(t["kind"], "cap")

    def test_a_squash_bite_that_slips_at_the_lift_is_a_miss(self):
        rc, out, t = self.run_grasp("--fake", "--fake-grip", "0.009", "--fake-soft", "0.035,0.37", "--fake-slip", "0.045",
                                    plan=self.squash_plan())
        self.assertEqual(rc, 4, out)
        self.assertEqual(t["slipped"], "lift")
        self.assertFalse(t["held"])
        self.assertEqual(t["layers_lift"], "empty")
        self.assertIn("slipped out at the lift", out)

    def test_a_thin_squash_bite_is_closed_again_in_place(self):
        rc, out, t = self.run_grasp("--fake", "--fake-grip", "0.0061", "--fake-soft", "0.035,0.37", plan=self.squash_plan(),
                                    cfg=replace(self.cfg, repinch_on=True))
        self.assertEqual(rc, 0, out)
        self.assertEqual(t["kind"], "squash")
        self.assertIn("in place", t["repinch"]["how"])

    def test_by_default_a_thin_bite_is_kept_as_it_is(self):
        # 12-18: no re-pinch ever helped; the first pinch is kept (thin bites are still told apart in touch.json)
        rc, out, t = self.run_grasp("--fake", "--fake-grip", "0.0061")
        self.assertEqual(rc, 0, out)
        self.assertNotIn("repinch", t)
        self.assertTrue(t["held"])

    def run_place(self, plan, fake=False):
        """Dry run with placing (the helper above passes --no-place); fake: on the fake arm holding tarp."""
        from grasp import run_grasp
        d = tempfile.mkdtemp()
        dump(plan, os.path.join(d, "plan.json"))
        out = io.StringIO()
        with mock.patch.object(contact, "load_config", return_value=self.cfg), redirect_stdout(out):
            rc = run_grasp.main([d, *(["--fake", "--fake-grip", "0.009"] if fake else [])])
        return rc, out.getvalue()

    def test_the_claw_is_read_after_the_drag(self):
        q = self.plan["q_lift_deg"]
        rc, out = self.run_place({**self.plan, "q_carry_deg": q, "q_place_deg": q, "drag": True}, fake=True)
        self.assertEqual(rc, 0, out)
        self.assertIn("after the lift: gripper 0.0090", out)
        self.assertIn("after the drag: gripper 0.0090 (1-4 layers)", out)

    def test_a_drag_plan_drags_at_the_near_speed(self):
        # S6c: the held tarp slides over the table on lift → carry; a drag plan (plan_place.py --drag) moves it at
        # the near speed (15 deg/s), an ordinary plan at the transit speed (45)
        q = self.plan["q_lift_deg"]
        placed = {**self.plan, "q_carry_deg": q, "q_place_deg": q}
        rc, out = self.run_place({**placed, "drag": True})
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"lift→carry \(drag\) @ +15 deg/s")
        rc, out = self.run_place(placed)
        self.assertEqual(rc, 0, out)
        self.assertRegex(out, r"lift→carry +@ +45 deg/s")


if __name__ == "__main__":
    unittest.main()
