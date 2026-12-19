"""grasp/sheet_reel.py: which bite reels the tarp out of the frame, and where it goes (no camera, no robot).

    PYTHONPATH=. ~/work/recog/.venv/bin/python -m unittest tests.test_sheet_reel -q
"""
import unittest

import numpy as np

from grasp import sheet_reel as reel
from grasp.sheet_ridge import Ridge

# the tape frame on the table on 12-10 (sheet_frame.polygon_on_table with the station camera), base x, y [m]
FRAME = np.array([[0.394, -0.511], [-0.285, -0.445], [-0.264, -0.060], [0.406, -0.123], [0.436, -0.244]])
# the image's left on the table (sheet_snap.pull_dir), where the pile goes
LEFT = np.array([-0.984, 0.181]) / np.linalg.norm([-0.984, 0.181])


def spot(x, y, score=0.75):
    r = Ridge(np.array([x, y]), np.array([0.0, 1.0]), 0.05, 0.008, 0.04, 0.02)
    r.score = score
    return r


class ReachTest(unittest.TestCase):
    """Against the place planner on the Orin (12-15, plan_place.py with a 3 cm carry)."""

    def test_the_19_17_bite_reaches_about_30_cm(self):
        # (0.143, -0.177): placed at x -0.15 and -0.05, refused at -0.25 and -0.33 (90 deg joint swing)
        d = reel.reach_drag([0.143, -0.177], [-1.0, 0.0])
        self.assertGreater(d, 0.143 + 0.15 - 0.02)
        self.assertLess(d, 0.143 + 0.25)

    def test_the_19_19_bite_reaches_past_the_edge(self):
        # (-0.007, -0.317): placed at x -0.375 (0.48 m from the base)
        self.assertGreaterEqual(reel.reach_drag([-0.007, -0.317], [-1.0, 0.0]), 0.36)


class ReelTest(unittest.TestCase):
    def test_the_19_17_bite_ends_inside_the_19_19_one_outside(self):
        (r,), n = reel.rank([spot(0.143, -0.177)], FRAME, LEFT)
        self.assertAlmostEqual(r.exit_d, 0.41, delta=0.01)
        self.assertFalse(r.out)
        p, outside = reel.drop_point(r.xy, n, r.drag, r.exit_d)
        self.assertFalse(outside)
        self.assertTrue(reel.inside(FRAME, p))
        (r2,), _ = reel.rank([spot(-0.007, -0.317)], FRAME, LEFT)
        self.assertTrue(r2.out)
        p2, outside2 = reel.drop_point(r2.xy, n, r2.drag, r2.exit_d)
        self.assertTrue(outside2)
        self.assertLess(p2[0], -0.285)

    def test_longest_drag_first_out_breaks_near_ties(self):
        near = spot(-0.20, -0.30)          # 7 cm from the edge: out after a 15 cm drag
        mid = spot(0.00, -0.30)            # 28 cm: out after a 36 cm drag
        far = spot(0.30, -0.30)            # 58 cm: a 50 cm drag (81 deg swing), ends inside
        order, _ = reel.rank([near, far, mid], FRAME, LEFT)
        self.assertEqual([r is o for r, o in zip(order, (far, mid, near))], [True] * 3)
        self.assertTrue(mid.out and near.out and not far.out)
        # a 40 cm drag that ends inside loses to a 36 cm one that takes tarp out
        mid_far = spot(0.20, -0.25)        # 47 cm in, the arm reaches 43 cm: ends inside
        order, _ = reel.rank([mid_far, mid], FRAME, LEFT)
        self.assertFalse(mid_far.out)
        self.assertLess(mid_far.drag, mid.drag + reel.OUT_BONUS)
        self.assertIs(order[0], mid)
        self.assertEqual(sum(n.startswith("reel:") for n in mid.notes), 1)   # ranked twice, noted once

    def test_quality_breaks_ties_only(self):
        a, b = spot(0.05, -0.30, score=0.55), spot(0.051, -0.30, score=1.0)
        self.assertIs(reel.rank([a, b], FRAME, LEFT)[0][0], b)

    def test_tarp_outside_the_frame_is_never_bitten(self):
        self.assertEqual(reel.rank([spot(-0.40, -0.30)], FRAME, LEFT)[0], [])

    def test_a_bite_near_the_arm_side_still_goes_to_the_left_pile(self):
        # offline 12-15, tarp4b: the image's left on the table has +y in it, so a bite near the frame's top edge
        # left through that edge (drop (-0.07, -0.08), beside the arm). The drag now goes out through the left edge.
        (r,), n = reel.rank([spot(-0.05, -0.10)], FRAME, LEFT)
        self.assertLess(n[0], -0.99)                                   # straight to -x, the left edge's normal
        p, outside = reel.drop_point(r.xy, n, r.drag, r.exit_d)
        self.assertTrue(outside)
        self.assertLess(p[0], -0.264 - reel.PAST_BAND)                 # past the left edge, not the top one

    def test_drops_walk_along_the_edge(self):
        xy = np.array([-0.05, -0.30])
        (r,), n = reel.rank([spot(*xy)], FRAME, LEFT)
        used = []
        for _ in range(4):
            p, outside = reel.drop_point(xy, n, r.drag, r.exit_d, np.array(used))
            self.assertTrue(outside)
            for u in used:
                self.assertGreaterEqual(np.linalg.norm(p - u), reel.PILE_STEP - 1e-9)
            used.append(p)
        for p in used:
            self.assertGreater(float((p - xy) @ n), r.exit_d + reel.PAST_BAND)


class BillowTest(unittest.TestCase):
    """sheet_flat.billow_spots (S6c, 12-15 17:15): a heaped tarp has no flat spot; with nothing under it the gripper
    may press down on a billow, starting above the tarp under its fingers."""

    def heap(self):
        from grasp.sheet_ridge import BODY
        cell = 0.01
        y, x = np.mgrid[0:60, 0:60]
        H = 0.08 + 0.02 * np.sin(x / 4.0) * np.cos(y / 5.0)              # 6-10 cm billows everywhere
        lo = np.array([-0.30, -0.60])
        sheet = np.ones(H.shape, bool)
        return H, lo, cell, sheet, BODY

    def test_heaped_tarp_has_billows_but_no_flat_spot(self):
        from grasp import sheet_flat
        H, lo, cell, sheet, _ = self.heap()
        reach, pull = np.ones(H.shape, bool), np.array([-1.0, 0.0])
        self.assertEqual(sheet_flat.flat_spots(H, lo, cell, sheet, reach, pull), [])
        bil = sheet_flat.billow_spots(H, lo, cell, sheet, reach, pull)
        self.assertTrue(bil)
        for r in bil:
            self.assertEqual(r.notes[:2], ["flat", "billow"])
            land = float(r.notes[2].split()[1]) / 100
            self.assertGreaterEqual(r.height, land + sheet_flat.PALM_H - 0.001)   # (the note rounds to 1 mm)

    def test_too_tall_is_not_pressed(self):
        from grasp import sheet_flat
        H, lo, cell, sheet, _ = self.heap()
        reach, pull = np.ones(H.shape, bool), np.array([-1.0, 0.0])
        self.assertEqual(sheet_flat.billow_spots(H + 0.10, lo, cell, sheet, reach, pull), [])   # 16-20 cm


if __name__ == "__main__":
    unittest.main()
