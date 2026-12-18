"""The sheet retry policy: fold choice with excluded spots (sheet_snap.py), judging the last grasp by the mask, and when
grasp/tools/sheet_loop.py gives up (no camera, no robot).

    PYTHONPATH=. ~/work/recog/.venv/bin/python -m unittest tests.test_sheet_loop -q
"""
import os
import unittest

import numpy as np

from grasp.tools.sheet_loop import RetryState, local_iou, pull_moved, surface_change
from grasp.tools.sheet_snap import choose_fold, clear_border, parse_xy_list


def sheet_with_folds():
    """Flat sheet on the table (z = 0) with two 5 cm folds: one at x = 0.10, one at x = 0.30 (y = -0.30)."""
    g = np.mgrid[0.0:0.4:0.005, -0.4:-0.2:0.005].reshape(2, -1).T
    z = np.zeros(len(g))
    for fx in (0.10, 0.30):
        z[np.linalg.norm(g - [fx, -0.30], axis=1) < 0.03] = 0.05
    return np.column_stack([g, z])


class FoldChoiceTest(unittest.TestCase):
    def test_trailing_fold_then_the_other_one_once_excluded(self):
        Q = sheet_with_folds()
        pull = np.array([1.0, 0.0])  # pull towards +x: the trailing fold is the one at smaller x
        c = choose_fold(Q, 0.0, 0.03, pull)
        self.assertAlmostEqual(c[0], 0.10, delta=0.035)
        c2 = choose_fold(Q, 0.0, 0.03, pull, exclude=np.array([c[:2]]), exclude_r=0.08)
        self.assertAlmostEqual(c2[0], 0.30, delta=0.035)
        both = np.array([c[:2], c2[:2]])
        self.assertIsNone(choose_fold(Q, 0.0, 0.03, pull, exclude=both, exclude_r=0.08))

    def test_flat_sheet_has_no_fold(self):
        Q = sheet_with_folds()
        Q[:, 2] = 0.0
        self.assertIsNone(choose_fold(Q, 0.0, 0.03, np.array([1.0, 0.0])))

    def test_border_zero_keeps_the_mask(self):
        m = np.ones((10, 10), bool)
        self.assertTrue(clear_border(m.copy(), 0).all())
        c = clear_border(m.copy(), 2)
        self.assertEqual(int(c.sum()), 36)

    def test_parse_xy_list(self):
        self.assertEqual(parse_xy_list("").shape, (0, 2))
        np.testing.assert_allclose(parse_xy_list("0.1,-0.3;0.2,-0.25"), [[0.1, -0.3], [0.2, -0.25]])


class RetryPolicyTest(unittest.TestCase):
    def test_local_iou_sees_a_moved_sheet(self):
        prev = np.zeros((100, 100), bool); prev[30:70, 30:70] = True
        self.assertEqual(local_iou(prev, prev.copy(), (50, 50), 20), 1.0)
        moved = np.zeros_like(prev); moved[30:70, 60:100] = True  # pulled 30 px to the right
        self.assertLess(local_iou(prev, moved, (50, 50), 20), 0.5)
        # window clipped at the image corner, no sheet in either mask there → counts as "did not change"
        self.assertEqual(local_iou(prev, prev.copy(), (2, 2), 5), 1.0)

    def test_failures_in_a_row_stop_progress_resets(self):
        st = RetryState(max_fails=3, max_attempts=10)
        st.failed((0.1, -0.3), "missed")
        st.failed((0.2, -0.3), "no plan")
        self.assertIsNone(st.gave_up())
        st.progress()
        self.assertEqual(st.fails, 0)
        self.assertEqual(st.exclude_arg(), "0.1,-0.3;0.2,-0.3")  # failed spots stay excluded after progress
        for _ in range(3):
            st.failed(None, "dry check blocked")
        self.assertIn("3 failures", st.gave_up())

    def test_attempt_budget(self):
        st = RetryState(max_fails=3, max_attempts=2)
        st.attempts = 2
        self.assertIn("max-attempts", st.gave_up())


PULL_DATA = os.path.join(os.path.dirname(__file__), "data", "station_pull_20261210")
BITE_UV = (385.1, 160.2)  # the 19:17 bite (pick.json grasp_uv), full-image pixels


def load_cap(name):
    """A 240 x 240 crop of a 12-10 station picture: colour, depth [m], tarp mask, crop offset, fx, tarp px in frame."""
    z = np.load(os.path.join(PULL_DATA, f"cap_{name}.npz"))
    return z["color"], z["depth_mm"].astype(np.float32) / 1000.0, z["mask"], z["offset"], float(z["fx"]), int(z["inside_px"])


def judge(a, b):
    ca, da, ma, off, fx, ia = load_cap(a)
    cb, db, mb, _, _, ib = load_cap(b)
    uv = (BITE_UV[0] - off[0], BITE_UV[1] - off[1])
    ch = surface_change(ca, da, cb, db, ma | mb, uv, fx)
    return ch, pull_moved(ch, ia, ib)


class SurfaceChangeTest(unittest.TestCase):
    """S6c: the judge must see a pull inside a tarp that fills the camera's view (12-10 19:17 read "missed")."""

    def test_the_19_17_pull_reads_moved(self):
        ch, moved = judge("191710", "191917")
        self.assertTrue(moved)
        self.assertGreater(ch["depth"], 0.8)        # measured 0.93
        self.assertGreater(ch["colour"], 0.15)      # measured 0.24
        self.assertEqual(ch["r_px"], 54)            # ±7.5 cm at 0.85 m

    def test_no_arm_move_reads_missed(self):
        ch, moved = judge("191611", "191710")       # 19:16 → 19:17: dry round, nothing moved
        self.assertFalse(moved)
        self.assertLess(ch["changed"], 0.05)

    def test_same_picture_and_no_tarp(self):
        c, d, m, *_ = load_cap("191710")
        self.assertEqual(surface_change(c, d, c, d, m, (120, 120), 605.0)["changed"], 0.0)
        empty = np.zeros_like(m)
        self.assertEqual(surface_change(c, d, c, d, empty, (120, 120), 605.0)["changed"], 0.0)

    def test_less_tarp_in_the_frame_counts_as_moved(self):
        still = {"changed": 0.0}
        self.assertTrue(pull_moved(still, 100_000, 96_000))
        self.assertFalse(pull_moved(still, 100_000, 99_000))


if __name__ == "__main__":
    unittest.main()
