"""The sheet retry policy: fold choice with excluded spots (sheet_snap.py), judging the last grasp by the mask, and when
grasp/tools/sheet_loop.py gives up (no camera, no robot).

    PYTHONPATH=. ~/work/recog/.venv/bin/python -m unittest tests.test_sheet_loop -q
"""
import unittest

import numpy as np

from grasp.tools.sheet_loop import RetryState, local_iou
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


if __name__ == "__main__":
    unittest.main()
