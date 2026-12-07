"""grasp/sheet_frame.py: outside check, pull side, the frame on the table, the way out (no camera, no robot).

    PYTHONPATH=. ~/work/recog/.venv/bin/python -m unittest tests.test_sheet_frame -q
"""
import unittest

import numpy as np

from grasp import sheet_frame

CFG = {"polygon_px": [[200, 100], [440, 100], [440, 380], [200, 380]], "band_px": 10}


class SheetFrameTest(unittest.TestCase):
    def test_outside_check(self):
        m = np.zeros((480, 640), bool)
        m[150:250, 250:350] = True  # inside
        self.assertEqual(sheet_frame.is_outside(m, 500, CFG), (False, 100 * 100))
        m[:] = False
        m[150:250, 10:150] = True  # left of the frame
        self.assertEqual(sheet_frame.is_outside(m, 500, CFG), (True, 0))
        m[150:250, 150:205] = True  # now lying over the left tape → not outside
        self.assertFalse(sheet_frame.is_outside(m, 100, CFG)[0])

    def test_band_is_on_the_outline(self):
        b = sheet_frame.band_mask((480, 640), CFG)
        self.assertTrue(b[240, 205])      # left tape, 6 px inside the outer edge
        self.assertFalse(b[240, 320])     # middle of the frame
        self.assertFalse(b[240, 100])     # outside

    def test_pull_towards_the_nearest_side(self):
        m = np.zeros((480, 640), bool)
        m[200:300, 210:260] = True  # near the left tape
        self.assertEqual(sheet_frame.choose_pull(m, ("left", "right"), CFG), "left")
        m[:] = False
        m[200:300, 380:430] = True  # near the right tape
        self.assertEqual(sheet_frame.choose_pull(m, ("left", "right"), CFG), "right")

    def test_exit_distance(self):
        sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
        self.assertAlmostEqual(sheet_frame.exit_distance(sq, np.array([0.2, 0.5]), np.array([1.0, 0.0])), 0.8)
        self.assertAlmostEqual(sheet_frame.exit_distance(sq, np.array([0.2, 0.5]), np.array([-1.0, 0.0])), 0.2)
        self.assertEqual(sheet_frame.exit_distance(sq, np.array([2.0, 0.5]), np.array([1.0, 0.0])), 0.0)

    def test_polygon_on_table_straight_down(self):
        # camera 1 m above the table looking straight down (camera z = -base z), f = 500 px, centre (320, 240)
        K = np.array([[500.0, 0, 320], [0, 500.0, 240], [0, 0, 1]])
        T = np.eye(4)
        T[:3, :3] = np.diag([1.0, -1.0, -1.0])
        T[2, 3] = 1.0
        xy = sheet_frame.polygon_on_table(K, T, 0.0, CFG)
        # pixel (440, 100): 120 px right, 140 px up of centre → x = +0.24 m, y = +0.28 m (image up = base +y here)
        np.testing.assert_allclose(xy[1], [0.24, 0.28], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
