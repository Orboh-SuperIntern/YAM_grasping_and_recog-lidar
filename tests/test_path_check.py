"""grasp/path_check.py: the swept-path check against a live camera + LiDAR height grid. Moves no motor.

    PYTHONPATH=. python -m unittest tests.test_path_check -v
"""
from __future__ import annotations

import os
import tempfile
import types
import unittest

import numpy as np

try:
    import pinocchio  # noqa: F401
    HAVE_PIN = True
except ImportError:
    HAVE_PIN = False

from grasp import path_check as pc

N, D = np.array([0.0, 0.0, 1.0]), 0.0   # table plane z = 0 in the base frame


def grid(fused: np.ndarray, lo=(0.0, 0.0), cell: float = 0.01, lidar_ok: bool = True) -> pc.HeightGrid:
    return pc.HeightGrid(np.array(lo, float), cell, fused.shape, fused.astype(float), N, D, lidar_ok)


class FootprintTest(unittest.TestCase):
    def test_cells_under_the_points(self):
        g = grid(np.full((5, 5), np.nan))
        P = np.array([[0.025, 0.025, 0.0], [0.045, 0.005, 0.0]])
        cells = pc.footprint(g, P)
        self.assertEqual(cells, {2 * 5 + 2, 0 * 5 + 4})

    def test_dilate_grows_by_n_cells_and_clips_to_the_grid(self):
        g = grid(np.full((3, 3), np.nan))
        cells = pc.footprint(g, np.array([[0.005, 0.005, 0.0]]), dilate=1)  # corner cell (0, 0)
        self.assertEqual(cells, {0, 1, 3, 4})  # (0,0) (0,1) (1,0) (1,1): no negative / out-of-range neighbours

    def test_points_off_the_grid_are_dropped(self):
        g = grid(np.full((2, 2), np.nan))
        self.assertEqual(pc.footprint(g, np.array([[9.0, 9.0, 0.0]])), set())


class ObstacleNearTest(unittest.TestCase):
    def setUp(self):
        self.fused = np.full((5, 5), np.nan)
        self.fused[2, 2] = 0.05   # a 5 cm obstacle under cell (row 2, col 2)
        self.g = grid(self.fused)

    def test_an_obstacle_within_clearance_of_the_point_is_flagged(self):
        P = np.array([[0.025, 0.025, 0.06]])   # 1 cm above a 5 cm obstacle
        hit = pc.obstacle_near(self.g, P, clearance=0.03)
        self.assertIsNotNone(hit)
        xy, h_obs, h_pt = hit
        self.assertAlmostEqual(h_obs, 0.05)
        self.assertAlmostEqual(h_pt, 0.06)

    def test_the_same_obstacle_well_clear_of_a_higher_point_is_not_flagged(self):
        P = np.array([[0.025, 0.025, 0.10]])   # 5 cm above it: more than the 3 cm clearance
        self.assertIsNone(pc.obstacle_near(self.g, P, clearance=0.03))

    def test_a_cell_with_no_live_data_never_blocks(self):
        P = np.array([[0.005, 0.005, 0.0]])   # cell (0, 0): fused is NaN there
        self.assertIsNone(pc.obstacle_near(self.g, P, clearance=1.0))

    def test_ignored_cells_are_skipped(self):
        P = np.array([[0.025, 0.025, 0.06]])
        ignore = pc.footprint(self.g, P)
        self.assertIsNone(pc.obstacle_near(self.g, P, clearance=0.03, ignore=ignore))

    def test_worst_of_several_points_is_returned(self):
        fused = self.fused.copy()
        fused[0, 0] = 0.095   # a smaller margin (0.5 cm) than cell (2, 2)'s (1 cm): the worse one
        g = grid(fused)
        P = np.array([[0.025, 0.025, 0.06], [0.005, 0.005, 0.10]])
        hit = pc.obstacle_near(g, P, clearance=0.03)
        self.assertAlmostEqual(hit[1], 0.095)


class SaveLoadTest(unittest.TestCase):
    def test_round_trip_matches_the_view(self):
        view = types.SimpleNamespace(lo=np.array([0.1, -0.2]), cell=0.01, shape=(4, 6),
                                     f={"fused": np.full((4, 6), 0.02)}, n_t=N, d_t=D, lidar_ok=True)
        with tempfile.TemporaryDirectory() as d:
            pc.save(view, d)
            self.assertTrue(os.path.isfile(os.path.join(d, pc.GRID_FILE)))
            g = pc.load(d)
            np.testing.assert_allclose(g.lo, view.lo)
            self.assertEqual(g.shape, view.shape)
            np.testing.assert_allclose(g.fused, view.f["fused"])
            self.assertTrue(g.lidar_ok)

    def test_missing_file_loads_as_none(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertIsNone(pc.load(d))


@unittest.skipUnless(HAVE_PIN, "pinocchio not installed")
class ArmMaskTest(unittest.TestCase):
    """2026-12-18: the arm's own gripper, in frame at GRASP_REST, must not be saved as a live obstacle."""

    def view(self):
        shape = (40, 40)
        return types.SimpleNamespace(lo=np.array([-0.4, -0.4]), cell=0.02, shape=shape,
                                     f={"fused": np.full(shape, 0.05)}, n_t=N, d_t=D, lidar_ok=True)

    def test_mask_arm_clears_cells_under_the_resting_arm(self):
        with tempfile.TemporaryDirectory() as d:
            pc.save(self.view(), d, mask_arm=True)
            g = pc.load(d)
        self.assertTrue(np.any(np.isnan(g.fused)), "no cell was cleared under the resting arm")

    def test_mask_arm_off_by_default_leaves_the_grid_untouched(self):
        with tempfile.TemporaryDirectory() as d:
            pc.save(self.view(), d)
            g = pc.load(d)
        self.assertFalse(np.any(np.isnan(g.fused)))


@unittest.skipUnless(HAVE_PIN, "pinocchio not installed")
class SweptObstacleTest(unittest.TestCase):
    """Against the real YamIK: an obstacle away from where the move is going blocks it; one at the destination
    itself (the grasp / touch target) does not."""

    @classmethod
    def setUpClass(cls):
        from ik.yam_ik import YamIK
        cls.ik = YamIK()
        cls.qa = np.radians([0.0, 40.0, 40.0, 0.0, -80.0, 0.0])
        cls.qb = np.radians([20.0, 40.0, 40.0, 0.0, -80.0, 0.0])
        if not (cls.ik.within_limits(cls.qa) and cls.ik.within_limits(cls.qb)):
            raise unittest.SkipTest("the test joint angles are out of this IK's limits")

    def grid_from_points(self, P: np.ndarray, h: float, shape=(60, 60), lo=(-0.3, -0.6), cell=0.01):
        fused = np.full(shape, np.nan)
        idx, ok = pc.lf.cell_index(P[:, :2], np.array(lo, float), shape, cell)
        fused.flat[idx] = h
        return grid(fused, lo=lo, cell=cell)

    def test_an_obstacle_under_the_sweep_but_not_at_either_end_blocks(self):
        from grasp.plan import arm_points
        mid = self.qa + (self.qb - self.qa) * 0.5
        g = self.grid_from_points(arm_points(self.ik, mid), h=0.5)   # a 50 cm obstacle: unmissable
        hit = pc.swept_obstacle(g, self.ik, self.qa, self.qb, clearance=0.03)
        self.assertIsNotNone(hit)

    def test_an_obstacle_only_at_the_destination_is_the_target_not_a_stray_obstacle(self):
        from grasp.plan import arm_points
        g = self.grid_from_points(arm_points(self.ik, self.qb), h=0.5)
        self.assertIsNone(pc.swept_obstacle(g, self.ik, self.qa, self.qb, clearance=0.03))

    def test_check_segment_blocks_on_a_live_obstacle_and_reports_why(self):
        from grasp.plan import arm_points
        from grasp.run_grasp import Blocked, check_segment
        mid = self.qa + (self.qb - self.qa) * 0.5
        g = self.grid_from_points(arm_points(self.ik, mid), h=0.5)
        with self.assertRaises(Blocked) as cm:
            check_segment(self.ik, self.qa, self.qb, N, D, 0.02, [], "test segment", grid=g)
        self.assertIn("live obstacle", str(cm.exception))

    def test_check_segment_passes_with_no_grid_or_a_clear_one(self):
        from grasp.run_grasp import check_segment
        check_segment(self.ik, self.qa, self.qb, N, D, 0.02, [], "test segment", grid=None)
        clear = grid(np.full((10, 10), np.nan))
        check_segment(self.ik, self.qa, self.qb, N, D, 0.02, [], "test segment", grid=clear)


if __name__ == "__main__":
    unittest.main()
