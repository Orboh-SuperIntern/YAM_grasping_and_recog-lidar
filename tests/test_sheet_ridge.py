"""grasp/sheet_ridge.py (+ the cable finder and grids of grasp/tools/sheet_ridge.py) on made-up height maps. LiDAR plan
P3 (2026-12-10, Sun). Moves nothing, no camera.

    PYTHONPATH=. ~/work/recog/.venv/bin/python -m unittest tests.test_sheet_ridge -q      # needs scipy (+ cv2)
"""
import importlib.util
import unittest

import numpy as np

HAS_SCIPY = importlib.util.find_spec("scipy") is not None
HAS_CV2 = importlib.util.find_spec("cv2") is not None
CELL = 0.01
LO = np.array([0.10, -0.40])          # x 0.10..0.50, y -0.40..0.00 (base frame, the arm's base at the origin)
SHAPE = (40, 40)
XS = LO[0] + (np.arange(SHAPE[1]) + 0.5) * CELL
YS = LO[1] + (np.arange(SHAPE[0]) + 0.5) * CELL
X, Y = np.meshgrid(XS, YS)
FOLD_X = 0.305                        # a cell centre
PULL = np.array([-1.0, 0.0])


def fold(height=0.08, sigma=0.012):
    """A fold standing up along y at x = FOLD_X (two layers meeting at a peak), on a flat table."""
    return height * np.exp(-((X - FOLD_X) ** 2) / (2 * sigma ** 2))


def everywhere():
    return np.ones(SHAPE, bool)


@unittest.skipUnless(HAS_SCIPY, "needs scipy")
class RidgeTest(unittest.TestCase):
    def find(self, H, **kw):
        from grasp import sheet_ridge as sr
        return sr.find(sr.height_map(H), LO, CELL, everywhere(), everywhere(), PULL, **kw)

    def test_a_fold_is_found_and_pinched_across(self):
        from grasp import sheet_ridge as sr
        good, bad = self.find(fold())
        self.assertTrue(good, [b.veto for b in bad])
        r = good[0]
        self.assertAlmostEqual(r.xy[0], FOLD_X, delta=0.006)
        self.assertGreater(abs(r.across[0]), 0.98)                  # jaws close across the fold (along x)
        self.assertAlmostEqual(r.height, 0.08, delta=0.003)
        self.assertEqual(r.tip_h, sr.TIP_H)
        self.assertLess(r.width, sr.MAX_WIDTH)
        self.assertGreaterEqual(r.score, 0.5)
        self.assertEqual(r.veto, "")

    def test_a_sheet_over_a_box_is_not_a_fold(self):
        H = 0.08 * np.clip(1 - (np.abs(X - FOLD_X) - 0.025) / 0.01, 0, 1)  # 5 cm flat top, steep sides: narrow enough
        good, bad = self.find(H)
        self.assertEqual(good, [])
        self.assertTrue(any(b.veto.startswith("flat top") for b in bad), [b.veto for b in bad])

    def test_a_fold_beside_something_taller_is_left_alone(self):
        for gap, why in ((0.045, "the fingers would land"), (0.066, "the gripper's body")):
            good, bad = self.find(fold() + np.where(X > FOLD_X + gap, 0.10, 0.0))    # a 10 cm wall beside it
            self.assertEqual(good, [], gap)
            self.assertTrue(any(b.veto.startswith(why) for b in bad), (gap, [b.veto for b in bad]))
        good, _ = self.find(fold() + np.where(X > FOLD_X + 0.09, 0.10, 0.0))          # clear of the jaws
        self.assertTrue(good)

    def test_a_lone_spike_is_dropped_but_a_sharp_crest_kept(self):
        from grasp import sheet_ridge as sr
        H = np.zeros(SHAPE)
        H[10, 10] = 0.13                                            # flying pixels / the resting gripper's fingertip
        H[:, 30] = 0.06
        H[:, 29] = H[:, 31] = 0.03                                  # a crest one cell wide: two neighbours along it
        D = sr.despike(H)
        self.assertTrue(np.isnan(D[10, 10]))
        np.testing.assert_array_equal(D[:, 29:32], H[:, 29:32])
        spike = np.zeros(SHAPE)
        spike[20, 20] = 0.13
        self.assertEqual(self.find(spike)[0], [])

    def test_the_edge_of_a_raised_sheet_is_not_a_fold(self):
        H = np.where(X > FOLD_X, 0.10, 0.0) + fold(0.02, 0.008)      # a 10 cm plateau with a lip at its edge
        good, bad = self.find(H)
        self.assertEqual(good, [])
        self.assertTrue(any(b.veto.startswith("too wide") for b in bad))

    def test_a_cable_across_the_fold_keeps_the_jaws_away(self):
        from grasp import sheet_ridge as sr
        foreign = np.zeros(SHAPE, int)
        cable_row = 20
        foreign[cable_row, :] = 40                                  # a cable lying across the fold
        good, bad = self.find(fold(), foreign=foreign)
        cable_y = YS[cable_row]
        self.assertTrue(good)
        for r in good:
            self.assertGreater(abs(r.xy[1] - cable_y), sr.FOOT_ALONG)
        self.assertTrue(any(b.veto.startswith("not only sheet") for b in bad))

    def test_a_tall_mound_needs_the_lidar_to_see_it_hollow(self):
        from grasp import sheet_ridge as sr
        H = fold(0.12, 0.04)                                        # broad: the tips must go up to ~8 cm
        good, bad = self.find(H)
        self.assertEqual(good, [])
        self.assertTrue(any(b.veto.startswith("a mound") for b in bad))
        hints = {"hollow": np.abs(X - FOLD_X) < 0.03, "solid": np.zeros(SHAPE, bool), "higher": np.zeros(SHAPE, bool)}
        good, bad = self.find(H, hints=hints)
        self.assertTrue(good, [b.veto for b in bad])
        self.assertGreater(good[0].tip_h, sr.TIP_H + sr.MAX_RAISE)
        self.assertGreater(good[0].hollow, 0)

    def test_nothing_under_lets_a_tall_fold_be_pinched_high_unless_the_lidar_sees_it_solid(self):
        from grasp import sheet_ridge as sr
        H = fold(0.12, 0.04)                                        # 12-10 scene A: lifted by hand, wide near the table
        good, bad = self.find(H, nothing_under=True)                # the operator's word, no LiDAR
        self.assertTrue(good, [b.veto for b in bad])
        self.assertGreater(good[0].tip_h, sr.TIP_H + sr.MAX_RAISE)
        self.assertLessEqual(good[0].width, sr.MAX_WIDTH)
        self.assertAlmostEqual(good[0].xy[0], FOLD_X, delta=0.006)
        self.assertGreater(sr.score(good[0], nothing_under=True), sr.score(good[0]))  # raised tips not marked down
        solid ={"hollow": np.zeros(SHAPE, bool), "solid": np.abs(X - FOLD_X) < 0.03, "higher": np.zeros(SHAPE, bool)}
        good, bad = self.find(H, hints=solid, nothing_under=True)   # ... but the LiDAR sees something under it
        self.assertEqual(good, [])
        self.assertTrue(any(b.veto.startswith("a mound with something solid") for b in bad))
        box = 0.08 * np.clip(1 - (np.abs(X - FOLD_X) - 0.025) / 0.01, 0, 1)  # a flat top is still a drape
        good, bad = self.find(box, nothing_under=True)
        self.assertEqual(good, [])
        self.assertTrue(any(b.veto.startswith("flat top") for b in bad), [b.veto for b in bad])

    def test_grasp_poses_put_the_lowest_fingertip_corner_at_the_tip_height(self):
        from grasp import gripper as grip
        from grasp import sheet_ridge as sr
        from grasp.plan import tip_corners
        r = self.find(fold())[0][0]
        Ts, S = sr.grasp_poses(r, np.array([0, 0, 1.0]), 0.0, grip.TIP, corners=tip_corners)
        self.assertTrue(np.all(np.diff(S) <= 1e-12))                # best first
        T = Ts[0]                                                   # straight down, on the ridge point
        np.testing.assert_allclose(T[:3, 2], [0, 0, -1], atol=1e-9)
        self.assertGreater(abs(T[:3, 0] @ np.r_[r.across, 0]), 0.999)
        for T in Ts:
            self.assertAlmostEqual(float(tip_corners(T)[:, 2].min()), r.tip_h, delta=1e-9)
            np.testing.assert_allclose(T[:3, :3] @ T[:3, :3].T, np.eye(3), atol=1e-9)
        tilt = np.degrees(np.arccos(np.clip(-Ts[:, 2, 2], -1, 1)))
        self.assertGreater(tilt.max(), 40)                          # tilted ones for the arm's far reach

    def test_sheet_heights_leave_out_what_is_not_sheet(self):
        from grasp import sheet_ridge as sr
        rng = np.random.default_rng(0)

        def cell_pts(c, r, h, n=20):
            xy = np.stack([LO[0] + (c + rng.random(n)) * CELL, LO[1] + (r + rng.random(n)) * CELL], 1)
            return xy, np.full(n, h)
        parts = [cell_pts(5, 5, 0.05) + (True,), cell_pts(6, 5, 0.15) + (False,), cell_pts(7, 5, 0.002) + (False,)]
        xy = np.vstack([p[0] for p in parts])
        h = np.concatenate([p[1] for p in parts])
        on = np.concatenate([np.full(len(p[1]), p[2]) for p in parts])
        med, n = sr.sheet_heights(h, xy, on, LO, SHAPE, CELL)
        self.assertAlmostEqual(med[5, 5], 0.05)                     # sheet
        self.assertTrue(np.isnan(med[5, 6]))                        # the gripper over the sheet: unknown
        self.assertAlmostEqual(med[5, 7], 0.002)                    # table, sheet or not
        self.assertEqual(n[5, 6], 20)
        lid = np.full(SHAPE, 0.09)
        H = sr.height_map(med, lid, n)
        self.assertTrue(np.isnan(H[5, 6]))                          # the camera saw something there: no LiDAR fill
        self.assertAlmostEqual(H[0, 0], 0.09)                       # the camera saw nothing: the LiDAR's
        foreign = sr.foreign_grid(xy, h, ~on, LO, SHAPE, CELL)
        self.assertEqual((foreign[5, 6], foreign[5, 7], foreign[5, 5]), (20, 0, 0))
        self.assertEqual(sr.footprint_sum(foreign, LO, CELL, np.array([XS[6], YS[5]]), np.array([1.0, 0.0])), 20)


@unittest.skipUnless(HAS_CV2, "needs cv2")
class CableTest(unittest.TestCase):
    def test_a_thin_dark_line_is_a_cable_a_small_dark_blob_is_not(self):
        import cv2

        from grasp.tools.sheet_ridge import thin_dark_lines
        rng = np.random.default_rng(1)
        hsv = np.zeros((240, 320, 3), np.uint8)
        hsv[..., 0] = 105                                           # tarp blue
        hsv[..., 1] = rng.integers(150, 230, hsv.shape[:2])
        hsv[..., 2] = rng.integers(130, 190, hsv.shape[:2])
        line = np.zeros(hsv.shape[:2], bool)
        cv2.line(line.view(np.uint8), (30, 20), (280, 200), 1, 4)
        hsv[..., 2][line] = 70
        hsv[100:106, 40:46, 2] = 60                                 # a small dark spot (an eyelet's shadow)
        found = thin_dark_lines(cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR))
        self.assertGreater(found[line].mean(), 0.8)
        self.assertFalse(found[100:106, 40:46].any())
        self.assertLess((found & ~line).sum(), 0.2 * line.sum())


if __name__ == "__main__":
    unittest.main()
