"""grasp/lidar_pose.py on a made-up room and table (no LiDAR, no camera). LiDAR plan, robust to bumps (12-10, Sun).

    PYTHONPATH=. ~/work/recog/.venv/bin/python -m unittest tests.test_lidar_pose -q      # needs open3d, scipy
"""
import importlib.util
import os
import tempfile
import unittest

import numpy as np

from grasp import lidar_calib as lc
from grasp import lidar_fuse as lf

try:
    from tests.test_lidar_track import AREA, T_CAL, room, rot, scan
except ImportError:                                  # unittest discover -s tests
    from test_lidar_track import AREA, T_CAL, room, rot, scan

HAS_DEPS = all(importlib.util.find_spec(m) is not None for m in ("open3d", "scipy"))
CELL = 0.01
LO, SHAPE = lf.grid_for(np.array([AREA[0], [AREA[1][0], AREA[0][1]], AREA[1], [AREA[0][0], AREA[1][1]]]), CELL, pad=0.0)
UP = np.array([0, 0, 9.81])


def table_patch(step=0.004):
    """The table under the work area, dense like a 1 s snapshot (several points per 1 cm cell)."""
    X, Y = np.meshgrid(np.arange(AREA[0][0], AREA[1][0], step), np.arange(AREA[0][1], AREA[1][1], step))
    return np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)


def camera_grids():
    """What the camera sees: a flat table at height 0 over the whole work area."""
    cam_med = np.zeros(SHAPE)
    return cam_med, np.ones(SHAPE, bool)


def lidar(T_true, rng, room_too=True):
    pts = np.vstack([room(), table_patch()]) if room_too else table_patch()
    return scan(T_true, pts, rng, noise=0.003), T_true[:3, :3].T @ UP


@unittest.skipUnless(HAS_DEPS, "needs open3d and scipy")
class PoseTest(unittest.TestCase):
    def estimate(self, L, g, **kw):
        from grasp import lidar_pose as lp
        cam_med, flat = camera_grids()
        return lp.estimate(L, g, T_CAL, kw.pop("ref", None), cam_med, flat, LO, CELL, np.array([0, 0, 1.0]), 0.0,
                           AREA, **kw)

    def test_camera_check_passes_the_right_pose_and_catches_a_wrong_height(self):
        from grasp import lidar_pose as lp
        rng = np.random.default_rng(0)
        L, _ = lidar(T_CAL, rng, room_too=False)
        cam_med, flat = camera_grids()
        ok = lp.camera_check(T_CAL, L, cam_med, flat, LO, CELL, np.array([0, 0, 1.0]), 0.0)
        self.assertTrue(ok["ok"])
        self.assertLess(abs(ok["offset_mm"]), 1.0)
        high = lp.camera_check(T_CAL @ lc.rt(np.eye(3), [0, 0, -0.02]), L, cam_med, flat, LO, CELL,
                               np.array([0, 0, 1.0]), 0.0)          # LiDAR placed 2 cm too high (dome down: -z)
        self.assertFalse(high["ok"])
        self.assertIn("offset", high["why"])
        few = lp.camera_check(T_CAL, L, cam_med, np.zeros(SHAPE, bool), LO, CELL, np.array([0, 0, 1.0]), 0.0)
        self.assertIsNone(few["ok"])

    def test_a_bump_is_corrected_from_the_calibration_scan(self):
        rng = np.random.default_rng(1)
        ref_L, ref_g = lidar(T_CAL, rng)
        T_now = T_CAL @ lc.rt(rot("y", 2.0) @ rot("x", -1.0) @ rot("z", 1.5), [0.004, -0.003, 0.002])
        L, g = lidar(T_now, rng)
        p = self.estimate(L, g, ref={"points": ref_L, "gravity": ref_g})
        self.assertEqual((p.status, p.source), ("ok", "calibration scan"))
        D = np.linalg.inv(T_now) @ p.T_base_lidar
        self.assertLess(np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1))), 0.05)
        self.assertTrue(p.check["ok"])

    def test_the_last_good_scan_takes_over_when_the_calibration_scan_no_longer_lines_up(self):
        rng = np.random.default_rng(2)
        T_last = T_CAL @ lc.rt(rot("y", 1.0), [0.002, 0, 0])
        last_L, last_g = lidar(T_last, rng)
        T_now = T_last @ lc.rt(rot("x", 1.5) @ rot("z", -1.0), [0, 0.003, 0])
        L, g = lidar(T_now, rng)
        gone = {"points": scan(T_CAL, room()[:200], rng), "gravity": T_CAL[:3, :3].T @ UP}   # the room changed
        last = {"points": last_L, "gravity": last_g, "T_base_lidar": T_last, "chain": 0}
        p = self.estimate(L, g, ref=gone, last_good=last)
        self.assertEqual((p.status, p.source, p.chain), ("ok", "last good scan", 1))
        D = np.linalg.inv(T_now) @ p.T_base_lidar
        self.assertLess(np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1))), 0.05)
        self.assertIn("calibration scan", p.tried[0])

    def test_as_is_needs_the_imu_and_the_camera(self):
        rng = np.random.default_rng(3)
        ref = {"points": scan(T_CAL, room()[:200], rng), "gravity": T_CAL[:3, :3].T @ UP}   # no room alignment
        L, g = lidar(T_CAL, rng)                                    # not moved
        self.assertEqual(self.estimate(L, g, ref=ref).source, "calibration as is")
        p = self.estimate(L, np.full(3, np.nan), ref=ref)          # no IMU: not confirmed
        self.assertFalse(p.ok)
        self.assertIn("no IMU", " ".join(p.tried))
        T_now = T_CAL @ lc.rt(rot("x", 2.0), [0, 0, 0])             # tilted 2 deg, room not recognisable
        L2, g2 = lidar(T_now, rng)
        p = self.estimate(L2, g2, ref=ref)
        self.assertFalse(p.ok)
        self.assertIn("IMU tilted", " ".join(p.tried))
        self.assertIn("recalibrate", " ".join(p.lines()))

    def test_last_good_is_saved_only_after_a_confirmed_room_alignment(self):
        from grasp import lidar_pose as lp
        rng = np.random.default_rng(4)
        ref_L, ref_g = lidar(T_CAL, rng)
        T_now = T_CAL @ lc.rt(rot("y", 1.0), [0.002, 0, 0])
        L, g = lidar(T_now, rng)
        good = self.estimate(L, g, ref={"points": ref_L, "gravity": ref_g})
        as_is = lp.Pose(T_CAL, "ok", "calibration as is", None, {"ok": True}, 0, [])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "lidar_track", "last_good.npz")
            self.assertFalse(lp.save_last_good(as_is, L, g, "cap", path))
            self.assertIsNone(lp.load_last_good(path))
            self.assertTrue(lp.save_last_good(good, L, g, "cap", path))
            z = lp.load_last_good(path)
            np.testing.assert_allclose(z["T_base_lidar"], good.T_base_lidar)
            self.assertEqual((z["chain"], z["capture"]), (0, "cap"))
            self.assertLess(len(z["points"]), len(L))                # thinned to 1 cm


if __name__ == "__main__":
    unittest.main()
