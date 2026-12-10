"""grasp/lidar_track.py on a made-up room (no LiDAR). LiDAR plan step P2.

    PYTHONPATH=. ~/work/recog/.venv/bin/python -m unittest tests.test_lidar_track -q      # needs open3d
"""
import importlib.util
import unittest

import numpy as np

from grasp import lidar_calib as lc

HAS_O3D = importlib.util.find_spec("open3d") is not None


def rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])}[axis]


def plane(c, u, v, su, sv, step):
    a, b = np.meshgrid(np.arange(-su / 2, su / 2, step), np.arange(-sv / 2, sv / 2, step))
    return np.asarray(c) + a.reshape(-1, 1) * np.asarray(u) + b.reshape(-1, 1) * np.asarray(v)


def room(step=0.03):
    """Base frame: table top z = 0 around the work area, floor, walls, a cupboard and a second desk."""
    x, y, z = np.eye(3)
    parts = [plane([0.1, -0.3, 0], x, y, 1.6, 1.2, step),                # table
             plane([0.3, -0.3, -0.73], x, y, 4.0, 4.0, step),            # floor
             plane([0.3, 1.5, 0.3], x, z, 4.0, 2.0, step),               # walls
             plane([0.3, -2.1, 0.3], x, z, 4.0, 2.0, step),
             plane([-1.7, -0.3, 0.3], y, z, 3.6, 2.0, step),
             plane([2.3, -0.3, 0.3], y, z, 3.6, 2.0, step),
             plane([-1.2, 0.8, 0.5], x, y, 0.6, 0.4, step), plane([-1.2, 0.6, 0.0], x, z, 0.6, 1.0, step),   # cupboard
             plane([1.4, -1.4, 0.05], x, y, 0.8, 0.6, step)]             # second desk, a little higher
    return np.vstack(parts)


def tarp(step=0.01):
    """A crumpled bump in the work area (changes between scans)."""
    g = np.arange(-0.2, 0.2, step)
    X, Y = np.meshgrid(g, g)
    return np.stack([0.1 + X.ravel(), -0.35 + Y.ravel(), 0.06 * np.exp(-(X.ravel() ** 2 + Y.ravel() ** 2) / 0.01)], 1)


T_CAL = lc.rt(rot("x", 180.0) @ rot("z", 20.0), [0.5, -0.65, 0.45])     # dome down, like the 12-10 fixture
AREA = (np.array([-0.3, -0.6]), np.array([0.5, -0.1]))


def scan(T_base_lidar, pts, rng, noise=0.008):
    p = lc.apply(np.linalg.inv(T_base_lidar), pts)
    return p + p / np.linalg.norm(p, axis=1, keepdims=True) * rng.normal(0, noise, (len(p), 1))


@unittest.skipUnless(HAS_O3D, "needs open3d")
class TrackTest(unittest.TestCase):
    def test_recovers_a_3_degree_creep_and_ignores_the_work_area(self):
        from grasp.lidar_track import track
        rng = np.random.default_rng(0)
        ref = scan(T_CAL, room(), rng)
        dT = lc.rt(rot("y", 2.5) @ rot("x", -1.2) @ rot("z", 1.0), [0.003, -0.002, 0.001])
        T_now = T_CAL @ dT
        now = scan(T_now, np.vstack([room(), tarp()]), rng)
        r = track(ref, now, T_CAL, AREA)
        D = np.linalg.inv(T_now) @ r["T_base_lidar"]
        ang = np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1)))
        self.assertLess(ang, 0.05)
        self.assertLess(np.linalg.norm(D[:3, 3]), 0.002)
        self.assertAlmostEqual(r["turn_deg"], 2.9, delta=0.2)
        self.assertGreater(r["fitness"], 0.8)

    def test_a_big_move_is_refused(self):
        from grasp.lidar_track import TrackError, track
        rng = np.random.default_rng(1)
        ref = scan(T_CAL, room(), rng)
        now = scan(T_CAL @ lc.rt(rot("x", 25.0) @ rot("z", 30.0), [0.2, 0.1, 0]), room(), rng)
        with self.assertRaises(TrackError):
            track(ref, now, T_CAL, AREA)

    def test_imu_confirms_a_low_fitness_match_and_refuses_one_it_contradicts(self):
        from grasp import lidar_track as lt
        rng = np.random.default_rng(2)
        ref = scan(T_CAL, room(), rng)
        T_now = T_CAL @ lc.rt(rot("y", 2.0) @ rot("x", 1.5), [0.002, 0.001, 0.0])
        now = scan(T_now, np.vstack([room(), tarp()]), rng)
        up = np.array([0, 0, 9.81])                                   # specific force at rest, base frame
        g_ref, g_now = T_CAL[:3, :3].T @ up, T_now[:3, :3].T @ up
        keep = lt.MIN_FITNESS
        try:
            lt.MIN_FITNESS = 0.999                                    # the share alone would refuse it ...
            with self.assertRaises(lt.TrackError):
                lt.track(ref, now, T_CAL, AREA)
            r = lt.track(ref, now, T_CAL, AREA, ref_gravity=g_ref, now_gravity=g_now)   # ... the IMU confirms it
            self.assertLess(r["imu_err_deg"], 0.1)
            bad = rot("x", 1.0) @ g_now                               # an IMU 1 deg off what the room says
            with self.assertRaisesRegex(lt.TrackError, "IMU"):
                lt.track(ref, now, T_CAL, AREA, ref_gravity=g_ref, now_gravity=bad)
        finally:
            lt.MIN_FITNESS = keep

    def test_a_bigger_bump_is_recovered_from_the_imu_start(self):
        """7 deg and 1 cm (Sun, 12-10: bumps up to about 10 deg are corrected automatically)."""
        from grasp.lidar_track import track
        rng = np.random.default_rng(3)
        ref = scan(T_CAL, room(), rng)
        T_now = T_CAL @ lc.rt(rot("x", 5.0) @ rot("y", -4.0) @ rot("z", 2.0), [0.008, -0.005, 0.004])
        now = scan(T_now, np.vstack([room(), tarp()]), rng)
        up = np.array([0, 0, 9.81])
        r = track(ref, now, T_CAL, AREA, ref_gravity=T_CAL[:3, :3].T @ up, now_gravity=T_now[:3, :3].T @ up)
        D = np.linalg.inv(T_now) @ r["T_base_lidar"]
        self.assertLess(np.degrees(np.arccos(np.clip((np.trace(D[:3, :3]) - 1) / 2, -1, 1))), 0.05)
        self.assertLess(np.linalg.norm(D[:3, 3]), 0.002)
        self.assertLess(r["imu_err_deg"], 0.05)

    def test_gravity_rotation(self):
        from grasp.lidar_track import gravity_rotation
        rng = np.random.default_rng(4)
        for _ in range(5):
            a, b = rng.normal(size=3), rng.normal(size=3)
            R = gravity_rotation(b, a)
            np.testing.assert_allclose(R @ (a / np.linalg.norm(a)), b / np.linalg.norm(b), atol=1e-9)
            np.testing.assert_allclose(R @ R.T, np.eye(3), atol=1e-9)
        np.testing.assert_allclose(gravity_rotation([0, 0, 9.8], [0, 0, 9.7]), np.eye(3), atol=1e-12)
        self.assertIsNone(gravity_rotation(None, [0, 0, 1.0]))
        self.assertIsNone(gravity_rotation([0, 0, 1.0], [np.nan] * 3))

    def test_imu_tilt_error(self):
        from grasp.lidar_track import imu_tilt_error
        g = np.array([0, 0, 9.8])
        self.assertAlmostEqual(imu_tilt_error(lc.rt(rot("z", 30.0), [0, 0, 0]), g, g), 0.0, places=6)   # yaw: no tilt
        self.assertAlmostEqual(imu_tilt_error(np.eye(4), g, rot("x", 2.0) @ g), 2.0, places=6)
        self.assertAlmostEqual(imu_tilt_error(lc.rt(rot("x", 2.0), [0, 0, 0]), g, rot("x", -2.0) @ g), 0.0, places=6)
        self.assertIsNone(imu_tilt_error(np.eye(4), None, g))
        self.assertIsNone(imu_tilt_error(np.eye(4), g, [np.nan] * 3))

    def test_static_points_leave_out_the_work_area_and_the_arm(self):
        from grasp.lidar_track import static_points
        pts = np.array([[0.1, -0.35, 0.02], [0.0, 0.1, 0.1], [-1.2, 0.8, 0.5], [0.4, -0.5, 0.9]])
        keep = static_points(lc.apply(np.linalg.inv(T_CAL), pts), T_CAL, AREA)
        kept_b = lc.apply(T_CAL, keep)
        # work area (low) and arm dropped; cupboard and the point high over the work area kept
        np.testing.assert_allclose(sorted(kept_b[:, 2]), [0.5, 0.9], atol=1e-9)


if __name__ == "__main__":
    unittest.main()
