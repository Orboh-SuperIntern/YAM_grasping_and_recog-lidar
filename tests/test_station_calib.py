"""Pre-run sync + calibration check (grasp/tools/station_calib.py, grasp/lidar_armcal.py, grasp/arm_model.py, 12-18):
the LiDAR found from its points on the arm, the camera's marker check and refit, the clock check, the empty-table
check, and the saved calibration poses. Synthetic data; moves nothing."""
import os
import unittest

import numpy as np

try:
    import pinocchio  # noqa: F401
    HAVE_PIN = True
except ImportError:
    HAVE_PIN = False

from grasp.tools import station_calib as sc


def rot(axis, deg):
    from scipy.spatial.transform import Rotation as Rot
    a = np.asarray(axis, float)
    return Rot.from_rotvec(np.radians(deg) * a / np.linalg.norm(a)).as_matrix()


def T_of(R, t):
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = t
    return T


# a LiDAR like the station's: near-right corner of the table, 45 cm up, looking at the arm
T_TRUE = T_of(rot([0.2, -0.1, 1.0], 140.0), [0.506, -0.65, 0.446])
POSES_DEG = [[-100, 60, 60, 0, 0, 0], [-80, 90, 90, -20, 0, 0], [-110, 40, 30, 20, 0, 10],
             [-90, 120, 110, -40, 0, -10], [-75, 70, 50, 10, 0, 0], [-120, 100, 80, -10, 0, 5]]


def to_lidar(B, T):
    return (B - T[:3, 3]) @ T[:3, :3]


@unittest.skipUnless(HAVE_PIN, "pinocchio (the Orin's venv)")
class ArmFit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from grasp.arm_model import ArmModel
        cls.m = ArmModel()
        rng = np.random.default_rng(3)
        cls.models, cls.scans = [], []
        for q in POSES_DEG:
            P, N, _ = cls.m.points(np.radians(q))
            cls.models.append((P, N))
            keep = rng.random(len(P)) < 0.6                     # the LiDAR sees part of the arm
            B = P[keep] + rng.normal(0, 0.003, (keep.sum(), 3))
            # table points around, away from the arm
            g = rng.uniform([-0.6, -1.0], [0.8, 0.6], (3000, 2))
            g = g[np.linalg.norm(g - P[:, :2].mean(0), axis=1) > 0.4]
            Tb = np.c_[g, rng.normal(0, 0.002, len(g)) - 0.30]
            cls.scans.append(to_lidar(np.vstack([B, Tb]), T_TRUE))
        cls.table = (np.array([0, 0, 1.0]), 0.30)              # table at z = -0.30, the poses above it

    def test_mesh_points_cover_every_link(self):
        P, N, L = self.m.points(np.radians(POSES_DEG[0]))
        self.assertEqual(set(L.tolist()), set(range(len(self.m.links))))
        np.testing.assert_allclose(np.linalg.norm(N, axis=1), 1.0, atol=1e-6)
        self.assertIn("link4", self.m.links)

    def test_small_bump_is_recovered(self):
        from grasp import lidar_armcal as lac
        start = T_of(rot([0.3, 0.5, 1.0], 1.5), [0.012, -0.009, 0.006]) @ T_TRUE
        f = lac.fit(self.scans, self.models, start, table=self.table)
        d = np.linalg.inv(f.T_base_lidar) @ T_TRUE
        self.assertTrue(f.ok, f.lines())
        self.assertLess(lac.turn_deg(d), 0.2)
        self.assertLess(np.linalg.norm(d[:3, 3]), 0.002)
        self.assertEqual(f.n_poses, len(POSES_DEG))

    def test_too_big_a_move_is_refused(self):
        from grasp import lidar_armcal as lac
        start = T_of(rot([0, 0, 1.0], 9.0), [0.06, 0.04, 0.0]) @ T_TRUE
        f = lac.fit(self.scans, self.models, start, table=self.table)
        self.assertFalse(f.ok)

    def test_too_few_points_is_refused(self):
        from grasp import lidar_armcal as lac
        few = [s[:: max(1, len(s) // 30)] for s in self.scans]
        f = lac.fit(few, self.models, T_TRUE, table=None)
        self.assertFalse(f.ok)
        self.assertTrue(any("only" in r for r in f.reasons), f.reasons)


class Level(unittest.TestCase):
    def test_tilt_and_height_recovered_heading_kept(self):
        from grasp import lidar_armcal as lac
        rng = np.random.default_rng(4)
        table = (np.array([0, 0, 1.0]), 0.0)
        B = np.c_[rng.uniform(-0.6, 0.8, (20000, 2)), rng.normal(0, 0.003, 20000)]
        B = B[np.linalg.norm(B[:, :2], axis=1) < 0.95]
        heap = np.c_[rng.uniform(0.1, 0.3, (3000, 2)), rng.uniform(0.03, 0.2, 3000)]   # a tarp heap: not table
        L = to_lidar(np.vstack([B, heap]), T_TRUE)
        start = T_of(rot([1, 0.4, 0], 1.2), [0, 0, 0.015]) @ T_TRUE          # tilted 1.2 deg, 15 mm high
        T, info = lac.level_to_table(L, start, table)
        self.assertTrue(info["ok"])
        self.assertAlmostEqual(info["tilt_deg"], 1.2, delta=0.15)
        h = (L @ T[:3, :3].T + T[:3, 3])[: len(B)] @ table[0]
        self.assertLess(abs(np.median(h)), 0.001)
        up_true = T_TRUE[:3, :3].T @ table[0]; up_new = T[:3, :3].T @ table[0]
        self.assertLess(np.degrees(np.arccos(np.clip(up_true @ up_new, -1, 1))), 0.1)


class Camera(unittest.TestCase):
    def test_verdicts(self):
        self.assertEqual(sc.camera_verdict(np.full(6, 0.003)), "ok")
        self.assertEqual(sc.camera_verdict(np.full(6, 0.012)), "refit")
        self.assertEqual(sc.camera_verdict(np.full(6, 0.030)), "fail")
        self.assertEqual(sc.camera_verdict(np.full(3, 0.002)), "fail")      # too few markers seen
        self.assertEqual(sc.camera_verdict(np.r_[np.full(5, 0.003), 0.012]), "refit")  # one far off

    def test_refit_recovers_a_small_camera_move(self):
        rng = np.random.default_rng(0)
        T_cam = T_of(rot([1, 0.2, 0.1], 120), [0.3, -0.7, 0.9])
        P_pred = rng.uniform([-0.1, -0.5, 0.1], [0.4, 0.0, 0.4], (6, 3))
        P_cam = to_lidar(P_pred, T_cam) + rng.normal(0, 0.0007, (6, 3))
        start = T_of(rot([0, 1, 0.3], 0.8), [0.008, -0.006, 0.004]) @ T_cam
        T, rms = sc.refit_camera(start, P_cam, P_pred)
        self.assertLess(rms, 0.002)
        self.assertLess(np.linalg.norm(T[:3, 3] - T_cam[:3, 3]), 0.003)


class Clock(unittest.TestCase):
    NOW = 1797566361.8

    def st(self, age=0.04, lag=0.12):
        return {"n_scans": 20, "last_stamp": self.NOW - age, "lag_s": lag}

    def test_locked(self):
        ok, line = sc.clock_check(self.st(), "Locked", self.NOW)
        self.assertTrue(ok, line)

    def test_unlocked_or_days_off(self):
        self.assertFalse(sc.clock_check(self.st(), "UnLock", self.NOW)[0])
        self.assertFalse(sc.clock_check(self.st(age=231360.0), "Locked", self.NOW)[0])   # 12-18 morning
        self.assertFalse(sc.clock_check({"n_scans": 0}, "Locked", self.NOW)[0])
        self.assertFalse(sc.clock_check(self.st(lag=1.5), "Locked", self.NOW)[0])


class EmptyTable(unittest.TestCase):
    poly = np.array([[0.0, -0.6], [0.5, -0.6], [0.5, -0.1], [0.0, -0.1]])
    table = (np.array([0, 0, 1.0]), 0.0)

    def test_polygon(self):
        inside = sc.in_polygon(np.array([[0.25, -0.35], [0.6, -0.35], [-0.1, -0.2]]), self.poly)
        self.assertEqual(inside.tolist(), [True, False, False])

    def test_bare_and_covered(self):
        rng = np.random.default_rng(1)
        flat = np.c_[rng.uniform([0, -0.6], [0.5, -0.1], (40000, 2)), rng.normal(0, 0.003, 40000)]
        self.assertLess(sc.table_cover(flat, self.poly, self.table), 0.01)
        heap = np.c_[rng.uniform([0, -0.6], [0.25, -0.1], (40000, 2)), rng.uniform(0.04, 0.2, 40000)]
        c = sc.table_cover(np.vstack([flat, heap]), self.poly, self.table)
        self.assertGreater(c, 0.4)
        self.assertLess(c, 0.6)


class FreePoses(unittest.TestCase):
    table = (np.array([0, 0, 1.0]), 0.0)

    def test_tarp_near_the_arm_blocks_the_pose(self):
        rng = np.random.default_rng(2)
        arm_pose = np.c_[rng.uniform(0.0, 0.1, (500, 2)), rng.uniform(0.20, 0.40, 500)]   # the arm up in the air
        arm_rest = np.c_[rng.uniform(-0.05, 0.05, (300, 2)) + [0, 0.4], rng.uniform(0.0, 0.1, 300)]
        table = np.c_[rng.uniform(-0.5, 0.5, (5000, 2)), rng.normal(0, 0.003, 5000)]
        flat_tarp = np.c_[rng.uniform(-0.1, 0.2, (3000, 2)), rng.uniform(0.0, 0.01, 3000)]
        heap = np.c_[rng.uniform(0.0, 0.1, (400, 2)), rng.uniform(0.12, 0.17, 400)]     # 3-8 cm under the arm
        scan = np.vstack([table, flat_tarp, arm_rest])
        self.assertEqual(sc.pose_obstacles(scan, arm_pose, arm_rest, self.table), 0)      # flat tarp, own arm: free
        self.assertGreater(sc.pose_obstacles(np.vstack([scan, heap]), arm_pose, arm_rest, self.table),
                           sc.FREE_MAX_POINTS)


@unittest.skipUnless(HAVE_PIN and os.path.exists(sc.POSES), "calib_poses.json and pinocchio")
class SavedPoses(unittest.TestCase):
    def test_every_move_passes_the_checks(self):
        sc.check_moves(sc.jload(sc.POSES))

    @unittest.skipUnless(os.path.exists(sc.HE_POSES), "handeye_poses.json")
    def test_handeye_route_passes_the_checks(self):
        p = sc.jload(sc.HE_POSES)
        sc.check_moves(p)
        self.assertEqual(sorted(k for k in sc.route(p) if k != "rest"), list(range(len(p["q_deg"]))))
        self.assertGreaterEqual(len(p["q_deg"]), sc.HE_MIN)


if __name__ == "__main__":
    unittest.main()
