"""grasp/lidar_calib.py + lidar_calib_checks.py on synthetic scenes (no LiDAR, no camera).

    PYTHONPATH=. ~/work/recog/.venv/bin/python -m unittest tests.test_lidar_calib -q      # needs open3d for ICP
"""
import importlib.util
import unittest
from unittest import mock

import numpy as np

from grasp import lidar_calib as lc
from grasp import lidar_calib_checks as chk

HAS_O3D = importlib.util.find_spec("open3d") is not None
CAM_POS = np.array([-0.04, -0.63, 0.73])
LIDAR_POS = np.array([0.45, -0.75, 0.585])


def rot(axis: str, deg: float) -> np.ndarray:
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
            "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


def T_TRUE() -> np.ndarray:
    """A pose like the real mount: dome tilted ~60 deg, looking across the table."""
    return lc.rt(rot("z", 37.0) @ rot("x", -121.0) @ rot("y", 3.0), LIDAR_POS)


def patch(c, u, v, su, sv, step):
    """Points on the rectangle c + a u + b v, |a| <= su/2, |b| <= sv/2, with outward normal u x v."""
    a, b = np.meshgrid(np.arange(-su / 2, su / 2, step), np.arange(-sv / 2, sv / 2, step))
    p = c + a.reshape(-1, 1) * u + b.reshape(-1, 1) * v
    return p, np.tile(np.cross(u, v), (len(p), 1))


def box(cx, cy, sx, sy, h, yaw_deg, step):
    R = rot("z", yaw_deg)
    ex, ey, ez = R[:, 0], R[:, 1], np.array([0, 0, 1.0])
    c = np.array([cx, cy, 0.0])
    faces = [patch(c + ez * h, ex, ey, sx, sy, step)]
    for d, u, s1 in ((ex, ey, sy), (-ex, -ey, sy), (ey, -ex, sx), (-ey, ex, sx)):
        size_d = sx if d @ ex != 0 else sy
        faces.append(patch(c + d * size_d / 2 + ez * h / 2, u, ez, s1, h, step))
    return np.vstack([f[0] for f in faces]), np.vstack([f[1] for f in faces])


def cylinder(cx, cy, r, h, step):
    th = np.arange(0, 2 * np.pi, step / r)
    z = np.arange(0, h, step)
    T, Z = np.meshgrid(th, z)
    side = np.stack([cx + r * np.cos(T.ravel()), cy + r * np.sin(T.ravel()), Z.ravel()], 1)
    n_side = np.stack([np.cos(T.ravel()), np.sin(T.ravel()), np.zeros(T.size)], 1)
    rr, tt = np.meshgrid(np.arange(0, r, step), th)
    top = np.stack([cx + rr.ravel() * np.cos(tt.ravel()), cy + rr.ravel() * np.sin(tt.ravel()), np.full(rr.size, h)], 1)
    return np.vstack([side, top]), np.vstack([n_side, np.tile([0, 0, 1.0], (len(top), 1))])


def scene(step, table, with_objects=True, clutter=False):
    """Surface points + normals of the base-frame scene (table at z = 0)."""
    parts = [patch(np.array([np.mean(table[:2]), np.mean(table[2:]), 0.0]), np.array([1.0, 0, 0]),
                   np.array([0, 1.0, 0]), table[1] - table[0], table[3] - table[2], step)]
    if with_objects:
        parts += [box(-0.10, -0.37, 0.06, 0.09, 0.20, 10, step), box(0.31, -0.16, 0.09, 0.06, 0.22, 25, step),
                  box(0.31, -0.43, 0.11, 0.11, 0.12, -15, step), cylinder(0.09, -0.27, 0.02, 0.26, step)]
    if clutter:
        parts += [patch(np.array([0.2, -0.2, -0.73]), np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), 4.0, 4.0, 0.03),
                  patch(np.array([0.2, 1.6, 0.3]), np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), 4.0, 1.2, 0.02),
                  box(-0.9, 0.4, 0.4, 0.3, 0.35, 5, step), box(1.0, -1.1, 0.2, 0.5, 0.30, 0, step)]
    pts, nrm = np.vstack([p for p, _ in parts]), np.vstack([n for _, n in parts])
    on_table = (pts[:, 2] == 0) & (np.abs(nrm[:, 2] - 1) < 1e-9)
    keep = np.ones(len(pts), bool)
    for x, y, sx, sy in ((-0.10, -0.37, 0.06, 0.09), (0.31, -0.16, 0.09, 0.06), (0.31, -0.43, 0.11, 0.11),
                         (0.09, -0.27, 0.04, 0.04)):          # no table under the objects
        keep &= ~(on_table & (np.abs(pts[:, 0] - x) < sx / 2) & (np.abs(pts[:, 1] - y) < sy / 2))
    return pts[keep], nrm[keep]


def seen_from(pts, nrm, eye, noise, rng):
    """Points facing the eye (no occlusion), with range noise along the ray."""
    ray = pts - eye
    m = np.einsum("ij,ij->i", nrm, -ray) > 0
    p, r = pts[m], ray[m]
    return p + r / np.linalg.norm(r, axis=1, keepdims=True) * rng.normal(0, noise, (len(p), 1))


def camera_and_lidar(with_objects=True, seed=0):
    rng = np.random.default_rng(seed)
    cp, cn = scene(0.004, (-0.40, 0.50, -0.60, 0.05), with_objects)
    cam = seen_from(cp, cn, CAM_POS, 0.0015, rng)
    lp, ln = scene(0.006, (-1.0, 1.2, -1.2, 0.6), with_objects, clutter=True)
    lid_b = seen_from(lp, ln, LIDAR_POS, 0.008, rng)
    lid_b = np.vstack([lid_b, lid_b + rng.normal(0, 0.008, lid_b.shape)])       # a second "scan"
    T = T_TRUE()
    lid = lc.apply(np.linalg.inv(T), lid_b)
    up = T[:3, :3].T @ np.array([0, 0, 1.0]) + rng.normal(0, 0.002, 3)
    return cam, lid, up


@unittest.skipUnless(HAS_O3D, "needs open3d")
class CalibrateTest(unittest.TestCase):
    def test_recovers_the_known_pose(self):
        cam, lid, up = camera_and_lidar()
        r = lc.calibrate(cam, lid, up, CAM_POS)
        T, Tt = r["T_base_lidar"], T_TRUE()
        dR = Tt[:3, :3].T @ T[:3, :3]
        ang = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
        self.assertLess(np.linalg.norm(T[:3, 3] - Tt[:3, 3]), 0.002)
        self.assertLess(ang, 0.2)
        self.assertTrue(r["ok"], r["checks"])
        self.assertGreaterEqual(r["layout"]["matched"], 3)
        self.assertEqual(r["passes"], 2)                    # pass 2 re-levels on the shared table ...
        self.assertLess(r["levelling_fix_deg"], 0.5)        # ... which here is the plane pass 1 used already
        self.assertEqual(len(r["cylinders"]), 1)
        self.assertLess(r["cylinders"][0]["diff_m"], 0.004)

    def test_bare_table_is_refused(self):
        cam, lid, up = camera_and_lidar(with_objects=False)
        with self.assertRaises(lc.CalibrationError):
            lc.calibrate(cam, lid, up, CAM_POS)

    def test_prior_start_when_the_layout_match_fails(self):
        """The LiDAR was nudged (8 deg tilt, 1 cm) since the last calibration and the layout match finds nothing:
        starting from the old calibration re-levelled by the IMU still recovers the true pose."""
        cam, lid, up = camera_and_lidar()
        Tt = T_TRUE()
        T_old = Tt @ lc.rt(rot("x", 8.0), [0.01, 0.0, 0.0])
        with mock.patch.object(lc, "match_layout", return_value=None):
            r = lc.calibrate(cam, lid, up, CAM_POS, T_prior=T_old)
        T = r["T_base_lidar"]
        dR = Tt[:3, :3].T @ T[:3, :3]
        ang = np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1)))
        self.assertEqual(r["layout"]["source"], "prior")
        self.assertAlmostEqual(r["layout"]["tilt_change_deg"], 8.0, delta=0.5)
        self.assertLess(np.linalg.norm(T[:3, 3] - Tt[:3, 3]), 0.002)
        self.assertLess(ang, 0.2)
        self.assertTrue(r["ok"], r["checks"])

    def test_a_bigger_tilted_surface_above_the_table_is_passed_over(self):
        """12-10, LiDAR in the fixture: the biggest horizontal plane under it was a surface 5 cm above the table,
        5-7 deg tilted, and the table was the 2nd or 3rd. Every candidate is tried; the table's wins."""
        cam, lid, up = camera_and_lidar()
        orig = lc.horizontal_planes

        def with_a_wrong_first(p, up_, rng, below, *a, **kw):
            planes = orig(p, up_, rng, below, *a, **kw)
            if not below:
                return planes
            n, d, _ = planes[0]
            ax = np.cross(n, [1.0, 0, 0])
            ax /= np.linalg.norm(ax)
            n2 = np.cos(np.radians(5.0)) * n + np.sin(np.radians(5.0)) * ax
            return [(n2, d - 0.05, np.abs(p @ n2 + d - 0.05) < 0.015)] + planes

        with mock.patch.object(lc, "horizontal_planes", side_effect=with_a_wrong_first):
            r = lc.calibrate(cam, lid, up, CAM_POS)
        T, Tt = r["T_base_lidar"], T_TRUE()
        dR = Tt[:3, :3].T @ T[:3, :3]
        self.assertNotEqual(r["plane_rank"], 1)          # the table may come as several near-equal planes
        self.assertLess(np.linalg.norm(T[:3, 3] - Tt[:3, 3]), 0.002)
        self.assertLess(np.degrees(np.arccos(np.clip((np.trace(dR) - 1) / 2, -1, 1))), 0.2)
        self.assertTrue(r["ok"], r["checks"])

    def test_failed_layout_without_prior_is_refused(self):
        cam, lid, up = camera_and_lidar()
        with mock.patch.object(lc, "match_layout", return_value=None):
            with self.assertRaises(lc.CalibrationError):
                lc.calibrate(cam, lid, up, CAM_POS)


class PiecesTest(unittest.TestCase):
    def test_shared_table_ignores_a_bigger_tilted_surface_outside_the_camera_view(self):
        """12-10: the LiDAR's biggest "horizontal" plane blended desk tops across the room, 6.5 deg off the table
        under the objects. shared_table only looks where the camera sees the table, so it finds the real table."""
        rng = np.random.default_rng(3)
        cam_xy = np.column_stack([rng.uniform(-0.4, 0.5, 4000), rng.uniform(-0.6, 0.05, 4000)])
        mask = lc.table_mask(cam_xy)
        table = np.column_stack([rng.uniform(-0.4, 0.5, 20000), rng.uniform(-0.6, 0.05, 20000), rng.normal(0.008, 0.004, 20000)])
        far = np.column_stack([rng.uniform(-3.0, 3.0, 80000), rng.uniform(0.3, 3.0, 80000)])
        tilted = np.column_stack([far, 0.008 + np.tan(np.radians(6.5)) * (far[:, 1] - 0.3)])   # 4x the points, outside
        obj, _ = box(0.1, -0.3, 0.1, 0.1, 0.2, 0, 0.005)
        c, n, k = lc.shared_table(np.vstack([table, tilted, obj]), mask, 0.008, 0.22, rng)
        self.assertLess(np.degrees(np.arccos(n[2])), 0.3)
        self.assertAlmostEqual(c[2], 0.008, delta=0.002)
        self.assertGreater(k, 10000)
        self.assertIsNone(lc.shared_table(tilted[tilted[:, 1] > 1.0], mask, 0.008, 0.22, rng))

    def test_information_of_a_plane_leaves_yaw_and_xy_free(self):
        rng = np.random.default_rng(1)
        p = np.column_stack([rng.uniform(-0.5, 0.5, 2000), rng.uniform(-0.5, 0.5, 2000), np.zeros(2000)])
        inf = chk.information(p, p, np.tile([0, 0, 1.0], (2000, 1)), 0.01)
        self.assertLess(inf["ratio"], 1e-3)
        q, n = box(0.0, 0.0, 0.3, 0.2, 0.2, 20, 0.01)
        both = np.vstack([p, q]), np.vstack([np.tile([0, 0, 1.0], (2000, 1)), n])
        self.assertGreater(chk.information(both[0], both[0], both[1], 0.01)["ratio"], 1e-3)

    def test_match_layout_finds_yaw_and_shift_among_clutter(self):
        cam = [{"top": np.array([x, y, h]), "height": h}
               for x, y, h in ((-0.1, -0.37, 0.2), (0.31, -0.16, 0.22), (0.31, -0.43, 0.12), (0.09, -0.27, 0.26))]
        yaw, t = np.radians(-50.0), np.array([0.3, -0.8])
        R = lc.rot_z(-yaw)[:2, :2]
        lid = [{"top": np.r_[R @ (o["top"][:2] - t), o["height"]], "height": o["height"] + 0.01} for o in cam[:3]]
        lid += [{"top": np.array([1.2, 0.4, 0.3]), "height": 0.3}, {"top": np.array([-0.5, 0.9, 0.21]), "height": 0.21}]
        m = lc.match_layout(cam, lid)
        self.assertEqual(m["matched"], 3)
        self.assertAlmostEqual(m["yaw"], yaw, places=3)
        np.testing.assert_allclose(m["t"], t, atol=1e-3)

    def test_rot_between_stays_a_rotation_near_180_degrees(self):
        """12-10: the LiDAR dome straight down puts its table normal ~177 deg from base z; the old formula turned a
        1.7e-5 error in |a| into a 5 % stretch. Also exactly opposite and exactly equal directions."""
        z = np.array([0, 0, 1.0])
        for a in (rot("x", 177.0) @ z * 1.000017, rot("y", 179.9) @ z, -z, z, rot("x", 30.0) @ z):
            R = lc.rot_between(a, z)
            self.assertLess(np.abs(R.T @ R - np.eye(3)).max(), 1e-12)
            self.assertAlmostEqual(np.linalg.det(R), 1.0, places=12)
            self.assertLess(np.linalg.norm(R @ (a / np.linalg.norm(a)) - z), 1e-9)

    def test_level_puts_the_plane_at_table_height(self):
        n = rot("x", 30) @ np.array([0, 0, 1.0])
        p = np.array([0.3, -0.2, 0.0])
        d = -n @ (p + n * -0.0)                  # plane through p
        q = lc.apply(lc.level(n, d, 0.01), p[None])[0]
        self.assertAlmostEqual(q[2], 0.01, places=9)


if __name__ == "__main__":
    unittest.main()
