"""grasp/lidar_fuse.py + grasp/tools/lidar_overlay.py on made-up data (no LiDAR, no camera). LiDAR plan step P2.

    PYTHONPATH=. ~/work/recog/.venv/bin/python -m unittest tests.test_lidar_fuse -q
"""
import importlib.util
import json
import os
import tempfile
import unittest

import numpy as np

from grasp import lidar_fuse as lf

HAS_CV2 = importlib.util.find_spec("cv2") is not None
REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
nan = np.nan


def stats(n, top, bottom=None, value=None) -> lf.CellStats:
    n = np.array([n])
    top = np.array([top], float)
    bottom = top if bottom is None else np.array([bottom], float)
    value = np.full(n.shape, nan) if value is None else np.array([value], float)
    return lf.CellStats(n, top, bottom, value)


class CellStatsTest(unittest.TestCase):
    def test_count_top_bottom_value_per_cell(self):
        p = np.array([[0.005, 0.005, 0], [0.006, 0.004, 0], [0.015, 0.005, 0], [0.5, 0.5, 0]])  # last is off the grid
        h = np.array([0.1, 0.3, 0.2, 9.0])
        s = lf.cell_stats(p, h, np.zeros(2), (1, 2), 0.01, values=np.array([10.0, 30.0, 5.0, 1.0]))
        np.testing.assert_array_equal(s.n, [[2, 1]])
        np.testing.assert_allclose(s.top, [[0.3, 0.2]])
        np.testing.assert_allclose(s.bottom, [[0.1, 0.2]])
        np.testing.assert_allclose(s.value, [[20.0, 5.0]])

    def test_empty_cells_are_nan(self):
        s = lf.cell_stats(np.array([[0.005, 0.005, 0]]), np.array([0.1]), np.zeros(2), (1, 2), 0.01)
        self.assertTrue(np.isnan(s.top[0, 1]) and np.isnan(s.bottom[0, 1]) and np.isnan(s.value[0, 0]))


class FuseTest(unittest.TestCase):
    def setUp(self):
        # cells: agree / camera hole / LiDAR 5 cm higher / LiDAR sees 6 cm under the camera's top
        self.cam = stats([1, 0, 1, 1], [0.0, nan, 0.0, 0.0])
        self.lid = stats([1, 1, 1, 1], [0.005, 0.05, 0.05, 0.0], [0.0, 0.05, 0.05, -0.06], [10, 50, 50, 10])
        self.f = lf.fuse(self.cam, self.lid)

    def test_camera_first_lidar_fills_holes(self):
        np.testing.assert_allclose(self.f["fused"], [[0.0, 0.05, 0.0, 0.0]])
        np.testing.assert_array_equal(self.f["source"], [[lf.CAMERA, lf.LIDAR_FILL, lf.CAMERA, lf.CAMERA]])

    def test_flags(self):
        np.testing.assert_array_equal(self.f["higher"], [[False, False, True, False]])
        np.testing.assert_array_equal(self.f["under"], [[False, False, False, True]])
        np.testing.assert_array_equal(self.f["both"], [[True, False, True, True]])

    def test_summary(self):
        s = lf.summary(self.cam, self.lid, self.f, np.ones((1, 4), bool))
        self.assertEqual(s["camera_holes_pct"], 25.0)
        self.assertEqual(s["lidar_fills_of_holes_pct"], 100.0)
        self.assertEqual(s["raised_filled_by_lidar_cells"], 1)
        self.assertEqual((s["lidar_higher_cells"], s["lidar_under_cells"]), (1, 1))
        self.assertEqual(s["intensity_raised_median"], 50.0)


class NearHollowTest(unittest.TestCase):
    """Short-range cut, on-table counts and the "hollow" flag (12-10 scene 4a3: a tarp roof open toward the LiDAR)."""

    def test_far_from_lidar_is_horizontal(self):
        lidar = np.array([0.5, -0.65, 0.45])
        p = np.array([[0.7, -0.65, 0.0], [0.5, -0.34, 0.3], [0.81, -0.65, 0.0]])    # 0.20, 0.31, 0.31 m away
        np.testing.assert_array_equal(lf.far_from_lidar(p, lidar), [False, True, True])

    def test_low_count(self):
        p = np.array([[0.005, 0.005, 0]] * 3 + [[0.015, 0.005, 0]] * 2)
        h = np.array([0.0, 0.01, 0.05, 0.0, 0.10])
        np.testing.assert_array_equal(lf.low_count(p, h, np.zeros(2), (1, 2), 0.01), [[2, 1]])

    def roof(self):
        """10 x 10 cells: the camera sees a roof at 14 cm over rows/cols 2-7 (nothing lower there), table elsewhere."""
        top = np.zeros((10, 10))
        bottom = np.zeros((10, 10))
        top[2:8, 2:8] = 0.14
        bottom[2:8, 2:8] = 0.13
        bottom[6, 3] = 0.0                       # here the camera also sees the table: not hollow (nor next to it)
        return lf.CellStats(np.full((10, 10), 50), top, bottom, np.full((10, 10), nan))

    def test_hollow_only_inside_a_surface_the_camera_sees_alone(self):
        cam = self.roof()
        low = np.zeros((10, 10), int)
        low[4, 3:7] = 5                          # LiDAR on the table under the roof
        low[2, 2] = 5                            # ... at the roof's edge (table beside an object): inset drops it
        low[0, 0] = 5                            # bare table
        low[3, 6] = 2                            # too few points
        h = lf.hollow(cam, low)
        self.assertEqual(sorted(zip(*np.nonzero(h))), [(4, 3), (4, 4), (4, 5), (4, 6)])
        low[6, 3] = 5
        self.assertFalse(lf.hollow(cam, low)[6, 3])

    def test_fuse_and_summary_count_hollow_and_skip_it_in_the_median_agreement(self):
        cam = self.roof()
        bottom = cam.top - 0.005
        bottom[4, 3:7] = 0.0                     # under the roof the LiDAR reaches the table
        lid = lf.CellStats(np.full((10, 10), 20), cam.top + 0.005, bottom, np.full((10, 10), 10.0))
        low = np.zeros((10, 10), int)
        low[4, 3:7] = 5
        f = lf.fuse(cam, lid, lid_low_n=low)
        cam_med = cam.top.copy()
        lid_med = cam.top + 0.004
        lid_med[4, 3:7] = 0.07                   # half way between the roof and the table: left out
        s = lf.summary(cam, lid, f, np.ones((10, 10), bool), cam_med=cam_med, lid_med=lid_med)
        self.assertEqual(s["lidar_hollow_cells"], 4)
        self.assertAlmostEqual(s["agree_cell_median_mm"], 4.0)
        self.assertNotIn("agree_cell_median_mm", lf.summary(cam, lid, f, np.ones((10, 10), bool)))


class MedianMotionTest(unittest.TestCase):
    def test_cell_median_ignores_one_high_point(self):
        p = np.array([[0.005, 0.005, 0]] * 5 + [[0.015, 0.005, 0]] * 2)
        h = np.array([0.0, 0.001, 0.002, 0.003, 0.05, 0.1, 0.1])
        m = lf.cell_median(p, h, np.zeros(2), (1, 2), 0.01)
        self.assertAlmostEqual(m[0, 0], 0.002)
        self.assertTrue(np.isnan(m[0, 1]))                 # 2 points < min_n

    def test_scene_motion(self):
        a = np.zeros((2, 5))
        b = a.copy()
        b[0, :2] = 0.03                                    # 2 of 10 cells sank / rose by 3 cm
        r = lf.scene_motion(a, b, np.ones((2, 5), bool))
        self.assertEqual((r["cells"], r["moved_pct"], r["median_mm"]), (10, 20.0, 0.0))


class DisplayTest(unittest.TestCase):
    def test_turn_puts_the_viewing_direction_up(self):
        for axis, k in (((1, 0, -1), 0), ((0, 1, -1), -1), ((-1, 0, -1), 2), ((0, -1, -1), 1)):
            T = np.eye(4)
            T[:3, 2] = np.array(axis) / np.linalg.norm(axis)
            self.assertEqual(lf.display_turn(T), k, axis)
            g = np.zeros((5, 7))                       # rows = y, cols = x
            far = np.array(axis[:2])                   # the cell furthest along the viewing direction
            g[2 + far[1] * 2, 3 + far[0] * 3] = 1
            r, _ = np.argwhere(lf.to_display(g, k))[0]
            self.assertEqual(r, 0, axis)               # ... is in the top row of the picture

    def test_unturned_picture_has_x_up_y_left(self):
        g = np.zeros((3, 4))
        g[1, 3] = 1          # max x
        g[2, 0] = 2          # max y
        im = lf.to_display(g)
        self.assertEqual(tuple(np.argwhere(im == 1)[0]), (0, 1))
        self.assertEqual(np.argwhere(im == 2)[0][1], 0)


def dump(obj, path):
    with open(path, "w") as f:
        json.dump(obj, f)


def read(path):
    with open(path) as f:
        return json.load(f)


def rot_x(deg):
    a = np.radians(deg)
    return np.array([[1, 0, 0], [0, np.cos(a), -np.sin(a)], [0, np.sin(a), np.cos(a)]])


@unittest.skipUnless(HAS_CV2, "needs cv2")
class OverlayToolTest(unittest.TestCase):
    """The whole tool on a made-up capture: table + one box, a hole in the camera's depth over the box."""

    def make(self, tmp, T_true, T_calib):
        """A capture folder (camera + LiDAR seen from T_true) and a calibration file saying T_calib."""
        import cv2

        from grasp import lidar_calib as lc
        from grasp import sheet_frame

        T_bc = np.array(read(os.path.join(REPO, "grasp", "config", "T_base_cam.json"))["T_base_cam"])
        K = np.array([[615.0, 0, 320], [0, 615.0, 240], [0, 0, 1]])
        poly = sheet_frame.polygon_on_table(K, T_bc, 0.0)
        bx, by = poly.mean(0)
        box = (bx - 0.05, bx + 0.05, by - 0.05, by + 0.05, 0.08)

        # camera depth: each pixel's ray cut with the box top, else the table (sides are not seen from above)
        u, v = np.meshgrid(np.arange(640), np.arange(480))
        rays = np.linalg.inv(K) @ np.stack([u.ravel(), v.ravel(), np.ones(u.size)])
        d = T_bc[:3, :3] @ rays
        t = T_bc[:3, 3:4]
        s_top = (box[4] - t[2]) / d[2]
        top = t + d * s_top
        on_box = (top[0] > box[0]) & (top[0] < box[1]) & (top[1] > box[2]) & (top[1] < box[3])
        depth = np.where(on_box, s_top, (0.0 - t[2]) / d[2]).reshape(480, 640).astype(np.float32)
        hole = on_box.reshape(480, 640) & (v < np.median(v[on_box.reshape(480, 640)]))
        depth[hole] = 0                                   # the camera misses half the box top

        # LiDAR: table + box top + box sides in base, then into a LiDAR frame looking down from (0.5, -0.65, 0.45)
        g = np.arange(-0.6, 0.6, 0.005)          # dense like a 1 s snapshot (10 scans): >= 3 points per 1 cm cell
        X, Y = np.meshgrid(bx + g, by + g)
        tab = np.stack([X.ravel(), Y.ravel(), np.zeros(X.size)], 1)
        tab = tab[~((tab[:, 0] > box[0]) & (tab[:, 0] < box[1]) & (tab[:, 1] > box[2]) & (tab[:, 1] < box[3]))]
        q = np.arange(0.0, 0.1, 0.01) + 0.005
        bt = np.stack(np.meshgrid(box[0] + q, box[2] + q), -1).reshape(-1, 2)
        bt = np.column_stack([bt, np.full(len(bt), box[4])])
        hz = np.arange(0.01, box[4], 0.01)
        side = np.array([[box[0] + qq, box[2], z] for qq in q for z in hz])
        pts_b = np.vstack([tab, bt, side])
        inten = np.r_[np.full(len(tab), 10.0), np.full(len(bt) + len(side), 50.0)]
        L = lc.apply(np.linalg.inv(T_true), pts_b)
        src = os.path.join(tmp, "cap")
        os.makedirs(src)
        cv2.imwrite(os.path.join(src, "color.png"), np.full((480, 640, 3), 128, np.uint8))
        np.save(os.path.join(src, "depth.npy"), depth)
        dump({"K": K.tolist()}, os.path.join(src, "intrinsics.json"))
        dump({"T_base_cam": T_bc.tolist(), "camera_frames": 1}, os.path.join(src, "meta.json"))
        up = np.array([0, 0, 9.81])                       # the IMU's specific force at rest (base frame)
        np.savez(os.path.join(src, "lidar.npz"), points=L.astype(np.float32), intensity=inten.astype(np.float32),
                 gravity=T_true[:3, :3].T @ up)
        calib = os.path.join(tmp, "calib.json")
        dump({"T_base_lidar": T_calib.tolist()}, calib)
        np.savez(os.path.join(tmp, "ref.npz"), points=lc.apply(np.linalg.inv(T_calib), pts_b).astype(np.float32),
                 gravity=T_calib[:3, :3].T @ up)          # the scan saved with the calibration
        return src, calib

    def test_runs_on_a_saved_capture_and_leaves_it_unchanged(self):
        from grasp import lidar_calib as lc
        from grasp.tools import lidar_overlay

        T_bl = lc.rt(rot_x(180.0), [0.5, -0.65, 0.45])
        with tempfile.TemporaryDirectory() as tmp:
            src, calib = self.make(tmp, T_bl, T_bl)
            out = os.path.join(tmp, "view")
            before = sorted(os.listdir(src))

            rc = lidar_overlay.main(["--cap", src, "--out", out, "--calib", calib, "--no-last-good", "--no-track",
                                     "--ref", os.path.join(tmp, "ref.npz")])

            self.assertEqual(rc, 0)
            self.assertEqual(sorted(os.listdir(src)), before)
            for f in ("overlay.png", "topdown.png", "fused.npz", "summary.json"):
                self.assertTrue(os.path.isfile(os.path.join(out, f)), f)
            s = read(os.path.join(out, "summary.json"))
            self.assertLess(s["agree_median_mm"], 3.0)
            self.assertGreater(s["lidar_fills_of_holes_pct"], 90.0)
            self.assertGreater(s["raised_filled_by_lidar_cells"], 10)
            self.assertGreater(s["intensity_raised_median"], s["intensity_table_median"])
            self.assertLess(s["table_tilt_deg"], 0.1)
            self.assertEqual(s["lidar_hollow_cells"], 0)            # a solid box is not hollow, not even at its edges
            self.assertTrue(s["lidar_ok"])                   # not moved: the IMU and the camera confirm it
            self.assertEqual(s["pose"]["source"], "calibration as is")
            self.assertTrue(s["pose"]["check"]["ok"])
            self.assertLess(abs(s["pose"]["check"]["offset_mm"]), 2.0)
            z = np.load(os.path.join(out, "fused.npz"))
            self.assertIn("hollow", z.files)
            self.assertTrue(bool(z["lidar_ok"]))

    def test_a_lidar_moved_without_a_way_to_correct_it_is_left_out(self):
        """No room alignment, and the LiDAR tilted 2 deg since the calibration: the IMU refuses "as is", and the
        merged view is the camera alone."""
        from grasp import lidar_calib as lc
        from grasp.tools import lidar_overlay

        T_cal = lc.rt(rot_x(180.0), [0.5, -0.65, 0.45])
        T_now = T_cal @ lc.rt(rot_x(2.0), [0, 0, 0])
        with tempfile.TemporaryDirectory() as tmp:
            src, calib = self.make(tmp, T_now, T_cal)
            out = os.path.join(tmp, "view")
            self.assertEqual(lidar_overlay.main(["--cap", src, "--out", out, "--calib", calib, "--no-last-good",
                                                 "--no-track", "--ref", os.path.join(tmp, "ref.npz")]), 0)
            s = read(os.path.join(out, "summary.json"))
            self.assertFalse(s["lidar_ok"])
            self.assertEqual(s["pose"]["status"], "refused")
            self.assertIn("IMU tilted 2.00 deg", " ".join(s["pose"]["tried"]))
            self.assertEqual(s["lidar_fills_of_holes_pct"], 0.0)     # camera only
            z = np.load(os.path.join(out, "fused.npz"))
            self.assertEqual(int(z["lidar_n"].sum()), 0)
            self.assertFalse(bool(z["lidar_ok"]))


if __name__ == "__main__":
    unittest.main()
