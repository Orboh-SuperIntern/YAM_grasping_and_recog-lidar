"""grasp/lidar.py: PointCloud2 parsing, the scan buffer, snapshot requests and the ZMQ wire (no ROS, no LiDAR).

    PYTHONPATH=. ~/work/recog/.venv/bin/python -m unittest tests.test_lidar_wire -q
"""
import socket
import threading
import time
import unittest
from types import SimpleNamespace

import numpy as np

from grasp import lidar


def free_tcp_address() -> str:
    """A localhost TCP address nobody is listening on right now."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return f"tcp://127.0.0.1:{s.getsockname()[1]}"


def fake_cloud(xyzi: np.ndarray, point_step: int = 16, with_intensity: bool = True):
    """PointCloud2-like fields + bytes for rows [x, y, z, intensity] (float32, rslidar_sdk XYZI layout)."""
    names = ["x", "y", "z"] + (["intensity"] if with_intensity else [])
    dt = np.dtype({"names": names, "formats": ["<f4"] * len(names), "offsets": [0, 4, 8, 12][:len(names)],
                   "itemsize": point_step})
    arr = np.zeros(len(xyzi), dt)
    for i, k in enumerate(names):
        arr[k] = xyzi[:, i]
    fields = [SimpleNamespace(name=k, offset=o, datatype=7, count=1) for k, o in zip(names, [0, 4, 8, 12])]
    return fields, arr.tobytes()


def filled_buffer(n: int = 30, rate: float = 10.0, t0: float = 1000.0, pts: int = 5) -> lidar.ScanBuffer:
    """A buffer with n scans at `rate`; scan i has points with x = i (so tests can tell scans apart)."""
    buf = lidar.ScanBuffer(keep_s=1.95)  # not exactly 2.0: keeps 20 scans whatever the float rounding
    for i in range(n):
        xyzi = np.zeros((pts, 4), np.float32)
        xyzi[:, 0] = i
        xyzi[:, 1] = np.arange(pts)
        xyzi[:, 3] = 7
        buf.add(t0 + i / rate, xyzi, "rslidar", arrival=t0 + i / rate + 0.12)
    return buf


class PointCloud2Test(unittest.TestCase):
    def test_parse_drops_no_return_points(self):
        rows = np.array([[1, 2, 3, 10], [np.nan, np.nan, np.nan, 0], [0, 0, 0, 0], [-1, 0.5, 2, 99]], np.float32)
        fields, data = fake_cloud(rows)
        out = lidar.pointcloud2_xyzi(fields, 16, data, len(rows))
        np.testing.assert_array_equal(out, rows[[0, 3]])
        self.assertEqual(out.dtype, np.float32)

    def test_padded_points_and_no_intensity(self):
        rows = np.array([[1, 2, 3, 0], [4, 5, 6, 0]], np.float32)
        fields, data = fake_cloud(rows, point_step=32, with_intensity=False)
        out = lidar.pointcloud2_xyzi(fields, 32, data, 2)
        np.testing.assert_array_equal(out, rows)

    def test_missing_axis_is_an_error(self):
        fields, data = fake_cloud(np.zeros((1, 4), np.float32))
        with self.assertRaises(ValueError):
            lidar.pointcloud2_xyzi([f for f in fields if f.name != "z"], 16, data, 1)


class BufferAndRequestTest(unittest.TestCase):
    def test_buffer_keeps_its_window(self):
        buf = filled_buffer(30)
        scans = buf.scans()
        self.assertEqual(len(scans), 20)                     # stamps 1001.0 .. 1002.9
        self.assertAlmostEqual(buf.rate_hz(), 10.0, places=6)
        st = buf.status(now=scans[-1].arrival + 0.05)
        self.assertEqual(st["n_scans"], 20)
        self.assertAlmostEqual(st["lag_s"], 0.12, places=6)
        self.assertAlmostEqual(st["age_s"], 0.05, places=6)
        self.assertEqual(st["points_per_scan"], 5)
        self.assertNotIn("gravity", st)                      # no IMU samples yet

    def test_status_gravity_from_the_last_second_of_imu(self):
        buf = filled_buffer(30)
        t_last = buf.scans()[-1].arrival
        buf.add_imu((9.0, 9.0, 9.0), arrival=t_last - 3.0)   # too old: dropped
        for k in range(200):                                 # 200 Hz, still LiDAR, "up" = +x
            buf.add_imu((9.81 + (0.02 if k % 2 else -0.02), 0.0, 0.0), arrival=t_last - 0.995 + k * 0.005)
        st = buf.status(now=t_last)
        np.testing.assert_allclose(st["gravity"], [9.81, 0.0, 0.0], atol=1e-6)
        self.assertEqual(st["imu_n"], 200)
        self.assertAlmostEqual(st["imu_shake"], 0.02, places=6)
        self.assertNotIn("gravity", buf.status(now=t_last + 5.0))   # stale samples are not reported

    def test_snapshot_takes_the_newest_seconds(self):
        rep = lidar.handle_request(filled_buffer(30), {"cmd": "snapshot", "seconds": 1.0})
        self.assertTrue(rep["ok"], rep)
        self.assertEqual(len(rep["stamps"]), 10)
        np.testing.assert_allclose(rep["stamps"], 1000.0 + np.arange(20, 30) / 10.0)
        self.assertEqual(rep["points"].shape, (50, 3))
        # scan index points back to the stamps: points of scan j have x = 20 + j
        np.testing.assert_array_equal(rep["points"][:, 0], 20 + rep["scan"].astype(np.float32))
        np.testing.assert_array_equal(rep["intensity"], np.full(50, 7, np.float32))

    def test_crop_and_min_stamp(self):
        rep = lidar.handle_request(filled_buffer(30), {"cmd": "snapshot", "seconds": 0.3, "min_stamp": 1002.0,
                                                       "crop": [0, 100, 1, 2, -1, 1]})
        self.assertTrue(rep["ok"], rep)
        np.testing.assert_allclose(rep["stamps"], [1002.7, 1002.8, 1002.9])
        self.assertEqual(sorted(set(rep["points"][:, 1].tolist())), [1.0, 2.0])   # y in [1, 2] only
        self.assertEqual(len(rep["points"]), 6)

    def test_waits_for_new_scans_then_times_out(self):
        buf = filled_buffer(30)
        t0 = time.monotonic()
        rep = lidar.handle_request(buf, {"cmd": "snapshot", "seconds": 0.1, "min_stamp": 2000.0, "wait_s": 0.2})
        self.assertFalse(rep["ok"])
        self.assertIn("only 0 of 1 scans", rep["error"])
        self.assertLess(time.monotonic() - t0, 1.0)

        threading.Timer(0.1, lambda: buf.add(2000.5, np.ones((3, 4), np.float32))).start()
        rep = lidar.handle_request(buf, {"cmd": "snapshot", "seconds": 0.1, "min_stamp": 2000.0, "wait_s": 2.0})
        self.assertTrue(rep["ok"], rep)
        np.testing.assert_allclose(rep["stamps"], [2000.5])

    def test_bad_requests(self):
        buf = filled_buffer(3)
        self.assertFalse(lidar.handle_request(buf, {"cmd": "nope"})["ok"])
        self.assertFalse(lidar.handle_request(buf, {"cmd": "snapshot", "seconds": 0})["ok"])
        with self.assertRaises(ValueError):
            lidar.handle_request(buf, {"cmd": "snapshot", "seconds": 0.1, "crop": [0, 1]})


class WireTest(unittest.TestCase):
    def setUp(self):
        self.address = free_tcp_address()
        self.buf = filled_buffer(30)
        self.stop = threading.Event()
        self.server = threading.Thread(target=lidar.serve_forever, daemon=True,
                                       kwargs=dict(buf=self.buf, address=self.address, should_stop=self.stop.is_set,
                                                   log=lambda s: None, poll_ms=20))
        self.server.start()
        time.sleep(0.05)

    def tearDown(self):
        self.stop.set()
        self.server.join(timeout=2.0)

    def test_round_trip(self):
        client = lidar.LidarClient(self.address, timeout_s=2.0)
        st = client.status()
        self.assertEqual(st["n_scans"], 20)
        snap = client.snapshot(seconds=0.5, crop=[0, 100, -1, 100, -1, 1])
        self.assertEqual(len(snap.stamps), 5)
        self.assertEqual(len(snap), 25)
        self.assertEqual(snap.points.dtype, np.float32)
        self.assertEqual(snap.frame_id, "rslidar")
        np.testing.assert_array_equal(snap.points[:, 0], 25 + snap.scan.astype(np.float32))

    def test_server_survives_a_bad_request(self):
        client = lidar.LidarClient(self.address, timeout_s=2.0)
        with self.assertRaises(lidar.LidarError) as cm:
            client.snapshot(seconds=0.1, crop=[0, 1])
        self.assertIn("crop needs 6 numbers", str(cm.exception))
        self.assertEqual(client.status()["n_scans"], 20)

    def test_no_server_times_out(self):
        client = lidar.LidarClient(free_tcp_address(), timeout_s=0.3)
        t0 = time.monotonic()
        with self.assertRaises(lidar.LidarError) as cm:
            client.status()
        self.assertIn("no reply", str(cm.exception))
        self.assertLess(time.monotonic() - t0, 2.0)

    def test_address_from_env(self):
        import os
        old = os.environ.get("GRASP_LIDAR")
        os.environ["GRASP_LIDAR"] = "tcp://127.0.0.1:1"
        try:
            self.assertEqual(lidar.LidarClient().address, "tcp://127.0.0.1:1")
        finally:
            if old is None:
                os.environ.pop("GRASP_LIDAR", None)
            else:
                os.environ["GRASP_LIDAR"] = old
        self.assertTrue(lidar.LidarClient(self.address).address.startswith("tcp://127.0.0.1:"))


if __name__ == "__main__":
    unittest.main()
