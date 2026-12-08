"""RS-Airy LiDAR snapshots for the grasp code, without ROS (2026-12-08, Sun). **Moves nothing.**

The LiDAR's ROS 2 driver runs on the Orin (`bash ~/projects/rslidar_ws/start_lidar.sh`). grasp/tools/lidar_server.py
(system python3 + ROS 2 Jazzy, started by grasp/tools/lidar_server.sh) keeps the last few seconds of /rslidar_points
in a ScanBuffer and answers snapshot requests over ZMQ. This module holds everything except the ROS part: the buffer,
the request handler, the server loop, the PointCloud2 parser and the client used from the recog venv.

Wire: ZMQ REQ/REP on tcp://127.0.0.1:5562 (env GRASP_LIDAR), msgpack + msgpack-numpy (as grasp/infer.py).
  {"cmd": "status"}
    -> {"ok": True, "n_scans", "last_stamp", "age_s", "lag_s", "rate_hz", "points_per_scan", "frame_id", "now"}
       age_s = now - arrival of the newest scan; lag_s = its arrival - its stamp (about 0.12 s when the LiDAR is
       PTP-locked to the Orin: the stamp is the first point of a 100 ms sweep).
       With IMU samples in the last IMU_KEEP_S also "gravity" [x, y, z] (mean specific force in the LiDAR frame,
       m/s^2: points UP when the LiDAR is still), "imu_n" and "imu_shake" (norm of the per-axis std, m/s^2).
  {"cmd": "snapshot", "seconds": 1.0, "crop": [x0, x1, y0, y1, z0, z1] or None, "min_stamp": t or None, "wait_s": 2.0}
    -> {"ok": True, "points": (N, 3) float32, "intensity": (N,) float32, "scan": (N,) uint16 index into "stamps",
        "stamps": (K,) float64, "frame_id": "rslidar", "now": t}
    or {"ok": False, "error": str}
  "seconds" asks for that much data (10 scans per second); "min_stamp" takes only scans stamped at or after it (for
  example after the arm left the view) and waits up to "wait_s" for them. Points are in the LiDAR frame, in metres;
  "crop" is a box in that frame. Stamps are the driver's: the Orin clock when the LiDAR is PTP-locked.

    from grasp.lidar import LidarClient
    snap = LidarClient().snapshot(seconds=1.0)      # snap.points (N, 3), snap.intensity, snap.scan, snap.stamps
"""
from __future__ import annotations

import os
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np

DEFAULT_ADDRESS = "tcp://127.0.0.1:5562"
DEFAULT_RATE_HZ = 10.0
MAX_WAIT_S = 30.0
IMU_KEEP_S = 1.0       # seconds of IMU samples averaged into "gravity"

# sensor_msgs/PointField datatypes
_PF_DTYPES = {1: "i1", 2: "u1", 3: "i2", 4: "u2", 5: "i4", 6: "u4", 7: "f4", 8: "f8"}


class LidarError(RuntimeError):
    """The snapshot server did not answer, or answered with an error."""


def pointcloud2_xyzi(fields: Any, point_step: int, data: Any, n_points: int, is_bigendian: bool = False) -> np.ndarray:
    """Parse PointCloud2 data into an (M, 4) float32 array [x, y, z, intensity], dropping no-return points.

    `fields` are PointField-like objects (.name, .offset, .datatype); `data` is any buffer (bytes, array.array).
    rslidar_sdk publishes non-dense clouds: points without a return are NaN. Intensity is 0 when the field is missing.
    """
    by_name = {f.name: f for f in fields}
    for axis in ("x", "y", "z"):
        if axis not in by_name:
            raise ValueError(f"PointCloud2 has no '{axis}' field (fields: {sorted(by_name)})")
    order = ">" if is_bigendian else "<"
    names = [k for k in ("x", "y", "z", "intensity") if k in by_name]
    dtype = np.dtype({"names": names,
                      "formats": [order + _PF_DTYPES[by_name[k].datatype] for k in names],
                      "offsets": [by_name[k].offset for k in names],
                      "itemsize": point_step})
    arr = np.frombuffer(data, dtype=dtype, count=n_points)
    out = np.zeros((n_points, 4), np.float32)
    for i, k in enumerate(names):
        out[:, i] = arr[k]
    xyz = out[:, :3]
    keep = np.isfinite(xyz).all(axis=1) & (np.abs(xyz).sum(axis=1) > 0)
    return out[keep]


@dataclass
class Scan:
    """One LiDAR scan: driver stamp [s], arrival time [s] and (M, 4) float32 [x, y, z, intensity] in the LiDAR frame."""
    stamp: float
    arrival: float
    xyzi: np.ndarray


class ScanBuffer:
    """The last `keep_s` seconds of scans (thread-safe: the ROS callback adds, the ZMQ loop reads)."""

    def __init__(self, keep_s: float = 2.0, max_scans: int = 200) -> None:
        self.keep_s = keep_s
        self.max_scans = max_scans
        self.frame_id = "rslidar"
        self.received = 0
        self._scans: deque[Scan] = deque()
        self._imu: deque[tuple[float, np.ndarray]] = deque()  # (arrival, specific force [3]) of the last IMU_KEEP_S
        self._lock = threading.Lock()

    def add(self, stamp: float, xyzi: np.ndarray, frame_id: str | None = None, arrival: float | None = None) -> None:
        """Append a scan and drop the ones older than keep_s before the newest."""
        scan = Scan(float(stamp), time.time() if arrival is None else float(arrival), np.asarray(xyzi, np.float32))
        with self._lock:
            if frame_id:
                self.frame_id = frame_id
            self._scans.append(scan)
            self.received += 1
            while len(self._scans) > self.max_scans or (
                    len(self._scans) > 1 and scan.stamp - self._scans[0].stamp > self.keep_s):
                self._scans.popleft()

    def add_imu(self, accel: Any, arrival: float | None = None) -> None:
        """Append one IMU sample: specific force [m/s^2] in the LiDAR frame (the converter's /rslidar_imu)."""
        t = time.time() if arrival is None else float(arrival)
        with self._lock:
            self._imu.append((t, np.asarray(accel, np.float64).reshape(3)))
            while self._imu and t - self._imu[0][0] > IMU_KEEP_S:
                self._imu.popleft()

    def scans(self) -> list[Scan]:
        """A copy of the buffered scans, oldest first."""
        with self._lock:
            return list(self._scans)

    def rate_hz(self, scans: list[Scan] | None = None) -> float:
        """Scan rate from the stamps (DEFAULT_RATE_HZ until there are two scans)."""
        scans = self.scans() if scans is None else scans
        if len(scans) < 2:
            return DEFAULT_RATE_HZ
        dt = float(np.median(np.diff([s.stamp for s in scans])))
        return 1.0 / dt if dt > 0 else DEFAULT_RATE_HZ

    def status(self, now: float | None = None) -> dict:
        """Buffer state for the "status" request."""
        now = time.time() if now is None else now
        scans = self.scans()
        rep: dict[str, Any] = {"ok": True, "n_scans": len(scans), "received": self.received,
                               "frame_id": self.frame_id, "now": now, "rate_hz": self.rate_hz(scans)}
        if scans:
            last = scans[-1]
            rep.update(last_stamp=last.stamp, age_s=now - last.arrival, lag_s=last.arrival - last.stamp,
                       points_per_scan=int(np.median([len(s.xyzi) for s in scans])))
        with self._lock:
            acc = [a for t, a in self._imu if now - t <= IMU_KEEP_S]
        if acc:
            a = np.asarray(acc)
            rep.update(gravity=a.mean(0).tolist(), imu_n=len(a), imu_shake=float(np.linalg.norm(a.std(0))))
        return rep


def _crop_mask(xyz: np.ndarray, crop: Any) -> np.ndarray:
    """Points inside the box [x0, x1, y0, y1, z0, z1]."""
    c = [float(v) for v in crop]
    if len(c) != 6:
        raise ValueError(f"crop needs 6 numbers x0,x1,y0,y1,z0,z1, got {len(c)}")
    return ((xyz[:, 0] >= c[0]) & (xyz[:, 0] <= c[1]) & (xyz[:, 1] >= c[2]) & (xyz[:, 1] <= c[3])
            & (xyz[:, 2] >= c[4]) & (xyz[:, 2] <= c[5]))


def handle_request(buf: ScanBuffer, req: dict, clock: Callable[[], float] = time.time,
                   sleep: Callable[[float], None] = time.sleep, should_stop: Callable[[], bool] = lambda: False) -> dict:
    """Answer one request (see the module docstring). Waits for enough scans up to "wait_s"."""
    cmd = req.get("cmd")
    if cmd == "status":
        return buf.status(clock())
    if cmd != "snapshot":
        return {"ok": False, "error": f"unknown cmd {cmd!r} (status, snapshot)"}
    seconds = float(req.get("seconds", 1.0))
    if seconds <= 0:
        return {"ok": False, "error": f"seconds must be > 0, got {seconds}"}
    min_stamp = req.get("min_stamp")
    wait_s = min(max(float(req.get("wait_s", 2.0)), 0.0), MAX_WAIT_S)
    deadline = clock() + wait_s
    while True:
        scans = buf.scans()
        need = max(1, int(round(seconds * buf.rate_hz(scans))))
        ok_scans = [s for s in scans if min_stamp is None or s.stamp >= float(min_stamp)]
        if len(ok_scans) >= need:
            break
        if clock() >= deadline or should_stop():
            since = "" if min_stamp is None else f" stamped at or after {float(min_stamp):.3f}"
            return {"ok": False, "error": f"only {len(ok_scans)} of {need} scans{since} after waiting {wait_s:.1f} s "
                                          f"(is the driver running? bash ~/projects/rslidar_ws/start_lidar.sh)"}
        sleep(0.01)
    chosen = ok_scans[-need:]
    xyzi = np.concatenate([s.xyzi for s in chosen]) if chosen else np.zeros((0, 4), np.float32)
    scan_idx = np.concatenate([np.full(len(s.xyzi), i, np.uint16) for i, s in enumerate(chosen)])
    crop = req.get("crop")
    if crop is not None:
        m = _crop_mask(xyzi[:, :3], crop)
        xyzi, scan_idx = xyzi[m], scan_idx[m]
    return {"ok": True, "points": np.ascontiguousarray(xyzi[:, :3]), "intensity": np.ascontiguousarray(xyzi[:, 3]),
            "scan": scan_idx, "stamps": np.array([s.stamp for s in chosen], np.float64),
            "frame_id": buf.frame_id, "now": clock()}


def pack(obj: dict) -> bytes:
    """msgpack + msgpack-numpy encoding (same wire as grasp/infer.py)."""
    import msgpack
    import msgpack_numpy

    return msgpack.packb(obj, default=msgpack_numpy.encode, use_bin_type=True)


def unpack(raw: bytes) -> dict:
    """Inverse of pack()."""
    import msgpack
    import msgpack_numpy

    return msgpack.unpackb(raw, object_hook=msgpack_numpy.decode, raw=False)


def serve_forever(buf: ScanBuffer, address: str = DEFAULT_ADDRESS, should_stop: Callable[[], bool] = lambda: False,
                  log: Callable[[str], None] = print, poll_ms: int = 100) -> None:
    """ZMQ REP loop: answer requests from `buf` until should_stop() is true. A bad request gets an error reply."""
    import zmq

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REP)
    sock.setsockopt(zmq.LINGER, 0)
    sock.bind(address)
    log(f"[lidar_server] listening on {address}")
    poller = zmq.Poller()
    poller.register(sock, zmq.POLLIN)
    try:
        while not should_stop():
            if not dict(poller.poll(poll_ms)):
                continue
            raw = sock.recv()
            try:
                rep = handle_request(buf, unpack(raw), should_stop=should_stop)
            except Exception as e:  # noqa: BLE001 - any bad request must still get a reply
                rep = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            sock.send(pack(rep))
    finally:
        sock.close()
        ctx.term()


@dataclass
class LidarSnapshot:
    """Points from one snapshot, in the LiDAR frame."""
    points: np.ndarray      # (N, 3) float32 [m]
    intensity: np.ndarray   # (N,) float32
    scan: np.ndarray        # (N,) uint16: index into stamps
    stamps: np.ndarray      # (K,) float64 [s], one per scan, oldest first
    frame_id: str

    def __len__(self) -> int:
        return len(self.points)


class LidarClient:
    """Client for grasp/tools/lidar_server.py (recog venv, no ROS). Every call opens its own socket, so a timeout
    never leaves a REQ socket stuck."""

    def __init__(self, address: str | None = None, timeout_s: float = 5.0) -> None:
        self.address = address or os.environ.get("GRASP_LIDAR") or DEFAULT_ADDRESS
        self.timeout_s = timeout_s

    def _call(self, req: dict, timeout_s: float) -> dict:
        import zmq

        sock = zmq.Context.instance().socket(zmq.REQ)
        ms = max(1, int(timeout_s * 1000))
        sock.setsockopt(zmq.LINGER, 0)
        sock.setsockopt(zmq.RCVTIMEO, ms)
        sock.setsockopt(zmq.SNDTIMEO, ms)
        try:
            sock.connect(self.address)
            sock.send(pack(req))
            rep = unpack(sock.recv())
        except zmq.error.Again as e:
            raise LidarError(f"no reply from the LiDAR snapshot server at {self.address} within {timeout_s:.1f} s "
                             f"(start it on the Orin: bash grasp/tools/lidar_server.sh)") from e
        finally:
            sock.close()
        if not rep.get("ok"):
            raise LidarError(f"LiDAR snapshot server: {rep.get('error', rep)}")
        return rep

    def status(self) -> dict:
        """Buffer state: n_scans, rate_hz, age_s, lag_s, points_per_scan, ..."""
        return self._call({"cmd": "status"}, self.timeout_s)

    def snapshot(self, seconds: float = 1.0, crop: Any = None, min_stamp: float | None = None,
                 wait_s: float = 2.0) -> LidarSnapshot:
        """`seconds` of scans (newest first chosen), optionally only those stamped at or after `min_stamp`."""
        req = {"cmd": "snapshot", "seconds": float(seconds), "wait_s": float(wait_s),
               "crop": None if crop is None else [float(v) for v in crop],
               "min_stamp": None if min_stamp is None else float(min_stamp)}
        rep = self._call(req, wait_s + self.timeout_s)
        return LidarSnapshot(np.asarray(rep["points"], np.float32), np.asarray(rep["intensity"], np.float32),
                             np.asarray(rep["scan"], np.uint16), np.asarray(rep["stamps"], np.float64),
                             str(rep.get("frame_id", "rslidar")))
