#!/usr/bin/env python3
"""LiDAR snapshot server (2026-12-08, Sun): keeps the last seconds of the RS-Airy's /rslidar_points and answers
grasp/lidar.py's LidarClient over ZMQ. **Moves nothing.** Runs on the Orin with the system python3 + ROS 2 Jazzy;
start it with grasp/tools/lidar_server.sh (sets up ROS, the DDS profile and the CPU cores):

    bash ~/projects/rslidar_ws/start_lidar.sh &          # the LiDAR driver (or setsid -f ..., see its README)
    bash grasp/tools/lidar_server.sh                     # this server; Ctrl-C to stop
    ~/work/recog/.venv/bin/python -c "from grasp.lidar import LidarClient; print(LidarClient().status())"

The wire, the buffer and the request handling are in grasp/lidar.py (no ROS there); this file only adds the ROS
subscription. It binds to 127.0.0.1 only.
"""
from __future__ import annotations

import argparse
import os
import signal
import sys
import threading

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import rclpy  # noqa: E402
from rclpy.executors import SingleThreadedExecutor  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402
from sensor_msgs.msg import Imu, PointCloud2  # noqa: E402

from grasp.lidar import DEFAULT_ADDRESS, ScanBuffer, pointcloud2_xyzi, serve_forever  # noqa: E402


def main() -> int:
    """Subscribe to the cloud topic in a background thread and serve snapshots until SIGINT/SIGTERM."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--address", default=os.environ.get("GRASP_LIDAR", DEFAULT_ADDRESS),
                    help=f"ZMQ address to bind (default GRASP_LIDAR or {DEFAULT_ADDRESS})")
    ap.add_argument("--topic", default="/rslidar_points")
    ap.add_argument("--keep", type=float, default=2.0, help="seconds of scans to keep (default 2.0)")
    ap.add_argument("--imu-topic", default="/rslidar_imu",
                    help="converted IMU (m/s^2, LiDAR frame) for status 'gravity'; '' to skip (default /rslidar_imu)")
    a = ap.parse_args()
    if not a.address.startswith("tcp://127.0.0.1:"):
        print(f"[lidar_server] note: binding {a.address}, not 127.0.0.1 only", file=sys.stderr)

    stop = threading.Event()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, lambda *_: stop.set())
    # rclpy's own SIGINT handler can raise inside a callback; we stop through the event instead
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("lidar_snapshot_server")
    buf = ScanBuffer(keep_s=a.keep)

    def on_cloud(msg: PointCloud2) -> None:
        try:
            xyzi = pointcloud2_xyzi(msg.fields, msg.point_step, msg.data, msg.width * msg.height, msg.is_bigendian)
        except ValueError as e:
            node.get_logger().error(str(e), throttle_duration_sec=5.0)
            return
        buf.add(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9, xyzi, msg.header.frame_id)

    node.create_subscription(PointCloud2, a.topic, on_cloud, qos_profile_sensor_data)
    if a.imu_topic:  # absent when the driver runs with LIDAR_IMU=0: status then has no "gravity"
        node.create_subscription(Imu, a.imu_topic, lambda m: buf.add_imu(
            (m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z)), qos_profile_sensor_data)
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin = threading.Thread(target=executor.spin, name="ros-spin", daemon=True)
    spin.start()
    print(f"[lidar_server] {a.topic} -> keeping {a.keep:.1f} s of scans", flush=True)
    try:
        serve_forever(buf, a.address, should_stop=stop.is_set, log=lambda s: print(s, flush=True))
    finally:
        executor.shutdown(timeout_sec=1.0)
        # join the spin thread before tearing ROS down: a daemon thread still inside rclpy's C++ wait at
        # interpreter exit aborts the process ("terminate called without an active exception")
        spin.join(timeout=2.0)
        if spin.is_alive():
            print("[lidar_server] warning: ROS spin thread did not stop within 2 s", file=sys.stderr, flush=True)
        node.destroy_node()
        rclpy.try_shutdown()
        print(f"[lidar_server] stopped ({buf.received} scans received)", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
