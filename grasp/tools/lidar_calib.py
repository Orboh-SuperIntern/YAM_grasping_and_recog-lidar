#!/usr/bin/env python3
"""LiDAR -> arm base calibration against the stand D435i (2026-12-08, Sun, LiDAR plan step P1). **Moves nothing.**

Put a few objects on the table (boxes, a cylinder; 5-30 cm tall, spread over the camera's view), arm at rest, then:

    # on the Orin: LiDAR driver (with the IMU converter) + snapshot server running
    bash ~/projects/rslidar_ws/start_lidar.sh &   bash grasp/tools/lidar_server.sh &
    PY=~/projects/YAM_grasping_and_recog/.venv/bin/python      # has pyrealsense2 + open3d
    PYTHONPATH=. $PY grasp/tools/lidar_calib.py capture --out grasp/runs/lidarcal_$(date +%H%M%S)
    PYTHONPATH=. $PY grasp/tools/lidar_calib.py solve grasp/runs/lidarcal_XXXXXX [--write]

capture: 2 s of LiDAR scans + IMU gravity from the snapshot server, then one D435i frame (no hole filling: it would
paint table depth into the shadows). Writes color.png, depth.npy, intrinsics.json, scene.ply, lidar.npz, meta.json.
solve: finds T_base_lidar (grasp/lidar_calib.py), prints the checks, saves calib.json and pictures in the capture
folder; --write also copies the result to grasp/config/T_base_lidar.json (only when every check passes, unless --force).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO)
T_BASE_CAM = os.path.join(REPO, "grasp", "config", "T_base_cam.json")
T_BASE_LIDAR = os.path.join(REPO, "grasp", "config", "T_base_lidar.json")


def cmd_capture(a: argparse.Namespace) -> int:
    """LiDAR snapshot + gravity, then one camera frame, saved together."""
    from grasp.capture import CHEST_SERIAL, capture, capture_median, save_capture
    from grasp.lidar import LidarClient

    cli = LidarClient()
    st = cli.status()
    if not st.get("n_scans"):
        print("[lidar-calib] the snapshot server has no scans: is the LiDAR driver running?", flush=True)
        return 2
    if "gravity" not in st and not a.no_imu:
        print("[lidar-calib] no IMU gravity in the server status: start the driver with the IMU converter "
              "(not LIDAR_IMU=0), or pass --no-imu", flush=True)
        return 2
    if st.get("imu_shake", 0.0) > 0.15:
        print(f"[lidar-calib] warning: the LiDAR is shaking ({st['imu_shake']:.3f} m/s^2)", flush=True)
    snap = cli.snapshot(seconds=a.seconds)
    t_lidar = time.time()
    best, cam_stats = None, None
    if a.frames > 1:  # 12-10: single frames moved the result 2.6 deg between captures of a still scene
        color, depth_m, K, intr, cam_stats = capture_median(a.serial or CHEST_SERIAL, frames=a.frames)
        valid = float(np.mean(depth_m > 0))
        print(f"[lidar-calib] camera: median of {a.frames} frames, {valid:.0%} valid depth kept "
              f"({cam_stats['dropped_flicker']:.1%} dropped as flickering)", flush=True)
        best = (valid, color, depth_m, K, intr)
    for k in range(a.tries if best is None else 0):  # depth quality varies (12-08: 95 %, 69 %, 88 % valid within 10 min): keep the best
        color, depth_m, K, intr = capture(a.serial or CHEST_SERIAL, warmup=30, temporal_frames=10, hole_fill=False)
        valid = float(np.mean(depth_m > 0))
        print(f"[lidar-calib] camera frame {k + 1}/{a.tries}: {valid:.0%} valid depth", flush=True)
        if best is None or valid > best[0]:
            best = (valid, color, depth_m, K, intr)
        if valid >= a.min_valid:
            break
    valid, color, depth_m, K, intr = best
    if a.frames > 1:
        a.min_valid = min(a.min_valid, 0.80)    # flickering pixels are dropped on purpose
    if valid < a.min_valid:
        print(f"[lidar-calib] warning: only {valid:.0%} valid depth (want {a.min_valid:.0%}); solve may fail", flush=True)
    t_cam = time.time()
    pts = save_capture(a.out, color, depth_m, K, intr)
    np.savez_compressed(os.path.join(a.out, "lidar.npz"), points=snap.points, intensity=snap.intensity,
                        scan=snap.scan, stamps=snap.stamps, frame_id=snap.frame_id,
                        gravity=np.asarray(st.get("gravity", [np.nan] * 3), float))
    with open(T_BASE_CAM) as f:
        tbc = json.load(f)
    meta = {"t_lidar": t_lidar, "t_cam": t_cam, "lidar_status": st, "lidar_scans": len(snap.stamps),
            "lidar_points": len(snap), "camera_points": len(pts), "camera_serial": intr.get("serial"),
            "camera_frames": a.frames, "camera_stats": cam_stats,
            "T_base_cam": tbc["T_base_cam"], "T_base_cam_created": tbc.get("created"), "T_base_cam_file": T_BASE_CAM}
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    print(f"[lidar-calib] saved {a.out}: LiDAR {len(snap.stamps)} scans / {len(snap)} points, gravity "
          f"{np.round(st.get('gravity', [np.nan] * 3), 2).tolist()} (shake {st.get('imu_shake', float('nan')):.3f}); "
          f"camera {len(pts)} points ({np.mean(depth_m > 0):.0%} valid depth)", flush=True)
    return 0


def overlay(color: np.ndarray, depth_m: np.ndarray, K: np.ndarray, T_cam_lidar: np.ndarray, pts: np.ndarray) -> np.ndarray:
    """LiDAR points drawn on the camera image, coloured by (LiDAR depth - camera depth) at their pixel: green within
    1 cm, yellow within 2 cm, red worse; points more than 3 cm behind the camera's surface (hidden from it) are not
    drawn; blue where the camera has no depth."""
    import cv2
    from grasp.lidar_calib import apply

    im = (color * 0.6).astype(np.uint8)
    pc = apply(T_cam_lidar, pts)
    pc = pc[pc[:, 2] > 0.2]
    uv = pc[:, :2] / pc[:, 2:3] * [K[0, 0], K[1, 1]] + [K[0, 2], K[1, 2]]
    u, v = np.round(uv).astype(int).T
    ok = (u >= 0) & (u < im.shape[1]) & (v >= 0) & (v < im.shape[0])
    u, v, z = u[ok], v[ok], pc[ok, 2]
    dc = depth_m[v, u]
    d = z - dc
    col = np.zeros((len(z), 3), np.uint8)
    col[:] = (0, 0, 255)
    col[np.abs(d) <= 0.02] = (0, 220, 255)
    col[np.abs(d) <= 0.01] = (0, 220, 0)
    col[dc <= 0] = (255, 120, 0)
    show = (dc <= 0) | (d < 0.03)
    im[v[show], u[show]] = col[show]
    return im


def cmd_solve(a: argparse.Namespace) -> int:
    """Calibrate from a capture folder; print the checks, save calib.json + pictures, optionally install it."""
    import cv2
    from grasp.capture import depth_to_points, load_capture
    from grasp.lidar_calib import CalibrationError, apply, calibrate

    color, depth_m, K = load_capture(a.dir)
    with open(os.path.join(a.dir, "meta.json")) as f:
        meta = json.load(f)
    T_bc = np.array(meta["T_base_cam"])
    lid = np.load(os.path.join(a.dir, "lidar.npz"))
    if not np.isfinite(lid["gravity"]).all():
        print("[lidar-calib] this capture has no IMU gravity: recapture with the IMU converter running", flush=True)
        return 2
    pc, _ = depth_to_points(depth_m, K, None)
    T_prior = None
    prior_file = a.prior or T_BASE_LIDAR
    if not a.no_prior and os.path.isfile(prior_file):
        with open(prior_file) as f:
            T_prior = np.array(json.load(f)["T_base_lidar"])
    t0 = time.time()
    try:
        r = calibrate(apply(T_bc, pc), lid["points"], lid["gravity"], T_bc[:3, 3], T_prior=T_prior)
    except CalibrationError as e:
        print(f"[lidar-calib] failed: {e}", flush=True)
        return 1
    T = r.pop("T_base_lidar")
    T_init = r.pop("T_init")
    T_cl = np.linalg.inv(T_bc) @ T
    lay = r["layout"]
    if lay.get("source") == "prior":
        start = (f"layout match failed, so it started from the prior calibration (--prior, else the installed one) re-levelled by the IMU "
                 f"(tilt changed {lay['tilt_change_deg']:.1f} deg; {lay['matched']} objects within 10 cm at the start)")
    else:
        start = f"layout {lay['matched']} objects matched (next best {lay['second']})"
    print(f"[lidar-calib] solved in {time.time() - t0:.1f} s: {start}, ICP moved it "
          f"{np.linalg.norm(T[:3, 3] - T_init[:3, 3]) * 1e3:.0f} mm", flush=True)
    for k, c in r["checks"].items():
        print(f"  {k:18s} {c['value']:9.4g}   limit {c['limit']:<7g} {'ok' if c['ok'] else 'FAIL'}", flush=True)
    for name, f in r["faces"].items():
        print(f"  face {name:9s} {f['median_m'] * 1e3:+5.1f} mm ({f['n']} points)", flush=True)
    for cy in r["cylinders"]:
        print(f"  cylinder r {cy['radius_m'] * 1e3:.0f} mm: LiDAR axis {cy['diff_m'] * 1e3:.1f} mm from the camera's "
              "(information)", flush=True)
    print(f"  LiDAR at {np.round(T[:3, 3], 3).tolist()} m in base; {'PASS' if r['ok'] else 'FAIL'}", flush=True)
    doc = {"T_base_lidar": T.tolist(), "T_cam_lidar": T_cl.tolist(), "T_base_cam": T_bc.tolist(),
           "T_base_cam_created": meta.get("T_base_cam_created"), "capture": os.path.abspath(a.dir),
           "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "note": "base = 'base' link of urdf/yam (as T_base_cam.json); lidar = RS-Airy driver frame 'rslidar'. "
                   "Made by grasp/tools/lidar_calib.py solve (LiDAR plan step P1).", **r}
    with open(os.path.join(a.dir, "calib.json"), "w") as f:
        json.dump(doc, f, indent=1, default=float)
    cv2.imwrite(os.path.join(a.dir, "overlay.png"), overlay(color, depth_m, K, T_cl, lid["points"]))
    print(f"[lidar-calib] wrote {a.dir}/calib.json and overlay.png", flush=True)
    if a.write:
        if not r["ok"] and not a.force:
            print("[lidar-calib] not installed: a check failed (--force to install anyway)", flush=True)
            return 1
        with open(T_BASE_LIDAR, "w") as f:
            json.dump(doc, f, indent=1, default=float)
        print(f"[lidar-calib] installed {T_BASE_LIDAR}", flush=True)
    return 0 if r["ok"] else 1


def main() -> int:
    """Command line: capture | solve."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("capture", help="LiDAR snapshot + camera frame")
    c.add_argument("--out", default=os.path.join("grasp", "runs", time.strftime("lidarcal_%Y%m%d_%H%M%S")))
    c.add_argument("--seconds", type=float, default=2.0, help="seconds of LiDAR scans (the server keeps 2 s)")
    c.add_argument("--serial", default=None, help="D435i serial (default GRASP_CAMERA_SERIAL)")
    c.add_argument("--no-imu", action="store_true", help="capture without IMU gravity")
    c.add_argument("--tries", type=int, default=3, help="camera frames to try for good depth (default 3)")
    c.add_argument("--min-valid", type=float, default=0.93, help="valid-depth fraction that is good enough (0.93)")
    c.add_argument("--frames", type=int, default=30,
                   help="camera depth = per-pixel median of this many frames, flickering pixels dropped (default 30; "
                        "1 = the old single filtered frame, best of --tries)")
    v = sub.add_parser("solve", help="calibrate from a capture folder")
    v.add_argument("dir")
    v.add_argument("--write", action="store_true", help=f"install the result as {os.path.relpath(T_BASE_LIDAR, REPO)}")
    v.add_argument("--force", action="store_true", help="with --write: install even if a check failed")
    v.add_argument("--prior", default=None,
                   help="calib.json / T_base_lidar.json to start from if the layout match fails (default: the installed one)")
    v.add_argument("--no-prior", action="store_true",
                   help="if the object layout cannot be matched, fail instead of starting from the installed calibration")
    a = ap.parse_args()
    if a.cmd == "capture":
        if not (a.serial or os.environ.get("GRASP_CAMERA_SERIAL")):
            print("[lidar-calib] no camera serial: source grasp/config/sites/<site>.env (GRASP_CAMERA_SERIAL) or pass "
                  "--serial (otherwise the first RealSense found is used, which can be the wrist camera)", flush=True)
            return 2
        return cmd_capture(a)
    return cmd_solve(a)


if __name__ == "__main__":
    sys.exit(main())
