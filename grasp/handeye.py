#!/usr/bin/env python3
"""Hand-eye calibration for the FIXED camera (eye-to-hand): where the RealSense on its stand sits in the YAM base frame.

Stick an ArUco marker (DICT_4X4_50, default id 0, ~3-5 cm) on the arm where the camera sees it (gripper body, or a
wrist motor). The marker only has to be rigid on one link: --marker-link names it (gripper / link5 / link4 / ...);
`fit` with --marker-link auto (default) tries the wrist links and keeps the one that explains the data best.

collect: the arm is in gravity compensation, you move it by hand. Whenever the arm has been still for a moment and
         the marker is visible, one sample is saved (joint angles + colour + depth). 15-40 varied poses (different
         heights, positions across the table, wrist rotations) give a good fit. **The arm is powered (gravity comp),
         hold it while collecting; at the end put it back in the rest pose before pressing Ctrl-C.**
fit:     unknowns = T_base_cam (6) + marker centre in the marker link's frame (3). Minimises
         || T_base_cam · p_cam − T_base_link(q) · p_marker || (RANSAC, then least squares), using the marker centre
         from depth (or from its size with --marker-size when depth is missing). Writes <run>/T_base_cam.json and
         handeye_check.jpg (green = predicted, red = detected); copy it to grasp/config/T_base_cam.json.

    python grasp/handeye.py collect --out grasp/runs/handeye_$(date +%Y%m%d_%H%M%S)
    python grasp/handeye.py fit grasp/runs/handeye_xxx [--marker-id 0] [--marker-link auto] [--install]
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
HERE = os.path.dirname(os.path.abspath(__file__))


def detect_aruco(color, depth, K, marker_id=0, marker_size=None):
    """ArUco (DICT_4X4_50) centre → 3D point in the camera frame (median depth over the marker; PnP with marker_size
    if the depth is missing). Returns (p_cam, (u, v)) or None."""
    import cv2
    det = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50))
    corners, ids, _ = det.detectMarkers(cv2.cvtColor(color, cv2.COLOR_BGR2GRAY))
    if ids is None:
        return None
    for c, i in zip(corners, ids.ravel()):
        if int(i) != marker_id:
            continue
        c = c.reshape(4, 2); u, v = c.mean(0)
        x0, x1 = int(c[:, 0].min()), int(c[:, 0].max()) + 1; y0, y1 = int(c[:, 1].min()), int(c[:, 1].max()) + 1
        zs = depth[max(0, y0):y1, max(0, x0):x1]; zs = zs[zs > 0]
        if len(zs) >= 10:
            z = float(np.median(zs))
            return np.array([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z]), (int(u), int(v))
        if marker_size:
            h = marker_size / 2
            obj = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], np.float32)
            ok, rvec, tvec = cv2.solvePnP(obj, c.astype(np.float32), K, None, flags=cv2.SOLVEPNP_IPPE_SQUARE)
            if ok:
                return tvec.ravel(), (int(u), int(v))
    return None


def collect(a) -> int:
    import cv2
    import pyrealsense2 as rs
    from grasp.yam_robot import YamArm

    os.makedirs(a.out, exist_ok=True)
    pipe = rs.pipeline(); cfg = rs.config()
    serial = os.environ.get("GRASP_CAMERA_SERIAL")
    if serial:
        cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 30)
    prof = pipe.start(cfg)
    scale = prof.get_device().first_depth_sensor().get_depth_scale()
    align = rs.align(rs.stream.color)
    intr = prof.get_stream(rs.stream.color).as_video_stream_profile().intrinsics
    K = np.array([[intr.fx, 0, intr.ppx], [0, intr.fy, intr.ppy], [0, 0, 1.0]])
    # Started in the background (nohup … &), SIGINT is inherited as *ignored*: re-enable it, and treat SIGTERM the same,
    # so both end the collection through the safe path below (stay in gravity comp until the arm is back at rest).
    import signal
    signal.signal(signal.SIGINT, signal.default_int_handler)
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    from grasp.yam_robot import STOP_FILE
    if os.path.exists(STOP_FILE):
        os.remove(STOP_FILE)  # a stale STOP from an earlier run would end this one at once
    arm = YamArm.connect(a.channel, gravity_comp=True)
    print(f"[handeye] gravity compensation on: move the arm by hand; a sample is saved when the arm is still and "
          f"marker {a.marker_id} is visible. Stop: Ctrl-C, kill -INT/-TERM, or touch {STOP_FILE} "
          "(the arm stays in gravity comp until you put it back at rest).", flush=True)
    Q, last_q, still_since, k = [], None, None, 0
    try:
        while k < a.max:
            if os.path.exists(STOP_FILE):
                print(f"[handeye] {STOP_FILE}: stop collecting", flush=True)
                break
            fs = align.process(pipe.wait_for_frames())
            col = np.asanyarray(fs.get_color_frame().get_data()).copy()
            dep = np.asanyarray(fs.get_depth_frame().get_data()).astype(np.float32) * scale
            q = np.rad2deg(arm.q())
            moving = last_q is not None and np.max(np.abs(q - last_q)) > a.still_deg
            last_q = q
            if moving or still_since is None:
                still_since = time.time() if not moving else None
                continue
            if time.time() - still_since < a.still_s:
                continue
            if Q and np.max(np.abs(q - Q[-1])) < a.min_move_deg:
                continue
            hit = detect_aruco(col, dep, K, a.marker_id, a.marker_size)
            if hit is None:
                continue
            cv2.imwrite(os.path.join(a.out, f"color_{k:03d}.jpg"), col)
            np.save(os.path.join(a.out, f"depth_{k:03d}.npy"), dep.astype(np.float16))
            Q.append(q); k += 1
            np.savez(os.path.join(a.out, "samples.npz"), q_deg=np.array(Q), K=K)
            print(f"[handeye] sample {k}: q {np.round(q, 1).tolist()} marker at {np.round(hit[0], 3).tolist()} m", flush=True)
            still_since = None
    except KeyboardInterrupt:
        pass
    finally:
        pipe.stop()
        # i2rt drops the torque on close: stay in gravity comp until the arm is back at the rest pose
        from grasp import arm as armcfg
        q_rest = np.array(armcfg.rest_deg())
        print(f"[handeye] done collecting. Put the arm back in the rest pose {q_rest.round(1).tolist()} deg; "
              "the motors are released once it is there.", flush=True)
        t_last = 0.0
        try:
            while True:
                err = np.abs(np.rad2deg(arm.q()) - q_rest)
                if np.max(err) < a.rest_tol_deg:
                    time.sleep(1.0)
                    if np.max(np.abs(np.rad2deg(arm.q()) - q_rest)) < a.rest_tol_deg:
                        break
                if time.time() - t_last > 3:
                    print(f"[handeye] waiting for rest: joint errors {err.round(1).tolist()} deg", flush=True)
                    t_last = time.time()
                time.sleep(0.1)
        except KeyboardInterrupt:
            print("[handeye] Ctrl-C while waiting: releasing now", flush=True)
        print("[handeye] at rest: releasing the motors", flush=True)
        arm.close()
    print(f"[handeye] {len(Q)} samples in {a.out}")
    return 0 if len(Q) >= 5 else 1


def residuals(x, P_cam, T_f):
    from scipy.spatial.transform import Rotation as Rot
    R = Rot.from_rotvec(x[:3]).as_matrix(); t = x[3:6]; off = x[6:9]
    return ((P_cam @ R.T + t) - (np.einsum("nij,j->ni", T_f[:, :3, :3], off) + T_f[:, :3, 3])).ravel()


def fit(a) -> int:
    import cv2
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation as Rot
    from ik.yam_ik import YamIK

    s = np.load(os.path.join(a.run_dir, "samples.npz"))
    Q, K = s["q_deg"], s["K"]
    ik = YamIK()
    links = ["gripper", "link5", "link4", "link3"] if a.marker_link == "auto" else [a.marker_link]
    Qs, P, imgs, uvs = [], [], [], []
    for k in range(len(Q)):
        col = cv2.imread(os.path.join(a.run_dir, f"color_{k:03d}.jpg"))
        dep = np.load(os.path.join(a.run_dir, f"depth_{k:03d}.npy")).astype(np.float32)
        hit = detect_aruco(col, dep, K, a.marker_id, a.marker_size)
        if hit is None:
            continue
        Qs.append(Q[k]); P.append(hit[0]); imgs.append(col); uvs.append(hit[1])
    P = np.array(P)
    print(f"[handeye] samples {len(Q)}, marker found in {len(P)}")
    if len(P) < 5:
        print("[handeye] too few detections (need ≥5)"); return 1

    def solve_link(link):
        T_f = np.array([ik.fk_T(np.deg2rad(q), link) for q in Qs])

        def err(x):
            return np.linalg.norm(residuals(x, P, T_f).reshape(-1, 3), axis=1)
        rng = np.random.default_rng(0)
        best = (None, -1, np.inf)
        for _ in range(a.iters):
            idx = rng.choice(len(P), size=min(6, len(P)), replace=False)
            x0 = np.r_[Rot.random(random_state=int(rng.integers(1 << 30))).as_rotvec(), rng.normal(0, 0.5, 3), rng.normal(0, 0.05, 3)]
            x = least_squares(residuals, x0, args=(P[idx], T_f[idx]), loss="soft_l1", f_scale=0.01, max_nfev=400).x
            if np.linalg.norm(x[6:9]) > 0.3:
                continue
            e = err(x); nin = int(np.sum(e < a.thresh)); med = float(np.median(e[e < a.thresh])) if nin else np.inf
            if nin > best[1] or (nin == best[1] and med < best[2]):
                best = (x, nin, med)
        x = best[0]
        if x is None:
            return None
        inl = np.where(err(x) < a.thresh)[0]
        x = least_squares(residuals, x, args=(P[inl], T_f[inl])).x
        e = err(x); inl = np.where(e < a.thresh)[0]
        rms = float(np.sqrt(np.mean(e[inl] ** 2))) if len(inl) else np.inf
        return dict(link=link, x=x, e=e, inl=inl, rms=rms, T_f=T_f)
    sols = [r for r in (solve_link(lk) for lk in links) if r is not None]
    for r in sols:
        print(f"[handeye] marker on {r['link']:8s}: inliers {len(r['inl'])}/{len(P)}  RMS {r['rms']*1000:.1f} mm")
    best = max(sols, key=lambda r: (len(r["inl"]), -r["rms"]))
    x, e, inl, rms, T_f, link = best["x"], best["e"], best["inl"], best["rms"], best["T_f"], best["link"]
    T_bc = np.eye(4); T_bc[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix(); T_bc[:3, 3] = x[3:6]
    print(f"[handeye] using marker link {link}: inliers {len(inl)}/{len(P)}  RMS {rms*1000:.1f} mm  per-sample error mm = {np.round(e*1000, 1).tolist()}")
    print(f"[handeye] camera position (base frame) = {np.round(x[3:6], 3).tolist()}  marker in {link} frame = {np.round(x[6:9], 3).tolist()}")
    res = {"T_base_cam": T_bc.tolist(), "marker_link": link, "marker_in_link_m": x[6:9].tolist(), "rms_m": rms, "inliers": int(len(inl)),
           "frames": int(len(P)), "marker_id": a.marker_id, "run_dir": os.path.abspath(a.run_dir),
           "created": time.strftime("%Y-%m-%d %H:%M:%S"),
           "note": "base = 'base' link of urdf/yam/yam.urdf (ik/yam_ik.py). cam = RealSense colour optical frame."}
    out = os.path.join(a.run_dir, "T_base_cam.json")
    json.dump(res, open(out, "w"), indent=2)
    Tcb = np.linalg.inv(T_bc); tiles = []
    for i in range(len(P)):
        img = imgs[i].copy()
        b = T_f[i][:3, :3] @ x[6:9] + T_f[i][:3, 3]; pc = Tcb[:3, :3] @ b + Tcb[:3, 3]
        if pc[2] > 0:
            u, v = (K @ pc)[:2] / pc[2]
            cv2.circle(img, (int(u), int(v)), 9, (0, 255, 0), 2)
        cv2.circle(img, uvs[i], 4, (0, 0, 255), -1)
        cv2.putText(img, f"#{i} err {e[i]*1000:.0f}mm", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                    (0, 255, 0) if e[i] < a.thresh else (0, 0, 255), 2)
        tiles.append(cv2.resize(img, (320, 240)))
    while len(tiles) % 4:
        tiles.append(np.zeros_like(tiles[0]))
    cv2.imwrite(os.path.join(a.run_dir, "handeye_check.jpg"), np.vstack([np.hstack(tiles[r:r + 4]) for r in range(0, len(tiles), 4)]))
    print(f"[handeye] wrote {out} and handeye_check.jpg")
    if a.install:
        dst = os.environ.get("GRASP_T_BASE_CAM", os.path.join(HERE, "config", "T_base_cam.json"))
        if os.path.exists(dst):
            shutil.copy(dst, dst.replace(".json", time.strftime(".%Y%m%d_%H%M%S.json")))
        shutil.copy(out, dst)
        print(f"[handeye] installed as {dst}")
    return 0 if rms < 0.01 else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--out", default=f"grasp/runs/handeye_{time.strftime('%Y%m%d_%H%M%S')}")
    c.add_argument("--channel", default=None)
    c.add_argument("--max", type=int, default=40)
    c.add_argument("--still-deg", type=float, default=0.3, help="the arm is still when no joint moved more than this between frames")
    c.add_argument("--still-s", type=float, default=0.8, help="... for this long")
    c.add_argument("--min-move-deg", type=float, default=8.0, help="min change from the last saved pose")
    c.add_argument("--rest-tol-deg", type=float, default=6.0, help="the arm counts as back at rest within this [deg]")
    f = sub.add_parser("fit")
    f.add_argument("run_dir")
    f.add_argument("--thresh", type=float, default=0.015)
    f.add_argument("--iters", type=int, default=400)
    f.add_argument("--install", action="store_true", help="copy the result to grasp/config/T_base_cam.json (keeps a backup)")
    f.add_argument("--marker-link", default="auto", help="URDF link the marker is fixed to (gripper, link5, link4, ...) or auto")
    for p in (c, f):
        p.add_argument("--marker-id", type=int, default=0)
        p.add_argument("--marker-size", type=float, default=None, help="marker side [m], used when the depth is missing")
    a = ap.parse_args(argv)
    return collect(a) if a.cmd == "collect" else fit(a)


if __name__ == "__main__":
    raise SystemExit(main())
