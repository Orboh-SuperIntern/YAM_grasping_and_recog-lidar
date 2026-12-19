#!/usr/bin/env python3
"""Pre-run sync + calibration check of the station (2026-12-18): the clock, the stand camera and the LiDAR, checked
against things known exactly in the arm's own frame. **--go moves the arm** (slowly, over the EMPTY table): a person
at the robot, e-stop in hand.

Why (12-18): the LiDAR was refused in all 9 rounds of the full-clearing run (its box had moved ~1 deg / 17 mm since
the 12-10 calibration, and the camera cross-check needs bare table), and its time sync had been broken since the
morning's reboot. So before every session:

  1. Clock: the LiDAR is gPTP-locked to the Orin (its diag page says "Locked") and its newest scan is stamped within
     CLOCK_MAX_AGE of the Orin clock, with the normal sweep lag.
  2. Free poses: a session starts with the tarp on the table, so the table need not be bare. With the arm at rest,
     the LiDAR's scan shows what is on the table; a pose is used only if nothing (but the table) is within POSE_FREE
     of the arm there, so the arm never moves into the tarp or an object, and only arm points enter the fit. Fewer
     than MIN_FREE_POSES free poses: blocked before the arm moves. (How much of the frame is covered is reported.)
  3. Camera (hand-eye): at every pose the ArUco marker on link4 (grasp/handeye.py detect_aruco, centre from depth)
     must be where FK + T_base_cam.json put it: median <= CAM_OK and max <= CAM_OK_MAX passes; a median up to
     CAM_REFIT is a small drift: T_base_cam is refitted from these poses (accepted if rms <= CAM_REFIT_RMS and the move
     is within CAM_MAX_SHIFT / CAM_MAX_TURN); more: FAIL, the run must not start (the camera drives every grasp).
  4. LiDAR: its tilt and height from the table the arm touched (grasp/lidar_armcal.py level_to_table, on the scan
     taken with the arm at rest). Level within 0.5 deg / 3 mm: nothing to do. Drifted up to 2.5 deg / 30 mm:
     re-levelled, T_base_lidar.json updated (backup kept) and this rest scan becomes the room alignment's reference
     (grasp/lidar_pose.py). More: reported, the session runs camera only until grasp/tools/lidar_calib.py is redone.
     The heading and x / y are NOT taken from the arm: 12-18, its fit over 20 poses moved the LiDAR 10 cm for a
     residual only 0.5 mm better (the links look like smooth tubes from 0.8 m); they come from the calibration and the
     room alignment. How far the LiDAR's arm points sit from the URDF meshes is reported as a check.
  5. --handeye: the stand camera's hand-eye calibration redone automatically (20 poses, handeye_poses.json; the
     same fit as grasp/handeye.py, each pose also left out once), installed only if rms <= 3 mm and the left-out
     poses are predicted within 5 mm. 12-18: the camera had turned 3.6 deg since 12-02 (marker 31 mm off -> 1.9 mm).

    python grasp/tools/station_calib.py --make-poses            # once: 6 poses over the frame -> calib_poses.json
    python grasp/tools/station_calib.py                          # dry: clock, LiDAR, empty table, the moves checked
    python grasp/tools/station_calib.py --go [--install]         # moves, measures, writes grasp/runs/calib_<time>/
    python grasp/tools/station_calib.py --analyze grasp/runs/calib_<time> [--install]   # again on saved data
    python grasp/tools/station_calib.py --handeye [--make-poses | --go --install]       # the camera's hand-eye

Exit codes: 0 = the camera is fine (the run may start; read report.json for the LiDAR and clock), 3 = blocked before
moving (too few poses free of the tarp, a move fails the checks, no poses), 4 = camera FAIL (do not run), 1 = error /
stopped.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import sys
import time
import urllib.request

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
sys.path.insert(0, REPO)

CFG = os.path.join(REPO, "grasp", "config")
POSES = os.environ.get("GRASP_CALIB_POSES", os.path.join(CFG, "calib_poses.json"))
HE_POSES = os.environ.get("GRASP_HANDEYE_POSES", os.path.join(CFG, "handeye_poses.json"))
T_BASE_CAM = os.environ.get("GRASP_T_BASE_CAM", os.path.join(CFG, "T_base_cam.json"))
T_BASE_LIDAR = os.environ.get("GRASP_T_BASE_LIDAR", os.path.join(CFG, "T_base_lidar.json"))
LIDAR_DIAG = os.environ.get("GRASP_LIDAR_DIAG", "http://192.168.1.200/diag_data.json")

SPEED_DPS = 15.0            # every calibration move
POSE_CLEAR = 0.08           # every arm point at least this far above the table at a calibration pose [m]
BETWEEN_CLEAR = 0.05        # ... during the moves between poses [m]
MOVE_CLEAR = 0.02           # ... out of and back to rest (as run_grasp's transits, --arm-clear) [m]
TIP_HEIGHTS = (0.18, 0.35)  # fingertips above the table at the poses [m]
SETTLE_S = 1.0
CLOCK_MAX_AGE = 1.0         # newest scan stamp vs the Orin clock [s]
LAG_RANGE = (0.03, 0.30)    # arrival - stamp of a scan (a 100 ms sweep + transport: ~0.12 s when locked) [s]
EMPTY_H = 0.03              # "covered": something this far above the table (reported only) [m]
POSE_FREE = 0.06            # nothing but the table this close to the arm at a pose [m]
FREE_MAX_POINTS = 15        # ... at most this many LiDAR points (noise, dust)
REST_MARGIN = 0.08          # points this close to the arm at rest are the arm (meshes + marker plate + cable) [m]
MIN_FREE_POSES = 4
MOVING = ("link2", "link3", "link4", "link5", "gripper", "tip_left", "tip_right")
# --handeye: the automatic hand-eye calibration of the stand camera (replaces moving the arm by hand, handeye.py)
HE_N = 20                   # poses
HE_HEIGHTS = (0.12, 0.40)   # fingertips above the table [m]: more spread than the check's poses
HE_MIN = 12                 # marker detections needed
HE_INLIER = 0.010           # a detection within this of the fit counts [m]
HE_MAX_RMS = 0.003          # installed only if the fit's rms is at most this [m] (12-02: 1.7 mm over 30 poses)
HE_MAX_LOO = 0.005          # ... and each pose left out of the fit is still predicted within this (median) [m]
CAM_OK, CAM_OK_MAX = 0.005, 0.010
CAM_REFIT = 0.015
CAM_REFIT_RMS = 0.003
CAM_MAX_SHIFT, CAM_MAX_TURN = 0.02, 2.0
MIN_MARKERS = 4
MARKER_CONE_DEG = 55.0      # a pose shows the marker if the camera is within this of the marker's facing direction


def jload(p):
    with open(p) as f:
        return json.load(f)


# ---- 1. clock -------------------------------------------------------------------------------------------------
def lidar_sync_state(url: str = LIDAR_DIAG, timeout: float = 2.0) -> str | None:
    """The LiDAR's own PTP state ("Locked" when it follows this Orin), None when its web page doesn't answer."""
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return str(json.load(r).get("sync_sts", "")).strip() or None
    except Exception:  # noqa: BLE001
        return None


def clock_check(status: dict, sync: str | None, now: float | None = None) -> tuple[bool, str]:
    """(ok, line) from the snapshot server's status and the LiDAR's sync state."""
    now = time.time() if now is None else now
    if not status or not status.get("n_scans"):
        return False, "clock: NOT checked: the LiDAR snapshot server has no scans"
    age = now - float(status["last_stamp"])
    lag = float(status.get("lag_s", float("nan")))
    why = []
    if sync != "Locked":
        why.append(f"the LiDAR's PTP state is {sync or 'unknown'} (needs Locked: sudo systemctl restart rslidar-ptp)")
    if not (-0.05 <= age <= CLOCK_MAX_AGE):
        why.append(f"its newest scan is stamped {age:+.1f} s from the Orin clock (restart the LiDAR driver)")
    if not (LAG_RANGE[0] <= lag <= LAG_RANGE[1]):
        why.append(f"scan lag {lag:.3f} s outside {LAG_RANGE[0]}-{LAG_RANGE[1]} s")
    if why:
        return False, "clock: NOT locked: " + "; ".join(why)
    return True, f"clock: locked (PTP {sync}, newest scan {age * 1000:.0f} ms old, lag {lag * 1000:.0f} ms)"


# ---- 2. empty table -------------------------------------------------------------------------------------------
def in_polygon(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    """Even-odd rule: which of the (n, 2) points lie inside the polygon (m, 2)."""
    x, y = pts[:, 0][:, None], pts[:, 1][:, None]
    x0, y0 = poly[:, 0][None], poly[:, 1][None]
    x1, y1 = np.roll(poly[:, 0], -1)[None], np.roll(poly[:, 1], -1)[None]
    cross = ((y0 > y) != (y1 > y)) & (x < (x1 - x0) * (y - y0) / np.where(y1 == y0, 1e-12, y1 - y0) + x0)
    return (cross.sum(1) % 2) == 1


def pose_obstacles(B: np.ndarray, P_pose: np.ndarray, P_rest: np.ndarray, table) -> int:
    """LiDAR points (base frame, the arm at rest) within POSE_FREE of the arm at a pose: not the table (within 1.5 cm
    of its plane) and not the arm itself at rest (within REST_MARGIN of its meshes: the ArUco plate on link4 and the
    cable stick out of them; 12-18: 4 cm left 69 such points 'near' a pose over the bare table)."""
    from scipy.spatial import cKDTree
    n, d = np.asarray(table[0], float), float(table[1])
    lo, hi = P_pose.min(0) - POSE_FREE, P_pose.max(0) + POSE_FREE
    C = B[(B > lo).all(1) & (B < hi).all(1)]
    C = C[C @ n + d > 0.015]
    if not len(C):
        return 0
    dr, _ = cKDTree(P_rest).query(C, distance_upper_bound=REST_MARGIN)
    C = C[~np.isfinite(dr)]
    if not len(C):
        return 0
    dp, _ = cKDTree(P_pose).query(C, distance_upper_bound=POSE_FREE)
    return int(np.isfinite(dp).sum())


def table_cover(B: np.ndarray, poly_xy: np.ndarray, table, arm_P: np.ndarray | None = None,
                cell: float = 0.02) -> float:
    """Share of the frame's cells (base x,y) holding LiDAR points more than EMPTY_H above the table (points within
    4 cm of the arm at rest left out)."""
    n, d = np.asarray(table[0], float), float(table[1])
    lo, hi = poly_xy.min(0), poly_xy.max(0)
    xs, ys = np.arange(lo[0], hi[0], cell) + cell / 2, np.arange(lo[1], hi[1], cell) + cell / 2
    gx, gy = np.meshgrid(xs, ys)
    inside = in_polygon(np.c_[gx.ravel(), gy.ravel()], poly_xy).reshape(gx.shape)
    if not inside.any():
        return 0.0
    h = B @ n + d
    P = B[(h > EMPTY_H) & (h < 0.6)]
    if arm_P is not None and len(P):
        from scipy.spatial import cKDTree
        dd, _ = cKDTree(arm_P).query(P, distance_upper_bound=0.04)
        P = P[~np.isfinite(dd)]
    ix = np.floor((P[:, 0] - lo[0]) / cell).astype(int)
    iy = np.floor((P[:, 1] - lo[1]) / cell).astype(int)
    ok = (ix >= 0) & (ix < len(xs)) & (iy >= 0) & (iy < len(ys))
    occ = np.zeros_like(inside)
    occ[iy[ok], ix[ok]] = True
    return float((occ & inside).sum() / inside.sum())


# ---- 3. camera ------------------------------------------------------------------------------------------------
def marker_points(ik, Q_deg, link: str, off) -> np.ndarray:
    return np.array([ik.fk_T(np.deg2rad(q), link)[:3, :3] @ off + ik.fk_T(np.deg2rad(q), link)[:3, 3] for q in Q_deg])


def camera_verdict(err_m: np.ndarray) -> str:
    """"ok" / "refit" / "fail" from the per-pose marker errors [m]."""
    if len(err_m) < MIN_MARKERS:
        return "fail"
    med, mx = float(np.median(err_m)), float(np.max(err_m))
    if med <= CAM_OK and mx <= CAM_OK_MAX:
        return "ok"
    if med <= CAM_REFIT:
        return "refit"
    return "fail"


def refit_camera(T_bc: np.ndarray, P_cam: np.ndarray, P_pred: np.ndarray) -> tuple[np.ndarray, float]:
    """T_base_cam that puts the camera's marker points on the FK ones (marker offset kept). Returns (T, rms)."""
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation as Rot

    def res(x):
        R = Rot.from_rotvec(x[:3]).as_matrix()
        return ((P_cam @ R.T + x[3:]) - P_pred).ravel()
    x0 = np.r_[Rot.from_matrix(T_bc[:3, :3]).as_rotvec(), T_bc[:3, 3]]
    x = least_squares(res, x0, loss="soft_l1", f_scale=0.005).x
    T = np.eye(4); T[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix(); T[:3, 3] = x[3:]
    e = np.linalg.norm(res(x).reshape(-1, 3), axis=1)
    return T, float(np.sqrt(np.mean(e ** 2)))


def marker_facing(ik, he_dir: str, link: str, off, T_bc) -> np.ndarray:
    """The marker's facing direction in its link's frame: the mean direction to the camera over the hand-eye
    samples (all of them saw the marker)."""
    s = np.load(os.path.join(he_dir, "samples.npz"))
    cam = T_bc[:3, 3]
    v = []
    for q in s["q_deg"]:
        T = ik.fk_T(np.deg2rad(q), link)
        m = T[:3, :3] @ off + T[:3, 3]
        u = cam - m
        v.append(T[:3, :3].T @ (u / np.linalg.norm(u)))
    v = np.mean(v, 0)
    return v / np.linalg.norm(v)


# ---- poses ----------------------------------------------------------------------------------------------------
def make_poses(n: int = 6, samples: int = 6000, seed: int = 0, heights=TIP_HEIGHTS, margin: float = 0.10,
               tries: int = 30) -> dict:
    """n poses over the frame, sampled in joint space around the region where the marker was seen in the hand-eye
    run (the fingers-down orientation barely reaches 20-30 cm here; the calibration doesn't need it). Kept: every
    arm point POSE_CLEAR above the table, fingertips TIP_HEIGHTS above it and over the frame (+10 cm), the marker
    facing the camera within MARKER_CONE_DEG and inside the image; then spread out (farthest point over the
    fingertips' position and the wrist turn), ordered from rest and every move checked."""
    from grasp import arm as armcfg
    from grasp import contact, sheet_frame
    from grasp.plan import arm_points, in_keepout
    from grasp.run_grasp import Blocked
    from ik.yam_ik import YamIK

    ik = YamIK()
    cam = jload(T_BASE_CAM)
    T_bc = np.array(cam["T_base_cam"]); link = cam["marker_link"]; off = np.array(cam["marker_in_link_m"])
    he = cam["run_dir"]
    he_q = np.load(os.path.join(he, "samples.npz"))["q_deg"]
    K = np.load(os.path.join(he, "samples.npz"))["K"]
    face = marker_facing(ik, he, link, off, T_bc)
    n_b, d_b = contact.load_table() or (np.array([0, 0, 1.0]), 0.0)
    poly = sheet_frame.polygon_on_table(K, T_bc, floor_z=-d_b)
    plo, phi = poly.min(0) - margin, poly.max(0) + margin
    rest = np.deg2rad(armcfg.rest_deg())
    boxes = armcfg.keepout_boxes()
    qlo, qhi = he_q.min(0) - 10.0, he_q.max(0) + 10.0
    qlo[5], qhi[5] = -60.0, 60.0                       # the last joint turns the wrist: more turn, more views
    rng = np.random.default_rng(seed)
    cands = []
    for qd in rng.uniform(qlo, qhi, (samples, 6)):
        q = np.deg2rad(qd)
        if not ik.within_limits(q):
            continue
        P = arm_points(ik, q)
        if float(np.min(P @ n_b + d_b)) < POSE_CLEAR or in_keepout(P, boxes):
            continue
        tip = ik.fk_T(q, "tcp")[:3, 3]
        h = float(tip @ n_b + d_b)
        if not (heights[0] <= h <= heights[1]) or np.any(tip[:2] < plo) or np.any(tip[:2] > phi):
            continue
        T4 = ik.fk_T(q, link)
        m = T4[:3, :3] @ off + T4[:3, 3]
        u = T_bc[:3, 3] - m
        ang = float(np.degrees(np.arccos(np.clip((T4[:3, :3] @ face) @ (u / np.linalg.norm(u)), -1, 1))))
        pc = np.linalg.inv(T_bc) @ np.r_[m, 1]
        uv = (K @ pc[:3])[:2] / pc[2] if pc[2] > 0 else np.array([-1.0, -1.0])
        if ang > MARKER_CONE_DEG or not (30 < uv[0] < 610 and 30 < uv[1] < 450):
            continue
        cands.append({"q": q, "tip": tip, "h": h, "marker_deg": ang})
    if len(cands) < n:
        raise SystemExit(f"[calib] only {len(cands)} usable poses found over the frame (need {n})")
    c = np.r_[poly.mean(0), np.mean(heights)]
    for _ in range(tries):
        if len(cands) < n:
            break
        poses = _choose(cands, n, c, rest)
        poses.update(frame_xy=poly.round(4).tolist(), made=time.strftime("%Y-%m-%d %H:%M:%S"),
                     candidates=len(cands), T_base_cam_created=cam.get("created"), speed_dps=SPEED_DPS)
        try:
            poses["path"] = plan_route(poses)
            check_moves(poses)
            return poses
        except Blocked as e:
            msg = str(e)
            k = int(msg.split("to pose ")[1].split()[0]) if "to pose " in msg else n
            bad = poses["_idx"][k - 1]
            print(f"[calib] {e}: dropping that pose and choosing again", flush=True)
            cands = [p for j, p in enumerate(cands) if j != bad]
    raise SystemExit("[calib] no set of poses passes the move checks")


def _choose(cands: list, n: int, c: np.ndarray, rest: np.ndarray) -> dict:
    """Farthest point over (fingertip position, wrist turn) from the candidate nearest c, ordered from rest."""
    feat = np.array([np.r_[k["tip"], 0.3 * np.sin(k["q"][5]), 0.3 * np.cos(k["q"][5])] for k in cands])
    pick = [int(np.argmin(np.linalg.norm(feat[:, :3] - c, axis=1)))]
    dmin = np.linalg.norm(feat - feat[pick[0]], axis=1)
    while len(pick) < n:
        i = int(np.argmax(dmin)); pick.append(i)
        dmin = np.minimum(dmin, np.linalg.norm(feat - feat[i], axis=1))
    order = sorted(pick, key=lambda j: cands[j]["q"][0])        # sweep the base joint once: short moves
    return {"q_deg": [np.rad2deg(cands[i]["q"]).round(3).tolist() for i in order],
            "tip_xyz": [cands[i]["tip"].round(4).tolist() for i in order],
            "tip_h": [round(cands[i]["h"], 4) for i in order],
            "marker_deg": [round(cands[i]["marker_deg"], 1) for i in order], "_idx": order}


def route(poses: dict) -> list:
    """The order of the moves: pose indices, with "rest" where a direct move between two poses is not clear
    (poses["path"] when make_poses wrote one, else every pose in order)."""
    return poses.get("path") or list(range(len(poses["q_deg"])))


def check_moves(poses: dict) -> None:
    """Every calibration move against the table, the joint limits and the keep-out boxes (run_grasp.check_segment):
    the arm BETWEEN_CLEAR above the table between poses, MOVE_CLEAR (as run_grasp's transits) out of / back to rest."""
    from grasp import arm as armcfg
    from grasp import contact
    from grasp.run_grasp import check_segment
    from ik.yam_ik import YamIK
    ik = YamIK()
    n_b, d_b = contact.load_table() or (np.array([0, 0, 1.0]), 0.0)
    rest = np.deg2rad(armcfg.rest_deg())
    path = ["rest"] + route(poses) + ["rest"]
    q = [rest if p == "rest" else np.deg2rad(poses["q_deg"][p]) for p in path]
    for i in range(len(path) - 1):
        clear = MOVE_CLEAR if "rest" in (path[i], path[i + 1]) else BETWEEN_CLEAR
        check_segment(ik, q[i], q[i + 1], n_b, d_b, clear, armcfg.keepout_boxes(), f"calibration move {i + 1}")


def plan_route(poses: dict) -> list:
    """Pose order with "rest" inserted where a direct move fails the checks; raises Blocked if a pose can't be
    reached even from rest."""
    from grasp import arm as armcfg
    from grasp import contact
    from grasp.run_grasp import Blocked, check_segment
    from ik.yam_ik import YamIK
    ik = YamIK()
    n_b, d_b = contact.load_table() or (np.array([0, 0, 1.0]), 0.0)
    rest = np.deg2rad(armcfg.rest_deg())
    boxes = armcfg.keepout_boxes()
    Q = [np.deg2rad(q) for q in poses["q_deg"]]
    path, cur = [], "rest"
    for k in range(len(Q)):
        if cur != "rest":
            try:
                check_segment(ik, Q[cur], Q[k], n_b, d_b, BETWEEN_CLEAR, boxes, "direct")
                path.append(k); cur = k
                continue
            except Blocked:
                path.append("rest")
        check_segment(ik, rest, Q[k], n_b, d_b, MOVE_CLEAR, boxes, f"rest to pose {k + 1}")
        path.append(k); cur = k
    return path


# ---- measuring ------------------------------------------------------------------------------------------------
def save_lidar(path: str, snap, status: dict) -> None:
    np.savez_compressed(path, points=snap.points, intensity=snap.intensity, scan=snap.scan, stamps=snap.stamps,
                        frame_id=np.array(snap.frame_id), gravity=np.asarray(status.get("gravity", [np.nan] * 3), float))


def sensor_helper(out: str) -> int:
    """The measuring side, in its OWN process (--sensor-helper): the camera and the LiDAR snapshot never run inside
    the process that holds i2rt's control loop (12-18 13:21: a RealSense start in that process stalled the loop and
    motor 2's watchdog dropped the arm; the same as 12-02, see run_grasp's recorder). Reads "k t0" lines on stdin,
    saves color_k.jpg, depth_k.npy, lidar_k.npz, cam_k.npz, answers "DONE k <points>" (or "FAIL k <why>")."""
    import cv2

    from grasp.capture import capture
    from grasp.lidar import LidarClient

    cli = LidarClient()
    capture(warmup=10, temporal_frames=1)          # wake the camera before the arm connects
    print("READY", flush=True)
    for line in sys.stdin:
        try:
            k, t0 = int(line.split()[0]), float(line.split()[1])
            col, dep, K, _ = capture(warmup=10, temporal_frames=3)
            st = cli.status()
            snap = cli.snapshot(seconds=1.0, min_stamp=t0 if st.get("n_scans") else None)
            cv2.imwrite(os.path.join(out, f"color_{k:02d}.jpg"), col)
            np.save(os.path.join(out, f"depth_{k:02d}.npy"), dep.astype(np.float32))
            save_lidar(os.path.join(out, f"lidar_{k:02d}.npz"), snap, st)
            np.savez(os.path.join(out, f"cam_{k:02d}.npz"), K=K)
            print(f"DONE {k} {len(snap)}", flush=True)
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {line.split()[0]} {type(e).__name__}: {e}".replace("\n", " "), flush=True)
    return 0


def _ask(helper, k: int, t0: float, timeout: float = 60.0) -> str:
    import select
    helper.stdin.write(f"{k} {t0}\n"); helper.stdin.flush()
    end = time.time() + timeout
    while time.time() < end:
        r, _, _ = select.select([helper.stdout], [], [], max(0.0, end - time.time()))
        if not r:
            break
        line = helper.stdout.readline()
        if not line:
            return "FAIL helper exited"
        if line.startswith(("DONE", "FAIL")):
            return line.strip()
        print("    " + line, end="", flush=True)
    return "FAIL no answer from the sensor helper"


def collect(out: str, poses: dict, channel: str | None) -> int:
    import subprocess

    from grasp import arm as armcfg
    from grasp import gripper as grip
    from grasp.run_grasp import shutdown
    from grasp.yam_robot import MotionAborted, YamArm

    rest = np.deg2rad(armcfg.rest_deg())
    with open(os.path.join(out, "poses_used.json"), "w") as f:
        json.dump(poses, f, indent=1)
    # the sensors first, in their own process, BEFORE the robot (their start-up load must not overlap i2rt's loop)
    helper = subprocess.Popen([sys.executable, "-u", os.path.abspath(__file__), "--sensor-helper", out],
                              cwd=REPO, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                              text=True, bufsize=1)
    t_w = time.time()
    while True:
        line = helper.stdout.readline()
        if line.startswith("READY"):
            break
        if not line or time.time() - t_w > 60:
            helper.kill()
            print("[calib] the sensor helper did not start (camera?): the arm did not move", flush=True)
            return 3
    print(f"[calib] sensors ready in their own process ({time.time() - t_w:.0f} s)", flush=True)
    arm = YamArm.connect(channel)
    rc = 0
    try:
        arm.set_gripper(grip.OPEN, 1.0, "open (the arm model has the jaws open)")
        for k in route(poses):
            if k == "rest":
                arm.move_to(rest, SPEED_DPS, label="via rest (a direct move would not be clear)")
                continue
            qd = poses["q_deg"][k]
            arm.move_to(np.deg2rad(qd), SPEED_DPS, label=f"calibration pose {k + 1}/{len(poses['q_deg'])}")
            time.sleep(SETTLE_S)
            t0 = time.time()
            q = np.rad2deg(arm.q())
            ans = _ask(helper, k, t0)
            if not arm.alive():
                raise MotionAborted("i2rt's control loop stopped while measuring")
            if not ans.startswith("DONE"):
                print(f"[calib] pose {k + 1}: not measured ({ans})", flush=True)
                continue
            K = np.load(os.path.join(out, f"cam_{k:02d}.npz"))["K"]
            np.savez(os.path.join(out, f"pose_{k:02d}.npz"), q_deg=q, K=K, t=t0)
            print(f"[calib] pose {k + 1}: q {np.round(q, 1).tolist()}, LiDAR {ans.split()[2]} points", flush=True)
        arm.move_to(rest, SPEED_DPS, label="back to rest")
    except MotionAborted as e:
        print(f"[calib] stopped: {e}", flush=True)
        rc = 1
    finally:
        shutdown(arm, rest)
        try:
            helper.stdin.close(); helper.wait(timeout=10)
        except Exception:  # noqa: BLE001
            helper.kill()
    return rc


def analyze(out: str, install: bool) -> dict:
    import cv2

    from grasp import contact, handeye
    from grasp import lidar_armcal as lac
    from grasp.arm_model import ArmModel
    from ik.yam_ik import YamIK

    ik = YamIK()
    cam = jload(T_BASE_CAM)
    T_bc = np.array(cam["T_base_cam"]); link = cam["marker_link"]; off = np.array(cam["marker_in_link_m"])
    mid = int(cam.get("marker_id", 20))
    tab = contact.load_table()
    rep = jload(os.path.join(out, "report.json")) if os.path.exists(os.path.join(out, "report.json")) else {}
    ks = sorted(int(f[5:7]) for f in os.listdir(out) if f.startswith("pose_") and f.endswith(".npz"))
    Q, P_cam, P_pred, tiles, errs = [], [], [], [], []
    for k in ks:
        z = np.load(os.path.join(out, f"pose_{k:02d}.npz"))
        q, K = z["q_deg"], z["K"]
        Q.append(q)
        col = cv2.imread(os.path.join(out, f"color_{k:02d}.jpg"))
        dep = np.load(os.path.join(out, f"depth_{k:02d}.npy"))
        hit = handeye.detect_aruco(col, dep, K, mid)
        pred = marker_points(ik, [q], link, off)[0]
        img = col.copy()
        pc = np.linalg.inv(T_bc) @ np.r_[pred, 1]
        if pc[2] > 0:
            u, v = (K @ pc[:3])[:2] / pc[2]
            cv2.circle(img, (int(u), int(v)), 10, (0, 255, 0), 2)
        if hit is not None:
            P_cam.append(hit[0]); P_pred.append(pred)
            e = float(np.linalg.norm(T_bc[:3, :3] @ hit[0] + T_bc[:3, 3] - pred)); errs.append(e)
            cv2.circle(img, hit[1], 4, (0, 0, 255), -1)
            txt, colr = f"pose {k + 1}: {e * 1000:.1f} mm", (0, 255, 0) if e <= CAM_OK_MAX else (0, 0, 255)
        else:
            txt, colr = f"pose {k + 1}: marker not seen", (0, 200, 255)
        cv2.putText(img, txt, (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.8, colr, 2)
        tiles.append(cv2.resize(img, (320, 240)))
    while len(tiles) % 3:
        tiles.append(np.zeros((240, 320, 3), np.uint8))
    if tiles:
        cv2.imwrite(os.path.join(out, "marker_check.jpg"),
                    np.vstack([np.hstack(tiles[r:r + 3]) for r in range(0, len(tiles), 3)]))
    errs = np.array(errs)
    verdict = camera_verdict(errs)
    camrep = {"verdict": verdict, "seen": int(len(errs)), "poses": len(ks),
              "err_mm": (errs * 1000).round(1).tolist(),
              "median_mm": float(np.median(errs) * 1000) if len(errs) else None}
    if verdict == "refit":
        T_new, rms = refit_camera(T_bc, np.array(P_cam), np.array(P_pred))
        dT = T_new @ np.linalg.inv(T_bc)
        turn = float(np.degrees(np.arccos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1))))
        shift = float(np.linalg.norm(T_new[:3, 3] - T_bc[:3, 3]))
        camrep.update(refit_rms_mm=rms * 1000, refit_turn_deg=turn, refit_shift_mm=shift * 1000)
        if rms <= CAM_REFIT_RMS and shift <= CAM_MAX_SHIFT and turn <= CAM_MAX_TURN:
            camrep["T_base_cam"] = T_new.tolist()
            if install:
                dst = T_BASE_CAM
                shutil.copy(dst, dst.replace(".json", time.strftime(".%Y%m%d_%H%M%S.json")))
                new = dict(cam, T_base_cam=T_new.tolist(), created=time.strftime("%Y-%m-%d %H:%M:%S"),
                           refit_from=os.path.abspath(out), refit_rms_m=rms)
                with open(dst, "w") as f:
                    json.dump(new, f, indent=2)
                camrep["installed"] = True
                T_bc = T_new
        else:
            camrep["verdict"] = verdict = "fail"
            camrep["why"] = (f"refit rms {rms * 1000:.1f} mm, move {turn:.2f} deg / {shift * 1000:.0f} mm: more than a "
                             f"drift, redo the hand-eye calibration (grasp/handeye.py)")
    # LiDAR: tilt + height from the table the arm touched (installed when it drifted a little); the arm fit only
    # reports how well the arm's points sit on its meshes (it can't fix the heading: grasp/lidar_armcal.py)
    from grasp import arm as armcfg
    from grasp import lidar_pose as lp
    m = ArmModel(ik)
    calib = jload(T_BASE_LIDAR)
    T_bl = np.array(calib["T_base_lidar"])
    rest_p = os.path.join(out, "lidar_rest.npz")
    P_rest = m.points(np.deg2rad(armcfg.rest_deg()))[0]
    from grasp import sheet_frame
    K0 = np.load(os.path.join(jload(T_BASE_CAM)["run_dir"], "samples.npz"))["K"]
    frame = sheet_frame.polygon_on_table(K0, T_bc, floor_z=-tab[1]) if tab else None
    T_new, lv = lac.level_to_table(np.load(rest_p)["points"], T_bl, tab, P_rest, region=frame) \
        if os.path.exists(rest_p) and tab else (T_bl, {"ok": False, "why": "no rest scan or no touched table plane"})
    lidrep = dict(lv)
    if not lv.get("ok"):
        lidrep["verdict"] = "unchecked"
    elif lv["tilt_deg"] <= lac.LEVEL_OK_DEG and abs(lv["offset_mm"]) <= lac.LEVEL_OK_MM:
        lidrep["verdict"] = "ok"; T_new = T_bl
    elif lv["tilt_deg"] <= lac.LEVEL_MAX_DEG and abs(lv["offset_mm"]) <= lac.LEVEL_MAX_MM:
        lidrep["verdict"] = "relevel"
    else:
        lidrep["verdict"] = "bad"; T_new = T_bl
    scans = [np.load(os.path.join(out, f"lidar_{k:02d}.npz"))["points"].astype(float) for k in ks]
    models = [m.points(np.deg2rad(Q[i]))[:2] for i in range(len(ks))]
    if scans:
        fa = lac.fit(scans, models, T_new, table=None, gates=(0.012,), iters=0)
        lidrep.update(arm_rmse_mm=fa.rmse * 1000, arm_points=fa.n_points)
        _draw_lidar(os.path.join(out, "lidar_arm.png"), scans, models, T_bl, T_new, tab)
    if lidrep["verdict"] == "relevel" and install:
        dst = T_BASE_LIDAR
        shutil.copy(dst, dst.replace(".json", time.strftime(".%Y%m%d_%H%M%S.json")))
        shutil.copy(rest_p, os.path.join(out, "lidar.npz"))       # the room alignment's new reference scan
        new = dict(calib, T_base_lidar=T_new.tolist(), T_cam_lidar=(np.linalg.inv(T_bc) @ T_new).tolist(),
                   T_base_cam=T_bc.tolist(), capture=os.path.abspath(out), created=time.strftime("%Y-%m-%d %H:%M:%S"),
                   note=calib.get("note", "") + f" | re-levelled by station_calib.py on {time.strftime('%Y-%m-%d %H:%M')} "
                        f"(tilt {lv['tilt_deg']:.2f} deg, height {lv['offset_mm']:+.1f} mm vs the touched table)")
        with open(dst, "w") as f:
            json.dump(new, f, indent=2)
        if os.path.exists(lp.LAST_GOOD):          # its pose belongs to the old calibration
            shutil.move(lp.LAST_GOOD, lp.LAST_GOOD.replace(".npz", time.strftime(".before_%Y%m%d_%H%M%S.npz")))
        lidrep["installed"] = True
    rep.update(camera=camrep, lidar=lidrep, analyzed=time.strftime("%Y-%m-%d %H:%M:%S"))
    rep["verdict_lines"] = verdict_lines(rep)
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    return rep


def verdict_lines(rep: dict) -> list[str]:
    out = []
    c = rep.get("clock")
    if c:
        out.append(c["line"])
    cam = rep.get("camera")
    if cam:
        v = cam["verdict"]
        word = {"ok": "ok", "refit": "refit" + (" (installed)" if cam.get("installed") else " (not installed)"),
                "fail": "FAIL"}[v]
        out.append(f"camera: {word}: marker seen in {cam['seen']}/{cam['poses']} poses, median "
                   f"{cam['median_mm'] if cam['median_mm'] is None else round(cam['median_mm'], 1)} mm"
                   + (f"; {cam['why']}" if cam.get("why") else ""))
    lid = rep.get("lidar")
    if lid:
        v = lid["verdict"]
        if v == "unchecked":
            out.append(f"LiDAR: NOT checked: {lid.get('why')}")
        else:
            word = {"ok": "level", "relevel": "re-levelled" + (" (installed)" if lid.get("installed") else " (not installed)"),
                    "bad": "FAR OFF: camera only until recalibrated (grasp/tools/lidar_calib.py)"}[v]
            out.append(f"LiDAR: {word}: tilt {lid['tilt_deg']:.2f} deg, height {lid['offset_mm']:+.1f} mm vs the touched "
                       f"table ({lid['n']} points)" + (f"; arm points sit {lid['arm_rmse_mm']:.1f} mm from its meshes"
                                                      if lid.get("arm_rmse_mm") else ""))
    return out


def _draw_lidar(path, scans, models, T0, T1, tab):
    """Top and side views: the arm model (grey) with the LiDAR's arm points before (red) and after (green)."""
    import cv2
    W, H, s = 900, 450, 900
    img = np.full((H * 2, W, 3), 255, np.uint8)
    allP = np.vstack([P for P, _ in models])
    c = allP.mean(0)

    def put(P, color, view, r=1):
        a, b = (0, 1) if view == 0 else (0, 2)
        u = (W / 2 + (P[:, a] - c[a]) * s).astype(int)
        v = (H / 2 - (P[:, b] - c[b]) * s).astype(int) + view * H
        ok = (u >= 0) & (u < W) & (v >= view * H) & (v < (view + 1) * H)
        for x, y in zip(u[ok][::2], v[ok][::2]):
            cv2.circle(img, (int(x), int(y)), r, color, -1)
    for view in (0, 1):
        put(allP, (190, 190, 190), view)
        for T, colr in ((T0, (0, 0, 230)), (T1, (0, 170, 0))):
            for L, (P, _) in zip(scans, models):
                B = L @ T[:3, :3].T + T[:3, 3]
                lo, hi = P.min(0) - 0.03, P.max(0) + 0.03
                sel = (B > lo).all(1) & (B < hi).all(1)
                if tab is not None:
                    sel &= B @ tab[0] + tab[1] > 0.012
                put(B[sel], colr, view)
    cv2.putText(img, "top view (x right, y up)   grey = arm model, red = LiDAR before, green = after", (10, 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    cv2.putText(img, "side view (x right, z up)", (10, H + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 1)
    cv2.imwrite(path, img)


# ---- main -----------------------------------------------------------------------------------------------------
def preflight(out: str | None, poses: dict) -> dict:
    """Clock + what is on the table, the arm at rest. Saves the rest scan when `out` is given."""
    from grasp import arm as armcfg
    from grasp import contact, sheet_frame
    from grasp.arm_model import ArmModel
    from grasp.lidar import LidarClient

    cli = LidarClient()
    st = cli.status()
    ok, line = clock_check(st, lidar_sync_state())
    rep = {"clock": {"ok": ok, "line": line, "status": {k: v for k, v in st.items() if k != "gravity"}}}
    print(f"[calib] {line}", flush=True)
    snap = cli.snapshot(seconds=1.0)
    if out:
        save_lidar(os.path.join(out, "lidar_rest.npz"), snap, st)
    cam = jload(T_BASE_CAM)
    T_bc = np.array(cam["T_base_cam"])
    K = np.load(os.path.join(cam["run_dir"], "samples.npz"))["K"]
    tab = contact.load_table() or (np.array([0, 0, 1.0]), 0.0)
    poly = sheet_frame.polygon_on_table(K, T_bc, floor_z=-tab[1])
    T_bl = np.array(jload(T_BASE_LIDAR)["T_base_lidar"])
    B = snap.points.astype(float) @ T_bl[:3, :3].T + T_bl[:3, 3]
    m = ArmModel()
    P, _, _ = m.points(np.deg2rad(armcfg.rest_deg()))
    cover = table_cover(B, poly, tab, P)
    obst = [pose_obstacles(B, m.points(np.deg2rad(q), MOVING)[0], P, tab) for q in poses["q_deg"]]
    free = [k for k, c in enumerate(obst) if c <= FREE_MAX_POINTS]
    rep["table"] = {"cover": cover, "obstacle_points": obst, "free_poses": free}
    print(f"[calib] table: {cover:.0%} of the frame has something over {EMPTY_H * 100:.0f} cm; poses free of it "
          f"(nothing within {POSE_FREE * 100:.0f} cm of the arm): {[k + 1 for k in free]} of {len(obst)}"
          + ("" if len(free) == len(obst) else f" (points near the others: "
             + ", ".join(f"{k + 1}: {c}" for k, c in enumerate(obst) if c > FREE_MAX_POINTS) + ")"), flush=True)
    return rep


def fit_handeye(out: str, install: bool) -> dict:
    """Camera pose + marker spot on its link from the saved poses (as grasp/handeye.py fit: the same residuals, started
    from the current calibration, soft-L1 then plain least squares on the inliers), checked by leaving each pose out.
    Installed (old file kept with a date) only if rms <= HE_MAX_RMS, at least HE_MIN detections and the median
    left-out error <= HE_MAX_LOO. Writes handeye_check.jpg, T_base_cam.json and samples.npz (q_deg, K) in `out`."""
    import cv2
    from scipy.optimize import least_squares
    from scipy.spatial.transform import Rotation as Rot

    from grasp import handeye
    from ik.yam_ik import YamIK

    ik = YamIK()
    cam = jload(T_BASE_CAM)
    T_bc = np.array(cam["T_base_cam"]); link = cam["marker_link"]; off = np.array(cam["marker_in_link_m"])
    mid = int(cam.get("marker_id", 20))
    ks = sorted(int(f[5:7]) for f in os.listdir(out) if f.startswith("pose_") and f.endswith(".npz"))
    Q, P, Tf, imgs, uvs, K = [], [], [], [], [], None
    for k in ks:
        z = np.load(os.path.join(out, f"pose_{k:02d}.npz"))
        K = z["K"]
        col = cv2.imread(os.path.join(out, f"color_{k:02d}.jpg"))
        hit = handeye.detect_aruco(col, np.load(os.path.join(out, f"depth_{k:02d}.npy")), K, mid)
        if hit is None:
            continue
        Q.append(z["q_deg"]); P.append(hit[0]); Tf.append(ik.fk_T(np.deg2rad(z["q_deg"]), link))
        imgs.append(col); uvs.append(hit[1])
    rep = {"poses": len(ks), "seen": len(P)}
    if len(P) < HE_MIN:
        rep.update(ok=False, why=f"marker seen in {len(P)} of {len(ks)} poses (need {HE_MIN})")
        return rep
    P, Tf = np.array(P), np.array(Tf)

    def err(x, idx=slice(None)):
        return np.linalg.norm(handeye.residuals(x, P[idx], Tf[idx]).reshape(-1, 3), axis=1)
    x_old = np.r_[Rot.from_matrix(T_bc[:3, :3]).as_rotvec(), T_bc[:3, 3], off]
    x = least_squares(handeye.residuals, x_old, args=(P, Tf), loss="soft_l1", f_scale=0.005).x
    inl = np.where(err(x) < HE_INLIER)[0]
    x = least_squares(handeye.residuals, x, args=(P[inl], Tf[inl])).x
    e = err(x); inl = np.where(e < HE_INLIER)[0]
    rms = float(np.sqrt(np.mean(e[inl] ** 2))) if len(inl) else float("inf")
    loo = []
    for i in inl:
        rest = np.array([j for j in inl if j != i])
        xi = least_squares(handeye.residuals, x, args=(P[rest], Tf[rest])).x
        loo.append(float(err(xi, [i])[0]))
    loo_med = float(np.median(loo)) if loo else float("inf")
    T_new = np.eye(4); T_new[:3, :3] = Rot.from_rotvec(x[:3]).as_matrix(); T_new[:3, 3] = x[3:6]
    dT = T_new @ np.linalg.inv(T_bc)
    turn = float(np.degrees(np.arccos(np.clip((np.trace(dT[:3, :3]) - 1) / 2, -1, 1))))
    ok = rms <= HE_MAX_RMS and len(inl) >= HE_MIN and loo_med <= HE_MAX_LOO
    rep.update(ok=ok, inliers=int(len(inl)), rms_mm=rms * 1000, loo_median_mm=loo_med * 1000,
               loo_max_mm=float(np.max(loo)) * 1000 if loo else None,
               before_median_mm=float(np.median(err(x_old))) * 1000, after_err_mm=(e * 1000).round(1).tolist(),
               camera_moved_mm=float(np.linalg.norm(x[3:6] - T_bc[:3, 3])) * 1000, camera_turned_deg=turn,
               marker_moved_mm=float(np.linalg.norm(x[6:9] - off)) * 1000)
    if not ok:
        rep["why"] = (f"rms {rms * 1000:.1f} mm (max {HE_MAX_RMS * 1000:.0f}), left-out median {loo_med * 1000:.1f} mm "
                      f"(max {HE_MAX_LOO * 1000:.0f}), {len(inl)} inliers (min {HE_MIN})")
    # picture: green = where the new fit puts the marker, red = detected
    Tcb = np.linalg.inv(T_new); tiles = []
    for i in range(len(P)):
        img = imgs[i].copy()
        b = Tf[i][:3, :3] @ x[6:9] + Tf[i][:3, 3]; pc = Tcb[:3, :3] @ b + Tcb[:3, 3]
        if pc[2] > 0:
            u, v = (K @ pc)[:2] / pc[2]
            cv2.circle(img, (int(u), int(v)), 9, (0, 255, 0), 2)
        cv2.circle(img, uvs[i], 4, (0, 0, 255), -1)
        cv2.putText(img, f"#{i + 1} {e[i] * 1000:.1f} mm", (6, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (0, 255, 0) if e[i] < HE_INLIER else (0, 0, 255), 2)
        tiles.append(cv2.resize(img, (320, 240)))
    while len(tiles) % 5:
        tiles.append(np.zeros((240, 320, 3), np.uint8))
    cv2.imwrite(os.path.join(out, "handeye_check.jpg"), np.vstack([np.hstack(tiles[r:r + 5]) for r in range(0, len(tiles), 5)]))
    np.savez(os.path.join(out, "samples.npz"), q_deg=np.array(Q), K=K)
    new = dict(cam, T_base_cam=T_new.tolist(), marker_in_link_m=x[6:9].tolist(), rms_m=rms, inliers=int(len(inl)),
               frames=int(len(P)), run_dir=os.path.abspath(out), created=time.strftime("%Y-%m-%d %H:%M:%S"),
               loo_median_m=loo_med, method="grasp/tools/station_calib.py --handeye (arm moved automatically)")
    with open(os.path.join(out, "T_base_cam.json"), "w") as f:
        json.dump(new, f, indent=2)
    if ok and install:
        shutil.copy(T_BASE_CAM, T_BASE_CAM.replace(".json", time.strftime(".%Y%m%d_%H%M%S.json")))
        with open(T_BASE_CAM, "w") as f:
            json.dump(new, f, indent=2)
        rep["installed"] = True
    return rep


def handeye_lines(rep: dict) -> list[str]:
    if "rms_mm" not in rep:
        return [f"hand-eye: NOT fitted: {rep.get('why')}"]
    head = (f"hand-eye: {'OK' if rep['ok'] else 'REFUSED'}{' and installed' if rep.get('installed') else ''}: "
            f"marker seen in {rep['seen']}/{rep['poses']} poses, {rep['inliers']} inliers; rms {rep['rms_mm']:.1f} mm, "
            f"left-out median {rep['loo_median_mm']:.1f} mm (max {rep['loo_max_mm']:.1f}); before {rep['before_median_mm']:.1f} mm; "
            f"camera moved {rep['camera_moved_mm']:.1f} mm / {rep['camera_turned_deg']:.2f} deg, marker {rep['marker_moved_mm']:.1f} mm")
    return [head] + ([f"  refused: {rep['why']}"] if rep.get("why") else [])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--make-poses", action="store_true", help="choose the poses and write calib_poses.json")
    ap.add_argument("--go", action="store_true", help="MOVE the arm over the empty table and measure")
    ap.add_argument("--analyze", default=None, help="analyse a saved calib_<time> folder again (no motion)")
    ap.add_argument("--install", action="store_true", help="write accepted updates to T_base_cam.json / T_base_lidar.json")
    ap.add_argument("--channel", default=os.environ.get("GRASP_CAN_CHANNEL"))
    ap.add_argument("--handeye", action="store_true",
                    help=f"the automatic hand-eye calibration of the stand camera ({HE_N} poses, handeye_poses.json)")
    ap.add_argument("--sensor-helper", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)

    if a.sensor_helper:
        return sensor_helper(a.sensor_helper)
    poses_path = HE_POSES if a.handeye else POSES
    if a.make_poses:
        poses = (make_poses(HE_N, samples=20000, heights=HE_HEIGHTS, margin=0.15, tries=120) if a.handeye
                 else make_poses())
        poses.pop("_idx", None)
        with open(poses_path, "w") as f:
            json.dump(poses, f, indent=1)
        print(f"[calib] wrote {poses_path}: {len(poses['q_deg'])} poses from {poses['candidates']} usable; fingertips "
              + "; ".join(str(t) for t in poses["tip_xyz"]) + f"; marker {poses['marker_deg']} deg off the camera")
        return 0
    if a.analyze and a.handeye:
        rep = fit_handeye(a.analyze, a.install)
        for line in handeye_lines(rep):
            print(f"[calib] {line}")
        return 0 if rep.get("ok") else 4
    if a.analyze:
        rep = analyze(a.analyze, a.install)
        for line in rep["verdict_lines"]:
            print(f"[calib] {line}")
        return 4 if rep["camera"]["verdict"] == "fail" else 0

    if not os.path.exists(poses_path):
        print(f"[calib] Blocked: no {poses_path} (run --make-poses{' --handeye' if a.handeye else ''} once)")
        return 3
    poses = jload(poses_path)
    from grasp.run_grasp import Blocked
    try:
        check_moves(poses)
    except Blocked as e:
        print(e)
        return 3
    print(f"[calib] {len(poses['q_deg'])} poses, every move clears the table ({POSE_CLEAR * 100:.0f} cm at the poses, "
          f"{BETWEEN_CLEAR * 100:.0f} cm between them), the joint limits and the keep-out boxes; {SPEED_DPS:.0f} deg/s")
    out = os.path.join(REPO, "grasp", "runs", time.strftime(("handeye_auto_" if a.handeye else "calib_") + "%Y%m%d_%H%M%S")) \
        if a.go else None
    if out:
        os.makedirs(out)
    rep = preflight(out, poses)
    free = rep["table"]["free_poses"]
    if len(free) < (HE_MIN if a.handeye else MIN_FREE_POSES):
        print(f"[calib] Blocked: only {len(free)} poses are free of the tarp / objects (need {MIN_FREE_POSES}): "
              "clear around the arm, or skip the check (--skip-calib) and run camera only as before")
        if out:
            with open(os.path.join(out, "report.json"), "w") as f:
                json.dump(rep, f, indent=2)
        return 3
    if len(free) < len(poses["q_deg"]):
        poses = {k: v for k, v in poses.items() if k != "path"}
        poses["q_deg"] = [poses["q_deg"][k] for k in free]
        try:
            poses["path"] = plan_route(poses)
            check_moves(poses)
        except Blocked as e:
            print(f"{e} (with poses {[k + 1 for k in free]} only)")
            return 3
    if not a.go:
        print("[calib] DRY RUN (no --go): the arm did not move")
        return 0
    with open(os.path.join(out, "report.json"), "w") as f:
        json.dump(rep, f, indent=2)
    rc = collect(out, poses, a.channel)
    if rc:
        return rc
    if a.handeye:
        he = fit_handeye(out, a.install)
        rep["handeye"] = he
        with open(os.path.join(out, "report.json"), "w") as f:
            json.dump(rep, f, indent=2)
        for line in handeye_lines(he):
            print(f"[calib] {line}", flush=True)
        print(f"[calib] wrote {out}/report.json, handeye_check.jpg, T_base_cam.json", flush=True)
        return 0 if he.get("ok") else 4
    rep = analyze(out, a.install)
    for line in rep["verdict_lines"]:
        print(f"[calib] {line}", flush=True)
    print(f"[calib] wrote {out}/report.json, marker_check.jpg, lidar_arm.png", flush=True)
    return 4 if rep["camera"]["verdict"] == "fail" else 0


if __name__ == "__main__":
    raise SystemExit(main())
