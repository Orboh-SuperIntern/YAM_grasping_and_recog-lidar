"""Dataset recording for each executed grasp (grasp/run_grasp.py --go): cameras during the motion + run metadata.

<cap_dir>/exec/
  stand_color.mp4, stand_depth.npz      fixed D435i (GRASP_CAMERA_SERIAL)
  wrist_color.mp4, wrist_depth.npz      wrist D405 (GRASP_WRIST_SERIAL), if connected
     *_depth.npz: depth uint16 (N,H,W) in units of depth_scale, t_host (N,) [s, time.time()], t_device (N,) [ms],
                  K (3,3), depth_scale, color_index (N,): depth frame i is aligned to colour frame color_index[i] of
                  the mp4. Depth is kept every GRASP_REC_DEPTH_EVERY-th frame (default 3, i.e. 10 fps at 30 fps):
                  2026-12-18, compressing every depth frame of both cameras took ~25 s after every move.
  commands.npz                          100 Hz commanded / measured joints + gripper (grasp/yam_robot.py)
  robot.mcap                            every motor feedback frame from i2rt (position, velocity, effort, torques)
  meta.json                             result, timing, git commit, calibration, GRASP_* settings
grasp/runs/dataset.jsonl                one line per executed round (paths + labels)

Everything is on one clock (time.time()), so the joint data and the frames line up.
"""
from __future__ import annotations

import json
import os
import subprocess
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
INDEX = os.path.join(REPO, "grasp", "runs", "dataset.jsonl")


def _record(name: str, serial: str, out_dir: str, fps: int, w: int, h: int, stop_evt, n_frames, err_q) -> None:
    """Child process: colour mp4 + depth stack of one RealSense until stop_evt is set."""
    import cv2
    import pyrealsense2 as rs
    try:
        os.nice(10)  # never compete with the robot's control loop
    except OSError:
        pass
    try:
        pipe = rs.pipeline(); cfg = rs.config()
        cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
        cfg.enable_stream(rs.stream.depth, w, h, rs.format.z16, fps)
        prof = pipe.start(cfg)
    except Exception as e:  # noqa: BLE001  recording must never stop the robot run
        err_q.put(f"{type(e).__name__}: {e}")
        return
    try:
        scale = prof.get_device().first_depth_sensor().get_depth_scale()
        i = prof.get_stream(rs.stream.color).as_video_stream_profile().intrinsics
        K = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1.0]])
        align = rs.align(rs.stream.color)
        vw = cv2.VideoWriter(os.path.join(out_dir, f"{name}_color.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
        every = max(1, int(os.environ.get("GRASP_REC_DEPTH_EVERY", "3")))
        depth, t_host, t_dev, c_idx = [], [], [], []
        k = 0   # colour frames written
        while not stop_evt.is_set():
            try:
                fs = pipe.wait_for_frames(2000)
            except RuntimeError:
                continue
            keep = k % every == 0
            if keep:
                fs = align.process(fs)   # aligning is costly: only for the depth frames that are kept
            c, d = fs.get_color_frame(), fs.get_depth_frame()
            if not c or not d:
                continue
            vw.write(np.asanyarray(c.get_data()))
            if keep:
                depth.append(np.asanyarray(d.get_data()).copy())
                t_host.append(time.time()); t_dev.append(c.get_timestamp()); c_idx.append(k)
            k += 1
            n_frames.value += 1
        vw.release()
        if depth:
            np.savez_compressed(os.path.join(out_dir, f"{name}_depth.npz"), depth=np.stack(depth), t_host=np.array(t_host),
                                t_device=np.array(t_dev), color_index=np.array(c_idx), K=K, depth_scale=scale,
                                serial=serial, depth_every=every)
    except Exception as e:  # noqa: BLE001
        err_q.put(f"{type(e).__name__}: {e}")
    finally:
        try:
            pipe.stop()
        except Exception:  # noqa: BLE001
            pass


class CameraRecorder:
    """Records one RealSense in a SEPARATE PROCESS. 2026-12-02: recording in threads of the executor's own process
    stalled i2rt's control loop for 50-60 ms (GIL), the motors' communication watchdog tripped ('loss communication')
    and the robot stopped twice before moving."""

    def __init__(self, name: str, serial: str, out_dir: str, fps: int = 15, w: int = 640, h: int = 480):
        import multiprocessing as mp
        self.name, self.serial, self.out_dir = name, serial, out_dir
        ctx = mp.get_context("spawn")
        self._stop = ctx.Event()
        self._n = ctx.Value("i", 0)
        self._err = ctx.Queue()
        self._p = ctx.Process(target=_record, args=(name, serial, out_dir, fps, w, h, self._stop, self._n, self._err),
                              name=f"rec_{name}", daemon=True)
        self.error = None

    @property
    def n(self) -> int:
        return int(self._n.value)

    def start(self):
        self._p.start()
        return self

    def stop(self, timeout: float = 90.0):
        self._stop.set()
        self._p.join(timeout)
        if self._p.is_alive():
            self._p.terminate()
            self.error = "recorder did not stop in time"
        while not self._err.empty():
            self.error = self._err.get_nowait()


def start_cameras(out_dir: str) -> list:
    os.makedirs(out_dir, exist_ok=True)
    cams = []
    for name, var in (("stand", "GRASP_CAMERA_SERIAL"), ("wrist", "GRASP_WRIST_SERIAL")):
        if os.environ.get(var):
            cams.append(CameraRecorder(name, os.environ[var], out_dir).start())
    return cams


def git_commit() -> str:
    try:
        r = subprocess.run(["git", "-C", REPO, "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        dirty = subprocess.run(["git", "-C", REPO, "status", "--porcelain"], capture_output=True, text=True, timeout=5)
        return (r.stdout.strip() or "unknown") + ("-dirty" if dirty.stdout.strip() else "")
    except Exception:  # noqa: BLE001
        return "unknown"


def write_meta(cap_dir: str, out_dir: str, plan: dict, result: str, t0: float, t1: float, extra: dict | None = None) -> dict:
    tbc = os.environ.get("GRASP_T_BASE_CAM", os.path.join(REPO, "grasp", "config", "T_base_cam.json"))
    meta = {
        "cap_dir": os.path.abspath(cap_dir), "result": result,
        "t_start": t0, "t_end": t1, "duration_s": round(t1 - t0, 2),
        "started": time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(t0)),
        "git": git_commit(),
        "material": plan.get("material"), "mat_conf": plan.get("mat_conf"),
        "grasp": {k: plan.get(k) for k in ("score", "tilt_deg", "flip", "depth_m", "tcp_base", "tcp_to_object_m")},
        "place": {k: plan.get(k) for k in ("place_target_xy", "place_yaw_deg", "place_from_xy")},
        "T_base_cam": json.load(open(tbc)) if os.path.exists(tbc) else None,
        "env": {k: v for k, v in sorted(os.environ.items()) if k.startswith("GRASP_")},
    }
    meta.update(extra or {})
    with open(os.path.join(out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    files = sorted(os.listdir(out_dir))
    with open(INDEX, "a") as f:
        f.write(json.dumps({"cap_dir": meta["cap_dir"], "exec_dir": os.path.abspath(out_dir), "started": meta["started"],
                            "result": result, "material": meta["material"], "mat_conf": meta["mat_conf"],
                            "duration_s": meta["duration_s"], "git": meta["git"], "files": files}, default=str) + "\n")
    return meta
