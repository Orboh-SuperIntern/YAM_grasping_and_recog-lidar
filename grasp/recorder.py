"""Dataset recording for each executed grasp (grasp/run_grasp.py --go): cameras during the motion + run metadata.

<cap_dir>/exec/
  stand_color.mp4, stand_depth.npz      fixed D435i (GRASP_CAMERA_SERIAL)
  wrist_color.mp4, wrist_depth.npz      wrist D405 (GRASP_WRIST_SERIAL), if connected
     *_depth.npz: depth uint16 (N,H,W) in units of depth_scale, t_host (N,) [s, time.time()], t_device (N,) [ms],
                  K (3,3), depth_scale. Colour frame i in the mp4 = depth frame i (aligned to colour).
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
import threading
import time

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
INDEX = os.path.join(REPO, "grasp", "runs", "dataset.jsonl")


class CameraRecorder:
    """Colour mp4 + depth stack of one RealSense in a background thread."""

    def __init__(self, name: str, serial: str, out_dir: str, fps: int = 15, w: int = 640, h: int = 480):
        self.name, self.serial, self.out_dir, self.fps, self.w, self.h = name, serial, out_dir, fps, w, h
        self.error = None
        self.n = 0
        self._stop = threading.Event()
        self._th = None

    def start(self):
        self._th = threading.Thread(target=self._run, name=f"rec_{self.name}", daemon=True)
        self._th.start()
        return self

    def _run(self):
        import cv2
        import pyrealsense2 as rs
        try:
            pipe = rs.pipeline(); cfg = rs.config()
            cfg.enable_device(self.serial)
            cfg.enable_stream(rs.stream.color, self.w, self.h, rs.format.bgr8, self.fps)
            cfg.enable_stream(rs.stream.depth, self.w, self.h, rs.format.z16, self.fps)
            prof = pipe.start(cfg)
        except Exception as e:  # noqa: BLE001  recording must never stop the robot run
            self.error = f"{type(e).__name__}: {e}"
            return
        try:
            scale = prof.get_device().first_depth_sensor().get_depth_scale()
            i = prof.get_stream(rs.stream.color).as_video_stream_profile().intrinsics
            K = np.array([[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1.0]])
            align = rs.align(rs.stream.color)
            vw = cv2.VideoWriter(os.path.join(self.out_dir, f"{self.name}_color.mp4"), cv2.VideoWriter_fourcc(*"mp4v"),
                                 self.fps, (self.w, self.h))
            depth, t_host, t_dev = [], [], []
            while not self._stop.is_set():
                try:
                    fs = align.process(pipe.wait_for_frames(2000))
                except RuntimeError:
                    continue
                c, d = fs.get_color_frame(), fs.get_depth_frame()
                if not c or not d:
                    continue
                vw.write(np.asanyarray(c.get_data()))
                depth.append(np.asanyarray(d.get_data()).copy())
                t_host.append(time.time()); t_dev.append(c.get_timestamp())
                self.n += 1
            vw.release()
            if depth:
                np.savez_compressed(os.path.join(self.out_dir, f"{self.name}_depth.npz"), depth=np.stack(depth),
                                    t_host=np.array(t_host), t_device=np.array(t_dev), K=K, depth_scale=scale,
                                    serial=self.serial)
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
        finally:
            try:
                pipe.stop()
            except Exception:  # noqa: BLE001
                pass

    def stop(self, timeout: float = 60.0):
        self._stop.set()
        if self._th is not None:
            self._th.join(timeout)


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
