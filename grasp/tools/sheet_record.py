#!/usr/bin/env python3
"""Record colour frames from the fixed D435i and the wrist D405 for sheet-segmentation training. The arm does not move.

    python grasp/tools/sheet_record.py --seconds 180 --every 1.0     # → grasp/runs/sheet_seg/rec_<ts>/{stand,wrist}/*.jpg

While it runs, a person changes the scene: move / crumple / fold the sheet, put objects on it, take it away, change the
light. Each saved frame is then pre-labelled (grasp/tools/sheet_prelabel.py). Serials from GRASP_CAMERA_SERIAL and
GRASP_WRIST_SERIAL (grasp/config/sites/yam-lab.env). A camera that fails to start is skipped, the other keeps going.
"""
from __future__ import annotations

import argparse
import os
import time

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "runs", "sheet_seg"))


def start(serial: str, w: int = 640, h: int = 480, fps: int = 30):
    """Start a colour-only RealSense stream; None when the camera is missing."""
    import pyrealsense2 as rs
    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device(serial)
    cfg.enable_stream(rs.stream.color, w, h, rs.format.bgr8, fps)
    try:
        pipe.start(cfg)
    except RuntimeError as e:
        print(f"[sheet-record] camera {serial} did not start: {e}", flush=True)
        return None
    return pipe


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--seconds", type=float, default=180)
    ap.add_argument("--every", type=float, default=1.0, help="seconds between saved frames")
    ap.add_argument("--out", default=os.path.join(ROOT, f"rec_{time.strftime('%Y%m%d_%H%M%S')}"))
    a = ap.parse_args(argv)
    import cv2

    cams = {"stand": os.environ.get("GRASP_CAMERA_SERIAL", ""), "wrist": os.environ.get("GRASP_WRIST_SERIAL", "")}
    pipes = {k: start(s) for k, s in cams.items() if s}
    pipes = {k: p for k, p in pipes.items() if p is not None}
    if not pipes:
        raise SystemExit("[sheet-record] no camera: set GRASP_CAMERA_SERIAL / GRASP_WRIST_SERIAL")
    for k in pipes:
        os.makedirs(os.path.join(a.out, k), exist_ok=True)
    for p in pipes.values():  # let auto-exposure settle
        for _ in range(20):
            p.wait_for_frames(3000)
    n, t0, nxt = 0, time.time(), time.time()
    print(f"[sheet-record] recording {list(pipes)} for {a.seconds:.0f} s → {a.out}", flush=True)
    try:
        while time.time() - t0 < a.seconds:
            frames = {k: p.wait_for_frames(3000).get_color_frame() for k, p in pipes.items()}
            if time.time() < nxt:
                continue
            nxt += a.every
            ts = time.strftime("%H%M%S") + f"_{int(time.time() * 1000) % 1000:03d}"
            for k, f in frames.items():
                if f:
                    cv2.imwrite(os.path.join(a.out, k, f"{ts}.jpg"), np.asanyarray(f.get_data()), [cv2.IMWRITE_JPEG_QUALITY, 92])
            n += 1
            if n % 15 == 0:
                print(f"[sheet-record] {n} frames  {time.time() - t0:.0f}/{a.seconds:.0f} s", flush=True)
    finally:
        for p in pipes.values():
            p.stop()
    print(f"[sheet-record] done: {n} frames per camera → {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
