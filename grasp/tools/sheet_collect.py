#!/usr/bin/env python3
"""Collect labelled stand-camera images for the blue-sheet classifier (grasp/sheet_cls.py). The arm does not move.

    python grasp/tools/sheet_collect.py                 # new session grasp/runs/sheet_cls/<YYYYmmdd_HHMMSS>/
    python grasp/tools/sheet_collect.py --session s01   # name the session (rerun to add to it)

Keys in the window:
  o   save the current frame as  outside      (whole sheet outside the white tape frame)
  i   save the current frame as  not_outside  (inside, over the tape, touching the tape)
  u   undo the last save
  q / Esc  quit

Tips for a classifier that works on the robot: move the sheet between every press; vary position, rotation, folds and
crumples; include the borderline cases (just over the tape → i, just clear of it → o); put the arm in the image in
some shots (it will be there after a place); change the room light a bit. Aim for >= 150 per class, over several
sessions (the trainer validates on whole held-out sessions).
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from grasp.sheet_cls import CLASSES  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "runs", "sheet_cls"))
KEYS = {ord("o"): "outside", ord("i"): "not_outside"}


def count(sess_dir: str) -> dict:
    return {c: len(os.listdir(os.path.join(sess_dir, c))) if os.path.isdir(os.path.join(sess_dir, c)) else 0
            for c in CLASSES}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--session", default=time.strftime("%Y%m%d_%H%M%S"))
    ap.add_argument("--root", default=ROOT)
    ap.add_argument("--serial", default=os.environ.get("GRASP_CAMERA_SERIAL", ""),
                    help="stand D435i (default GRASP_CAMERA_SERIAL; set it: the wrist D405 is also connected)")
    a = ap.parse_args(argv)
    import cv2
    import pyrealsense2 as rs

    sess = os.path.join(a.root, a.session)
    for c in CLASSES:
        os.makedirs(os.path.join(sess, c), exist_ok=True)
    pipe, cfg = rs.pipeline(), rs.config()
    if a.serial:
        cfg.enable_device(a.serial)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipe.start(cfg)
    print(f"[sheet-collect] session {sess}  keys: o=outside  i=not_outside  u=undo  q=quit", flush=True)
    saved: list[str] = []
    try:
        while True:
            f = pipe.wait_for_frames(3000).get_color_frame()
            if not f:
                continue
            img = np.asanyarray(f.get_data()).copy()
            n = count(sess)
            view = img.copy()
            cv2.putText(view, f"o:outside={n['outside']}  i:not_outside={n['not_outside']}  u:undo  q:quit",
                        (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 255), 2)
            cv2.imshow("sheet_collect", view)
            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k in KEYS:
                p = os.path.join(sess, KEYS[k], f"{time.strftime('%H%M%S')}_{int(time.time() * 1000) % 1000:03d}.jpg")
                cv2.imwrite(p, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
                saved.append(p)
                print(f"[sheet-collect] {KEYS[k]:<12} {p}", flush=True)
            elif k == ord("u") and saved:
                p = saved.pop()
                os.remove(p)
                print(f"[sheet-collect] undo: removed {p}", flush=True)
    finally:
        pipe.stop()
        cv2.destroyAllWindows()
    print(f"[sheet-collect] done: {count(sess)}  ({sess})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
