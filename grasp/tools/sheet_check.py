#!/usr/bin/env python3
"""Run the blue-sheet classifier: is the sheet completely outside the white tape frame? The arm does not move.

    python grasp/tools/sheet_check.py --model <sheet_*.pt> img1.jpg grasp/runs/cap_x/color.png ...
    python grasp/tools/sheet_check.py --model <sheet_*.pt> --live          # stand camera, overlay, q to quit

Exit code (single image): 0 = outside, 1 = not outside, so a script can use it after a place.
"""
from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from grasp.sheet_cls import SheetClassifier  # noqa: E402


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--serial", default=os.environ.get("GRASP_CAMERA_SERIAL", ""))
    ap.add_argument("images", nargs="*")
    a = ap.parse_args(argv)
    import cv2
    import numpy as np

    clf = SheetClassifier(a.model)
    if not a.live:
        if not a.images:
            ap.error("give image paths or --live")
        res = []
        for p in a.images:
            img = cv2.imread(p)
            if img is None:
                raise SystemExit(f"[sheet-check] cannot read {p}")
            ok, prob = clf.is_outside(img)
            res.append(ok)
            print(f"{'OUTSIDE    ' if ok else 'NOT_OUTSIDE'}  p_outside={prob:.3f}  {p}")
        return 0 if all(res) else 1

    import pyrealsense2 as rs
    pipe, cfg = rs.pipeline(), rs.config()
    if a.serial:
        cfg.enable_device(a.serial)
    cfg.enable_stream(rs.stream.color, 640, 480, rs.format.bgr8, 30)
    pipe.start(cfg)
    try:
        while True:
            f = pipe.wait_for_frames(3000).get_color_frame()
            if not f:
                continue
            img = np.asanyarray(f.get_data()).copy()
            ok, prob = clf.is_outside(img)
            if clf.roi:
                cv2.rectangle(img, clf.roi[:2], clf.roi[2:], (255, 200, 0), 1)
            cv2.putText(img, f"{'OUTSIDE' if ok else 'NOT OUTSIDE'}  p={prob:.2f}", (8, 28),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0) if ok else (0, 0, 255), 2)
            cv2.imshow("sheet_check", img)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        pipe.stop()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
