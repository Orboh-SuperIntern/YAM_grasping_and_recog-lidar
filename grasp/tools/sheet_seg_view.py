#!/usr/bin/env python3
"""Run the plastic-sheet segmenter (grasp/sheet_seg.py) on images or the live cameras. The arm does not move.

    python grasp/tools/sheet_seg_view.py --model seg.pt img1.jpg ... --out overlays/   # overlays for saved images
    python grasp/tools/sheet_seg_view.py --model seg.pt --live                         # window, stand + wrist, q quits
    python grasp/tools/sheet_seg_view.py --model seg.pt --live --headless --seconds 10 --out snap/   # no display

Red = sheet. The text shows the sheet's share of the image and the inference time.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from grasp.sheet_seg import SheetSegmenter  # noqa: E402


def overlay(img: np.ndarray, m: np.ndarray, label: str) -> np.ndarray:
    """Tint the sheet pixels red, outline them, write the label."""
    import cv2
    o = img.copy()
    o[m] = (0.45 * img[m] + 0.55 * np.array([0, 0, 255])).astype(np.uint8)
    cs, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(o, cs, -1, (0, 255, 255), 2)
    cv2.putText(o, label, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return o


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--live", action="store_true")
    ap.add_argument("--headless", action="store_true", help="live without a window: save one overlay per second to --out")
    ap.add_argument("--seconds", type=float, default=0, help="stop after this long (0 = until q)")
    ap.add_argument("--out", default=None)
    ap.add_argument("images", nargs="*")
    a = ap.parse_args(argv)
    import cv2

    seg = SheetSegmenter(a.model)
    if a.out:
        os.makedirs(a.out, exist_ok=True)
    if not a.live:
        for p in a.images:
            img = cv2.imread(p)
            t = time.time(); m = seg.mask(img); ms = (time.time() - t) * 1000
            print(f"sheet {m.mean() * 100:5.1f}%  {ms:5.1f} ms  {p}")
            if a.out:
                cv2.imwrite(os.path.join(a.out, os.path.basename(p)), overlay(img, m, f"sheet {m.mean()*100:.0f}%"))
        return 0

    from grasp.tools.sheet_record import start
    cams = {"stand": os.environ.get("GRASP_CAMERA_SERIAL", ""), "wrist": os.environ.get("GRASP_WRIST_SERIAL", "")}
    pipes = {k: p for k, p in ((k, start(s)) for k, s in cams.items() if s) if p is not None}
    if not pipes:
        raise SystemExit("[sheet-seg-view] no camera: set GRASP_CAMERA_SERIAL / GRASP_WRIST_SERIAL")
    t0, nxt, times = time.time(), time.time(), []
    try:
        while not a.seconds or time.time() - t0 < a.seconds:
            views = []
            for k, p in pipes.items():
                f = p.wait_for_frames(3000).get_color_frame()
                img = np.asanyarray(f.get_data()).copy()
                t = time.time(); m = seg.mask(img); times.append((time.time() - t) * 1000)
                views.append(overlay(img, m, f"{k}: sheet {m.mean()*100:.0f}%  {times[-1]:.0f} ms"))
            view = np.hstack(views)
            if a.headless:
                if a.out and time.time() >= nxt:
                    nxt += 1.0
                    cv2.imwrite(os.path.join(a.out, time.strftime("%H%M%S") + ".jpg"), view)
                continue
            cv2.imshow("sheet_seg", view)
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        for p in pipes.values():
            p.stop()
        cv2.destroyAllWindows()
    if times:
        w = times[5:] or times
        print(f"[sheet-seg-view] inference p50 {np.median(w):.1f} ms  p90 {np.percentile(w, 90):.1f} ms ({len(w)} frames)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
