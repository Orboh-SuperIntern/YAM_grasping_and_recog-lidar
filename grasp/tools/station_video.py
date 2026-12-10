#!/usr/bin/env python3
"""One video of a station_clear.py session from the top (stand) camera (2026-12-10, Sun: "record the full
interaction via the top camera"). **Moves nothing.** For every round of the session's CSV: the round's picture
(<cap>/color.png, with the ridge / flat pick drawn when there is one: ridge_snap.jpg) held --still-s seconds with a
caption (round, what was decided, the result), then the arm's move as the stand camera recorded it
(<cap>/exec*/stand_color.mp4, written by grasp/recorder.py during run_grasp.py --go), with the wrist camera inset when
it was recorded, and the touch result (<cap>/touch.json) in the caption.

    python grasp/tools/station_video.py grasp/runs/station_clear_20261210_190843.csv [--out x.mp4]
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

W, H = 640, 480


def caption(img: np.ndarray, lines: list[str]) -> np.ndarray:
    import cv2
    out = img.copy()
    h = 22 * len(lines) + 10
    cv2.rectangle(out, (0, 0), (W, h), (0, 0, 0), -1)
    for k, ln in enumerate(lines):
        cv2.putText(out, ln, (8, 22 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def fit(img: np.ndarray) -> np.ndarray:
    import cv2
    return img if img.shape[:2] == (H, W) else cv2.resize(img, (W, H))


def frames_of(path: str):
    import cv2
    cap = cv2.VideoCapture(path)
    while True:
        ok, f = cap.read()
        if not ok:
            break
        yield f
    cap.release()


def round_lines(r: dict, touch: dict | None) -> list[str]:
    head = f"round {r.get('round')}: {r.get('action')} {r.get('what', '')}".strip()
    res = r.get("result", "")
    if r.get("grasp_xy"):
        res += f" | grasp {r['grasp_xy']} -> {r.get('to_xy') or '?'}"
    out = [head, res[:80]]
    if r.get("judged_last"):
        out.append(f"last pull judged: {r['judged_last']}")
    if touch:
        out.append(f"touch: {touch.get('kind')} at {touch.get('h_touch_mm')} mm, gripper {touch.get('grip')}, "
                   f"held {touch.get('held')}")
    return out


def main(argv=None) -> int:
    import cv2
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv")
    ap.add_argument("--out", default=None)
    ap.add_argument("--fps", type=int, default=15)
    ap.add_argument("--still-s", type=float, default=3.0)
    a = ap.parse_args(argv)
    with open(a.csv) as f:
        rows = list(csv.DictReader(f))
    if not rows:
        print(f"[video] {a.csv}: no rounds")
        return 1
    out = a.out or os.path.splitext(a.csv)[0] + "_top.mp4"
    vw = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))
    n_move = 0
    for r in rows:
        cap = r.get("cap", "")
        touch = None
        tj = os.path.join(cap, "touch.json")
        if os.path.exists(tj):
            with open(tj) as f:
                touch = json.load(f)
        pic = next((p for p in (os.path.join(cap, "ridge_snap.jpg"), os.path.join(cap, "color.png")) if os.path.exists(p)), None)
        lines = round_lines(r, touch)
        if pic is not None:
            still = caption(fit(cv2.imread(pic)), ["picture", *lines])
            for _ in range(int(a.still_s * a.fps)):
                vw.write(still)
        for ex in sorted(glob.glob(os.path.join(cap, "exec*"))):
            top = os.path.join(ex, "stand_color.mp4")
            if not os.path.exists(top):
                continue
            wrist = frames_of(os.path.join(ex, "wrist_color.mp4")) if os.path.exists(os.path.join(ex, "wrist_color.mp4")) else None
            for k, f in enumerate(frames_of(top)):
                f = fit(f)
                if wrist is not None:
                    wf = next(wrist, None)
                    if wf is not None:
                        f[H - 160:H - 10, W - 210:W - 10] = cv2.resize(wf, (200, 150))
                vw.write(caption(f, [f"{lines[0]} - arm moving ({k / a.fps:.1f} s)", *lines[1:]]))
                n_move += 1
    vw.release()
    print(f"[video] {out}: {len(rows)} rounds, {n_move / a.fps:.0f} s of arm motion")
    return 0


if __name__ == "__main__":
    sys.exit(main())
