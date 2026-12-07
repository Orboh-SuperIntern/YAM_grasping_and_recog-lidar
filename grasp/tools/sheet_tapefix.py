#!/usr/bin/env python3
"""Remove the white tape frame from SAM 3 sheet masks of the fixed stand camera (training labels for grasp/sheet_seg.py).

2026-12-07 Shreyan: SAM 3 ("plastic sheet" …) sometimes marks the white tape frame when little sheet is in view. The
12-04 fix removed every white-ish pixel, which also punched holes wherever the tarp was washed out to near white
(most of the sheet on the wrist D405), so the 12-04 model missed those parts (held-out wrist IoU 0.905 → 0.981 after
this fix). Now only the tape band (grasp/config/sheet_frame.json) is touched:
  inside the band, a mask pixel that is not clearly blue is removed; a removed patch that ends up as a hole inside the
  sheet (glare on sheet lying over the tape) is put back. Bare tape joins the table outside, so it stays removed.

    python grasp/tools/sheet_tapefix.py grasp/runs/sheet_seg/labels/rec0*_stand_*.json       # in place
    python grasp/tools/sheet_tapefix.py --src grasp/runs/sheet_seg/labels_raw_rec01 --out grasp/runs/sheet_seg/labels \
        grasp/runs/sheet_seg/labels_raw_rec01/rec01_stand_*.json                                # from the raw SAM 3 masks
Only for the stand camera (the wrist camera moves; SAM 3 did not mark the tape there). The arm does not move.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from grasp.sheet_frame import band_mask  # noqa: E402


def blue(img_bgr: np.ndarray) -> np.ndarray:
    import cv2
    hsv = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2HSV)
    return (hsv[..., 0] >= 90) & (hsv[..., 0] <= 135) & (hsv[..., 1] > 60)


def remove_tape(img_bgr: np.ndarray, mask: np.ndarray, band: np.ndarray) -> np.ndarray:
    """mask without the tape: non-blue pixels in the band go, holes inside the sheet come back."""
    import cv2
    removed = mask & band & ~blue(img_bgr)
    m2 = mask & ~removed
    bg = (~m2).astype(np.uint8)
    _, lab = cv2.connectedComponents(bg, connectivity=4)
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    m2 |= (bg > 0) & ~np.isin(lab, border) & removed
    return cv2.morphologyEx(m2.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--src", default=None, help="read <stem>.png / .json from here (default: next to each json)")
    ap.add_argument("--out", default=None, help="write here (default: in place)")
    ap.add_argument("labels", nargs="+", help="<stem>.json files of grasp/tools/sheet_prelabel.py")
    a = ap.parse_args(argv)
    import cv2
    band = None
    n_changed = 0
    for j in a.labels:
        stem = os.path.basename(j)[:-5]
        src = a.src or os.path.dirname(j)
        out = a.out or os.path.dirname(j)
        info = json.load(open(os.path.join(src, stem + ".json")))
        img = cv2.imread(info["image"])
        m = cv2.imread(os.path.join(src, stem + ".png"), 0) > 127
        if band is None:
            band = band_mask(m.shape)
        m2 = remove_tape(img, m, band)
        ch = int((m & ~m2).sum())
        info.pop("fixed", None)
        if ch:
            info["fixed"] = "tape band removed (grasp/tools/sheet_tapefix.py)"
            n_changed += 1
        info["sheet_frac"] = round(float(m2.mean()), 4)
        os.makedirs(out, exist_ok=True)
        cv2.imwrite(os.path.join(out, stem + ".png"), (m2 * 255).astype(np.uint8))
        json.dump(info, open(os.path.join(out, stem + ".json"), "w"))
    print(f"[tapefix] {len(a.labels)} masks, tape removed in {n_changed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
