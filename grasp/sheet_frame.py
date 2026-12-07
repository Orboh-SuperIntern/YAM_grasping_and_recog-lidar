"""The white tape frame in the fixed stand camera: is the sheet completely outside it? (segmentation → yes / no)

2026-12-07 Shreyan: the task (Kota, 12-04) is "pull the blue sheet from inside the white tape frame to outside". The
outside / not_outside classifier (grasp/sheet_cls.py) was never trained on real images, so the check is made from the
sheet segmenter (grasp/sheet_seg.py) and the frame's outline in the stand image (grasp/config/sheet_frame.json):
outside = (almost) no sheet pixel on or inside the tape. The camera is fixed, so the outline is made once.

    python grasp/sheet_frame.py --setup <stand image with no sheet> --weights /dev/shm/facebook--sam3   # camera moved
    python grasp/sheet_frame.py --check --model seg.pt img.jpg ...                                       # outside?
"""
from __future__ import annotations

import argparse
import json
import os

import numpy as np

CONFIG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config", "sheet_frame.json")
MIN_INSIDE_PX = 500  # sheet pixels on / inside the tape below this count as "outside" (mask noise, a loose thread)


def load(path: str = CONFIG) -> dict:
    if not os.path.exists(path):
        raise SystemExit(f"[sheet-frame] no {path}: run grasp/sheet_frame.py --setup on an empty stand image")
    return json.load(open(path))


def polygon(cfg: dict | None = None) -> np.ndarray:
    return np.array((cfg or load())["polygon_px"], np.int32)


def inside_mask(shape, cfg: dict | None = None) -> np.ndarray:
    """Pixels on or inside the tape (the outline is the tape's outer edge)."""
    import cv2
    m = np.zeros(shape[:2], np.uint8)
    cv2.fillPoly(m, [polygon(cfg)], 1)
    return m > 0


def band_mask(shape, cfg: dict | None = None) -> np.ndarray:
    """The tape itself: a band along the outline, moved 6 px inwards (the outline is the outer edge)."""
    import cv2
    cfg = cfg or load()
    q = polygon(cfg).astype(float)
    c = q.mean(0)
    q_in = (q + 6 * (c - q) / np.linalg.norm(c - q, axis=1, keepdims=True)).astype(np.int32)
    m = np.zeros(shape[:2], np.uint8)
    cv2.polylines(m, [q_in], True, 1, int(cfg.get("band_px", 26)))
    return m > 0


def sheet_inside(sheet: np.ndarray, cfg: dict | None = None) -> int:
    """Number of sheet pixels on or inside the tape."""
    return int((sheet & inside_mask(sheet.shape, cfg)).sum())


def is_outside(sheet: np.ndarray, min_px: int = MIN_INSIDE_PX, cfg: dict | None = None) -> tuple[bool, int]:
    """(sheet completely outside the frame, sheet pixels still on / inside it). Touching the tape = not outside."""
    n = sheet_inside(sheet, cfg)
    return n < min_px, n


def choose_pull(sheet: np.ndarray, choices=("left", "right"), cfg: dict | None = None) -> str:
    """Image direction in which the sheet's part on / inside the frame has the shortest way out (frame bounding box)."""
    ys, xs = np.nonzero(sheet & inside_mask(sheet.shape, cfg))
    if len(xs) == 0:
        return choices[0]
    q = polygon(cfg)
    need = {"left": xs.max() - q[:, 0].min(), "right": q[:, 0].max() - xs.min(),
            "up": ys.max() - q[:, 1].min(), "down": q[:, 1].max() - ys.min()}
    return min(choices, key=lambda c: need[c])


def polygon_on_table(K: np.ndarray, T_base_cam: np.ndarray, floor_z: float = 0.0, cfg: dict | None = None) -> np.ndarray:
    """The frame outline on the table, base x,y [m]: each corner's camera ray cut with the plane z = floor_z."""
    q = polygon(cfg).astype(float)
    rays = np.linalg.inv(K) @ np.vstack([q.T, np.ones(len(q))])  # camera frame, z = 1
    R, t = T_base_cam[:3, :3], T_base_cam[:3, 3]
    d = R @ rays
    s = (floor_z - t[2]) / d[2]
    return (t[:, None] + d * s)[:2].T


def exit_distance(poly_xy: np.ndarray, p: np.ndarray, d: np.ndarray) -> float:
    """How far from p along unit d until the polygon is left (0 when p is already outside)."""
    import cv2
    if cv2.pointPolygonTest(poly_xy.astype(np.float32).reshape(-1, 1, 2), (float(p[0]), float(p[1])), False) < 0:
        return 0.0
    best = 0.0
    for a, b in zip(poly_xy, np.roll(poly_xy, -1, axis=0)):
        e = b - a
        M = np.array([d, -e]).T
        if abs(np.linalg.det(M)) < 1e-12:
            continue
        s, u = np.linalg.solve(M, a - p)
        if s > 0 and 0 <= u <= 1:
            best = max(best, s)
    return float(best)


def setup(image: str, weights: str, out: str = CONFIG) -> list:
    """Outline of the white tape from one stand image with no sheet: SAM 3 'white tape' → big pieces → convex hull →
    polygon (1 %). Colour thresholds were tried first and failed (cables cut the tape, a bright spot on the table)."""
    import cv2
    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = Sam3Processor.from_pretrained(weights)
    model = Sam3Model.from_pretrained(weights, dtype=torch.bfloat16).to(dev).eval()
    img = Image.open(image).convert("RGB")
    W, H = img.size
    t = np.zeros((H, W), bool)
    with torch.inference_mode():
        vis = model.get_vision_features(pixel_values=proc(images=img, return_tensors="pt").to(dev).pixel_values.to(torch.bfloat16))
        for p in ("white tape", "white tape line on the table", "white rectangle frame"):
            ti = proc(text=p, return_tensors="pt").to(dev)
            o = model(vision_embeds=vis, input_ids=ti.input_ids, attention_mask=ti.get("attention_mask"))
            r = proc.post_process_instance_segmentation(o, threshold=0.3, mask_threshold=0.5, target_sizes=[(H, W)])[0]
            if len(r["scores"]):
                t |= r["masks"].bool().cpu().numpy().any(0)
    n, lab, st, _ = cv2.connectedComponentsWithStats(t.astype(np.uint8), 8)
    keep = np.isin(lab, [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] >= 1500])  # drops the socket etc.
    if keep.sum() < 5000:
        raise SystemExit(f"[sheet-frame] SAM 3 found almost no tape in {image}: is the frame in view and the sheet off it?")
    hull = cv2.convexHull(np.column_stack(np.nonzero(keep)[::-1]).astype(np.int32))
    q = cv2.approxPolyDP(hull, 0.01 * cv2.arcLength(hull, True), True).reshape(-1, 2).tolist()
    json.dump({"note": f"white tape frame outer edge from {os.path.abspath(image)} (SAM 3 'white tape', convex hull)",
               "camera_serial": os.environ.get("GRASP_CAMERA_SERIAL", ""), "image_size": [H, W], "polygon_px": q,
               "band_px": 26}, open(out, "w"), indent=1)
    return q


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--setup", metavar="EMPTY_IMAGE", help="make grasp/config/sheet_frame.json from a stand image with no sheet")
    ap.add_argument("--weights", default="/dev/shm/facebook--sam3", help="facebook/sam3 folder (--setup)")
    ap.add_argument("--check", action="store_true", help="outside? for the images given (needs --model)")
    ap.add_argument("--model", help="sheet segmenter (grasp/tools/sheet_seg_train.py)")
    ap.add_argument("--min-px", type=int, default=MIN_INSIDE_PX)
    ap.add_argument("images", nargs="*")
    a = ap.parse_args(argv)
    if a.setup:
        q = setup(a.setup, a.weights)
        print(f"[sheet-frame] {CONFIG}: {len(q)} corners {q}. Check it: --check on a few images, or the overlay of sheet_loop")
        return 0
    if a.check:
        import cv2
        from grasp.sheet_seg import SheetSegmenter
        seg = SheetSegmenter(a.model)
        res = []
        for p in a.images:
            ok, n = is_outside(seg.mask(cv2.imread(p)), a.min_px)
            res.append(ok)
            print(f"{'OUTSIDE    ' if ok else 'NOT_OUTSIDE'}  sheet px inside={n}  {p}")
        return 0 if res and all(res) else 1
    ap.print_help()
    return 2


if __name__ == "__main__":
    import sys
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
    raise SystemExit(main())
