#!/usr/bin/env python3
"""Pre-label plastic sheets with SAM 3 text prompts → one binary mask PNG per image (255 = sheet).

2026-12-04 Shreyan: the sheets (tarps, film, bags) are big, any colour, and sometimes under other objects, so a
segmentation network is trained on per-pixel masks (grasp/tools/sheet_seg_train.py). Drawing those masks by hand
is slow; SAM 3 draws a first version from text prompts and a person fixes the bad ones.

    python grasp/tools/sheet_prelabel.py --weights /dev/shm/facebook--sam3 --out grasp/runs/sheet_seg/labels \
        grasp/runs/sheet_seg/site_g1/head/*.jpg ...

Writes <out>/<image stem>.png (mask) and <out>/<image stem>.json (per-prompt scores). SAM 3 is under the SAM License
(commercial use allowed with restrictions): used here only to make training labels, not shipped on the robot.
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

PROMPTS = ["plastic sheet", "tarp", "plastic bag", "plastic film", "vinyl sheet", "crumpled plastic"]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--weights", required=True, help="folder with the facebook/sam3 files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.3, help="instance score threshold")
    ap.add_argument("--prompts", default=",".join(PROMPTS))
    ap.add_argument("--skip-done", action="store_true")
    ap.add_argument("images", nargs="+")
    a = ap.parse_args(argv)
    import torch
    from PIL import Image
    from transformers import Sam3Model, Sam3Processor

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    proc = Sam3Processor.from_pretrained(a.weights)
    model = Sam3Model.from_pretrained(a.weights, dtype=torch.bfloat16).to(dev).eval()
    prompts = [p.strip() for p in a.prompts.split(",") if p.strip()]
    text = [(p, proc(text=p, return_tensors="pt").to(dev)) for p in prompts]
    os.makedirs(a.out, exist_ok=True)
    for n, path in enumerate(a.images):
        stem = os.path.splitext(os.path.basename(path))[0]
        if os.path.basename(path) == "color.png":  # Orin captures: name after the capture folder
            stem = os.path.basename(os.path.dirname(path))
        mpath = os.path.join(a.out, stem + ".png")
        if a.skip_done and os.path.exists(mpath):
            continue
        img = Image.open(path).convert("RGB")
        W, H = img.size
        union = np.zeros((H, W), bool)
        info = {"image": os.path.abspath(path), "prompts": {}}
        with torch.inference_mode():
            ii = proc(images=img, return_tensors="pt").to(dev)
            vis = model.get_vision_features(pixel_values=ii.pixel_values.to(torch.bfloat16))
            for p, ti in text:
                out = model(vision_embeds=vis, input_ids=ti.input_ids, attention_mask=ti.get("attention_mask"))
                r = proc.post_process_instance_segmentation(out, threshold=a.threshold, mask_threshold=0.5,
                                                            target_sizes=[(H, W)])[0]
                sc = r["scores"].float().cpu().numpy()
                if len(sc):
                    union |= r["masks"].bool().cpu().numpy().any(0)
                info["prompts"][p] = [round(float(s), 3) for s in sc]
        info["sheet_frac"] = round(float(union.mean()), 4)
        Image.fromarray((union * 255).astype(np.uint8)).save(mpath)
        with open(os.path.join(a.out, stem + ".json"), "w") as f:
            json.dump(info, f)
        print(f"[prelabel] {n + 1}/{len(a.images)} sheet {info['sheet_frac']*100:5.1f}%  {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
