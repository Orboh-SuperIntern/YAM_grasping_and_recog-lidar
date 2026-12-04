#!/usr/bin/env python3
"""Train the plastic-sheet segmenter (grasp/sheet_seg.py) on mask PNGs from grasp/tools/sheet_prelabel.py.

    python grasp/tools/sheet_seg_train.py --labels grasp/runs/sheet_seg/labels --val-runs 20261117_125625,20261124_155623

Each <labels>/<stem>.json names its image; <stem>.png is the mask (255 = sheet). Validation holds out whole runs
(the stem starts with the run's date_time), so near-identical frames of one episode are never split.
Writes grasp/runs/sheet_seg/models/seg_<ts>.pt (+ .json with per-image val IoU) and val overlays.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from grasp.sheet_seg import DEFAULT_SIZE, MEAN, STD, build_model, iou, to_input  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "runs", "sheet_seg"))


def load(labels_dir: str, size):
    """→ list of (stem, image CHW, mask HxW uint8 0/1)."""
    import cv2
    out = []
    for j in sorted(f for f in os.listdir(labels_dir) if f.endswith(".json")):
        stem = j[:-5]
        info = json.load(open(os.path.join(labels_dir, j)))
        img = cv2.imread(info["image"])
        m = cv2.imread(os.path.join(labels_dir, stem + ".png"), 0)
        if img is None or m is None:
            print(f"[seg-train] skip {stem}: image or mask missing")
            continue
        m = cv2.resize((m > 127).astype(np.uint8), (size[1], size[0]), interpolation=cv2.INTER_NEAREST)
        out.append((stem, to_input(img, size), m))
    return out


def augment(x, y, rng):
    """Batch: flips, brightness/contrast/colour-channel jitter (sheets come in any colour), random zoom-crop."""
    import torch
    import torch.nn.functional as F
    b, _, H, W = x.shape
    flip = torch.from_numpy(rng.random(b) < 0.5).to(x.device)
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    y = torch.where(flip[:, None, None], y.flip(2), y)
    # colour jitter in [0,1] pixel space. 2026-12-04: on the Orin the wrist D405's auto-exposure washed the blue tarp
    # out to near white and the first model found only 14% of it → also over-exposure (gain up to 2, clipped) and
    # desaturation (blend towards grey)
    mean = torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(STD, device=x.device).view(1, 3, 1, 1)
    x = x * std + mean
    gain = torch.from_numpy(rng.uniform(0.6, 1.4, (b, 3, 1, 1)).astype(np.float32)).to(x.device)
    expo = torch.from_numpy(np.where(rng.random((b, 1, 1, 1)) < 0.3, rng.uniform(1.3, 2.0, (b, 1, 1, 1)),
                                     1.0).astype(np.float32)).to(x.device)
    x = (x * gain * expo).clamp(0, 1)
    sat = torch.from_numpy(rng.uniform(0.3, 1.0, (b, 1, 1, 1)).astype(np.float32)).to(x.device)
    x = x * sat + x.mean(1, keepdim=True) * (1 - sat)
    x = (x - mean) / std
    perm = torch.from_numpy(np.stack([rng.permutation(3) if rng.random() < 0.3 else np.arange(3) for _ in range(b)])).to(x.device)
    x = torch.gather(x, 1, perm[:, :, None, None].expand_as(x))  # channel shuffle: blue tarp → red / green tarp
    s = rng.uniform(0.6, 1.0)
    h, w = int(H * s), int(W * s)
    y0, x0 = rng.integers(0, H - h + 1), rng.integers(0, W - w + 1)
    x = F.interpolate(x[:, :, y0:y0 + h, x0:x0 + w], (H, W), mode="bilinear", align_corners=False)
    y = F.interpolate(y[:, None, y0:y0 + h, x0:x0 + w].float(), (H, W), mode="nearest")[:, 0].long()
    return x, y


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", default=os.path.join(ROOT, "labels"))
    ap.add_argument("--val-runs", default="20261117_125625,20261124_155623,20261125_165030",
                    help="comma list of stem prefixes held out for validation")
    ap.add_argument("--out", default=None)
    ap.add_argument("--size", default=f"{DEFAULT_SIZE[0]},{DEFAULT_SIZE[1]}")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(argv)
    import torch
    import torch.nn.functional as F

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    size = tuple(int(v) for v in a.size.split(","))
    data = load(a.labels, size)
    vr = [v for v in a.val_runs.split(",") if v]
    va = [d for d in data if any(d[0].startswith(v) for v in vr)]
    tr = [d for d in data if d not in va]
    print(f"[seg-train] train {len(tr)}  val {len(va)}  (val runs {vr})", flush=True)
    Xtr = np.stack([d[1] for d in tr]); Ytr = np.stack([d[2] for d in tr]).astype(np.int64)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    steps = a.epochs * ((len(tr) + a.bs - 1) // a.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=steps)
    out = a.out or os.path.join(ROOT, "models", f"seg_{time.strftime('%Y%m%d_%H%M%S')}.pt")
    os.makedirs(os.path.dirname(out), exist_ok=True)

    def evaluate():
        model.eval(); res = []
        with torch.no_grad():
            for stem, x, m in va:
                p = torch.softmax(model(torch.from_numpy(x)[None].to(dev))["out"], 1)[0, 1].cpu().numpy()
                res.append((stem, iou(p >= 0.5, m > 0)))
        return res

    best = -1.0
    for ep in range(a.epochs):
        model.train(); idx = rng.permutation(len(tr)); tot = 0.0
        for i in range(0, len(idx), a.bs):
            j = idx[i:i + a.bs]
            xb, yb = augment(torch.from_numpy(Xtr[j]).to(dev), torch.from_numpy(Ytr[j]).to(dev), rng)
            logits = model(xb)["out"]
            p = torch.softmax(logits, 1)[:, 1]
            dice = 1 - (2 * (p * yb).sum() + 1) / (p.sum() + yb.sum() + 1)
            loss = F.cross_entropy(logits, yb) + dice
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(j)
        res = evaluate()
        miou = float(np.mean([r for _, r in res])) if res else 0.0
        print(f"[seg-train] epoch {ep + 1:2d}/{a.epochs}  loss {tot / len(tr):.3f}  val mean IoU {miou:.3f}", flush=True)
        if miou >= best:
            best = miou
            torch.save({"arch": "lraspp_mobilenet_v3_large", "size": list(size), "threshold": 0.5,
                        "state_dict": model.state_dict(), "val_miou": miou, "epoch": ep + 1, "val_runs": vr}, out)
            rep = {"model": out, "val_miou": miou, "epoch": ep + 1, "n_train": len(tr), "n_val": len(va),
                   "per_image": sorted(({"stem": s, "iou": round(r, 3)} for s, r in res), key=lambda d: d["iou"])}
            json.dump(rep, open(os.path.splitext(out)[0] + ".json", "w"), indent=1)
    print(f"[seg-train] best val mean IoU {best:.3f} → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
