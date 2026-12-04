#!/usr/bin/env python3
"""Fine-tune the blue-sheet classifier (ResNet18, ImageNet weights) on images from grasp/tools/sheet_collect.py.

    python grasp/tools/sheet_train.py                                  # all sessions under grasp/runs/sheet_cls/
    python grasp/tools/sheet_train.py --roi 80,40,600,470 --epochs 20  # crop to the table area first

Writes grasp/runs/sheet_cls/models/sheet_<ts>.pt (+ .json with the val metrics and the wrong val images).
The kept checkpoint is the epoch with the best val balanced accuracy.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))
from grasp.sheet_cls import (CLASSES, DEFAULT_SIZE, build_model, find_images, parse_roi, preprocess,  # noqa: E402
                             save_model, split_by_session)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "runs", "sheet_cls"))


def load_all(items, size, roi):
    """Decode + preprocess every image once (a few hundred images fit in memory easily)."""
    import cv2
    X = np.stack([preprocess(cv2.imread(p), size, roi) for p, _ in items])
    y = np.array([l for _, l in items], np.int64)
    return X, y


def augment(x, rng):
    """Batch augmentation on normalised tensors: brightness/contrast jitter, small shift, horizontal flip.
    Geometric changes move sheet and frame together, so the label stays valid; no crops that could cut the frame off."""
    import torch
    b = x.shape[0]
    gain = torch.from_numpy(rng.uniform(0.75, 1.25, (b, 1, 1, 1)).astype(np.float32)).to(x.device)
    bias = torch.from_numpy(rng.uniform(-0.25, 0.25, (b, 1, 1, 1)).astype(np.float32)).to(x.device)
    x = x * gain + bias
    flip = torch.from_numpy(rng.random(b) < 0.5).to(x.device)
    x = torch.where(flip[:, None, None, None], x.flip(3), x)
    dy, dx = (int(v) for v in rng.integers(-8, 9, 2))
    return torch.roll(x, shifts=(dy, dx), dims=(2, 3))


def evaluate(model, X, y, device, bs=32):
    """→ (P(outside) per image, balanced accuracy at 0.5)."""
    import torch
    model.eval()
    ps = []
    with torch.no_grad():
        for i in range(0, len(X), bs):
            xb = torch.from_numpy(X[i:i + bs]).to(device)
            ps.append(torch.softmax(model(xb), 1)[:, 1].cpu().numpy())
    p = np.concatenate(ps)
    pred = (p >= 0.5).astype(int)
    bal = float(np.mean([np.mean(pred[y == c] == c) for c in range(len(CLASSES))]))
    return p, bal


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", nargs="+", default=[ROOT], help="session folders or their parent")
    ap.add_argument("--out", default=None)
    ap.add_argument("--roi", default=None, help="x0,y0,x1,y1 pixel crop of the 640x480 frame (the table area)")
    ap.add_argument("--size", default=f"{DEFAULT_SIZE[0]},{DEFAULT_SIZE[1]}", help="network input H,W")
    ap.add_argument("--epochs", type=int, default=15)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-pretrained", action="store_true", help="random init (tests only)")
    a = ap.parse_args(argv)
    import torch

    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    size = tuple(int(v) for v in a.size.split(","))
    roi = parse_roi(a.roi)
    items = find_images(a.data)
    tr, va = split_by_session(items, a.val_frac, a.seed)
    print(f"[sheet-train] train {len(tr)} ({sum(l for _, l in tr)} outside)  val {len(va)} ({sum(l for _, l in va)} outside)")
    Xtr, ytr = load_all(tr, size, roi)
    Xva, yva = load_all(va, size, roi)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = build_model(pretrained=not a.no_pretrained).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    w = torch.tensor(len(ytr) / (len(CLASSES) * np.bincount(ytr, minlength=len(CLASSES))), dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=w.to(device))  # classes need not be balanced
    out = a.out or os.path.join(ROOT, "models", f"sheet_{time.strftime('%Y%m%d_%H%M%S')}.pt")
    best = (-1.0, None)
    for ep in range(a.epochs):
        model.train()
        idx = rng.permutation(len(Xtr))
        tot = 0.0
        for i in range(0, len(idx), a.bs):
            j = idx[i:i + a.bs]
            xb = augment(torch.from_numpy(Xtr[j]).to(device), rng)
            loss = loss_fn(model(xb), torch.from_numpy(ytr[j]).to(device))
            opt.zero_grad(); loss.backward(); opt.step()
            tot += loss.item() * len(j)
        sched.step()
        p, bal = evaluate(model, Xva, yva, device)
        print(f"[sheet-train] epoch {ep + 1:2d}/{a.epochs}  loss {tot / len(Xtr):.4f}  val balanced acc {bal:.3f}", flush=True)
        if bal > best[0]:
            best = (bal, p)
            save_model(out, model, size, roi, {"threshold": 0.5, "val_bal_acc": bal, "epoch": ep + 1})
    bal, p = best
    wrong = [{"path": va[k][0], "label": CLASSES[yva[k]], "p_outside": round(float(p[k]), 3)}
             for k in range(len(va)) if (p[k] >= 0.5) != bool(yva[k])]
    rep = {"model": out, "val_bal_acc": bal, "n_train": len(tr), "n_val": len(va), "roi": roi, "size": size,
           "data": a.data, "wrong_val": wrong}
    with open(os.path.splitext(out)[0] + ".json", "w") as f:
        json.dump(rep, f, indent=2)
    print(f"[sheet-train] best val balanced acc {bal:.3f}  wrong {len(wrong)}/{len(va)}  → {out}")
    for w_ in wrong:
        print(f"  wrong: {w_['label']:<12} p_outside={w_['p_outside']:.2f}  {w_['path']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
