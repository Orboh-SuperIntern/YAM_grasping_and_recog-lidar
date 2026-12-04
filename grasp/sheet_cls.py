"""Blue-sheet classifier: is the blue sheet completely OUTSIDE the white tape frame? (stand camera, one image → yes/no)

2026-12-04 Shreyan (asked by Kota): the task is "grasp the blue sheet and move it outside the white frame", and a CNN
checks the result. A torchvision ResNet18 pretrained on ImageNet is fine-tuned on a few hundred stand-camera images
(grasp/tools/sheet_collect.py → grasp/tools/sheet_train.py). Inference: grasp/tools/sheet_check.py or `predict()`.

Labels (folder names under each collection session):
  outside      the whole sheet is outside the frame (nothing on or over the tape)
  not_outside  anything else: inside, half over the tape, touching the tape

The checkpoint (.pt) carries everything needed to preprocess: classes, input size, optional pixel ROI.
"""
from __future__ import annotations

import glob
import os

import numpy as np

CLASSES = ("not_outside", "outside")
MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
DEFAULT_SIZE = (240, 320)  # (H, W): half of the D435i 480x640 frame
IMG_EXT = (".jpg", ".jpeg", ".png")


def parse_roi(s: str | None) -> tuple[int, int, int, int] | None:
    """'x0,y0,x1,y1' in pixels of the full frame → tuple, or None for the whole frame."""
    if not s:
        return None
    v = tuple(int(x) for x in s.split(","))
    if len(v) != 4 or v[2] <= v[0] or v[3] <= v[1]:
        raise ValueError(f"ROI must be x0,y0,x1,y1 with x1>x0, y1>y0: {s!r}")
    return v  # type: ignore[return-value]


def preprocess(img_bgr: np.ndarray, size=DEFAULT_SIZE, roi=None) -> np.ndarray:
    """BGR uint8 image → float32 CHW tensor data (crop to ROI, resize, ImageNet normalisation)."""
    import cv2
    if roi is not None:
        x0, y0, x1, y1 = roi
        img_bgr = img_bgr[y0:y1, x0:x1]
    img = cv2.resize(img_bgr, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    img = img[:, :, ::-1].astype(np.float32) / 255.0
    img = (img - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return np.ascontiguousarray(img.transpose(2, 0, 1))


def find_images(roots: list[str]) -> list[tuple[str, int]]:
    """(path, label index) for every image under <root>/**/<class>/ for each root. Raises if a class has no image."""
    items: list[tuple[str, int]] = []
    for root in roots:
        for ci, c in enumerate(CLASSES):
            for p in sorted(glob.glob(os.path.join(root, "**", c, "*"), recursive=True)):
                if p.lower().endswith(IMG_EXT):
                    items.append((p, ci))
    items = sorted(set(items))
    for ci, c in enumerate(CLASSES):
        if not any(l == ci for _, l in items):
            raise SystemExit(f"[sheet] no '{c}' images under {roots}: collect both classes first")
    return items


def split_by_session(items, val_frac: float = 0.2, seed: int = 0):
    """Train/val split. Whole sessions (parent of the class folder) go to val when there are >= 3 sessions, so val
    images were not taken minutes apart from near-identical train images; otherwise a random per-class split."""
    rng = np.random.default_rng(seed)
    sess = sorted({os.path.dirname(os.path.dirname(p)) for p, _ in items})
    if len(sess) >= 3:
        n_val = max(1, round(len(sess) * val_frac))
        val_s = set(rng.permutation(sess)[:n_val].tolist())
        tr = [it for it in items if os.path.dirname(os.path.dirname(it[0])) not in val_s]
        va = [it for it in items if os.path.dirname(os.path.dirname(it[0])) in val_s]
        if {l for _, l in va} == {0, 1} and {l for _, l in tr} == {0, 1}:
            return tr, va
    tr, va = [], []
    for ci in range(len(CLASSES)):
        cls = [it for it in items if it[1] == ci]
        idx = rng.permutation(len(cls))
        n_val = max(1, round(len(cls) * val_frac)) if len(cls) > 1 else 0
        va += [cls[i] for i in idx[:n_val]]
        tr += [cls[i] for i in idx[n_val:]]
    return tr, va


def build_model(pretrained: bool = True):
    """ResNet18 with a 2-class head."""
    import torch.nn as nn
    from torchvision.models import ResNet18_Weights, resnet18
    m = resnet18(weights=ResNet18_Weights.IMAGENET1K_V1 if pretrained else None)
    m.fc = nn.Linear(m.fc.in_features, len(CLASSES))
    return m


def save_model(path: str, model, size, roi, extra: dict | None = None) -> None:
    """Weights + preprocessing settings in one file."""
    import torch
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    torch.save({"arch": "resnet18", "classes": list(CLASSES), "size": list(size), "roi": list(roi) if roi else None,
                "state_dict": model.state_dict(), **(extra or {})}, path)


class SheetClassifier:
    """Loaded checkpoint. `p_outside(img_bgr)` → probability that the sheet is completely outside the frame."""

    def __init__(self, path: str, device: str | None = None):
        import torch
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        if list(ck["classes"]) != list(CLASSES):
            raise SystemExit(f"[sheet] {path}: classes {ck['classes']} != {list(CLASSES)}")
        self.size = tuple(ck["size"])
        self.roi = tuple(ck["roi"]) if ck.get("roi") else None
        self.threshold = float(ck.get("threshold", 0.5))
        self.model = build_model(pretrained=False)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval().to(self.device)

    def p_outside(self, img_bgr: np.ndarray) -> float:
        x = self.torch.from_numpy(preprocess(img_bgr, self.size, self.roi))[None].to(self.device)
        with self.torch.no_grad():
            p = self.torch.softmax(self.model(x), dim=1)[0, CLASSES.index("outside")]
        return float(p)

    def is_outside(self, img_bgr: np.ndarray) -> tuple[bool, float]:
        p = self.p_outside(img_bgr)
        return p >= self.threshold, p
