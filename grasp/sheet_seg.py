"""Plastic-sheet segmentation: per-pixel "sheet / not sheet" for big tarps, film and bags of any colour.

2026-12-04 Shreyan: sheets on the site are bigger than the camera view, any colour and partly under other objects, so
a whole-image classifier (grasp/sheet_cls.py) cannot locate them. This is a torchvision LR-ASPP MobileNetV3-Large
(ImageNet backbone, Apache-2.0-compatible BSD licence) with a 2-class head, small enough for the Orin.

Labels: SAM 3 text-prompt masks (grasp/tools/sheet_prelabel.py), fixed by hand where wrong.
Training: grasp/tools/sheet_seg_train.py. Inference: `SheetSegmenter(path).mask(img_bgr)`.
"""
from __future__ import annotations

import os

import numpy as np

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)
DEFAULT_SIZE = (384, 512)  # (H, W) network input


def build_model(pretrained_backbone: bool = True):
    """LR-ASPP MobileNetV3-Large, 2 classes (0 = not sheet, 1 = sheet)."""
    from torchvision.models import MobileNet_V3_Large_Weights
    from torchvision.models.segmentation import lraspp_mobilenet_v3_large
    return lraspp_mobilenet_v3_large(
        weights=None, num_classes=2,
        weights_backbone=MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained_backbone else None)


def to_input(img_bgr: np.ndarray, size=DEFAULT_SIZE) -> np.ndarray:
    """BGR uint8 → float32 CHW at the network size, ImageNet-normalised."""
    import cv2
    img = cv2.resize(img_bgr, (size[1], size[0]), interpolation=cv2.INTER_AREA)
    img = img[:, :, ::-1].astype(np.float32) / 255.0
    img = (img - np.array(MEAN, np.float32)) / np.array(STD, np.float32)
    return np.ascontiguousarray(img.transpose(2, 0, 1))


def iou(pred: np.ndarray, gt: np.ndarray) -> float:
    """IoU of two boolean masks; 1.0 when both are empty."""
    u = np.logical_or(pred, gt).sum()
    return 1.0 if u == 0 else float(np.logical_and(pred, gt).sum() / u)


class SheetSegmenter:
    """Loaded checkpoint. `prob(img)` → P(sheet) per pixel at the image size; `mask(img)` → bool mask."""

    def __init__(self, path: str, device: str | None = None):
        import torch
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.size = tuple(ck["size"])
        self.threshold = float(ck.get("threshold", 0.5))
        self.model = build_model(pretrained_backbone=False)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval().to(self.device)

    _cache: dict = {}

    @classmethod
    def cached(cls, path: str) -> "SheetSegmenter":
        """One loaded model per checkpoint file for the whole process (station_clear.py runs the ridge picker in its
        own process every round: 2026-12-18, loading torch + the model took ~4 s of every round)."""
        key = os.path.realpath(path)
        if key not in cls._cache:
            cls._cache[key] = cls(path)
        return cls._cache[key]

    def prob(self, img_bgr: np.ndarray) -> np.ndarray:
        import cv2
        x = self.torch.from_numpy(to_input(img_bgr, self.size))[None].to(self.device)
        with self.torch.no_grad():
            p = self.torch.softmax(self.model(x)["out"], 1)[0, 1].cpu().numpy()
        return cv2.resize(p, (img_bgr.shape[1], img_bgr.shape[0]), interpolation=cv2.INTER_LINEAR)

    def mask(self, img_bgr: np.ndarray) -> np.ndarray:
        return self.prob(img_bgr) >= self.threshold
