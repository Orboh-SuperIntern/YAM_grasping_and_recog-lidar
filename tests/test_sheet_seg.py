"""grasp/sheet_seg.py: IoU, input shape, and a saved/loaded checkpoint giving a full-size mask (no camera).

    PYTHONPATH=. ~/work/recog/.venv/bin/python -m unittest tests.test_sheet_seg -q
"""
import os
import tempfile
import unittest

import numpy as np

from grasp import sheet_seg


class SheetSegTest(unittest.TestCase):
    def test_iou(self):
        a = np.zeros((4, 4), bool); b = a.copy()
        self.assertEqual(sheet_seg.iou(a, b), 1.0)  # both empty = agree
        a[:2] = True; b[1:3] = True
        self.assertAlmostEqual(sheet_seg.iou(a, b), 4 / 12)

    def test_roundtrip_mask_has_image_size(self):
        import torch
        m = sheet_seg.build_model(pretrained_backbone=False)
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "m.pt")
            torch.save({"size": [96, 128], "threshold": 0.5, "state_dict": m.state_dict()}, p)
            seg = sheet_seg.SheetSegmenter(p, device="cpu")
            out = seg.mask(np.zeros((480, 640, 3), np.uint8))
        self.assertEqual(out.shape, (480, 640))
        self.assertEqual(out.dtype, bool)


if __name__ == "__main__":
    unittest.main()
