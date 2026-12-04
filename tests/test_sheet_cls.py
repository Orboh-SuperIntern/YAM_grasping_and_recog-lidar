"""grasp/sheet_cls.py: finding labelled images, the session split, preprocessing (no camera, no GPU).

    PYTHONPATH=. ~/work/recog/.venv/bin/python -m unittest tests.test_sheet_cls -q
"""
import os
import tempfile
import unittest

import numpy as np

from grasp import sheet_cls


def make_tree(root, sessions, n=4, classes=sheet_cls.CLASSES):
    import cv2
    for s in sessions:
        for c in classes:
            d = os.path.join(root, s, c)
            os.makedirs(d)
            for k in range(n):
                cv2.imwrite(os.path.join(d, f"{k}.jpg"), np.zeros((48, 64, 3), np.uint8))


class SheetClsTest(unittest.TestCase):
    def test_split_holds_out_whole_sessions(self):
        with tempfile.TemporaryDirectory() as root:
            make_tree(root, ["a", "b", "c", "d", "e"])
            items = sheet_cls.find_images([root])
            self.assertEqual(len(items), 5 * 2 * 4)
            tr, va = sheet_cls.split_by_session(items, 0.2)
            sess = lambda xs: {os.path.dirname(os.path.dirname(p)) for p, _ in xs}  # noqa: E731
            self.assertFalse(sess(tr) & sess(va))
            self.assertEqual({l for _, l in va}, {0, 1})
            x = sheet_cls.preprocess(np.zeros((480, 640, 3), np.uint8), (240, 320), (10, 10, 330, 250))
            self.assertEqual(x.shape, (3, 240, 320))

    def test_missing_class_stops(self):
        with tempfile.TemporaryDirectory() as root:
            make_tree(root, ["a"], classes=("not_outside",))
            with self.assertRaises(SystemExit):
                sheet_cls.find_images([root])


if __name__ == "__main__":
    unittest.main()
