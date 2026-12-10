"""grasp/tools/station_clear.py's decisions (objects first, then the tarp; where the tarp goes) and snap.py's station
filter (the tarp and things off the station are not objects to sort). 2026-12-10 Sun. No camera, no robot.

    PYTHONPATH=. ~/work/recog/.venv/bin/python -m unittest tests.test_station_clear -q
"""
import importlib.util
import unittest

import numpy as np

from grasp.tools.station_clear import next_action, parse_bins, place_at, sheet_target, xy_list

BINS = "metal:-0.324,-0.316;wood:0.423,-0.290;composite:0.342,-0.525"   # grasp/config/sites/yam-lab.env


class DecisionTest(unittest.TestCase):
    def test_objects_go_before_the_tarp_and_clear_needs_neither(self):
        self.assertEqual(next_action(1, 20000, 500), "object")     # an object on the tarp: never pull the tarp
        self.assertEqual(next_action(0, 20000, 500), "sheet")
        self.assertEqual(next_action(0, 499, 500), "clear")        # a few stray sheet pixels are not a tarp

    def test_bins_and_where_the_tarp_goes(self):
        bins = parse_bins(BINS)
        self.assertEqual(bins["metal"], (-0.324, -0.316))
        self.assertEqual(parse_bins(""), {})
        self.assertIsNone(sheet_target("left", bins))               # out of the frame: the ridge picker's own drop
        self.assertEqual(sheet_target("metal", bins), (-0.324, -0.316))
        self.assertEqual(sheet_target("-0.40,-0.20", bins), (-0.40, -0.20))
        with self.assertRaises(ValueError):
            sheet_target("over there", bins)
        self.assertEqual(xy_list(bins.values()), "-0.324,-0.316;0.423,-0.290;0.342,-0.525")

    def test_a_fixed_target_is_for_the_grasp_point(self):
        pick = {"drop_xy_base": [-0.10, -0.40], "drop_grasp_xy_base": [-0.12, -0.42]}  # patch centre 2 cm off
        self.assertEqual(place_at(None, pick), (-0.10, -0.40))
        np.testing.assert_allclose(place_at((-0.324, -0.316), pick), (-0.304, -0.296))
        np.testing.assert_allclose(place_at((0.0, 0.0), {"drop_xy_base": [0.1, 0.1]}), (0.0, 0.0))


@unittest.skipUnless(importlib.util.find_spec("cv2") and importlib.util.find_spec("open3d"), "needs cv2 + open3d")
class StationFilterTest(unittest.TestCase):
    def test_the_tarp_and_things_off_the_station_are_not_objects(self):
        from grasp.tools.snap import station_filter
        sheet = np.zeros((100, 100), bool); sheet[:, :60] = True     # the tarp on the left
        frame = np.zeros((100, 100), bool); frame[10:90, 10:90] = True
        on_tarp = np.zeros_like(sheet); on_tarp[40:50, 30:40] = True  # a block lying on the tarp: its own pixels
        self.assertIsNone(station_filter(on_tarp, sheet & ~on_tarp, frame))
        fold = np.zeros_like(sheet); fold[20:80, 20:50] = True        # YOLOE's mask of a heap of the tarp
        self.assertTrue(station_filter(fold, sheet, frame).startswith("sheet"))
        at_bin = np.zeros_like(sheet); at_bin[40:50, 92:99] = True    # a sorted object outside the frame
        self.assertTrue(station_filter(at_bin, sheet, frame).startswith("outside"))
        self.assertIsNone(station_filter(at_bin, None, None))         # filters off: as before


if __name__ == "__main__":
    unittest.main()
