"""The station loop's speed-ups (2026-12-18): the same results, faster.

A round took ~165 s on 12-15 (41 s of arm motion): the capture's nanmedian 33 s, a new python per step reloading torch
and the segmenter, i2rt's gripper calibration on every connect, ~25 s compressing every depth frame after each move."""
from __future__ import annotations

import os
import sys
import unittest
import warnings
from unittest import mock

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from grasp.capture import nan_quantiles  # noqa: E402
from grasp.tools import sheet_loop  # noqa: E402
from grasp.tools.station_clear import gripper_limits_from  # noqa: E402


class NanQuantiles(unittest.TestCase):
    def test_same_as_numpy(self):
        rng = np.random.default_rng(0)
        for frames in (15, 10, 2, 1):
            z = (0.7 + 0.01 * rng.standard_normal((frames, 40, 50))).astype(np.float32)
            z[rng.random(z.shape) < 0.3] = np.nan
            z[:, :3, :3] = np.nan                     # pixels never valid
            med, lo, hi = nan_quantiles(z, (0.5, 0.16, 0.84))
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                want = [np.nanmedian(z, axis=0), *np.nanpercentile(z, [16, 84], axis=0)]
            for got, w in zip((med, lo, hi), want):
                np.testing.assert_array_equal(np.isnan(got), np.isnan(w))
                np.testing.assert_allclose(got[~np.isnan(w)], w[~np.isnan(w)], atol=1e-6)


def _ok(argv):
    print("hello", argv)
    return 3


def _exit(argv):
    raise SystemExit(2)


def _crash(argv):
    raise ValueError("boom")


def _env(argv):
    print(os.environ.get("GRASP_TEST_X"))


class RunInProcess(unittest.TestCase):
    def test_exit_codes_and_output(self):
        rc, out = sheet_loop.run_inproc(_ok, ["a"], {}, show=False)
        self.assertEqual((rc, out), (3, "hello ['a']\n"))
        self.assertEqual(sheet_loop.run_inproc(_exit, [], {}, show=False)[0], 2)
        rc, out = sheet_loop.run_inproc(_crash, [], {}, show=False)
        self.assertEqual(rc, 1)
        self.assertIn("ValueError: boom", out)

    def test_the_site_env_is_applied_and_restored(self):
        os.environ.pop("GRASP_TEST_X", None)
        rc, out = sheet_loop.run_inproc(_env, [], {"GRASP_TEST_X": "1"}, show=False)
        self.assertEqual(out.strip(), "1")
        self.assertNotIn("GRASP_TEST_X", os.environ)

    def test_the_log_gets_the_output(self):
        import tempfile
        log = os.path.join(tempfile.mkdtemp(), "station.log")
        sheet_loop.run_inproc(_ok, ["b"], {}, log=log, show=False, name="x.py")
        self.assertIn("(in process) x.py b", open(log).read())


class GripperLimits(unittest.TestCase):
    def test_from_run_grasp_output(self):
        out = ('[yam] gripper limits [0.1123, -5.0448] (set GRASP_GRIPPER_LIMITS="0.1123,-5.0448" to skip the '
               'calibration next time)\n')
        self.assertEqual(gripper_limits_from(out), "0.1123,-5.0448")
        self.assertIsNone(gripper_limits_from("[yam] connected on can2"))
        self.assertIsNone(gripper_limits_from(None))


class CachedSegmenter(unittest.TestCase):
    def test_one_model_per_file(self):
        from grasp.sheet_seg import SheetSegmenter
        SheetSegmenter._cache.clear()
        with mock.patch.object(SheetSegmenter, "__init__", return_value=None) as init:
            a = SheetSegmenter.cached("/tmp/x.pt")
            b = SheetSegmenter.cached("/tmp/../tmp/x.pt")
            self.assertIs(a, b)
            self.assertEqual(init.call_count, 1)
        SheetSegmenter._cache.clear()


if __name__ == "__main__":
    unittest.main()
