"""grasp/tools/loop_check.py: per-phase loop statistics and the pass mark (no arm, no i2rt).

    PYTHONPATH=. ~/work/recog/.venv/bin/python -m unittest tests.test_loop_check -q
"""
import os
import tempfile
import time
import unittest

import numpy as np

from grasp.tools import loop_check as lc


def ticks(t0: float, t1: float, hz: float) -> np.ndarray:
    """Evenly spaced stamps in [t0, t1)."""
    return np.arange(t0, t1, 1.0 / hz)


class SummarizeTest(unittest.TestCase):
    def test_two_phases_rate_gap_and_pass(self):
        # phase "off" 0..10 s: grav-comp 300 Hz, CAN 500 Hz -> pass
        # phase "on" 10..20 s: grav-comp 300 Hz but one 30 ms hole, CAN 500 Hz -> fail on the gap
        srv_on = ticks(10, 20, 300)
        srv_on = srv_on[(srv_on < 15.0) | (srv_on >= 15.03)]
        srv = np.concatenate([ticks(0, 10, 300), srv_on])
        can = ticks(0, 20, 500)
        r = lc.summarize(srv, can, [(0.0, "off"), (10.0, "on")], 20.0)
        self.assertEqual(set(r), {"off", "on"})
        self.assertAlmostEqual(r["off"]["grav_comp"]["rate_hz"], 300, delta=1)
        self.assertAlmostEqual(r["off"]["can"]["rate_hz"], 500, delta=1)
        self.assertEqual(r["off"]["grav_comp"]["gaps_over_limit"], 0)
        self.assertTrue(r["off"]["pass"])
        self.assertEqual(r["on"]["grav_comp"]["gaps_over_limit"], 1)
        self.assertGreater(r["on"]["grav_comp"]["gap_max_ms"], 29)
        self.assertFalse(r["on"]["pass"])

    def test_slow_loop_fails_and_returning_label_is_pooled(self):
        # off 0..5, on 5..10 at 200 Hz (below 250), off again 10..15
        srv = np.concatenate([ticks(0, 5, 300), ticks(5, 10, 200), ticks(10, 15, 300)])
        can = ticks(0, 15, 500)
        r = lc.summarize(srv, can, [(0.0, "off"), (5.0, "on"), (10.0, "off")], 15.0)
        self.assertEqual(r["off"]["seconds"], 10.0)
        self.assertAlmostEqual(r["off"]["grav_comp"]["rate_hz"], 300, delta=1)
        # the 5 s of "on" between the two "off" windows is not a gap of "off"
        self.assertLess(r["off"]["grav_comp"]["gap_max_ms"], 4)
        self.assertFalse(r["on"]["pass"])
        self.assertTrue(r["off"]["pass"])

    def test_phase_without_samples(self):
        r = lc.summarize(ticks(0, 5, 300), ticks(0, 5, 500), [(0.0, "a"), (5.0, "b")], 5.5)
        self.assertIsNone(r["b"]["grav_comp"]["rate_hz"])
        self.assertIsNone(r["b"]["grav_comp"]["gap_max_ms"])
        self.assertFalse(r["b"]["pass"])


class HelpersTest(unittest.TestCase):
    def test_read_phase(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "phase")
            self.assertEqual(lc.read_phase(p), "default")
            with open(p, "w") as f:
                f.write("  lidar-on \nignored\n")
            self.assertEqual(lc.read_phase(p), "lidar-on")

    def test_stamps_wrap_keeps_result_and_stamps_each_call(self):
        s = lc.Stamps()
        f = s.wrap(lambda x: x + 1)
        before = time.perf_counter()
        self.assertEqual([f(1), f(2)], [2, 3])
        self.assertEqual(len(s.t), 2)
        self.assertGreaterEqual(s.t[0], before)


if __name__ == "__main__":
    unittest.main()
