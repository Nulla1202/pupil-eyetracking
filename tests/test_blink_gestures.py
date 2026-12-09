# -*- coding: utf-8 -*-
"""
Tests for src/blink_gestures.py: deliberate blink, quick double blink, and the blinks that must not fire.

Run with: python -m unittest discover -s tests
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.blink_gestures import BlinkGestures, DOUBLE, HOLD

STEP = 1.0 / 60.0


class Feeder:
    """Feeds BlinkGestures at the cursor loop's 60 Hz and collects the gestures."""

    def __init__(self):
        self.gestures = BlinkGestures()
        self.t = 0.0
        self.fired = []

    def hold(self, closed, seconds):
        end = self.t + seconds
        while self.t < end - 1e-9:
            g = self.gestures.update(closed, self.t)
            if g:
                self.fired.append(g)
            self.t += STEP
        return self

    def blink(self, seconds):
        return self.hold(True, seconds).hold(False, 0.2)

    def open(self, seconds):
        return self.hold(False, seconds)


class BlinkGesturesTest(unittest.TestCase):
    def test_deliberate_blink_is_hold(self):
        self.assertEqual(Feeder().open(0.5).blink(0.7).open(1.0).fired, [HOLD])

    def test_two_quick_blinks_are_double(self):
        self.assertEqual(Feeder().open(0.5).blink(0.15).blink(0.15).open(1.0).fired, [DOUBLE])

    def test_single_quick_blink_does_nothing(self):
        self.assertEqual(Feeder().open(0.5).blink(0.15).open(2.0).fired, [])

    def test_quick_blinks_too_far_apart_do_nothing(self):
        self.assertEqual(Feeder().open(0.5).blink(0.15).open(1.0).blink(0.15).open(1.0).fired, [])

    def test_long_rest_does_nothing(self):
        self.assertEqual(Feeder().open(0.5).blink(2.0).open(1.0).fired, [])

    def test_flicker_inside_long_closure_is_not_double(self):
        f = Feeder().open(0.5).hold(True, 0.3).hold(False, 2 * STEP).hold(True, 0.4).open(1.0)
        self.assertEqual(f.fired, [HOLD])

    def test_quick_blink_then_deliberate_blink_is_hold(self):
        self.assertEqual(Feeder().open(0.5).blink(0.15).blink(0.7).open(1.0).fired, [HOLD])

    def test_double_right_after_hold_is_ignored(self):
        self.assertEqual(Feeder().open(0.5).blink(0.7).hold(True, 0.1).open(0.1).blink(0.1).open(1.0).fired,
                         [HOLD])

    def test_hold_reports_when_the_closure_began(self):
        f = Feeder().open(0.5)
        began = f.t
        f.blink(0.7).open(0.5)
        self.assertEqual(f.fired, [HOLD])
        self.assertAlmostEqual(f.gestures.closure_start, began, delta=STEP)

    def test_hold_then_later_double(self):
        f = Feeder().open(0.5).blink(0.7).open(1.5).blink(0.15).blink(0.15).open(1.0)
        self.assertEqual(f.fired, [HOLD, DOUBLE])


if __name__ == "__main__":
    unittest.main()
