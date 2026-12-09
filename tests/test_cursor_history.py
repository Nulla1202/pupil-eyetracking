# -*- coding: utf-8 -*-
"""
Tests for src/cursor_history.py: looking back to where the cursor was, and what is kept.

Run with: python -m unittest discover -s tests
"""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.cursor_history import CursorHistory


class CursorHistoryTest(unittest.TestCase):
    def test_empty_has_no_position(self):
        self.assertIsNone(CursorHistory().at(10.0))

    def test_returns_position_at_or_before_time(self):
        h = CursorHistory()
        for i in range(10):
            h.add(float(i), i * 10.0, i * 20.0)
        self.assertEqual(h.at(4.0), (40.0, 80.0))
        self.assertEqual(h.at(4.5), (40.0, 80.0))
        self.assertEqual(h.at(100.0), (90.0, 180.0))

    def test_too_old_returns_oldest_kept(self):
        h = CursorHistory(keep_s=2.0)
        for i in range(10):
            h.add(float(i), float(i), 0.0)
        self.assertEqual(h.at(0.0), (7.0, 0.0))

    def test_drops_positions_older_than_keep(self):
        h = CursorHistory(keep_s=1.0)
        h.add(0.0, 1.0, 1.0)
        h.add(5.0, 2.0, 2.0)
        self.assertEqual(h.at(0.0), (2.0, 2.0))


if __name__ == "__main__":
    unittest.main()
