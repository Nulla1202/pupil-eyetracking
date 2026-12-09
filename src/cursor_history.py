# -*- coding: utf-8 -*-
"""
Recent cursor positions, so a freezing blink can put the cursor back where it was before the eyes began to close.

Cursor mode records every position it moves the cursor to. The eyelids pull the gaze estimate down while they close,
before the blink is detected, so pinning the cursor where it is when the blink ends would pin it a little off target.
at(t) returns the last position recorded at or before time t: the cursor as it was at that moment. When nothing that
old is kept, it returns the oldest position there is; with nothing recorded, None. Positions older than keep_s are
dropped.
"""

from collections import deque
from typing import Deque, Optional, Tuple


class CursorHistory:
    """Time-stamped cursor positions for the last keep_s seconds."""

    def __init__(self, keep_s: float = 5.0) -> None:
        self.keep_s = keep_s
        self._points: Deque[Tuple[float, float, float]] = deque()

    def add(self, t: float, x: float, y: float) -> None:
        self._points.append((t, x, y))
        while self._points and self._points[0][0] < t - self.keep_s:
            self._points.popleft()

    def at(self, t: float) -> Optional[Tuple[float, float]]:
        if not self._points:
            return None
        found = self._points[0]
        for point in self._points:
            if point[0] > t:
                break
            found = point
        return (found[1], found[2])
