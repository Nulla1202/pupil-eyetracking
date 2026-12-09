# -*- coding: utf-8 -*-
"""
Blink gestures for cursor mode: tells a deliberate blink from a quick double blink.

The input is the per-loop "eyes closed" flag with a wall-clock time; each closure is measured once the eyes have
reopened. Two gestures come out:

    * HOLD   - one closure held for DELIBERATE_MIN_S..DELIBERATE_MAX_S (about 0.4-1.4 s); cursor mode
               freezes or resumes the cursor with it.
    * DOUBLE - two short closures (under DELIBERATE_MIN_S), the second starting within DOUBLE_GAP_S of the
               first reopening; cursor mode stops with it.

A lone short closure is an ordinary involuntary blink and does nothing. A closure longer than DELIBERATE_MAX_S
(resting the eyes) does nothing and cancels a pending double. The eyes must stay open for REOPEN_S before a
closure counts as over, so a frame or two of flicker inside one long closure cannot split it into two short ones
and fire DOUBLE by accident. After a gesture, REFRACTORY_S must pass before the next one counts.
closure_start holds when the last finished closure began (the eyes-closed flag first went up), so the caller can
look back from the start of a HOLD blink.
"""

from typing import Optional

HOLD = "hold"
DOUBLE = "double"

DELIBERATE_MIN_S = 0.4
DELIBERATE_MAX_S = 1.4
DOUBLE_GAP_S = 0.6
REOPEN_S = 0.08
REFRACTORY_S = 0.7


class BlinkGestures:
    """Turns a stream of eyes-closed flags into HOLD and DOUBLE gestures."""

    def __init__(self) -> None:
        self._closed_since: Optional[float] = None
        self._opened_at: Optional[float] = None
        self._last_short_end: Optional[float] = None
        self._last_gesture = float("-inf")
        self.closure_start: Optional[float] = None

    def update(self, closed: bool, now: float) -> Optional[str]:
        """Feed one sample; returns HOLD, DOUBLE or None."""
        if closed:
            if self._closed_since is None:
                self._closed_since = now
            self._opened_at = None
            return None
        if self._closed_since is None:
            return None
        if self._opened_at is None:
            self._opened_at = now
        if now - self._opened_at < REOPEN_S:
            return None
        start, end = self._closed_since, self._opened_at
        self._closed_since = None
        self._opened_at = None
        self.closure_start = start
        return self._closure(start, end, now)

    def _closure(self, start: float, end: float, now: float) -> Optional[str]:
        duration = end - start
        if duration < DELIBERATE_MIN_S:
            if self._last_short_end is not None and start - self._last_short_end <= DOUBLE_GAP_S:
                self._last_short_end = None
                return self._fire(DOUBLE, now)
            self._last_short_end = end
            return None
        self._last_short_end = None
        if duration <= DELIBERATE_MAX_S:
            return self._fire(HOLD, now)
        return None

    def _fire(self, gesture: str, now: float) -> Optional[str]:
        if now - self._last_gesture <= REFRACTORY_S:
            return None
        self._last_gesture = now
        return gesture
