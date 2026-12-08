# -*- coding: utf-8 -*-
"""
Cursor control mode — drive the Windows mouse cursor with webcam gaze tracking.

Turns GazeTrack into a headless service that moves the OS cursor to the user's
gaze point. A blink toggles a "freeze" state:

    * blink once  -> the cursor stops and pins in place (so you can dwell on an
                     SSVEP click target without the pointer drifting away),
    * blink again -> the cursor resumes following your eyes.

It is meant to be spawned by the NeuroBlocks desktop app when "Gaze Mode" is
enabled, but it also runs on its own:

    python main.py --cursor                 # preview + calibration, then track
    python main.py --cursor --skip-preview  # what the desktop app launches

Machine-readable status is emitted on stdout as single-line JSON tagged with a
sentinel so a parent process (Electron) can follow the state:

    @@GAZE {"state": "starting"}
    @@GAZE {"state": "calibrating"}
    @@GAZE {"state": "tracking", "frozen": false}
    @@GAZE {"state": "frozen", "frozen": true}
    @@GAZE {"state": "error", "message": "..."}
    @@GAZE {"state": "stopped"}

The parent can stop the service gracefully by writing a line containing "STOP"
to stdin, or by closing stdin (EOF). Ctrl+C also works for a standalone run.
"""

import sys
import json
import time
import signal
import threading
import ctypes

import config
from src.gaze_tracker import GazeTracker
from src.physics import PhysicsCalculator
from src.pupil_detector import PupilDetector
from src.metrics import MetricsCalculator, GazeInfoMetricsCalculator


# Sentinel prefix for status lines the parent process parses out of stdout.
GAZE_TAG = "@@GAZE "

# A *deliberate* blink toggles freeze. Quick involuntary blinks (~0.1-0.3s) are
# ignored so the cursor doesn't pin/unpin at random ~15-20x/min; the user holds
# their eyes shut briefly (~0.4-1.4s) to toggle. The refractory period keeps one
# long blink from registering as two toggles.
DELIBERATE_BLINK_MIN_S = 0.4
DELIBERATE_BLINK_MAX_S = 1.4
TOGGLE_REFRACTORY_S = 0.7


def emit(state: str, **extra) -> None:
    """Emit one machine-readable status line for the parent process."""
    payload = {"state": state}
    payload.update(extra)
    try:
        print(GAZE_TAG + json.dumps(payload), flush=True)
    except Exception:
        # Parent went away / pipe closed — nothing useful we can do here.
        pass


# --- Windows cursor helpers -------------------------------------------------

def _setup_windows():
    """Make the process DPI aware (so SetCursorPos uses the same physical pixel
    space the gaze calibration mapped to) and return the user32 handle, or None
    off Windows."""
    if sys.platform != "win32":
        return None
    try:
        # 2 = PROCESS_PER_MONITOR_DPI_AWARE. Must happen before any window opens.
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        try:
            ctypes.windll.user32.SetProcessDPIAware()
        except Exception:
            pass
    user32 = ctypes.windll.user32
    user32.SetCursorPos.argtypes = [ctypes.c_int, ctypes.c_int]
    user32.SetCursorPos.restype = ctypes.c_int
    return user32


def _screen_size(user32):
    """Primary display size in physical pixels."""
    if user32 is None:
        return (config.SCREEN_WIDTH, config.SCREEN_HEIGHT)
    SM_CXSCREEN, SM_CYSCREEN = 0, 1
    w = user32.GetSystemMetrics(SM_CXSCREEN) or config.SCREEN_WIDTH
    h = user32.GetSystemMetrics(SM_CYSCREEN) or config.SCREEN_HEIGHT
    return (w, h)


def _move_cursor(user32, x, y, screen_w, screen_h) -> None:
    """Move the OS cursor, clamped to the primary display."""
    if user32 is None:
        return
    cx = int(max(0, min(screen_w - 1, x)))
    cy = int(max(0, min(screen_h - 1, y)))
    try:
        user32.SetCursorPos(cx, cy)
    except Exception:
        pass


def _close_calibration_window() -> None:
    """Close the pygame display GazeFollower opened for preview/calibration."""
    try:
        import pygame

        if pygame.display.get_init():
            pygame.display.quit()
    except Exception:
        pass


# --- stdin / signal driven shutdown -----------------------------------------

def _watch_stdin(stop_event: threading.Event) -> None:
    """Stop when the parent writes a line containing STOP, or closes stdin."""
    try:
        for line in sys.stdin:
            if "STOP" in line.upper():
                break
    except Exception:
        pass
    stop_event.set()


def run_cursor_mode(args) -> int:
    """Run the gaze-driven cursor loop until stopped."""
    user32 = _setup_windows()
    if user32 is None:
        emit("error", message="Gaze Mode only works on Windows.")
        return 1

    emit("starting")

    # Watch for a stop request (stdin "STOP"/EOF, SIGINT/SIGTERM) from the very
    # start, so a quit during the long init/calibration steps is noticed too.
    stop_event = threading.Event()
    threading.Thread(target=_watch_stdin, args=(stop_event,), daemon=True).start()

    def _on_signal(_signum, _frame):
        stop_event.set()

    try:
        signal.signal(signal.SIGINT, _on_signal)
        signal.signal(signal.SIGTERM, _on_signal)
    except Exception:
        pass

    tracker = GazeTracker()
    if not tracker.initialize():
        emit("error", message="Can't reach your webcam. Make sure it's connected and not in use, then try again.")
        return 1

    def _bail() -> int:
        tracker.release()
        emit("stopped")
        return 0

    if stop_event.is_set():
        return _bail()

    # Optional preview (standalone use); the desktop app passes --skip-preview.
    if not args.skip_preview:
        try:
            tracker.preview()
        except Exception as e:
            print(f"Preview skipped: {e}")
    if stop_event.is_set():
        return _bail()

    # Calibration maps gaze -> screen pixels; essential for an accurate cursor.
    if not args.skip_calibration:
        emit("calibrating")
        if not tracker.calibrate():
            emit("error", message="Calibration didn't finish. Center your face, keep the room well lit, and try again.")
            tracker.release()
            return 1
    if stop_event.is_set():
        return _bail()

    # GazeFollower's preview/calibration leave their fullscreen pygame window
    # open. Nothing pumps its events from here on, so Windows marks it "Not
    # Responding" and the frozen frame covers the whole screen while the cursor
    # moves underneath. Close it before tracking starts.
    _close_calibration_window()

    # Blink detection: prefer the camera-frame EAR path (matches --pupil mode);
    # fall back to GazeFollower's eye-openness if frames aren't exposed.
    use_frames = tracker.enable_frame_callback()
    pupil_detector = PupilDetector() if use_frames else None
    metrics = MetricsCalculator(ear_threshold=args.ear_threshold) if use_frames else None
    gaze_metrics = None if use_frames else GazeInfoMetricsCalculator()

    physics = PhysicsCalculator(smoothing_factor=config.SMOOTHING_FACTOR)
    screen_w, screen_h = _screen_size(user32)

    if not tracker.start_sampling():
        emit("error", message="Can't start the camera. Close other apps using your webcam, then try again.")
        tracker.release()
        if pupil_detector is not None:
            pupil_detector.release()
        return 1

    emit("ready")

    frozen = False
    got_gaze = False
    eye_closed_since = None
    last_toggle = 0.0
    last_heartbeat = 0.0
    emit("tracking", frozen=False)

    try:
        while not stop_event.is_set():
            now = time.time()
            x, y, _ts = tracker.get_gaze_position()
            # Smooth and time blinks against a real wall clock: gaze's own
            # timestamp stalls whenever tracking briefly loses status (e.g.
            # mid-blink), which would otherwise collapse blink durations and
            # drop the freeze toggle.
            gaze_state = physics.update(x, y, now)
            if x != 0.0 or y != 0.0:
                got_gaze = True

            # --- blink detection ---
            is_blinking = False
            if use_frames:
                frame = tracker.get_frame()
                if frame is not None:
                    pupil_data = pupil_detector.process_frame(frame, now)
                    is_blinking = metrics.update(pupil_data).is_blinking
            else:
                is_blinking = gaze_metrics.update_from_gaze_info(
                    tracker.get_gaze_info(), now
                ).is_blinking

            # A deliberate blink (eyes held shut ~0.4-1.4s) toggles freeze on the
            # rising edge of re-opening. Quick involuntary blinks are too short to
            # qualify, so they don't disturb the cursor.
            if is_blinking and eye_closed_since is None:
                eye_closed_since = now
            elif not is_blinking and eye_closed_since is not None:
                closure = now - eye_closed_since
                eye_closed_since = None
                if (DELIBERATE_BLINK_MIN_S <= closure <= DELIBERATE_BLINK_MAX_S
                        and now - last_toggle > TOGGLE_REFRACTORY_S):
                    frozen = not frozen
                    last_toggle = now
                    emit("frozen" if frozen else "tracking", frozen=frozen)

            # Move the cursor only while actively tracking — never mid-blink (so a
            # blink can't yank the pointer), and not before the first real fix (so
            # we never park it at the 0,0 corner while sampling spins up).
            if got_gaze and not frozen and not is_blinking:
                _move_cursor(user32, gaze_state.x, gaze_state.y, screen_w, screen_h)

            # Periodic heartbeat so the parent knows we're alive.
            if now - last_heartbeat > 2.0:
                last_heartbeat = now
                emit("frozen" if frozen else "tracking", frozen=frozen)

            time.sleep(1.0 / 60.0)
    except KeyboardInterrupt:
        pass
    finally:
        tracker.stop_sampling()
        tracker.release()
        if pupil_detector is not None:
            pupil_detector.release()
        emit("stopped")

    return 0
