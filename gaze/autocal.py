"""Continuous calibration: the driver's "looking at the road" reference,
kept up to date from the drive itself. No camera in it.

The 5 s calibration (gaze/calibration.py, ``live._calibrate``) asks the
driver to stare at the road at every start, with the alerts off for about
8 s, and the reference it takes then never changes for the rest of the
drive. Since 2026-10-23 the runtime instead starts from the saved
reference and keeps it current:

* **Buffer.** The raw feature vector of every classified frame (10 Hz)
  of the last ``AUTOCAL_WINDOW_S``, with whether the classifier called it
  on-road *under the current reference*. Frames taken while stopped, in a
  break, or with the menu open are not buffered: none of them is driving.
* **Update.** Every ``AUTOCAL_EVERY_S``, once at least
  ``AUTOCAL_MIN_FRAMES`` buffered frames are on-road, the reference
  becomes their per-dimension median, and the offset is that minus the
  dataset's front mean -- the same correction ``Calibration`` applies.
  Off-road frames never enter it: in the planning replay a buffer that
  was 60% on the phone still caught 89.6% of phone frames afterwards, a
  plain running median 51.7%. In normal driving it matched the 5 s
  calibration (binary accuracy 0.891 both).
* **Drift.** How far the reference has moved since the session started,
  reported each minute (gaze/run_metrics.py).

``ReferenceCapture`` is the one-off kind, for the two buttons that take a
reference on demand: start over (button 1: the next 5 s of face frames)
and the reset button's quiet calibration.

``--no-autocal`` keeps the old flow, for Chapter IV's comparison.

NOTE ON THE NUMBERS: engineering choices for this rig, labelled where
they are defined. The 2-minute window is long enough that a stretch of
mirror checks or a phone glance is outvoted, short enough to follow a
driver who shifts in the seat.
"""

from __future__ import annotations

from collections import deque

import numpy as np

from .calibration import Calibration

__all__ = ["AutoCalibrator", "ReferenceCapture", "from_front",
           "AUTOCAL_WINDOW_S", "AUTOCAL_EVERY_S", "AUTOCAL_MIN_FRAMES",
           "AUTOCAL_SAVE_S", "START_OVER_S", "START_OVER_MAX_S",
           "MIN_FRAMES"]

# Engineering choices: see the module docstring.
AUTOCAL_WINDOW_S = 120.0
AUTOCAL_EVERY_S = 10.0
AUTOCAL_MIN_FRAMES = 30
# Engineering choice: how often live.py saves the reference, so a power
# cut keeps the last minute's.
AUTOCAL_SAVE_S = 60.0
# Engineering choice: start over takes this much face time ...
START_OVER_S = 5.0
# ... within this long, or keeps the old reference. 15 s matches the
# reset button's quiet calibration (QUIET_CAL_MAX_SECONDS in live.py).
START_OVER_MAX_S = 15.0
# The fewest frames any reference is taken from, as the 5 s calibration
# has always required.
MIN_FRAMES = 30


def from_front(user_front: np.ndarray, dataset_front: np.ndarray,
               n_frames: int) -> Calibration:
    """A Calibration whose reference is ``user_front``."""
    user_front = np.asarray(user_front, dtype=np.float32)
    return Calibration(
        offset=(user_front - dataset_front).astype(np.float32),
        n_frames=int(n_frames), user_front_mean=user_front,
        dataset_front_mean=np.asarray(dataset_front, dtype=np.float32))


class AutoCalibrator:
    """The rolling reference. Feed classified frames; call ``update``."""

    def __init__(self, reference: Calibration, dataset_front: np.ndarray,
                 window_s: float = AUTOCAL_WINDOW_S,
                 every_s: float = AUTOCAL_EVERY_S,
                 min_frames: int = AUTOCAL_MIN_FRAMES) -> None:
        self.cal = reference
        self.dataset_front = np.asarray(dataset_front, dtype=np.float32)
        self.window_s = float(window_s)
        self.every_s = float(every_s)
        self.min_frames = int(min_frames)
        self._start_offset = np.array(reference.offset, dtype=np.float32)
        self._buf: deque[tuple[float, np.ndarray, bool]] = deque()
        self._next: float | None = None
        self.updates = 0

    def feed(self, t: float, vec: np.ndarray, on_road: bool,
             moving: bool = True, face: bool = True,
             menu_open: bool = False) -> None:
        """One classified frame: the raw vector, before any correction,
        and the classifier's on-road call under the current reference."""
        if not (moving and face) or menu_open:
            return
        self._buf.append((float(t), np.array(vec, dtype=np.float32),
                          bool(on_road)))
        self._evict(t)

    def update(self, now: float) -> Calibration | None:
        """Every ``every_s``: the new reference, or None if it is not due
        or too few on-road frames are buffered. live.py only calls this
        while moving with the menu closed."""
        if self._next is None:
            self._next = now + self.every_s
        if now < self._next:
            return None
        self._next = now + self.every_s
        self._evict(now)
        on_road = [v for _t, v, on in self._buf if on]
        if len(on_road) < self.min_frames:
            return None
        front = np.median(np.stack(on_road), axis=0)
        self.cal = from_front(front, self.dataset_front, len(on_road))
        self.updates += 1
        return self.cal

    def set_reference(self, cal: Calibration) -> None:
        """A reference taken on demand (start over, reset) replaces the
        rolling one, and the buffer -- judged under the old -- goes."""
        self.cal = cal
        self.clear()

    def clear(self) -> None:
        self._buf.clear()

    @property
    def buffered(self) -> int:
        return len(self._buf)

    @property
    def drift(self) -> float:
        """|offset now - offset at session start|, in feature units."""
        return float(np.linalg.norm(self.cal.offset - self._start_offset))

    def _evict(self, now: float) -> None:
        while self._buf and now - self._buf[0][0] > self.window_s:
            self._buf.popleft()


class ReferenceCapture:
    """Collect face frames for a reference taken on demand.

    Done once ``target_frames`` are in, or ``target_seconds`` of face time
    with at least ``min_frames``, or at ``started + max_seconds`` whatever
    it has. ``result()`` is then the per-dimension median, or None with
    fewer than ``min_frames``.
    """

    def __init__(self, started: float, max_seconds: float,
                 min_frames: int = MIN_FRAMES,
                 target_frames: int | None = None,
                 target_seconds: float | None = None) -> None:
        self.started = float(started)
        self.deadline = self.started + float(max_seconds)
        self.min_frames = int(min_frames)
        self.target_frames = target_frames
        self.target_seconds = target_seconds
        self._vecs: list[np.ndarray] = []
        self._face_s = 0.0

    def feed(self, vec: np.ndarray, dt: float) -> None:
        """One face frame, raw (before the reference it will replace)."""
        self._vecs.append(np.array(vec, dtype=np.float32))
        self._face_s += max(0.0, float(dt))

    @property
    def n(self) -> int:
        return len(self._vecs)

    def done(self, now: float) -> bool:
        if self.target_frames is not None and self.n >= self.target_frames:
            return True
        if (self.target_seconds is not None and self.n >= self.min_frames
                and self._face_s >= self.target_seconds):
            return True
        return now >= self.deadline

    def result(self) -> np.ndarray | None:
        if self.n < self.min_frames:
            return None
        return np.median(np.stack(self._vecs), axis=0).astype(np.float32)
