"""Streaming smoothers used at inference time.

EMA is the cheapest stable choice and runs in microseconds on a Pi.
The 1-Euro filter is included as a slightly smarter alternative for
deployment - it adapts smoothing strength to the speed of motion,
giving low lag on fast head turns and heavy smoothing when still.
"""

from __future__ import annotations

import math
from collections import deque
from itertools import islice

import numpy as np


class EMA:
    """Exponential moving average over a fixed-length feature vector."""

    def __init__(self, alpha: float, dim: int) -> None:
        self.alpha = float(alpha)
        self._state: np.ndarray | None = None
        self._dim = dim

    def reset(self) -> None:
        self._state = None

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self._state is None:
            self._state = x.astype(np.float32, copy=True)
        else:
            self._state = self.alpha * x + (1.0 - self.alpha) * self._state
        return self._state


class OneEuroFilter:
    """Casiez et al. 2012 - low-lag smoothing for noisy 1-D signals."""

    def __init__(
        self,
        freq: float,
        min_cutoff: float = 1.0,
        beta: float = 0.0,
        d_cutoff: float = 1.0,
    ) -> None:
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: float | None = None
        self._dx_prev = 0.0

    @staticmethod
    def _alpha(cutoff: float, freq: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        te = 1.0 / freq
        return 1.0 / (1.0 + tau / te)

    def __call__(self, x: float) -> float:
        if self._x_prev is None:
            self._x_prev = x
            return x
        dx = (x - self._x_prev) * self.freq
        a_d = self._alpha(self.d_cutoff, self.freq)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a = self._alpha(cutoff, self.freq)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat
        self._dx_prev = dx_hat
        return x_hat


# Per-sample state inside TimedPerclosWindow.
_OPEN, _PENDING, _CLOSED = 0, 1, 2


class TimedPerclosWindow:
    """PERCLOS over a trailing window measured in wall-clock seconds.

    PERCLOS is defined as the fraction of *time* the eyes are closed, and
    its alert threshold is calibrated against a 60 s window. Sizing the
    window in frames against a target FPS silently rescales it whenever
    the loop misses that target - 1800 frames is 60 s at 30 fps but 180 s
    at 10 fps - which de-sensitises the alert on exactly the hardware
    where it matters. This accumulates per-frame ``dt`` instead, so the
    span is 60 s on any board. Update is O(1) amortised; the running sums
    also avoid re-summing the whole window every frame.

    ``min_closure_seconds`` keeps fast closures -- blinks -- out of the
    numerator. The PERCLOS that alert thresholds are quoted against
    "reflects slow eyelid closures ('droops') rather than blinks" (Dinges
    & Grace 1998), so a numerator that also collects every blink measures
    something else, and reads high by however much the driver happens to
    blink. The rule, per closed run (consecutive closed samples):

    * Nothing from the run counts until it has lasted
      ``min_closure_seconds`` -- ``>=``, as in TimedHysteresisCounter,
      and the run's length includes any of its samples already evicted
      from the window, because it is the closure that must be long, not
      the part of it the window still holds.
    * At that moment the run is back-filled: every one of its samples
      still inside the window becomes closed time. Later samples of the
      same run count as they arrive. Samples evicted while the run was
      still pending are never added.
    * A run that ends (an open sample) short of the minimum contributes
      nothing, ever.

    The denominator is untouched: a blink is still time, just not closed
    time. ``min_closure_seconds=0`` counts every closed sample the moment
    it arrives, with the same arithmetic in the same order as before the
    parameter existed.

    Back-filling touches each sample at most once (pending -> closed, or
    pending -> open when a run ends short), so update stays O(1)
    amortised.
    """

    def __init__(self, seconds: float, min_closure_seconds: float = 0.0) -> None:
        self.seconds = float(seconds)
        self.min_closure_seconds = max(0.0, float(min_closure_seconds))
        # Samples are two-item lists, [dt, state], rather than tuples so a
        # pending run can be promoted in place when it qualifies.
        self._buf: deque[list] = deque()
        self._closed_time = 0.0   # numerator: counted closure in the window
        self._closed_n = 0        # samples behind _closed_time
        self._span = 0.0          # denominator
        # The current closed run. Its samples still in the window sit at
        # the tail of _buf and are _PENDING until the run qualifies.
        self._run_s = 0.0         # whole run so far, evicted samples too
        self._run_counts = False  # reached min_closure_seconds
        self._pending_time = 0.0
        self._pending_n = 0

    def update(self, closed: bool, dt: float) -> float:
        dt = max(0.0, float(dt))
        if closed:
            self._run_s += dt
            if self._run_counts:
                self._buf.append([dt, _CLOSED])
                self._closed_time += dt
                self._closed_n += 1
            else:
                self._buf.append([dt, _PENDING])
                self._pending_time += dt
                self._pending_n += 1
                if self._run_s >= self.min_closure_seconds:
                    self._settle_pending(_CLOSED)
                    self._run_counts = True
        else:
            if self._pending_n:
                # The run ended short: a blink, not a closure.
                self._settle_pending(_OPEN)
            self._run_s = 0.0
            self._run_counts = False
            self._buf.append([dt, _OPEN])
        self._span += dt
        # Drop the oldest samples that fall outside the window, but keep
        # enough to still cover it.
        while self._buf and self._span - self._buf[0][0] >= self.seconds:
            old_dt, state = self._buf.popleft()
            self._span -= old_dt
            if state == _CLOSED:
                self._closed_time -= old_dt
                self._closed_n -= 1
            elif state == _PENDING:
                self._pending_time -= old_dt
                self._pending_n -= 1
        if self._pending_n == 0:
            self._pending_time = 0.0
        return self.value

    def _settle_pending(self, state: int) -> None:
        """Resolve the pending run's in-window samples to ``state``."""
        for sample in islice(reversed(self._buf), self._pending_n):
            sample[1] = state
        if state == _CLOSED:
            self._closed_time += self._pending_time
            self._closed_n += self._pending_n
        self._pending_time = 0.0
        self._pending_n = 0

    @property
    def value(self) -> float:
        return self.closed_time / self._span if self._span > 0 else 0.0

    @property
    def span(self) -> float:
        """Wall-clock seconds currently covered by the window."""
        return self._span

    @property
    def closed_time(self) -> float:
        """Seconds of counted (slow) closure currently in the window.

        The running sum picks up float rounding over a long run, so it is
        pinned here where the answer is known exactly: 0.0 -- not 1e-17 --
        once the last counted closure has left the window, and never
        below zero or above the span. Pinning on read rather than in the
        sum keeps the sum's arithmetic identical to the pre-2026-09-30
        window when min_closure_seconds is 0.
        """
        if self._closed_n == 0:
            return 0.0
        return min(max(self._closed_time, 0.0), self._span)

    def reset(self) -> None:
        self._buf.clear()
        self._closed_time = 0.0
        self._closed_n = 0
        self._span = 0.0
        self._run_s = 0.0
        self._run_counts = False
        self._pending_time = 0.0
        self._pending_n = 0


class HysteresisCounter:
    """Trip when ``cond`` holds for >= ``frames_required`` consecutive frames."""

    def __init__(self, frames_required: int) -> None:
        self.frames_required = int(frames_required)
        self._count = 0
        self._tripped = False

    def update(self, cond: bool) -> bool:
        if cond:
            self._count += 1
        else:
            self._count = 0
            self._tripped = False
        if self._count >= self.frames_required:
            self._tripped = True
        return self._tripped

    def reset(self) -> None:
        self._count = 0
        self._tripped = False


class TimedHysteresisCounter:
    """Trip when ``cond`` holds for >= ``seconds_required`` wall-clock seconds.

    Frame-count hysteresis silently stretches to 2-3x real time when the
    capture/inference loop runs below the configured target FPS. This
    counter accumulates the per-frame dt so the trip threshold is always
    in real seconds.
    """

    def __init__(self, seconds_required: float) -> None:
        self.seconds_required = float(seconds_required)
        self._elapsed = 0.0
        self._tripped = False

    def update(self, cond: bool, dt: float) -> bool:
        if cond:
            self._elapsed += max(0.0, float(dt))
        else:
            self._elapsed = 0.0
            self._tripped = False
        if self._elapsed >= self.seconds_required:
            self._tripped = True
        return self._tripped

    @property
    def elapsed(self) -> float:
        return self._elapsed

    def reset(self) -> None:
        self._elapsed = 0.0
        self._tripped = False


class GraceHysteresisCounter:
    """TimedHysteresisCounter that a brief lapse does not restart.

    Time accumulates while ``cond`` holds. When it stops holding a grace
    clock starts, and only ``grace_seconds`` of continuous lapse ends the
    episode: elapsed goes back to zero and the trip clears. During the
    grace, elapsed holds where it was and a trip stays tripped; ``cond``
    holding again picks up where it left off.

    Made for OFF-ROAD (gaze/detection.py): one on-road reading in the
    middle of a glance -- a classifier flicker, a half-turn of the head --
    used to restart its 1.5 s from zero. With a 0.3 s grace, a 3.0 s
    glance with a 0.1 s on-road blip at 1.2 s trips at 1.6 s, not 2.8 s.
    ``elapsed`` is the episode's length so far, which is what the alert
    policy's 1.5 / 3 / 5 s ladder reads.

    ``grace_seconds=0`` behaves as TimedHysteresisCounter.
    """

    def __init__(self, seconds_required: float, grace_seconds: float) -> None:
        self.seconds_required = float(seconds_required)
        self.grace_seconds = max(0.0, float(grace_seconds))
        self._elapsed = 0.0
        self._lapse = 0.0
        self._tripped = False

    def update(self, cond: bool, dt: float) -> bool:
        dt = max(0.0, float(dt))
        if cond:
            self._elapsed += dt
            self._lapse = 0.0
        elif self._elapsed > 0.0 or self._tripped:
            self._lapse += dt
            if self._lapse >= self.grace_seconds:
                self.reset()
        if self._elapsed >= self.seconds_required:
            self._tripped = True
        return self._tripped

    @property
    def elapsed(self) -> float:
        return self._elapsed

    def reset(self) -> None:
        self._elapsed = 0.0
        self._lapse = 0.0
        self._tripped = False


class TrailingTimeWindow:
    """Seconds of ``cond`` over a trailing window, with a trigger.

    The window is wall-clock seconds accumulated from per-frame ``dt``,
    like TimedPerclosWindow, so it does not stretch when the loop runs
    slow. ``update`` returns True on the frame the total first goes over
    ``limit_seconds``, and again every ``seconds`` it stays over -- by
    then the window holds none of what triggered it last time.

    Made for repeated glances (gaze/detection.py): more than 10 s off the
    road in any 30 s, which a driver glancing 1.4 s at a time with 0.5 s
    back on the road never trips OFF-ROAD with, but spends 74% of the
    time doing.
    """

    def __init__(self, seconds: float, limit_seconds: float) -> None:
        self.seconds = float(seconds)
        self.limit_seconds = float(limit_seconds)
        self._buf: deque[tuple[float, bool]] = deque()
        self._span = 0.0
        self._on = 0.0
        self._on_n = 0
        self._above = False
        self._since_trigger = math.inf

    def update(self, cond: bool, dt: float) -> bool:
        dt = max(0.0, float(dt))
        cond = bool(cond)
        self._buf.append((dt, cond))
        self._span += dt
        if cond:
            self._on += dt
            self._on_n += 1
        while self._buf and self._span - self._buf[0][0] >= self.seconds:
            old_dt, old = self._buf.popleft()
            self._span -= old_dt
            if old:
                self._on -= old_dt
                self._on_n -= 1
        above = self.total > self.limit_seconds
        self._since_trigger += dt
        fire = above and (not self._above
                          or self._since_trigger >= self.seconds)
        if fire:
            self._since_trigger = 0.0
        self._above = above
        return fire

    @property
    def total(self) -> float:
        """Seconds of ``cond`` in the window (0.0 exactly once none is)."""
        return max(self._on, 0.0) if self._on_n else 0.0

    @property
    def active(self) -> bool:
        """Over the limit on the last update."""
        return self._above

    def reset(self) -> None:
        self._buf.clear()
        self._span = 0.0
        self._on = 0.0
        self._on_n = 0
        self._above = False
        self._since_trigger = math.inf


class BlinkCounter:
    """Count blinks by duration, once each, when the eye reopens.

    A blink is a closed run that lasted at least ``min_seconds`` and ended
    before ``max_seconds``. A run that reaches ``max_seconds`` is a long
    closure: the long-closure alert scores it, and it is never a blink
    as well.

    Scoring on the reopen is the point of this class. The rule it replaces
    counted the rising edge of a ``min_seconds`` hysteresis flag, gated by
    "not a long closure (yet)" -- but that flag rises at 0.06 s and the
    long-closure alert only at 0.4 s, so every long closure had already
    been counted as a blink by the time it was recognised as one. Whether
    a closure was a blink is only known once it has ended.

    ``valid=False`` (no face) abandons the run uncounted: the eye was not
    seen to reopen, so how long it stayed shut -- and therefore what the
    closure was -- is unknown.

    Durations accumulate exactly as in TimedHysteresisCounter (the same
    ``+= max(0, dt)``, in the same order), so with ``max_seconds`` equal
    to that alert's threshold the two agree on every run to the last bit:
    a closure is a blink, a long closure, or -- under ``min_seconds`` --
    neither, and never two of those.
    """

    def __init__(self, min_seconds: float, max_seconds: float) -> None:
        self.min_seconds = float(min_seconds)
        self.max_seconds = float(max_seconds)
        self.count = 0
        self._elapsed = 0.0
        self._in_run = False

    def update(self, closed: bool, dt: float, valid: bool = True) -> bool:
        """Feed one frame. True on the frame a blink completes."""
        if not valid:
            self._elapsed = 0.0
            self._in_run = False
            return False
        if closed:
            self._elapsed += max(0.0, float(dt))
            self._in_run = True
            return False
        blink = (self._in_run
                 and self.min_seconds <= self._elapsed < self.max_seconds)
        self._elapsed = 0.0
        self._in_run = False
        if blink:
            self.count += 1
        return blink

    def abandon(self) -> None:
        """Drop the closure in progress, uncounted, but keep the count.

        For a relax (the reset button): it restarts the long-closure timer
        mid-closure, and dropping this run too keeps the two agreeing.
        """
        self._elapsed = 0.0
        self._in_run = False

    def reset(self) -> None:
        self.count = 0
        self._elapsed = 0.0
        self._in_run = False
