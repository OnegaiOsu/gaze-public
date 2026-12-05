"""Per-alert and per-classification CSV logs for a live run.

The per-minute JSON (gaze/run_metrics.py) says how often each alert
fired. It cannot say what the driver was doing around each one, and the
thesis's paired comparison -- off-road gaze share in the 30 s before an
alert starts against the 30 s after it ends -- needs exactly that: every
alert episode with its start and end, and the gaze label as a time series
around it. These two files are that record. They are written only when
``--metrics-json`` is given, next to the JSON and named after it::

    <stem>.json          per-minute latency and counters (RunMetrics)
    <stem>.events.csv    one row per alert episode, plus markers and
                         standstill spans
    <stem>.gaze.csv      one row per gaze classification
    <stem>.motion.csv    once a second, what the IMU measured (``--imu``
                         runs only)

``tools/alert_windows.py`` turns the pair into before/after shares.

events.csv --
``event,start_iso,start_s,end_iso,end_s,duration_s,ended_by,detail``

* ``event`` is the detection: OFF-ROAD, EYES CLOSED, YAWN or DROWSY, at
  the cited thresholds. An episode starts on the frame the word enters
  the detection set and ends on the frame it leaves; the row is written
  when it ends. The start is when the alert *fired*, not when the
  behaviour began -- OFF-ROAD fires after 1.5 s off the road, EYES
  CLOSED after 0.4 s shut. Since 2026-10-23 a detection is not the same
  as a warning: gaze/alert_policy.py decides what sounds, and the SOUND
  rows below record that.
* ``SOUND`` rows are what the driver heard: one per cue played, with the
  cue in ``detail`` (URGENT, TRIPLE, SLOW_DOUBLE, DOUBLE, BEEP, TICK),
  spanning the time it sounded. ``ended_by`` is ``played`` (a one-shot
  ran its course), ``interrupted`` (a higher cue cut it off),
  ``stopped`` (URGENT's cause ended, or mute, a stop or a calibration
  ended it) or ``run_end``. "The 30 s before the driver was warned" is
  keyed on these (``tools/alert_windows.py --on sound``).
* ``detail`` is empty except where a row says more: the SOUND's cue, a
  MARK's number.
* ``ended_by`` is ``cleared`` (the alert went away by itself), ``reset``
  or ``recalibrate`` (an operator action cut it short and its timer
  started again), ``standstill`` (the vehicle stopped and alerting
  rested), or ``run_end`` (still active when the run stopped).
* Every other row is a marker: start = end, duration 0, ``ended_by`` =
  ``marker``. RESET and RECALIBRATE end every open alert; RECALIBRATE is
  stamped when calibration *starts*, and nothing is classified until it
  finishes. The rest end nothing:

  - ``MARK`` -- the ride-along's button, so pressing it during an alert
    leaves that alert's row whole. ``detail`` is its number.
  - ``QUIET CALIBRATE`` -- a background recalibration took effect.
  - ``START OVER`` -- button 1 with the auto-calibration on: a new
    reference from the next 5 s of face, alerts live throughout. ``CAL
    KEPT`` -- that, or the reset button's quiet calibration, found too
    little face and kept the old reference (``detail``: start_over or
    quiet).
  - ``IR ON`` -- the IR LEDs switched on by themselves (no face).
  - ``BREAK`` -- the vehicle has been stopped 60 s: PERCLOS starts
    afresh. ``IR OFF`` follows it if that turned the LEDs off; AUTO then
    looks for the face again.
  - menu changes: ``BUZZER OFF`` / ``BUZZER ON``, ``STANDSTILL OFF`` /
    ``STANDSTILL ON``, ``IR FORCED`` / ``IR AUTO``. A stretch between
    BUZZER OFF and BUZZER ON is one where the driver was not warned
    aloud. ``MENU OPEN`` / ``MENU CLOSE`` bracket the menu, with why it
    closed in ``detail`` (button, idle, cap, urgent, run_end), and
    ``moving`` as ``MENU OPEN``'s detail when the vehicle state was
    Moving. OFF-ROAD, YAWN and DROWSY are paused in between; moving, that
    is a real gap in the alerts (gaze/menu.py).
  - ``REPEATED GLANCES`` -- more than 10 s off the road in the last
    30 s (gaze/detection.py); ``detail`` is the seconds. Each trigger is
    a row, whether or not the policy let it sound.
  - ``WEB ON`` / ``WEB OFF`` -- the web console (``gaze/web.py``) came up
    or went down; ``detail`` says who asked: ``menu``, ``elsewhere`` (its
    own page, a shell) or ``already`` (up when the run started). Between
    them a phone could watch the run; ``drive.viewer_seconds`` in the
    JSON says how long anyone watched the HUD itself.
  - ``TEST`` -- a test item from the menu (``--test-binds``), so a run
    that was tested on can be told from one that was not. Since 2026-10-28
    the only test item is FORCE STOP, which also writes a STANDSTILL span.
    Runs before that may carry TEST rows from TEST ALERT, a cue played on
    demand: never logged as an alert, only as its SOUND row.
* ``STANDSTILL`` rows are not alerts: each spans a stretch where the IMU
  read the vehicle as stopped and no alert could fire. ``ended_by`` is
  ``cleared`` when the vehicle moved again, or ``run_end``. Gaze is still
  classified and logged inside them.
* Rows are in the order episodes *ended*, so overlapping alerts can
  appear out of start order. Sort on ``start_s`` for a timeline.

gaze.csv -- ``t_s,zone,on_road,top_prob,face,eye_avg``

* One row per gaze-classifier inference -- the throttled ONNX run
  (``INFER.gaze_infer_hz``, 10 Hz), not every camera frame. ``on_road``
  is 1/0 and ``top_prob`` the winning softmax probability.
* ``eye_avg`` (since 2026-10-24) is mean(eyeBlinkLeft, eyeBlinkRight) on
  the same frame, before the look-down filter: with the zone beside it,
  it shows whether a closure began before or after the gaze went down
  (the onset rule, gaze/detection.py).
* While no face is found, one ``<no face>`` row at the same cadence, with
  ``on_road``, ``top_prob`` and ``eye_avg`` empty and ``face`` 0, so a
  silence in the file never has to be guessed at.
* A recalibration writes one ``<calibrating>`` row (``face`` 0) as it
  starts, for the same reason: the classifier does not run until it ends.

Each row's label holds until the next row. That is how alert_windows.py
weights them, and why the file must have no silent gaps.

motion.csv -- ``t_s,vibration_g,rotation_dps,stationary``

* One row a second while an IMU is fitted: the two numbers the standstill
  decision is made on (``gaze/imu.py``) and the decision itself, 1/0.
  They are logged because the thresholds are not calibrated yet: a drive
  that records them is also the data that sets them.

**Clocks.** ``t_s``, ``start_s`` and ``end_s`` are seconds since this log
opened, from ``time.monotonic()``, and are exact relative to one another
whatever the wall clock does. ``*_iso`` is local wall-clock time with its
UTC offset, computed as ``wall0 + (t - t0)`` from one reading of each
clock taken together at open and never read again, so the two cannot
disagree within a run. That does not make the wall clock right: a Pi with
no RTC battery and no NTP -- an offline rig -- can boot with a clock that
is simply wrong. The ISO columns are for finding a run; the ``_s``
columns are the ones to compute with.

**Writes.** Ordinary buffered files through the csv module: no fsync per
row, a flush every ``FLUSH_SECONDS`` (5 s) and a flush + fsync at close. Any
OSError -- a full card, a directory that went away -- is printed once and
turns the log off for the rest of the run. It never stops the loop and
never masks an exception on the way out, the same contract RunMetrics
keeps in live.py's ``finally``. A power cut -- the ignition, the normal
end of a drive -- is the one ending with no ``finally``: it loses
whatever was not yet flushed, about the last 5 s, and an alert still open
at that moment leaves no row at all, because rows are written when an
episode ends.

Nothing here imports cv2, so the format is testable anywhere.
"""

from __future__ import annotations

import csv
import os
import time
from collections.abc import Iterable
from datetime import datetime, timedelta
from pathlib import Path

__all__ = ["EventLog", "sidecar_paths", "motion_path", "EVENTS_COLUMNS",
           "GAZE_COLUMNS", "MOTION_COLUMNS", "MARKERS", "CUTTING_MARKERS",
           "STANDSTILL", "SOUND", "SOUND_ENDED_BY", "ENDED_BY", "NO_FACE",
           "CALIBRATING", "FLUSH_SECONDS", "MOTION_SECONDS"]

EVENTS_COLUMNS: tuple[str, ...] = ("event", "start_iso", "start_s",
                                   "end_iso", "end_s", "duration_s",
                                   "ended_by", "detail")
GAZE_COLUMNS: tuple[str, ...] = ("t_s", "zone", "on_road", "top_prob",
                                 "face", "eye_avg")
MOTION_COLUMNS: tuple[str, ...] = ("t_s", "vibration_g", "rotation_dps",
                                   "stationary")

# Operator actions. Each is a row; the first two also cut every open
# alert short.
MARKERS: tuple[str, ...] = ("RESET", "RECALIBRATE", "MARK",
                            "QUIET CALIBRATE", "IR ON", "BUZZER OFF",
                            "BUZZER ON", "STANDSTILL OFF", "STANDSTILL ON",
                            "IR FORCED", "IR AUTO", "TEST",
                            "REPEATED GLANCES", "BREAK", "IR OFF",
                            "MENU OPEN", "MENU CLOSE", "START OVER",
                            "CAL KEPT", "WEB ON", "WEB OFF")
CUTTING_MARKERS: tuple[str, ...] = ("RESET", "RECALIBRATE")
STANDSTILL = "STANDSTILL"
SOUND = "SOUND"
SOUND_ENDED_BY: tuple[str, ...] = ("played", "interrupted", "stopped",
                                   "run_end")
ENDED_BY: tuple[str, ...] = ("cleared", "reset", "recalibrate", "standstill",
                             "run_end", "marker", "played", "interrupted",
                             "stopped")

# motion.csv cadence. The detector decides on a 1 s window, so a row a
# second carries everything it saw.
MOTION_SECONDS = 1.0

NO_FACE = "<no face>"
CALIBRATING = "<calibrating>"

# Since 2026-10-23 the ignition is how a drive normally ends, with no
# finally, so the rows not yet flushed are what a drive loses: at most
# about this long, plus a stall between two checks (the --no-autocal
# calibration holds the loop for ~8 s). Engineering choice; it was 30 s.
FLUSH_SECONDS = 5.0


def sidecar_paths(metrics_path: Path | str) -> tuple[Path, Path]:
    """``(<stem>.events.csv, <stem>.gaze.csv)`` next to a metrics JSON.

    Pass the path RunMetrics settled on (``RunMetrics.path``), not the raw
    ``--metrics-json`` argument: a directory argument only becomes a file
    name inside RunMetrics.
    """
    p = Path(metrics_path)
    return (p.with_name(f"{p.stem}.events.csv"),
            p.with_name(f"{p.stem}.gaze.csv"))


def motion_path(metrics_path: Path | str) -> Path:
    """``<stem>.motion.csv`` next to a metrics JSON, as sidecar_paths."""
    p = Path(metrics_path)
    return p.with_name(f"{p.stem}.motion.csv")


class EventLog:
    """Writes events.csv and gaze.csv for one run. See the module docstring.

    Every method takes ``now`` from the caller's ``time.monotonic()`` so a
    row carries the frame's own timestamp, the one its alert decision was
    made on. ``t0`` and ``wall0`` exist for tests; live.py leaves them to
    default to "now".
    """

    def __init__(self, metrics_path: Path | str, gaze_hz: float = 10.0,
                 t0: float | None = None, wall0: datetime | None = None,
                 flush_seconds: float = FLUSH_SECONDS,
                 motion: bool = False) -> None:
        self.events_path, self.gaze_path = sidecar_paths(metrics_path)
        # None when no IMU is fitted, so no empty motion.csv is left behind.
        self.motion_path = motion_path(metrics_path) if motion else None
        # Both clocks read once, back to back. Every ISO time is derived
        # from this pair, never from a fresh wall-clock reading.
        self._t0 = time.monotonic() if t0 is None else float(t0)
        wall = datetime.now().astimezone() if wall0 is None else wall0
        if wall.tzinfo is None:
            wall = wall.astimezone()
        # Whole milliseconds, so an ISO time and its _s column agree to
        # the last printed digit.
        self._wall0 = wall.replace(microsecond=wall.microsecond // 1000 * 1000)
        self._min_gap = 1.0 / max(1e-3, float(gaze_hz))
        self._flush_s = float(flush_seconds)
        self._last_flush = self._t0
        self._active: dict[str, float] = {}      # alert word -> start
        self._last_no_face: float | None = None  # None: next one writes
        self._standstill_since: float | None = None
        self._last_motion: float | None = None
        self._files: list = []
        self._events = None
        self._gaze = None
        self._motion = None
        self._failed = False
        self._closed = False
        try:
            self.events_path.parent.mkdir(parents=True, exist_ok=True)
            ev = open(self.events_path, "w", newline="", encoding="utf-8")
            self._files.append(ev)
            gz = open(self.gaze_path, "w", newline="", encoding="utf-8")
            self._files.append(gz)
            self._events = csv.writer(ev)
            self._gaze = csv.writer(gz)
            self._events.writerow(EVENTS_COLUMNS)
            self._gaze.writerow(GAZE_COLUMNS)
            if self.motion_path is not None:
                mo = open(self.motion_path, "w", newline="", encoding="utf-8")
                self._files.append(mo)
                self._motion = csv.writer(mo)
                self._motion.writerow(MOTION_COLUMNS)
        except OSError as exc:
            self._fail("open", exc)

    # --- state ----------------------------------------------------------

    @property
    def ok(self) -> bool:
        """False once anything has failed; the log is then off for good."""
        return not self._failed

    @property
    def t0_iso(self) -> str:
        """Wall-clock time of ``t_s == 0``, as written in the ISO columns."""
        return self._wall0.isoformat(timespec="milliseconds")

    # --- the seams live.py calls ----------------------------------------

    def update_alerts(self, words: Iterable[str], now: float) -> None:
        """Feed the frame's alert words. Call it on every frame."""
        if not self._live():
            return
        words = list(words)
        current = set(words)
        for word in [w for w in self._active if w not in current]:
            self._write_event(word, self._active.pop(word), now, "cleared")
        for word in words:
            self._active.setdefault(word, now)
        self._maybe_flush(now)

    def marker(self, kind: str, now: float, detail: str = "") -> None:
        """Write a marker row. RESET and RECALIBRATE first end every open
        alert with that reason; MARK ends nothing."""
        if kind not in MARKERS:
            raise ValueError(f"marker must be one of {MARKERS}, not {kind!r}")
        if not self._live():
            return
        if kind in CUTTING_MARKERS:
            self._end_all(now, kind.lower())
        self._write_event(kind, now, now, "marker", detail)
        if kind == "RECALIBRATE":
            self._write_gaze(now, CALIBRATING, "", "", 0, "")
            self._last_no_face = None
        self._maybe_flush(now)

    def sound(self, cue: str, start: float, end: float, how: str) -> None:
        """A cue the driver heard, written once it has stopped."""
        if how not in SOUND_ENDED_BY:
            raise ValueError(f"how must be one of {SOUND_ENDED_BY}, not {how!r}")
        if not self._live():
            return
        self._write_event(SOUND, start, end, how, cue)
        self._maybe_flush(end)

    def gaze(self, now: float, zone: str, on_road: bool,
             top_prob: float, eye_avg: float | None = None) -> None:
        """One gaze-classifier inference; ``eye_avg`` empty if not given."""
        if not self._live():
            return
        # A face loss after this is logged on its first frame, so this
        # row's label stops holding exactly when the face went.
        self._last_no_face = None
        self._write_gaze(now, zone, 1 if on_road else 0,
                         f"{float(top_prob):.4f}", 1,
                         "" if eye_avg is None else f"{float(eye_avg):.4f}")

    def no_face(self, now: float) -> None:
        """Call on every frame without a face; writes at the gaze cadence."""
        if not self._live():
            return
        if (self._last_no_face is not None
                and now - self._last_no_face < self._min_gap):
            return
        self._last_no_face = now
        self._write_gaze(now, NO_FACE, "", "", 0, "")

    def standstill(self, stopped: bool, now: float) -> None:
        """Call when the IMU's verdict changes. Stopping ends every open
        alert as ``standstill`` and opens a STANDSTILL span; moving again
        closes it as ``cleared``."""
        if not self._live():
            return
        if stopped and self._standstill_since is None:
            self._end_all(now, "standstill")
            self._standstill_since = now
        elif not stopped and self._standstill_since is not None:
            self._write_event(STANDSTILL, self._standstill_since, now,
                              "cleared")
            self._standstill_since = None
        self._maybe_flush(now)

    def motion(self, now: float, vibration_g: float, rotation_dps: float,
               stationary: bool) -> None:
        """What the IMU measured. Call every frame; writes once a second."""
        if not self._live() or self._motion is None:
            return
        if (self._last_motion is not None
                and now - self._last_motion < MOTION_SECONDS):
            return
        self._last_motion = now
        try:
            self._motion.writerow((f"{self._s(now):.3f}",
                                   f"{float(vibration_g):.5f}",
                                   f"{float(rotation_dps):.4f}",
                                   1 if stationary else 0))
        except OSError as exc:
            self._fail("write", exc)

    def close(self, now: float) -> None:
        """End of run: close open alerts, and an open standstill span, as
        ``run_end``; flush, fsync."""
        if self._closed:
            return
        if not self._failed:
            self._end_all(now, "run_end")
            if self._standstill_since is not None:
                self._write_event(STANDSTILL, self._standstill_since, now,
                                  "run_end")
                self._standstill_since = None
        self._closed = True
        if not self._failed:
            try:
                for f in self._files:
                    f.flush()
                    os.fsync(f.fileno())
            except OSError as exc:
                self._fail("flush", exc)
        self._close_files()

    # --- internals --------------------------------------------------------

    def _live(self) -> bool:
        return not (self._failed or self._closed)

    def _s(self, t: float) -> float:
        return round(t - self._t0, 3)

    def _iso(self, s: float) -> str:
        return (self._wall0 + timedelta(seconds=s)).isoformat(
            timespec="milliseconds")

    def _end_all(self, now: float, reason: str) -> None:
        for word in list(self._active):
            self._write_event(word, self._active.pop(word), now, reason)

    def _write_event(self, event: str, start: float, end: float,
                     ended_by: str, detail: str = "") -> None:
        if self._failed:
            return
        s0, s1 = self._s(start), self._s(end)
        try:
            self._events.writerow((event, self._iso(s0), f"{s0:.3f}",
                                   self._iso(s1), f"{s1:.3f}",
                                   f"{s1 - s0:.3f}", ended_by, detail))
        except OSError as exc:
            self._fail("write", exc)

    def _write_gaze(self, now: float, zone: str, on_road, top_prob,
                    face: int, eye_avg: str) -> None:
        if self._failed:
            return
        try:
            self._gaze.writerow((f"{self._s(now):.3f}", zone, on_road,
                                 top_prob, face, eye_avg))
        except OSError as exc:
            self._fail("write", exc)

    def _maybe_flush(self, now: float) -> None:
        if now - self._last_flush < self._flush_s:
            return
        self._last_flush = now
        try:
            for f in self._files:
                f.flush()
        except OSError as exc:
            self._fail("flush", exc)

    def _fail(self, what: str, exc: OSError) -> None:
        if not self._failed:
            names = [self.events_path.name, self.gaze_path.name]
            if self.motion_path is not None:
                names.append(self.motion_path.name)
            print(f"events: FAILED to {what} {' / '.join(names)} ({exc}) -- "
                  "event logging is off for the rest of this run")
        self._failed = True
        self._close_files()

    def _close_files(self) -> None:
        files, self._files = self._files, []
        for f in files:
            try:
                f.close()
            except OSError:
                # A buffer that cannot be flushed to a full card. The
                # descriptor is released regardless; nothing is left to do.
                pass
