"""Persist what a live run measured, so a headless run leaves evidence.

``live.py`` computes per-stage latency and session counters but only
draws them into the HUD, so a ``--no-display`` run discarded exactly the
numbers RQ4 needs (THESIS-9). :class:`RunMetrics` keeps every frame's
stage latencies for the whole run, rolls them into one-minute buckets so
drift over a sustained run is visible rather than averaged away, and
writes one JSON file.

The file is rewritten at every minute boundary, atomically. A pilot
device that loses power mid-drive keeps everything up to the last full
minute instead of nothing.

Storage is ``array('f')``, 4 bytes a sample: three streams at 30 fps are
about 1.3 MB an hour, which a Pi 5 does not notice.

What this does *not* measure: alert latency against ground truth. An
alert fires ``off_road_seconds`` (or the drowsiness equivalent) after
the classifier first reports the condition, plus the frame latency
recorded here; when the driver actually looked away is not known to the
device. The thresholds are written into the file so the two can be
combined, not claimed as one number.

Nor does it hold individual alerts. Those -- each episode's start and
end, and the gaze label as a time series around it -- go to two CSVs
next to this file (gaze/event_log.py), named in its ``event_log`` block.
"""

from __future__ import annotations

import json
import os
import platform
import subprocess
import sys
import time
from array import array
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import numpy as np

# 2 (2026-09-30): "microsleep" became "long_closure" in
# events_since_last_reset, and microsleep_seconds became
# long_closure_seconds in thresholds, which also gained
# perclos_min_closure_seconds (and perclos_alert moved to 0.15). The
# "event_log" block naming the sidecar CSVs is new. A reader keyed on the
# old names should fail on the version, not on a missing key.
# 3 (2026-10-22): the reset button stopped zeroing the session counters
# (it only relaxes the alerts now), so "events_since_last_reset" became
# "session_events" and covers the whole run. "quiet_recalibrations"
# counts the reset button's background recalibrations.
# 4 (2026-10-23): what the driver heard and how the drive went, apart from
# what was detected (gaze/alert_policy.py): a "drive" block per run and
# per minute -- cues started by type, urgent-alarm seconds, menu seconds,
# breaks, auto-calibration updates and its drift from the session's first
# reference. Context gains "calibration_mode" ("auto" or "5s").
# 5 (2026-10-27): "no_face_runs", per run and per minute: how many times the
# face was lost, by how long it stayed lost. gaze.csv writes <no face> at
# 10 Hz, so it cannot show a dropout of a frame or three; this counts them
# at the camera's own rate. It is what the OFF-ROAD timer's 0.3 s hold over
# a lost face (gaze/detection.py) is to be judged against.
SCHEMA_VERSION = 5
BUCKET_SECONDS = 60.0

# A lost-face run is binned by its length in seconds: upper edges, then the
# open-ended last bin. At 28.5 fps one frame is 0.035 s, so the first bin is
# one or two frames, the second up to eight (the hold's range).
NO_FACE_EDGES_S = (0.1, 0.3, 1.0, 3.0)
NO_FACE_BINS = ("<0.1", "0.1-0.3", "0.3-1", "1-3", "3+")

# Linux exposes the SoC temperature here on a Pi; absent elsewhere.
_THERMAL_ZONE = Path("/sys/class/thermal/thermal_zone0/temp")


def _stats(values: array) -> dict:
    if len(values) == 0:
        return {"n": 0}
    a = np.frombuffer(values, dtype=np.float32)
    p50, p95, p99 = np.percentile(a, (50, 95, 99))
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 3),
        "p50": round(float(p50), 3),
        "p95": round(float(p95), 3),
        "p99": round(float(p99), 3),
        "max": round(float(a.max()), 3),
    }


def _cpu_temp_c() -> float | None:
    try:
        return round(int(_THERMAL_ZONE.read_text().strip()) / 1000.0, 1)
    except (OSError, ValueError):
        return None


def _throttled() -> str | None:
    """``vcgencmd get_throttled`` on a Pi; None anywhere it does not exist.

    Non-zero bits mean under-voltage or thermal throttling happened at
    some point since boot - a latency figure taken under it is not a
    clean one, so the file says so.
    """
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True,
                             text=True, timeout=2.0)
    except (OSError, subprocess.SubprocessError):
        return None
    text = out.stdout.strip()
    return text.split("=", 1)[-1] if text else None


def _rounded(d: dict) -> dict:
    return {k: (_rounded(v) if isinstance(v, dict)
                else round(v, 3) if isinstance(v, float) else v)
            for k, v in d.items()}


def _drive_delta(before: dict, after: dict) -> dict:
    """One minute of the drive block: counts and seconds as differences,
    the drift as it stands at the minute's end."""
    out: dict = {}
    for k, v in after.items():
        if k == "autocal_drift" or not isinstance(v, (int, float, dict)):
            out[k] = v
        elif isinstance(v, dict):
            prev = before.get(k, {})
            out[k] = {c: n - prev.get(c, 0) for c, n in v.items()}
        else:
            out[k] = v - before.get(k, 0)
    return _rounded(out)


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class RunMetrics:
    """Accumulates per-frame latencies and writes them to ``path``.

    ``path`` may be a directory (existing, or given with a trailing
    slash), in which case a ``live-<host>-<UTC stamp>.json`` file is
    created inside it - convenient for a boot service that runs many
    times into one folder.

    ``snapshot`` is called at every write and returns the session
    counters as they stand; live.py owns those, this class only records
    them. ``drive``, the same for the schema-4 block: cumulative numbers
    (``cues`` a dict of counts, the rest numbers) whose per-minute share
    is the difference between two minutes -- except ``autocal_drift``, a
    level, recorded as it stands.
    """

    def __init__(self, path: Path | str, context: dict,
                 snapshot: Callable[[], dict],
                 drive: Callable[[], dict] | None = None) -> None:
        # Test the trailing slash on the raw string: Path() strips it.
        as_dir = str(path).endswith(("/", "\\"))
        path = Path(path)
        if as_dir or path.is_dir():
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            path = path / f"live-{platform.node()}-{stamp}.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        self.path = path
        # A copy, so add_context() never edits the caller's dict.
        self._context = dict(context)
        self._snapshot = snapshot
        self._drive = drive
        self._b_drive = drive() if drive is not None else None

        self._started_at = _utc_now()
        self._t0 = time.monotonic()
        self._mp = array("f")
        self._nn = array("f")
        self._frame = array("f")
        self._frames = 0
        self._face_frames = 0
        self._lost_at: float | None = None   # when the current no-face run began
        self._lost_runs = [0] * len(NO_FACE_BINS)
        self._b_lost_runs = [0] * len(NO_FACE_BINS)
        self._resets = 0
        self._recalibrations = 0
        self._quiet_recalibrations = 0
        self._paused_s = 0.0

        self._minutes: list[dict] = []
        self._b_t0 = self._t0
        self._b_idx = 0        # index into _frame / _mp where the bucket starts
        self._b_face = 0
        self._b_paused = 0.0

    # -- recording ------------------------------------------------------

    def record(self, mediapipe_ms: float, onnx_ms: float | None,
               frame_ms: float, face: bool) -> None:
        self._mp.append(mediapipe_ms)
        # The classifier is throttled to gaze_infer_hz, so most frames
        # carry no ONNX sample. That is why its n is smaller.
        if onnx_ms is not None:
            self._nn.append(onnx_ms)
        self._frame.append(frame_ms)
        self._frames += 1
        self._face_frames += int(face)

        now = time.monotonic()
        if face:
            self._end_lost_run(now)
        elif self._lost_at is None:
            self._lost_at = now
        if now - self._b_t0 >= BUCKET_SECONDS:
            self._close_bucket(now, partial=False)
            self.write(end_cause=None)

    def _end_lost_run(self, now: float) -> None:
        """Count the no-face run in progress, if any, in its length bin. A
        run is counted in the minute it ends."""
        if self._lost_at is None:
            return
        seconds = now - self._lost_at
        self._lost_at = None
        self._lost_runs[sum(seconds >= e for e in NO_FACE_EDGES_S)] += 1

    def add_context(self, **items) -> None:
        """Add run-level facts that only exist after construction.

        The event-log CSVs are named after ``self.path``, which is only
        settled in ``__init__`` (a directory argument becomes a file name
        there), so they cannot be in ``context`` when it is passed.
        """
        self._context.update(items)

    def note_reset(self) -> None:
        self._resets += 1

    def note_quiet_recalibration(self) -> None:
        # Runs inside the loop, so there is no paused time to take out.
        self._quiet_recalibrations += 1

    def note_recalibration(self, seconds: float) -> None:
        # Calibration captures frames outside the loop. Without taking its
        # time out, that minute's fps would read as a performance drop.
        self._recalibrations += 1
        self._paused_s += seconds
        self._b_paused += seconds

    def _close_bucket(self, now: float, partial: bool) -> None:
        active = max(now - self._b_t0 - self._b_paused, 1e-6)
        frame = self._frame[self._b_idx:]
        mp = self._mp[self._b_idx:]
        n = len(frame)
        bucket = {
            "minute": len(self._minutes),
            "active_seconds": round(active, 2),
            "frames": n,
            "fps": round(n / active, 2),
            "face_pct": round(100.0 * (self._face_frames - self._b_face)
                              / max(n, 1), 1),
            "no_face_runs": dict(zip(NO_FACE_BINS, (
                a - b for a, b in zip(self._lost_runs, self._b_lost_runs)))),
            "frame_ms": _stats(frame),
            "mediapipe_ms": _stats(mp),
            "cpu_temp_c": _cpu_temp_c(),
        }
        if self._drive is not None:
            now_drive = self._drive()
            bucket["drive"] = _drive_delta(self._b_drive, now_drive)
            self._b_drive = now_drive
        if partial:
            bucket["partial"] = True
        self._minutes.append(bucket)
        self._b_t0 = now
        self._b_idx = len(self._frame)
        self._b_face = self._face_frames
        self._b_lost_runs = list(self._lost_runs)
        self._b_paused = 0.0

    # -- output -----------------------------------------------------------

    def write(self, end_cause: str | None) -> None:
        """Write the file. ``end_cause`` set means this is the final write."""
        now = time.monotonic()
        final = end_cause is not None
        if final:
            self._end_lost_run(now)          # a face still lost at the end
        if final and len(self._frame) > self._b_idx:
            self._close_bucket(now, partial=True)

        duration = now - self._t0
        active = max(duration - self._paused_s, 1e-6)
        doc = {
            "schema_version": SCHEMA_VERSION,
            "complete": final,
            "end_cause": end_cause,
            "started_at_utc": self._started_at,
            "written_at_utc": _utc_now(),
            "duration_seconds": round(duration, 2),
            "active_seconds": round(active, 2),
            "host": {
                "node": platform.node(),
                "machine": platform.machine(),
                "system": platform.platform(),
                "python": sys.version.split()[0],
                "cpu_temp_c": _cpu_temp_c(),
                "throttled": _throttled() if final else None,
            },
            **self._context,
            "frames": self._frames,
            "face_detected_pct": round(100.0 * self._face_frames
                                       / max(self._frames, 1), 2),
            "no_face_runs": dict(zip(NO_FACE_BINS, self._lost_runs)),
            "fps": round(self._frames / active, 2),
            "latency_ms": {
                "mediapipe": _stats(self._mp),
                "onnx": _stats(self._nn),
                # Loop top to alert decision: includes the blocking
                # camera read, excludes HUD drawing and the stream.
                "frame": _stats(self._frame),
            },
            "resets": self._resets,
            "recalibrations": self._recalibrations,
            "quiet_recalibrations": self._quiet_recalibrations,
            # The whole run: since schema 3 neither a reset nor a
            # recalibration zeroes these.
            "session_events": self._snapshot(),
            "drive": (_rounded(self._drive()) if self._drive is not None
                      else None),
            "per_minute": self._minutes,
        }
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(doc, indent=2))
        os.replace(tmp, self.path)
