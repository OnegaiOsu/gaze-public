"""The per-frame detectors, with no camera in them.

What gaze/live.py decides from each frame -- eyes closed, off the road,
yawning, PERCLOS, repeated glances -- is here, fed one frame at a time
with its ``dt``. live.py runs it on the camera; tools/replay_alerts.py
runs the same code over the DMD feature cache, so a number the replay
reports is a number this code produces. The thresholds are the cited
ones in ``DrowsinessConfig`` (gaze/live.py) and ``off_road_seconds``
(gaze/config.py), passed in, never restated here.

Three inputs changed on 2026-10-23, and the thresholds did not:

* **Look-down filter.** A glance at the speedometer or the infotainment
  screen lowers the lids, and MediaPipe's eyeBlink reads it as a closure:
  in the planning replay 47% of steering-wheel frames (36% on infrared)
  read as closed eyes, and EYES CLOSED fired 113 times an hour on alert
  drivers. ``eyeLookDown`` does not separate the two. So a closure in a
  look-down zone is excused (the eye counts as open) -- if the gaze was
  already there before the lids closed. That feeds EYES CLOSED and
  PERCLOS. The blink counter keeps the raw signal: blinks are a metric,
  not an alert.

The onset rule was added on 2026-10-24, after the rig showed the filter's
other side: closed eyes facing the road read as steering_wheel too (the
driver at the rig confirmed it; those holds scored 0.71-0.96), so every
closure was excused and a microsleep reached URGENT only through OFF-ROAD, at
5 s instead of 1 s. The zone *during* a closure cannot tell the two
apart; the zone just *before* it can. So a closure counts unless the held
zone had been a look-down zone for ``LOOK_DOWN_LEAD_S`` when the lids
crossed ``eye_closed_thr``. Falling asleep while already looking at the
wheel is still excused, and still reaches URGENT through OFF-ROAD.
* **OFF-ROAD grace.** One on-road reading in the middle of a glance used
  to restart the 1.5 s timer. Now only 0.3 s of continuous on-road ends
  the episode (smoothing.GraceHysteresisCounter); until then its elapsed
  time holds, which is what the policy's 1.5 / 3 / 5 s ladder reads.
* **Repeated glances.** More than 10 s off the road in any 30 s
  (smoothing.TrailingTimeWindow), which a driver glancing 1.4 s at a time
  never trips OFF-ROAD with.

A lost face is no evidence of looking away, and Chapter III states that as
a limit. Until 2026-10-27 it reset the off-road timer at once; it is now a
lapse like an on-road reading (the 0.3 s grace above), so the episode holds
through a dropout of up to 0.3 s and a longer loss ends it. The timer does
not advance during the hold. tools/threshold_sim.py: with the rig's 9.6%
no-face share as 1-frame dropouts, a 3 s glance sounded its first cue 4% of
the time before, 100% with the hold; 0.5 s and longer dropouts are
unchanged. Whether the rig's dropouts are that short is what the metrics
file's ``no_face_runs`` records.
"""

from __future__ import annotations

from dataclasses import dataclass

from .smoothing import (BlinkCounter, GraceHysteresisCounter,
                        TimedHysteresisCounter, TimedPerclosWindow,
                        TrailingTimeWindow)

__all__ = ["Detectors", "Detections", "LOOK_DOWN_ZONES", "LOOK_DOWN_LEAD_S",
           "OFF_ROAD_GRACE_S", "GLANCE_WINDOW_S", "GLANCE_LIMIT_S",
           "eye_closed"]

# The authors' decision, 2026-10-23: the two zones a driver looks down at.
LOOK_DOWN_ZONES: frozenset[str] = frozenset({"steering_wheel",
                                             "infotainment"})
# Engineering choice, 2026-10-24: a closure is excused only if the held
# zone had been a look-down zone this long when the lids crossed
# eye_closed_thr. On DMD's alert drivers most look-down closures begin
# well after the gaze went down; a closure from the road turns the zone
# with the lids, so the margin is for a classifier that turns a frame or
# two before the threshold. tools/replay_alerts.py measures both.
LOOK_DOWN_LEAD_S = 0.3
# Engineering choice: how long the gaze must stay back on the road to end
# an off-road episode. The planning replay: the slowest tenth of alerts on
# 3 s+ glances went from 3.7 s to 2.3 s, false starts from 8 to 11 in
# 7.1 min of on-road gaze.
OFF_ROAD_GRACE_S = 0.3
# Engineering choice: more than GLANCE_LIMIT_S off the road in any
# GLANCE_WINDOW_S is repeated glancing. Check Euro NCAP before citing it.
GLANCE_WINDOW_S = 30.0
GLANCE_LIMIT_S = 10.0


def eye_closed(eye_avg: float, zone: str, thr: float,
               excused: bool = True) -> bool:
    """The look-down filter: a closure only outside LOOK_DOWN_ZONES, unless
    it began from outside them (``excused`` False: the onset rule)."""
    return eye_avg > thr and not (excused and zone in LOOK_DOWN_ZONES)


@dataclass(frozen=True)
class Detections:
    """One frame's detections. The four flags are what the event log
    records as episodes; the rest is what the alert policy reads."""

    off_road: bool
    long_closure: bool
    yawn: bool
    perclos_alert: bool
    perclos: float
    # Elapsed seconds of the current off-road episode and eye closure.
    off_road_s: float
    eyes_closed_s: float
    # Repeated glances: triggered on this frame / still above the limit.
    glances: bool
    glances_active: bool
    # The filtered closure, after the look-down filter.
    eye_closed: bool


class Detectors:
    """Every timed detector, fed once per frame. See the module docstring.

    ``drowsy`` is a DrowsinessConfig (anything with its fields).
    """

    def __init__(self, drowsy, off_road_seconds: float,
                 grace_seconds: float = OFF_ROAD_GRACE_S,
                 glance_window_s: float = GLANCE_WINDOW_S,
                 glance_limit_s: float = GLANCE_LIMIT_S,
                 look_down_lead_s: float = LOOK_DOWN_LEAD_S) -> None:
        self.cfg = drowsy
        # The onset rule. 0 excuses every closure in a look-down zone: the
        # filter as merged on 2026-10-23, which the replay compares with.
        self.look_down_lead_s = look_down_lead_s
        self._look_down_s = 0.0     # how long the held zone has been down
        self._was_closed = False    # the raw signal, last frame
        self._excused = False       # decided once, as the closure begins
        self.off_road = GraceHysteresisCounter(off_road_seconds, grace_seconds)
        self.long_closure = TimedHysteresisCounter(drowsy.long_closure_seconds)
        self.yawn = TimedHysteresisCounter(drowsy.yawn_seconds)
        # Trailing 60 s of slow eye-closure, measured in seconds rather than
        # frames so the window does not stretch when the board runs slow.
        # Closures under perclos_min_closure_seconds -- blinks -- are time
        # in the window but not closed time.
        self.perclos = TimedPerclosWindow(
            drowsy.perclos_window_seconds,
            min_closure_seconds=drowsy.perclos_min_closure_seconds)
        self.glances = TrailingTimeWindow(glance_window_s, glance_limit_s)
        # Blinks are not edge-triggered: whether a closure was a blink is
        # only known once it ends, so BlinkCounter scores it on the
        # reopen. Its upper bound is the long-closure threshold, so no
        # closure is ever both a blink and a long closure.
        self.blinks = BlinkCounter(drowsy.blink_min_seconds,
                                   drowsy.long_closure_seconds)

    def update(self, dt: float, face: bool, zone: str, on_road: bool,
               eye_avg: float, jaw_open: float, resting: bool = False,
               menu_open: bool = False) -> Detections:
        """Feed one frame. ``zone`` / ``on_road`` are the classifier's held
        result. ``resting``: the vehicle is stopped -- nothing is fed and
        nothing alerts, and PERCLOS is frozen rather than emptied.
        ``menu_open``: OFF-ROAD, YAWN, repeated glances and PERCLOS pause
        as at a stop (gaze/menu.py), and EYES CLOSED stays live."""
        cfg = self.cfg
        raw_closed = face and eye_avg > cfg.eye_closed_thr
        if raw_closed and not self._was_closed:
            # The lids just closed: excused only if the gaze was already
            # down, on the time up to the previous frame.
            self._excused = self._look_down_s >= self.look_down_lead_s
        self._was_closed = raw_closed
        self._look_down_s = (self._look_down_s + dt
                             if face and zone in LOOK_DOWN_ZONES else 0.0)
        closed = face and eye_closed(eye_avg, zone, cfg.eye_closed_thr,
                                     self._excused)
        if resting:
            perclos = self.perclos.value
            off = long_ = yawn = perclos_alert = glanced = False
        elif menu_open:
            perclos = self.perclos.value
            self.off_road.reset()
            self.yawn.reset()
            off = yawn = perclos_alert = glanced = False
            long_ = self.long_closure.update(closed, dt)
        else:
            perclos = self.perclos.update(closed, dt)
            # A lost face counts as a lapse, as an on-road reading does:
            # the counter's grace holds the episode, then ends it.
            off = self.off_road.update(face and not on_road, dt)
            long_ = self.long_closure.update(closed, dt)
            yawn = self.yawn.update(face and jaw_open > cfg.yawn_thr, dt)
            glanced = self.glances.update(face and not on_road, dt)
            # Need real history before the ratio means anything -- in
            # seconds, not frames, for the same reason the window is. See
            # perclos_min_span_seconds for why one second was not enough.
            perclos_alert = (perclos > cfg.perclos_alert
                             and self.perclos.span
                             >= cfg.perclos_min_span_seconds)
        # Scored on the reopen, by duration, on the raw signal; a lost face
        # abandons the closure uncounted, since the eye was never seen to
        # reopen.
        self.blinks.update(raw_closed, dt, valid=face)
        return Detections(
            off_road=off, long_closure=long_, yawn=yawn,
            perclos_alert=perclos_alert, perclos=perclos,
            off_road_s=0.0 if resting else self.off_road.elapsed,
            eyes_closed_s=0.0 if resting else self.long_closure.elapsed,
            glances=glanced,
            glances_active=(not resting and not menu_open
                            and self.glances.active),
            eye_closed=closed)

    def reset_timers(self, eyes: bool = True) -> None:
        """Every alert times afresh: the vehicle stopped, or the menu
        closed. PERCLOS and the blink count are left alone. ``eyes=False``
        keeps the closure timer -- for a menu closed *by* URGENT from
        closed eyes, whose cause must not be wiped by its own effect."""
        self.off_road.reset()
        if eyes:
            self.long_closure.reset()
        self.yawn.reset()
        self.glances.reset()

    def relax(self) -> None:
        """The reset button: the timers, PERCLOS too, and the closure in
        progress. The blink count is kept -- it is a session counter."""
        self.reset_timers()
        self.perclos.reset()
        self.blinks.abandon()
