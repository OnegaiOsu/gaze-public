"""What the driver hears and sees, decided apart from what was detected.

The detectors (gaze/live.py, gaze/smoothing.py) keep their cited
thresholds, and the event log records their episodes unchanged. This
module decides, every frame, which of those detections become a sound and
which alert the panel shows. It owns no GPIO and no clock: live.py hands
it ``now`` and the frame's state, so every rule here is testable on a
laptop and replayable over recorded data (tools/replay_alerts.py).

**Cues** (the rhythms are in gaze/buzzer.py):

======================  =============================================
URGENT (continuous)     eyes closed for 1.0 s, or off the road for 5 s.
                        Until the eyes open or the off-road episode
                        ends (0.3 s back on the road).
TRIPLE                  off the road for 3 s; or repeated glances, at
                        most once per 30 s
SLOW_DOUBLE             the PERCLOS alert, at most once per 5 min;
                        again after that only while it still holds
DOUBLE                  off the road for 1.5 s, at most once per 10 s,
                        and not in the first 3 s after pulling away
BEEP                    the monitor is up; a start-over calibration
                        took
TICK                    buttons 1, 2 and 4 (menu presses are silent)
======================  =============================================

YAWN and NO FACE never sound.

**One sound at a time.** Priority runs down the table. A higher cue
interrupts a lower one; a lower cue that would start during a higher one
is dropped, not queued, and the trigger that raised it is spent: a DOUBLE
dropped under URGENT still starts its 10 s cooldown. The 3 s and 5 s
off-road steps have no cooldown of their own and ignore the DOUBLE's.

**When nothing sounds.** At a standstill no alert cue fires; with the
menu open the off-road and DROWSY cues do not, but URGENT from closed
eyes still can; mute (the menu) silences every cue, URGENT included.
Mute only reaches the sound: the panel still shows the alert, and a cue
that would have sounded still spends its trigger.

**The panel** gets the alert this policy considers active, most urgent
first: URGENT (flashing), NO FACE (flashing, once the face has been gone
4 s and the IR is on), the steady OFF-ROAD from 1.5 s or repeated
glances, and DROWSY for 5 s after each SLOW_DOUBLE. gaze/oled.py places
those among its other views.

NOTE ON THE NUMBERS: two have sources, the rest are engineering choices
for this rig and are labelled where they are defined.
``SOUND_EYES_CLOSED_S`` is the BERN floor for a microsleep (Hertig-
Godeschalk et al. 2020, verified in FACTS.md). ``OFF_ROAD_TRIPLE_S`` is
Euro NCAP's (2023) 3 s long distraction as the 2026-10-23 Answer Table
row states it; that source is not yet among FACTS.md's verified ones, so
it is [CITATION NEEDED] until someone checks it. The 1.5 s step is the
detector's own ``off_road_seconds``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from .buzzer import CUE_PRIORITY, cue_seconds

__all__ = ["AlertPolicy", "Decision", "Inputs", "Screen", "SoundEnd",
           "SOUND_EYES_CLOSED_S", "OFF_ROAD_TRIPLE_S", "OFF_ROAD_URGENT_S",
           "GLANCE_COOLDOWN_S", "DOUBLE_COOLDOWN_S", "PULL_AWAY_HOLD_S",
           "DROWSY_REMIND_S", "DROWSY_MESSAGE_S", "NO_FACE_FLASH_S",
           "TEST_URGENT_S"]

# Cited: the BERN criteria put a microsleep at 1-15 s (Hertig-Godeschalk
# et al. 2020). EYES CLOSED is still detected and logged at the 0.4 s blink
# edge; it is the sound that waits for 1.0 s. The planning replay
# (2026-10-23) found only 44% of false closures last that long.
SOUND_EYES_CLOSED_S = 1.0
# Euro NCAP (2023) long distraction, 3 s off the road -- as the Answer
# Table row of 2026-10-23 states it. [CITATION NEEDED]: not yet checked
# against the protocol itself (FACTS.md has no entry for it).
OFF_ROAD_TRIPLE_S = 3.0
# Engineering choice: the off-road step that becomes the urgent alarm.
OFF_ROAD_URGENT_S = 5.0
# Engineering choice: repeated glances sound at most this often.
GLANCE_COOLDOWN_S = 30.0
# Engineering choice: DOUBLE sounds at most this often.
DOUBLE_COOLDOWN_S = 10.0
# Engineering choice: no DOUBLE this soon after the vehicle starts
# moving -- pulling away is mirror and shoulder checks.
PULL_AWAY_HOLD_S = 3.0
# Engineering choice: SLOW_DOUBLE at most this often. The planning replay
# found the DROWSY alert stays on 40-45 s after the last closure, so one
# cue per episode carries what the old loop did.
DROWSY_REMIND_S = 300.0
# Engineering choice: how long the panel says DROWSY after each
# SLOW_DOUBLE.
DROWSY_MESSAGE_S = 5.0
# Engineering choice: the panel flashes NO FACE once the face has been
# gone this long -- 1 s after the IR LEDs' AUTO switch-on at 3 s
# (gaze/ir.py), so the light has had its chance first.
NO_FACE_FLASH_S = 4.0
# Bench only (--test-binds): how long a test URGENT sounds.
TEST_URGENT_S = 4.0

_RANK = {cue: i for i, cue in enumerate(CUE_PRIORITY)}   # 0 = most urgent
_ALERT_CUES = ("URGENT", "TRIPLE", "SLOW_DOUBLE", "DOUBLE")


@dataclass(frozen=True)
class Inputs:
    """One frame's state, as live.py (or the replay) sees it."""

    # Seconds of the current off-road episode (smoothing's OFF-ROAD
    # counter: held through its grace, 0 once the episode ends).
    off_road_s: float = 0.0
    # Seconds of the current eye closure, after the look-down filter.
    eyes_closed_s: float = 0.0
    perclos_alert: bool = False
    # The repeated-glance counter triggered on this frame.
    glances: bool = False
    # ... and is still above its limit.
    glances_active: bool = False
    face: bool = True
    # None: no IR LEDs fitted.
    ir_on: bool | None = None
    # The vehicle state is Moving (alerts live). False at a stop or break.
    moving: bool = True
    # Seconds since the state last became Moving; None if it never
    # changed (the run started moving).
    since_moving: float | None = None
    menu_open: bool = False
    muted: bool = False


@dataclass(frozen=True)
class Screen:
    """The alert the panel shows. ``view`` is urgent, no_face, steady or
    drowsy."""

    view: str
    word: str
    detail: str = ""


@dataclass(frozen=True)
class SoundEnd:
    """A cue that stopped this frame, for the event log's SOUND row.

    ``how`` is ``played`` (a one-shot ran its course), ``interrupted`` (a
    higher cue cut it off), ``stopped`` (URGENT's cause went away, or mute,
    a stop or a calibration ended it) or ``run_end``.
    """

    cue: str
    start: float
    end: float
    how: str


@dataclass(frozen=True)
class Decision:
    # The cue that starts this frame, at most one.
    cue: str | None
    # Whether the continuous alarm should be sounding now.
    urgent: bool
    screen: Screen | None
    ended: tuple[SoundEnd, ...] = ()


class AlertPolicy:
    """Feed it every frame; play what it says. See the module docstring."""

    def __init__(self, off_road_double_s: float = 1.5) -> None:
        self.off_road_double_s = float(off_road_double_s)
        self._playing: tuple[str, float, float] | None = None  # cue, t0, t1
        self._requests: list[str] = []
        self._test_urgent_until = -math.inf
        self._prev_off = 0.0
        self._last_double: float | None = None
        self._last_glance: float | None = None
        self._last_drowsy: float | None = None
        self._drowsy_until = -math.inf
        self._face_gone_at: float | None = None
        # Cues started over the run, by name, for the metrics file.
        self.counts: dict[str, int] = {c: 0 for c in CUE_PRIORITY}

    # --- the seams live.py calls ------------------------------------------

    def request(self, cue: str, now: float) -> None:
        """Ask for an event cue: BEEP or TICK, or (``--test-binds``) any
        cue at all. Decided on the next update, by the same rules."""
        if cue not in _RANK:
            raise ValueError(f"cue must be one of {CUE_PRIORITY}, not {cue!r}")
        if cue == "URGENT":
            self._test_urgent_until = now + TEST_URGENT_S
        else:
            self._requests.append(cue)

    def update(self, now: float, inp: Inputs) -> Decision:
        ended: list[SoundEnd] = []
        playing = self._playing
        if playing is not None and playing[0] != "URGENT" and now >= playing[2]:
            ended.append(SoundEnd(playing[0], playing[1], playing[2], "played"))
            self._playing = playing = None

        moving = inp.moving
        eyes_urgent = moving and inp.eyes_closed_s >= SOUND_EYES_CLOSED_S
        road_live = moving and not inp.menu_open
        road_urgent = road_live and inp.off_road_s >= OFF_ROAD_URGENT_S
        test_urgent = now < self._test_urgent_until
        urgent_cond = eyes_urgent or road_urgent or test_urgent
        alarm = urgent_cond and not inp.muted

        candidates: list[str] = []
        if road_live:
            off, prev = inp.off_road_s, self._prev_off
            if prev < self.off_road_double_s <= off and self._double_ok(now, inp):
                self._last_double = now
                candidates.append("DOUBLE")
            if prev < OFF_ROAD_TRIPLE_S <= off:
                candidates.append("TRIPLE")
            if inp.glances and (self._last_glance is None
                                or now - self._last_glance >= GLANCE_COOLDOWN_S):
                self._last_glance = now
                candidates.append("TRIPLE")
            if inp.perclos_alert and (self._last_drowsy is None
                                      or now - self._last_drowsy
                                      >= DROWSY_REMIND_S):
                self._last_drowsy = now
                self._drowsy_until = now + DROWSY_MESSAGE_S
                candidates.append("SLOW_DOUBLE")
        self._prev_off = inp.off_road_s
        candidates.extend(self._requests)
        self._requests.clear()

        cue: str | None = None
        if playing is not None and playing[0] == "URGENT":
            if not alarm:
                ended.append(SoundEnd("URGENT", playing[1], now, "stopped"))
                self._playing = playing = None
        elif alarm:
            candidates.append("URGENT")

        if candidates and not inp.muted:
            best = min(candidates, key=_RANK.__getitem__)
            if playing is None or _RANK[best] < _RANK[playing[0]]:
                if playing is not None:
                    ended.append(SoundEnd(playing[0], playing[1], now,
                                          "interrupted"))
                end = math.inf if best == "URGENT" else now + cue_seconds(best)
                self._playing = (best, now, end)
                self.counts[best] += 1
                cue = best
            # Otherwise every candidate is dropped, its trigger spent.

        return Decision(cue=cue, urgent=alarm,
                        screen=self._screen(now, inp, eyes_urgent,
                                            road_urgent, test_urgent),
                        ended=tuple(ended))

    def silence(self, now: float) -> tuple[SoundEnd, ...]:
        """Stop whatever is sounding (a calibration's blackout, a test).
        Returns its SOUND row."""
        return self._stop(now, "stopped")

    def finish(self, now: float) -> tuple[SoundEnd, ...]:
        """End of run: the SOUND row for anything still sounding."""
        return self._stop(now, "run_end")

    @property
    def playing(self) -> str | None:
        return self._playing[0] if self._playing is not None else None

    # --- internals ----------------------------------------------------------

    def _double_ok(self, now: float, inp: Inputs) -> bool:
        if (self._last_double is not None
                and now - self._last_double < DOUBLE_COOLDOWN_S):
            return False
        return inp.since_moving is None or inp.since_moving >= PULL_AWAY_HOLD_S

    def _stop(self, now: float, how: str) -> tuple[SoundEnd, ...]:
        playing, self._playing = self._playing, None
        self._test_urgent_until = -math.inf
        if playing is None:
            return ()
        end = min(now, playing[2])
        if playing[0] != "URGENT" and now >= playing[2]:
            how = "played"
        return (SoundEnd(playing[0], playing[1], end, how),)

    def _screen(self, now: float, inp: Inputs, eyes_urgent: bool,
                road_urgent: bool, test_urgent: bool) -> Screen | None:
        if inp.face:
            self._face_gone_at = None
        elif self._face_gone_at is None:
            self._face_gone_at = now
        if eyes_urgent:
            return Screen("urgent", "EYES CLOSED")
        if road_urgent:
            return Screen("urgent", "OFF-ROAD")
        if test_urgent:
            return Screen("urgent", "TEST")
        if (self._face_gone_at is not None
                and now - self._face_gone_at >= NO_FACE_FLASH_S
                and inp.ir_on is not False):
            return Screen("no_face", "NO FACE")
        if inp.moving and not inp.menu_open:
            if inp.off_road_s >= self.off_road_double_s:
                return Screen("steady", "OFF-ROAD")
            if inp.glances_active:
                return Screen("steady", "GLANCES", "repeated glances")
            if now < self._drowsy_until:
                return Screen("drowsy", "DROWSY", "take a break")
        return None
