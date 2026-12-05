"""Piezo buzzer alerts on a GPIO -- the only output a driver hears.

The OLED and the HUD both assume someone is looking at a screen, which is
exactly what a driver must not be doing. The buzzer is the only surface in
this system that works with eyes on the road, so it carries the alerts
that matter and stays quiet for the ones that do not.

Wiring (Pi 5 40-pin header, 3V3 -- do not feed a module 5 V, some pull
their signal line up to VCC and the GPIOs are not 5 V tolerant)::

    buzzer VCC -> pin 1   (3V3)
    buzzer GND -> pin 9   (GND)
    buzzer I-O -> pin 12  (GPIO18)
    10k from pin 12 to the 3V3 rail   <- active-low modules, see below

**Active vs passive.** An ACTIVE module contains its own oscillator: hold
its line at the asserted level and it sounds by itself, so pitch is fixed
and rhythm is the only thing left to vary. A PASSIVE element is a bare
transducer, silent on a steady level, and needs a square wave. The bench
module (measured 2026-09-04) is active, so the patterns below are rhythms
rather than tunes. ``--buzzer-passive`` drives a passive part with PWM at
a fixed tone instead; the rhythms are unchanged either way.

**Active-low modules and the dead-system problem.** Many modules sound
when the line is pulled LOW. When no software owns GPIO18 it reverts to an
input, and on such a module the buzzer then sounds continuously -- through
boot, through shutdown, and after a crash. (Observed repeatedly on this
rig. The exact mechanism is NOT confirmed: ``pinctrl get 18`` after a
release reports ``ip pn | hi`` -- input, no pull, reading high -- so a
released pin is not simply held low, and the hum may come from the pad
floating or from the module's own input threshold. The symptom is
measured; the cause is not. It does not change the fix.) That is
backwards for an alerting device: the sound comes to mean "the monitor is
dead" rather than "look at the road", and a driver quickly learns to
ignore it. ``active_high=False`` fixes the polarity while this module is
running, but it cannot fix boot, shutdown or a crash, because in all three
there is no software running to fix anything. **A 10k pull-up from the
signal pin to 3V3 is the actual fix** -- the line then idles high and
silent in every one of those windows, and the GPIO still sinks it easily
when it does want noise.

**Turning it down.** ``level`` (0.0-1.0) exists for bench work, where a
full-volume alarm every few seconds is unbearable and nobody is driving.
On a passive element it is the PWM duty and behaves as expected.

On an ACTIVE module there is nothing to turn down -- the drive amplitude
is internal and the pin is a switch, not a volume knob -- so ``level``
chops the enable line instead. Measured on this rig: gating above hearing
does nothing at all, and gating inside the audible band *does* get quieter
but shifts the pitch, because the gate beats against the module's own
tone. **So this is not a volume control. It trades the tone for a quieter,
different one.** The rhythms are unaffected, which is what actually
carries the meaning, so for bench use that trade is usually fine.

If you want the same sound, quieter, it has to be hardware: a resistor in
series with the module's VCC turns an active buzzer down for real, and
tape over the sound port costs nothing.

``level`` is a development convenience and **must not be carried into a
pilot run.** EYES CLOSED exists to interrupt a driver whose eyes have
stayed shut; a quiet version of it is a safety regression, not a
preference. Default is 1.0 and the default is the one that ships.

**Why rhythm, and why only one at a time.** A single tone that means five
things means nothing. Each cue gets a rhythm distinct enough to name
without looking, and only one sounds at a time: two patterns played
together produce a rhythm that belongs to no cue at all, which is worse
than either alone. Which cue sounds, and when, is gaze/alert_policy.py's
decision; this module only plays what it is handed.

**Cues, not loops** (since 2026-10-23). Every alert used to loop its own
rhythm for as long as it held, which on scripted gaze kept the buzzer
sounding 276 s an hour. Now there are one-shot cues -- TICK, DOUBLE,
TRIPLE, SLOW_DOUBLE, BEEP -- and a single continuous alarm, URGENT, which
is the old EYES CLOSED loop. ``play(cue)`` starts a one-shot and
``set_urgent(on)`` the alarm; the alarm outranks any one-shot. Both only
hand a value to the pattern thread and return at once, the same
never-block contract the old ``update()`` kept.

NOTE ON THE RHYTHMS: the on/off times below are engineering choices for
this rig, picked to be told apart by ear in a noisy cabin, and still to
be confirmed by ear in the car. They are not drawn from the literature
and no study is claimed for them. [CITATION NEEDED] if they ever have to
be defended as more than a design decision.

Bring-up, without the rest of the pipeline::

    python -m gaze.buzzer --selftest             # every cue, named
    python -m gaze.buzzer --cue URGENT           # one cue (URGENT loops
                                                 # until ctrl-C)
"""

from __future__ import annotations

import argparse
import threading
import time

__all__ = ["Buzzer", "BuzzerUnavailable", "open_buzzer", "CUES",
           "CUE_PRIORITY", "cue_seconds"]


class BuzzerUnavailable(RuntimeError):
    """Raised with the wire or the package to check."""


# How responsive close() and a priority change are, in seconds. The thread
# spends its life asleep; this only bounds how long a newly raised, more
# urgent alert waits behind the current step of an older pattern.
_TICK = 0.02

# Gate frequency for ``level`` on an ACTIVE module, in Hz.
#
# MEASURED 2026-09-16, and not what was expected. 20 kHz -- above hearing,
# so the gating itself would be inaudible -- changed the volume not at all:
# the module's enable input never deasserts at that rate, so its oscillator
# simply runs. Gating inside the audible band does reduce loudness, but the
# gate then beats against the module's own ~2.7 kHz tone and the PITCH
# audibly changes with it. There is no setting that gives the same sound
# more quietly; the choice is between full volume and a different, quieter
# noise. 600 Hz is a middle setting from the 60/200/600/2000 sweep --
# ``--gate-hz`` tunes it by ear.
_GATE_HZ = 600.0

# (seconds asserted, seconds silent) steps. Every cue plays once, except
# URGENT, which loops until it is switched off.
#
# The shapes are meant to be nameable by ear. TICK is a click: a button
# was taken. DOUBLE is a quick nudge, TRIPLE a firmer one, SLOW_DOUBLE a
# spaced pair that reads as "take note", BEEP a plain "ready". URGENT is
# nearly continuous because it is the one that has to interrupt: it is the
# EYES CLOSED loop the buzzer played before 2026-10-23, unchanged.
CUES: dict[str, tuple[tuple[float, float], ...]] = {
    "URGENT": ((0.60, 0.12),),
    "TRIPLE": ((0.04, 0.08), (0.04, 0.08), (0.04, 0.08)),
    "SLOW_DOUBLE": ((0.04, 0.40), (0.04, 0.0)),
    "DOUBLE": ((0.04, 0.08), (0.04, 0.0)),
    "BEEP": ((0.30, 0.0),),
    "TICK": ((0.04, 0.0),),
}

# Most urgent first: the order gaze/alert_policy.py arbitrates in.
#
# NO FACE and YAWN have no cue. Losing the face is a fault in this system
# rather than a behaviour of the driver, and it happens on ordinary head
# turns -- on the buzzer it would chirp through normal driving and teach
# the driver that the sound is noise. It goes to the panel instead.
CUE_PRIORITY: tuple[str, ...] = ("URGENT", "TRIPLE", "SLOW_DOUBLE", "DOUBLE",
                                 "BEEP", "TICK")


def cue_seconds(cue: str) -> float:
    """How long a one-shot cue takes to play, silences included."""
    return sum(on + off for on, off in CUES[cue])


class Buzzer:
    """Owns the pin and a pattern thread. ``play()`` and ``set_urgent()``
    never block."""

    def __init__(self, pin: int = 18, active_high: bool = False,
                 passive: bool = False, tone_hz: float = 2700.0,
                 level: float = 1.0, gate_hz: float = _GATE_HZ) -> None:
        try:
            from gpiozero import DigitalOutputDevice, PWMOutputDevice
        except ImportError as exc:      # apt install python3-gpiozero
            raise BuzzerUnavailable(
                "gpiozero is not installed in this environment. Run "
                "without --buzzer, or install it (apt install "
                "python3-gpiozero python3-lgpio)."
            ) from exc

        try:
            if passive:
                # A passive element needs a waveform, and 50% duty is the
                # loudest a square wave gets. gpiozero applies active_high
                # to both device types, so polarity is handled the same.
                self._dev = PWMOutputDevice(
                    pin, active_high=active_high, initial_value=0.0,
                    frequency=tone_hz)
                self._level = 0.5
            elif level >= 1.0:
                self._dev = DigitalOutputDevice(
                    pin, active_high=active_high, initial_value=False)
                self._level = 1.0
            else:
                # Turning an active module down: chop its enable line and
                # its oscillator only runs for that fraction of the time.
                # The gate is deliberately well above hearing, so what you
                # hear is a quieter version of the same tone rather than a
                # new one -- but how well that works is a property of the
                # module's oscillator, not of this code. See the note in
                # the header docstring.
                self._dev = PWMOutputDevice(
                    pin, active_high=active_high, initial_value=0.0,
                    frequency=gate_hz)
                self._level = level
        except Exception as exc:
            raise BuzzerUnavailable(
                f"could not claim GPIO{pin}: {exc}\n"
                f"  - is something already holding it?  pinctrl get {pin}\n"
                "  - are you in the gpio group?         groups\n"
                "  - on a Pi 5 this needs lgpio; RPi.GPIO does not work"
            ) from exc

        self._urgent = False
        self._cue: str | None = None
        self._changed = threading.Event()
        self._stop = threading.Event()
        self._thread = threading.Thread(
            target=self._loop, name="buzzer", daemon=True)
        self._thread.start()

    # --- the seams the pipeline calls -----------------------------------

    def play(self, cue: str) -> None:
        """Start a one-shot cue, cutting off any one-shot still playing.
        Under URGENT it is taken and never heard. Never blocks."""
        if cue not in CUES or cue == "URGENT":
            raise ValueError(f"not a one-shot cue: {cue!r}")
        self._cue = cue
        self._changed.set()

    def set_urgent(self, on: bool) -> None:
        """Switch the continuous alarm. Called every frame, so it wakes the
        thread only on a change. Never blocks."""
        on = bool(on)
        if on != self._urgent:
            self._urgent = on
            self._changed.set()

    def silence(self) -> None:
        """Stop sounding without giving up the pin."""
        self._cue = None
        self._urgent = False
        self._changed.set()

    # --- internals ------------------------------------------------------

    def _set(self, on: bool) -> None:
        try:
            self._dev.value = self._level if on else 0.0
        except Exception:
            # A failing buzzer must never take the inference loop with it.
            pass

    def _wait(self, secs: float) -> bool:
        """Sleep, waking early to close or to a change.

        True means interrupted -- abandon the rest of this step rather
        than make the driver wait out a rhythm that is now stale.
        """
        end = time.monotonic() + secs
        while True:
            left = end - time.monotonic()
            if left <= 0.0:
                return False
            if self._stop.wait(min(left, _TICK)):
                return True
            if self._changed.is_set():
                return True

    def _loop(self) -> None:
        steps: tuple[tuple[float, float], ...] = ()
        loop = False
        step = 0
        while not self._stop.is_set():
            if self._changed.is_set():
                self._changed.clear()
                self._set(False)
                step = 0
                # A one-shot is taken once, so a later change cannot
                # replay it -- and one handed over under URGENT is spent.
                cue, self._cue = self._cue, None
                if self._urgent:
                    steps, loop = CUES["URGENT"], True
                else:
                    steps, loop = (CUES[cue] if cue else ()), False

            if not steps or (not loop and step >= len(steps)):
                self._stop.wait(_TICK)
                continue

            on_s, off_s = steps[step % len(steps)]
            step += 1
            self._set(True)
            interrupted = self._wait(on_s)
            self._set(False)
            if not interrupted and off_s > 0:
                self._wait(off_s)

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._set(False)
        try:
            self._dev.close()
        except Exception:
            pass
        # NOTE: closing releases the pin, which reverts to an input with a
        # pull-down. On an active-low module with no pull-up fitted the
        # buzzer starts humming right here and does not stop until the
        # board loses power. That is the shutdown hum, and only the 10k
        # resistor named in the header docstring actually cures it.


def open_buzzer(pin: int = 18, active_high: bool = False,
                passive: bool = False, tone_hz: float = 2700.0,
                level: float = 1.0, gate_hz: float = _GATE_HZ) -> Buzzer:
    return Buzzer(pin=pin, active_high=active_high, passive=passive,
                  tone_hz=tone_hz, level=level, gate_hz=gate_hz)


# --- bring-up helpers ---------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pin", type=int, default=18)
    ap.add_argument("--active-high", action="store_true",
                    help="module sounds on a HIGH line (default: active-low)")
    ap.add_argument("--passive", action="store_true",
                    help="bare element -- drive it with PWM instead")
    ap.add_argument("--tone-hz", type=float, default=2700.0,
                    help="passive elements only")
    ap.add_argument("--gate-hz", type=float, default=_GATE_HZ,
                    help="active modules only: rate at which --level chops "
                         "the enable line")
    ap.add_argument("--level", type=float, default=1.0,
                    help="0.0-1.0, bench volume. 1.0 is full and is what a "
                         "pilot run must use")
    ap.add_argument("--cue", choices=CUE_PRIORITY,
                    help="play one cue (URGENT loops until ctrl-C)")
    ap.add_argument("--selftest", action="store_true",
                    help="every cue in turn, named as it plays")
    args = ap.parse_args()

    buz = open_buzzer(pin=args.pin, active_high=args.active_high,
                      passive=args.passive, tone_hz=args.tone_hz,
                      level=args.level, gate_hz=args.gate_hz)
    try:
        if args.selftest:
            for cue in CUE_PRIORITY:
                print(f"  {cue}", flush=True)
                if cue == "URGENT":
                    buz.set_urgent(True)
                    time.sleep(3.0)
                    buz.set_urgent(False)
                else:
                    buz.play(cue)
                time.sleep(1.5)
            print("  (silent)", flush=True)
        elif args.cue == "URGENT":
            print("sounding URGENT; ctrl-C to stop", flush=True)
            buz.set_urgent(True)
            while True:
                time.sleep(0.5)
        elif args.cue:
            buz.play(args.cue)
            time.sleep(cue_seconds(args.cue) + 0.2)
        else:
            ap.error("pass --selftest or --cue")
    except KeyboardInterrupt:
        pass
    finally:
        buz.close()


if __name__ == "__main__":
    main()
