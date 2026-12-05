"""The 940 nm IR LEDs in the head -- on when the camera needs them.

The camera is a NoIR Camera Module 3, so at night it sees only what these
LEDs light. They are switched rather than wired to the 5V rail so they can
stay dark when they are not needed: the head is closed, and the camera
beside them is rated to 50 C.

**When they come on** (:class:`IrPolicy`, the authors' rule of
2026-10-22). In AUTO they start dark and switch on once no face has been
found for ``no_face_seconds`` -- in the dark, that is the first thing that
happens. They then stay on: with no light sensor there is no way to tell
from the camera whether the face is found *because* of them, so turning
them off to check would blind the monitor. The latch is a sticky
parameter, and the reset button clears it. FORCED, from the menu, keeps
them on regardless.

**When they go off** (2026-10-24). Blinding the monitor is harmless only
while no alert can fire -- at a stop. So once a stop has lasted
``PROBE_AFTER_S`` and the lamp is latched on (whichever comes later), an
AUTO lamp goes dark, once per stop (:meth:`IrPolicy.probe`): if the face
is still found, daylight is enough and they stay off; if not, the same
3 s rule turns them back on, and they stay on for the rest of the stop
rather than flicker. A break (60 s) clears the latch again, as before.

NOTE: ``no_face_seconds`` (3 s) is an engineering choice for this rig --
longer than a shoulder check, short enough that a dark cabin is lit before
the driver settles. Not from the literature: [CITATION NEEDED] if it ever
has to be defended as more than that. ``PROBE_AFTER_S`` (5 s) is one
too: past a rolling halt, so the LEDs do not flick off at every
slowdown, and well inside a red light.

Wiring (FACTS.md, "Verified on the board 2026-10-21" and "2026-10-22")::

    5V (pin 4) -> 2 strings of 3 LEDs, each through 22 ohm -> 2N2222A C
    2N2222A E  -> GND
    GPIO12 (pin 32) -> 1k -> 2N2222A B,   10k from B to GND

**Active-high, and off when nobody drives it.** A high line turns both
strings on, about 43 mA each (estimated from the 22 ohm). The 10k holds
the base low whenever the pin is not driven, so the LEDs are dark through
boot, after a clean exit, after a crash and after a power-off: releasing
the pin is enough to turn them off, and no software has to be running for
that to be true. (The buzzer had the opposite problem; see buzzer.py.)

Bring-up, without the rest of the pipeline::

    python -m gaze.ir --on 10       # on for 10 s, then off
    python -m gaze.ir --blink 10    # 1 Hz for 10 s, to see through a phone

940 nm is invisible to the eye. A phone's front camera usually shows it;
the rear one often has an IR-cut filter and does not.
"""

from __future__ import annotations

import argparse
import time

__all__ = ["IrLamp", "IrPolicy", "IrUnavailable", "open_ir", "DEFAULT_PIN",
           "NO_FACE_SECONDS", "PROBE_AFTER_S"]

DEFAULT_PIN = 12
NO_FACE_SECONDS = 3.0
# Engineering choice, 2026-10-24: seconds into a stop before a latched
# lamp is switched off to see whether the face is found without it.
PROBE_AFTER_S = 5.0


class IrUnavailable(RuntimeError):
    """Raised with the wire or the package to check."""


class IrLamp:
    """Owns GPIO12. Starts dark; ``on()`` and ``off()`` never raise."""

    def __init__(self, pin: int = DEFAULT_PIN) -> None:
        try:
            from gpiozero import DigitalOutputDevice
        except ImportError as exc:      # apt install python3-gpiozero
            raise IrUnavailable(
                "gpiozero is not installed in this environment. Run "
                "without --ir, or install it (apt install "
                "python3-gpiozero python3-lgpio)."
            ) from exc
        try:
            self._dev = DigitalOutputDevice(pin, active_high=True,
                                            initial_value=False)
        except Exception as exc:
            raise IrUnavailable(
                f"could not claim GPIO{pin}: {exc}\n"
                f"  - is something already holding it?  pinctrl get {pin}\n"
                "  - are you in the gpio group?         groups\n"
                "  - on a Pi 5 this needs lgpio; RPi.GPIO does not work"
            ) from exc
        self.pin = pin

    @property
    def is_on(self) -> bool:
        try:
            return bool(self._dev.value)
        except Exception:
            return False

    def on(self) -> None:
        self._set(True)

    def off(self) -> None:
        self._set(False)

    def _set(self, on: bool) -> None:
        try:
            self._dev.value = on
        except Exception:
            # A failing lamp must never take the inference loop with it.
            pass

    def close(self) -> None:
        self.off()
        try:
            self._dev.close()
        except Exception:
            pass
        # Closing releases the pin. The 10k base pull-down then keeps the
        # transistor off, so the LEDs stay dark until the next run.


def open_ir(pin: int = DEFAULT_PIN) -> IrLamp:
    return IrLamp(pin=pin)


class IrPolicy:
    """AUTO or FORCED, and the no-face latch. See the module docstring.

    Drives anything with ``on()``, ``off()`` and ``is_on``, so it is
    testable without a pin.
    """

    def __init__(self, lamp, no_face_seconds: float = NO_FACE_SECONDS,
                 forced: bool = False,
                 probe_after_s: float = PROBE_AFTER_S) -> None:
        self.lamp = lamp
        self.no_face_seconds = float(no_face_seconds)
        self.forced = bool(forced)
        self.probe_after_s = float(probe_after_s)
        self.latched = False
        self._no_face = 0.0
        self._probed = False        # this stop's probe has been made
        self._apply()

    @property
    def is_on(self) -> bool:
        return self.forced or self.latched

    @property
    def mode(self) -> str:
        if self.forced:
            return "ON"
        return "AUTO, on" if self.latched else "AUTO, off"

    def update(self, face: bool, dt: float) -> bool:
        """Feed one frame. True on the frame the latch trips."""
        if face:
            self._no_face = 0.0
            return False
        self._no_face += max(0.0, float(dt))
        if self.latched or self._no_face < self.no_face_seconds:
            return False
        self.latched = True
        self._apply()
        return True

    def probe(self, stopped_s: float) -> bool:
        """Feed how long the vehicle has been stopped (0 while moving).
        Once per stop, from ``probe_after_s`` into it, a latched AUTO lamp
        is cleared as :meth:`reset` does. True on the frame it went dark."""
        if stopped_s <= 0.0:
            self._probed = False
            return False
        if (self._probed or stopped_s < self.probe_after_s
                or self.forced or not self.latched):
            return False
        self._probed = True
        return self.reset()

    def set_forced(self, forced: bool) -> None:
        self.forced = bool(forced)
        self._apply()

    def reset(self) -> bool:
        """Clear the latch. True if that turned the LEDs off."""
        was_on = self.is_on
        self.latched = False
        self._no_face = 0.0
        self._apply()
        return was_on and not self.is_on

    def _apply(self) -> None:
        if self.is_on:
            self.lamp.on()
        else:
            self.lamp.off()


# --- bring-up helpers ---------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--pin", type=int, default=DEFAULT_PIN)
    group = ap.add_mutually_exclusive_group(required=True)
    group.add_argument("--on", type=float, metavar="SECONDS",
                       help="on for this long, then off")
    group.add_argument("--blink", type=float, metavar="SECONDS",
                       help="toggle at 1 Hz for this long")
    args = ap.parse_args()

    lamp = open_ir(pin=args.pin)
    try:
        if args.on is not None:
            print(f"IR on (GPIO{args.pin}) for {args.on:g} s", flush=True)
            lamp.on()
            time.sleep(args.on)
        else:
            print(f"IR blinking (GPIO{args.pin}) for {args.blink:g} s",
                  flush=True)
            end = time.monotonic() + args.blink
            while time.monotonic() < end:
                lamp.on()
                time.sleep(0.5)
                lamp.off()
                time.sleep(0.5)
    except KeyboardInterrupt:
        pass
    finally:
        lamp.close()
        print("IR off", flush=True)


if __name__ == "__main__":
    main()
