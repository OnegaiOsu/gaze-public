"""Physical buttons -- the only input a headless rig has.

With ``--no-display`` there is no keyboard and no window, so the ``c``,
``r`` and ``q`` keys that drive calibration, reset and quit have no way in.
In a vehicle that is the normal case, not the exception: the box boots
without a screen and nobody is going to SSH into it at a traffic light.
These four buttons are that interface.

Wiring (Pi 5 40-pin header, as wired 2026-10-22 -- ``docs/PINOUT.md``),
listed top to bottom as they sit on the face of the case. One leg to the
GPIO, the other to a common ground; the internal pull-up does the rest,
so no external resistors::

    1 calibrate -> pin 10  (GPIO15)   camera and IMU; the car is stopped
    2 reset     -> pin 7   (GPIO4)    relax the alerts, then recalibrate
                                      the camera quietly while driving
    3 menu      -> pin 18  (GPIO24)   press: next item; hold 2 s: do it.
                                      Shutdown is in here.
    4 mark      -> pin 8   (GPIO14)   a numbered row in the event log
    common      -> a GND pin

The layout is the authors' (2026-10-22). What each action does is
``gaze/live.py``'s business; this module only reports presses.

**GPIO14 and GPIO15 need the header free.** They are UART0's pins, and
from 2026-10-18 to -22 they were I2C bus 3 for the IMU. Either claim
makes them unopenable here, so ``/boot/firmware/config.txt`` must not
carry ``dtoverlay=i2c3-pi5,pins_14_15`` or ``dtparam=uart0=on``.

**Every press shakes the case.** Pressing a button rings the IMU far
harder than an idling engine, so a stopped car would read as moving
whenever someone used the buttons at a red light. Besides the actions,
the panel therefore reports raw contact -- ``last_activity()`` and an
``on_activity`` hook called on every press and release -- and live.py
freezes the standstill verdict from the press until 1 s after the
release (gaze/imu.py).

**The menu button is the only one with a hold.** A short press reports
``menu`` when it is *released*, because only then is it known not to have
been a hold; holding it for ``hold_seconds`` reports ``menu_select``
instead. The other three report the moment they are pressed.

**Why shutdown lives in the menu.** Pulling power from a running Pi
corrupts SD cards, so a clean power-off is the single most valuable
control on a headless box. It is also the most expensive to trigger by
accident, so it takes three deliberate steps: open the menu, step to
SHUTDOWN, hold. Requesting the power-off can still be refused: a systemd
service is not a logged-in session, so polkit may deny it. The refusal is
printed with the fix rather than swallowed.

**Stuck buttons are detected at startup, not trusted.** A chafed wire in a
vehicle reads exactly like a permanently pressed button. So every pin is
sampled once at open: any that is already low with nobody touching it is
disabled for the session and reported. A button cannot be trusted just
because a pin is wired to it. (live.py adds the other half: a hold only
selects if the menu was already open, so a menu wire that shorts
mid-drive opens nothing and selects nothing.)

The RESTART button was dropped on 2026-09-30. ``Restart=always`` in
``tools/pi/gaze.service`` stays -- that is crash recovery, and it never
needed a button. A pin map that still names an action outside
``ACTIONS`` is refused at startup.

NOTE ON THE TIMINGS: the debounce and hold values below are engineering
choices for this rig, not values from the literature. [CITATION NEEDED]
if they ever have to be defended as more than a bench decision.

Bring-up, without the rest of the pipeline::

    python -m gaze.buttons --watch
"""

from __future__ import annotations

import argparse
import subprocess
import threading
import time

__all__ = ["ButtonPanel", "ButtonsUnavailable", "open_buttons",
           "DEFAULT_PINS", "ACTIONS", "HOLDS"]


class ButtonsUnavailable(RuntimeError):
    """Raised with the wire or the package to check."""


# action -> BCM pin. Header pins 10, 7, 18 and 8, top to bottom.
DEFAULT_PINS: dict[str, int] = {
    "calibrate": 15,
    "reset": 4,
    "menu": 24,
    "mark": 14,
}

ACTIONS: tuple[str, ...] = ("calibrate", "reset", "menu", "mark")

# button -> what holding it reports instead of the press.
HOLDS: dict[str, str] = {"menu": "menu_select"}

# What a failed claim on GPIO14 or GPIO15 almost always means on this rig.
_UART_PINS_HINT = ("  - GPIO14/15: is dtoverlay=i2c3-pi5,pins_14_15 or "
                   "dtparam=uart0=on still in /boot/firmware/config.txt?\n")

# Mechanical contacts ring for a few milliseconds; 50 ms swallows that
# without being long enough to feel like a delay.
_BOUNCE_S = 0.05

# How long a hold is. Long enough that a knee or a sleeve cannot do it,
# short enough that a person does not think it is broken.
_HOLD_S = 2.0


class ButtonPanel:
    """Owns the pins. ``poll()`` drains actions and never blocks."""

    def __init__(self, pins: dict[str, int] | None = None,
                 hold_seconds: float = _HOLD_S) -> None:
        # Checked before gpiozero is imported or a pin is claimed, so a
        # stale map fails the same way on a laptop as on the board. A name
        # outside ACTIONS would arm a pin that live.py does not act on --
        # "shutdown", from a map written before it moved into the menu, is
        # the likely one -- and a button that does nothing when pressed is
        # worse on a headless rig than a startup that says why.
        self._pins = dict(pins or DEFAULT_PINS)
        unknown = sorted(set(self._pins) - set(ACTIONS))
        if unknown:
            raise ValueError(
                f"unknown button action(s): {', '.join(map(repr, unknown))}. "
                f"Valid actions are {', '.join(ACTIONS)}.")

        try:
            from gpiozero import Button
        except ImportError as exc:      # apt install python3-gpiozero
            raise ButtonsUnavailable(
                "gpiozero is not installed in this environment. Run "
                "without --buttons, or install it (apt install "
                "python3-gpiozero python3-lgpio)."
            ) from exc

        self._queue: list[str] = []
        self._lock = threading.Lock()
        self._btns: dict[str, object] = {}
        self.disabled: dict[str, str] = {}
        # Raw contact, for whoever needs to know a hand is on the case:
        # the buttons held down now, and when any last went down or up.
        self._down: set[str] = set()
        self._last_activity: float | None = None
        # Called as on_activity(any_down, t) on every press and release,
        # from gpiozero's thread, the moment it happens. live.py points it
        # at the IMU, whose standstill verdict a press would otherwise
        # shake loose (gaze/imu.py, StandstillDetector.hold_until).
        self.on_activity = None

        for action, bcm in self._pins.items():
            hold = HOLDS.get(action)
            try:
                btn = Button(bcm, pull_up=True, bounce_time=_BOUNCE_S,
                             hold_time=hold_seconds if hold else 1.0)
            except Exception as exc:
                raise ButtonsUnavailable(
                    f"could not claim GPIO{bcm} for {action!r}: {exc}\n"
                    + (_UART_PINS_HINT if bcm in (14, 15) else "") +
                    f"  - is something already holding it?  pinctrl get {bcm}\n"
                    "  - are you in the gpio group?         groups\n"
                    "  - on a Pi 5 this needs lgpio; RPi.GPIO does not work"
                ) from exc

            # Sampled once, before anything is bound. A pin already low
            # with nobody touching it is a short, a miswire or a jam.
            # Refuse to arm it rather than obey it.
            if btn.is_pressed:
                self.disabled[action] = f"GPIO{bcm} already low at startup"
                btn.close()
                continue

            if hold:
                pressed, held, released = self._press_or_hold(action, hold)
                btn.when_held = held
            else:
                pressed, released = self._emitter(action), None
            btn.when_pressed = self._tracked(action, True, pressed)
            btn.when_released = self._tracked(action, False, released)
            self._btns[action] = btn

    # --- the seam the pipeline calls ------------------------------------

    def poll(self) -> list[str]:
        """Return the actions pressed since the last call, oldest first."""
        with self._lock:
            if not self._queue:
                return []
            out, self._queue = self._queue, []
            return out

    def last_activity(self) -> tuple[bool, float | None]:
        """(any button held down now, ``time.monotonic()`` of the last
        press or release, None before the first). Menu holds included."""
        with self._lock:
            return bool(self._down), self._last_activity

    # --- internals ------------------------------------------------------

    def _tracked(self, action: str, down: bool, then):
        """A gpiozero callback that records the contact, tells
        on_activity, then does ``then`` (the press or release action)."""
        def fire() -> None:
            t = time.monotonic()
            with self._lock:
                if down:
                    self._down.add(action)
                else:
                    self._down.discard(action)
                self._last_activity = t
                any_down = bool(self._down)
            hook = self.on_activity
            if hook is not None:
                try:
                    hook(any_down, t)
                except Exception as exc:
                    # A failing listener must not cost the press itself.
                    print(f"buttons: on_activity failed ({exc})")
            if then is not None:
                then()
        return fire

    def _emitter(self, action: str):
        def fire() -> None:
            with self._lock:
                # Latest-wins per action: holding calibrate down should
                # not queue six calibrations to run back to back.
                if action not in self._queue:
                    self._queue.append(action)
        return fire

    def _press_or_hold(self, action: str, hold: str):
        """(when_pressed, when_held, when_released) for a button with a
        hold: the hold fires ``hold`` at hold_seconds, and the release
        fires ``action`` only if the hold never did."""
        state = {"held": False}
        emit_action, emit_hold = self._emitter(action), self._emitter(hold)

        def pressed() -> None:
            state["held"] = False

        def held() -> None:
            state["held"] = True
            emit_hold()

        def released() -> None:
            if not state["held"]:
                emit_action()

        return pressed, held, released

    def describe(self) -> str:
        live = ", ".join(
            f"{a}=GPIO{self._pins[a]}"
            + (f" (hold: {HOLDS[a]})" if a in HOLDS else "")
            for a in self._btns)
        if not self.disabled:
            return live
        bad = "; ".join(f"{a} DISABLED ({why})"
                        for a, why in self.disabled.items())
        return f"{live}  [{bad}]"

    def close(self) -> None:
        for btn in self._btns.values():
            try:
                btn.close()
            except Exception:
                pass
        self._btns.clear()


def open_buttons(pins: dict[str, int] | None = None,
                 hold_seconds: float = _HOLD_S) -> ButtonPanel:
    return ButtonPanel(pins=pins, hold_seconds=hold_seconds)


def request_poweroff() -> bool:
    """Ask systemd to power the machine down. True if the request stuck.

    Deliberately not ``sudo``: a service that can become root to answer a
    button is a service whose buttons are a privilege boundary. If polkit
    refuses, that is the correct default and the fix belongs in system
    configuration, printed here rather than worked around.
    """
    try:
        proc = subprocess.run(["systemctl", "poweroff"],
                              capture_output=True, text=True, timeout=10)
    except Exception as exc:
        print(f"shutdown: could not run systemctl ({exc})")
        return False
    if proc.returncode == 0:
        return True
    print("shutdown: refused by the system -- "
          f"{(proc.stderr or '').strip() or 'no reason given'}\n"
          "  A service is not a logged-in session, so polkit denies it by\n"
          "  default. To allow it, install a polkit rule permitting\n"
          "  org.freedesktop.login1.power-off for this user. Until then the\n"
          "  app still exits cleanly -- only the power-off is skipped.")
    return False


# --- bring-up helpers ---------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--watch", action="store_true",
                    help="print actions as they are pressed")
    ap.add_argument("--seconds", type=float, default=30.0)
    ap.add_argument("--hold-seconds", type=float, default=_HOLD_S)
    args = ap.parse_args()

    if not args.watch:
        ap.error("pass --watch")

    panel = open_buttons(hold_seconds=args.hold_seconds)
    print(f"buttons: {panel.describe()}")
    print(f"press them top to bottom. The menu button also takes a "
          f"{args.hold_seconds:.0f}s hold. Nothing is acted on here -- it "
          "only prints.")
    try:
        end = time.monotonic() + args.seconds
        while time.monotonic() < end:
            for action in panel.poll():
                print(f"  {action}", flush=True)
            time.sleep(0.02)
    except KeyboardInterrupt:
        pass
    finally:
        panel.close()


if __name__ == "__main__":
    main()
