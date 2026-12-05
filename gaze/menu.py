"""The button menu's rules, with no buttons and no panel in it.

The menu button steps through the items and a 2 s hold chooses the one on
show (gaze/buttons.py). What each item does is gaze/live.py's; *when* the
menu may be open is decided here, so it can be tested on a laptop:

* **Opens whether or not the car is moving** (the authors, 2026-10-27;
  until then it opened only at a standstill, or with the IMU off, failed
  or not fitted). Nothing here looks at the vehicle.
* **Closes** on any of: 10 s without a press (as built), 30 s since it
  opened, or URGENT starting. Stepping past the last item closes it too,
  as before. Pulling away no longer closes it.
* **While it is open** live.py pauses OFF-ROAD and DROWSY (their timers
  reset and unfed, no cues), pauses YAWN, and stops feeding PERCLOS and
  the auto-calibration; EYES CLOSED stays live. The menu owns the panel,
  so a hold always acts on the item shown. A hold with the menu closed is
  ignored, so a menu wire that shorts mid-drive chooses nothing.

At a standstill the pause costs nothing, the alerts already rest. Moving,
it is up to MENU_CAP_S without OFF-ROAD, YAWN, repeated-glance or DROWSY
alerts, which is what MENU_IDLE_S and MENU_CAP_S bound.
"""

from __future__ import annotations

__all__ = ["Menu", "MENU_IDLE_S", "MENU_CAP_S", "CLOSE_REASONS"]

# As built: the menu closes this long after the last press.
MENU_IDLE_S = 10.0
# Engineering choice: the longest the menu stays open however busy the
# buttons are, so it cannot hold the alerts paused for a whole drive.
MENU_CAP_S = 30.0

# Why it closed, as the MENU CLOSE row's detail says it.
CLOSE_REASONS = ("button", "idle", "cap", "urgent", "run_end")


class Menu:
    """Which item is on show, and when the menu opens and closes."""

    def __init__(self, items, idle_s: float = MENU_IDLE_S,
                 cap_s: float = MENU_CAP_S) -> None:
        self.items: tuple[str, ...] = tuple(items)
        if not self.items:
            raise ValueError("a menu needs at least one item")
        self.idle_s = float(idle_s)
        self.cap_s = float(cap_s)
        self.index: int | None = None
        self._opened_at = 0.0
        self._last_press = 0.0

    @property
    def is_open(self) -> bool:
        return self.index is not None

    @property
    def item(self) -> str | None:
        return None if self.index is None else self.items[self.index]

    def press(self, now: float) -> str:
        """The menu button's short press. Returns ``opened``, ``next`` or
        ``closed`` (stepped past the last item)."""
        if self.index is None:
            self.index = 0
            self._opened_at = self._last_press = now
            return "opened"
        self.index += 1
        if self.index >= len(self.items):
            self.index = None
            return "closed"
        self._last_press = now
        return "next"

    def hold(self, now: float) -> str | None:
        """The 2 s hold: the item to act on, or None with the menu closed."""
        if self.index is None:
            return None
        self._last_press = now
        return self.items[self.index]

    def update(self, now: float, urgent: bool) -> str | None:
        """Call every frame. Closes the menu and returns the reason when
        one applies: ``urgent``, ``idle`` or ``cap``."""
        if self.index is None:
            return None
        if urgent:
            reason = "urgent"
        elif now - self._last_press >= self.idle_s:
            reason = "idle"
        elif now - self._opened_at >= self.cap_s:
            reason = "cap"
        else:
            return None
        self.index = None
        return reason

    def close(self) -> bool:
        """Close it outright (the run ending). True if it was open."""
        was = self.index is not None
        self.index = None
        return was
