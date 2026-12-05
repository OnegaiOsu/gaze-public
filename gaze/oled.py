"""1-inch I2C OLED status display (SH1106 / SSD1306, 128x64 mono).

On a headless board the OLED is the only thing that says the system is
alive without opening an SSH session, and it is the only output a driver
could ever see. A driver should not be reading it, so while the vehicle
moves it says one calm word, and it only flashes when it has to be seen.
One view at a time, the first that applies (since 2026-10-23):

=============  ==========================================================
URGENT         the urgent alarm's word, whole panel inverted, flashing
               at 2.5 Hz
MENU           the menu, which owns the panel so a hold acts on the item
               shown (URGENT closes it)
NO FACE        no face for 4 s with the IR on: whole panel flashing 1 Hz
STEADY         OFF-ROAD from 1.5 s, or repeated glances: the word, steady
DROWSY         "DROWSY / take a break", steady, 5 s after each cue
BANNER         a button's result: MARK n, LOOK AT THE ROAD, CAL KEPT,
               Stop to use the menu, SHUTTING DOWN / SAFE TO UNPLUG
MONITORING     moving and nothing active: one word, and the MUTE / IR /
               NOIMU footer
DETAIL         stopped or in a break: status, zone, a PERCLOS bar, fps,
               CAL -- enough to debug a run at a glance
=============  ==========================================================

The order follows the sound priority (gaze/alert_policy.py), so the panel
can no longer headline OFF-ROAD while the buzzer sounds EYES CLOSED. The
one exception is the menu over NO FACE: whoever is pressing the buttons
may well be blocking the camera, and a hold must never act on a hidden
item. YAWN is never shown; it is logged only. Flashing is timed by the
clock, not by refreshes, so both rates hold at any ``--oled-hz``. While
the IR LEDs are on -- it is dark -- the contrast drops, so the panel is
not a glare in the cabin.

Wiring (Pi 5 40-pin header, 3V3 -- the module must not be fed 5 V):

    OLED VCC -> pin 1  (3V3)
    OLED GND -> pin 9  (GND)
    OLED SDA -> pin 3  (GPIO2 / SDA1)
    OLED SCL -> pin 5  (GPIO3 / SCL1)

``sudo raspi-config nonint do_i2c 0`` enables the bus; ``i2cdetect -y 1``
must then show the module, almost always at ``0x3c``.

**Why the driver name matters.** SH1106 and SSD1306 take the same command
set but the SH1106's RAM is 132 columns wide against a 128-pixel panel,
so its image sits at a 2-pixel offset. Driving an SH1106 as an SSD1306
gives a picture shifted two columns with wrap-around on one edge -- it
looks like a broken panel and it is only the wrong constructor. luma.oled
handles the offset once told which chip it is; there is no autodetect,
because both answer at the same I2C address.

**The I2C bus is slow and it is not allowed to cost frames.** A full
128x64 page is 1024 bytes, ~25 ms at 400 kHz and ~100 ms at the default
100 kHz. That is between one and five frames of the inference budget, so
rendering runs on its own thread with latest-state-wins, refreshing a few
times a second. :meth:`StatusDisplay.update` only assigns a dataclass.

Render the layout without any hardware (design it on the laptop)::

    python -m gaze.oled --preview /tmp/oled.png                # detail
    python -m gaze.oled --preview /tmp/u.png --view urgent --word "EYES CLOSED"
    python -m gaze.oled --preview /tmp/all.png --view all      # every view

Prove the wiring on the board::

    python -m gaze.oled --selftest --driver sh1106
"""

from __future__ import annotations

import argparse
import threading
import time
from dataclasses import dataclass, field, replace

WIDTH, HEIGHT = 128, 64

_FONT_CANDIDATES = (
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)


class OledUnavailable(RuntimeError):
    """Raised when the display was asked for and cannot be opened.

    Deliberately fatal rather than a warning: ``--oled`` is an explicit
    request, and a silently dead panel during a pilot run is worse than a
    startup that stops and names the wire to check.
    """


VIEWS: tuple[str, ...] = ("urgent", "menu", "no_face", "steady", "drowsy",
                          "banner", "monitoring", "detail")

# Flash rates, in full on/off cycles a second. URGENT keeps the ~2.5 Hz
# the alert screen had at the default 5 Hz refresh; NO FACE is slower, a
# fault rather than an alarm. Engineering choices.
URGENT_FLASH_HZ = 2.5
NO_FACE_FLASH_HZ = 1.0

# Contrast (luma's 0-255). luma's own defaults are the normal level; the
# dim one, while the IR LEDs are on, is an engineering choice to be
# checked readable at night (Acceptance, on the Pi).
NORMAL_CONTRAST = {"sh1106": 0x7F, "ssd1306": 0xCF}
DIM_CONTRAST = 0x10


@dataclass
class DisplayState:
    """Everything the panel can show, snapshotted once per frame.

    Several fields can be set at once; ``choose_view`` decides which one
    the panel shows. live.py fills what is true and leaves the choice
    here, where it is testable.
    """

    zone: str = "-"
    on_road: bool = True
    face: bool = False
    perclos: float = 0.0          # 0..1
    fps: float = 0.0
    calibrated: bool = False
    # The urgent alarm's word (EYES CLOSED, OFF-ROAD), None while off.
    urgent: str | None = None
    # No face for 4 s with the IR on (gaze/alert_policy.py decides).
    no_face: bool = False
    # A steady alert, (word, detail): OFF-ROAD, repeated glances.
    steady: tuple[str, str] | None = None
    drowsy: bool = False
    # The menu's item on show, (title, detail), while it is open.
    menu: tuple[str, str] | None = None
    banner: str | None = None     # a button's result, calibration, boot
    banner_detail: str = ""
    # The vehicle is moving: MONITORING rather than the detail view.
    moving: bool = False
    # The IR LEDs are on: the panel dims.
    dim: bool = False
    # Short words for settings someone changed from the menu, shown in the
    # footer so a muted buzzer can never go unnoticed: "MUTE", "IR",
    # "NOIMU". All three together must fit beside "CAL".
    flags: tuple[str, ...] = ()


def choose_view(state: DisplayState) -> str:
    """The one view the panel shows for ``state``, from ``VIEWS``."""
    if state.urgent:
        return "urgent"
    if state.menu is not None:
        return "menu"
    if state.no_face:
        return "no_face"
    if state.steady is not None:
        return "steady"
    if state.drowsy:
        return "drowsy"
    if state.banner is not None:
        return "banner"
    return "monitoring" if state.moving else "detail"


def flash_on(view: str, t: float) -> bool:
    """Whether a flashing view is in its lit half at time ``t``."""
    hz = {"urgent": URGENT_FLASH_HZ, "no_face": NO_FACE_FLASH_HZ}.get(view)
    if hz is None:
        return True
    return (t * hz) % 1.0 < 0.5


def next_flash_edge(view: str, t: float) -> float | None:
    """Seconds until the flashing view next changes phase, if it flashes."""
    hz = {"urgent": URGENT_FLASH_HZ, "no_face": NO_FACE_FLASH_HZ}.get(view)
    if hz is None:
        return None
    half = 0.5 / hz
    return half - (t % half)


# --- rendering (no hardware involved) -----------------------------------

def _fonts():
    from PIL import ImageFont

    def pick(size: int):
        for path in _FONT_CANDIDATES:
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                continue
        try:
            # A Lite image without fonts-dejavu-core, or a Windows dev
            # machine: Pillow's built-in font still scales, so the layout
            # keeps its proportions instead of collapsing to one size.
            return ImageFont.load_default(size=size)
        except TypeError:  # Pillow < 10.1: fixed-size bitmap only
            return ImageFont.load_default()

    # "tiny" only for a line that must be read whole and does not fit at
    # "small": the hotspot passphrase is ~129 px in DejaVu Sans Bold 11.
    return {"big": pick(20), "mid": pick(15), "small": pick(11),
            "tiny": pick(10)}


def _at(draw, font, text: str, x: int, y: int, fill: int = 255) -> None:
    """Draw ``text`` with its ink starting at ``y``.

    PIL positions from the ascender box, which for these fonts leaves a
    few blank rows on top. On a 64-pixel panel that is the difference
    between four rows fitting and the last one being cut in half.
    """
    left, top, _r, _b = draw.textbbox((0, 0), text, font=font)
    draw.text((x - left, y - top), text, font=font, fill=fill)


def _centered(draw, font, text: str, y: int, fill: int = 255) -> None:
    left, top, right, bottom = draw.textbbox((0, 0), text, font=font)
    draw.text(((WIDTH - (right - left)) // 2 - left, y - top),
              text, font=font, fill=fill)


def _wrap(draw, font, text: str) -> list[str]:
    """``text`` as one line if it fits the panel, else two, split at the
    space that balances them best (SAFE TO / UNPLUG)."""
    def width(s: str) -> int:
        left, _t, right, _b = draw.textbbox((0, 0), s, font=font)
        return right - left
    if width(text) <= WIDTH - 4 or " " not in text:
        return [text]
    words = text.split(" ")
    best = min(range(1, len(words)),
               key=lambda i: max(width(" ".join(words[:i])),
                                 width(" ".join(words[i:]))))
    return [" ".join(words[:best]), " ".join(words[best:])]


def _word_font(fonts, word: str):
    # Length stands in for width. The longest word, EYES CLOSED (11
    # characters), measured 114 px at "mid" in DejaVu Sans Bold and 93 px
    # in Pillow 12's built-in fallback -- it fits the 128 px panel. At
    # "big" it would be 152 px, which is why it is not.
    return fonts["big"] if len(word) <= 9 else fonts["mid"]


def _flags_footer(draw, fonts, flags) -> None:
    """The menu's settings, inverted at the bottom left so a muted buzzer
    reads as a warning."""
    text = " ".join(flags)
    left, _t, right, _b = draw.textbbox((0, 0), text, font=fonts["small"])
    draw.rectangle((0, 49, right - left + 3, 63), fill=255)
    _at(draw, fonts["small"], text, 2, 51, fill=0)


def _block(draw, fonts, title: str, detail: str) -> None:
    """Lines to read off and type in -- the web console's Wi-Fi, passphrase,
    address and PIN. The title goes in an inverted bar, leaving four rows of
    the small font; a line too wide for it drops to "tiny" rather than
    losing its last characters."""
    draw.rectangle((0, 0, WIDTH - 1, 12), fill=255)
    _centered(draw, fonts["small"], title[:24], 1, fill=0)
    for i, line in enumerate(detail.split("\n")[:4]):
        left, _t, right, _b = draw.textbbox((0, 0), line, font=fonts["small"])
        font = (fonts["small"] if right - left <= WIDTH - 2
                else fonts.get("tiny", fonts["small"]))
        _at(draw, font, line, 1, 15 + 12 * i)


def render_frame(state: DisplayState, fonts=None, blink_on: bool = True):
    """Return a 1-bit 128x64 PIL image for ``state``.

    Pure function of the state -- no I2C, no threads -- so the layout can
    be designed and reviewed on a laptop with ``--preview``. ``blink_on``
    is the flashing views' phase (``flash_on``); the rest ignore it.
    """
    from PIL import Image, ImageDraw

    fonts = fonts or _fonts()
    img = Image.new("1", (WIDTH, HEIGHT), 0)
    draw = ImageDraw.Draw(img)
    view = choose_view(state)

    if view in ("urgent", "no_face"):
        # One word owns the panel. Inverted, so it reads from the corner
        # of the eye; flashing, so a driver notices it without looking.
        word = state.urgent if view == "urgent" else "NO FACE"
        if blink_on:
            draw.rectangle((0, 0, WIDTH - 1, HEIGHT - 1), fill=255)
        fg = 0 if blink_on else 255
        _centered(draw, _word_font(fonts, word), word, 22, fill=fg)
        return img

    if view == "menu":
        title, detail = state.menu
        if "\n" in detail:
            _block(draw, fonts, title, detail)
            return img
        _centered(draw, fonts["small"], "MENU", 0)
        draw.line((0, 14, WIDTH - 1, 14), fill=255)
        _centered(draw, fonts["mid"], title[:16], 20)
        if detail:
            _centered(draw, fonts["small"], detail[:24], 44)
        return img

    if view in ("steady", "drowsy"):
        word, detail = (state.steady if view == "steady"
                        else ("DROWSY", "take a break"))
        _centered(draw, _word_font(fonts, word), word, 12)
        if detail:
            _centered(draw, fonts["small"], detail[:24], 44)
        return img

    if view == "banner":
        if "\n" in state.banner_detail:
            _block(draw, fonts, state.banner, state.banner_detail)
            return img
        lines = _wrap(draw, fonts["mid"], state.banner)
        if len(lines) == 1:
            _centered(draw, fonts["mid"], lines[0][:16], 12)
            if state.banner_detail:
                _centered(draw, fonts["small"], state.banner_detail[:24], 36)
        else:
            _centered(draw, fonts["mid"], lines[0][:16], 4)
            _centered(draw, fonts["mid"], lines[1][:16], 23)
            if state.banner_detail:
                _centered(draw, fonts["small"], state.banner_detail[:24], 47)
        return img

    if view == "monitoring":
        _centered(draw, fonts["mid"], "MONITORING", 18)
        if state.flags:
            _flags_footer(draw, fonts, state.flags)
        return img

    # Detail: four rows in 64 pixels -- state, zone, PERCLOS bar, footer.
    status = "ON ROAD" if state.on_road else "OFF ROAD"
    if not state.face:
        status = "NO FACE"
    _centered(draw, fonts["mid"], status, 0)          # rows 0-15
    _centered(draw, fonts["small"], state.zone[:22], 18)   # rows 18-29

    # PERCLOS as a bar: a fraction is easier to judge than to read. The
    # bar stops short of the right edge to leave the number beside it.
    pct = max(0.0, min(1.0, state.perclos))
    bar_right = 86
    draw.rectangle((0, 33, bar_right, 43), outline=255, fill=0)
    if pct > 0:
        draw.rectangle((2, 35, 2 + int((bar_right - 4) * pct), 41), fill=255)
    _at(draw, fonts["small"], f"{pct * 100:3.0f}%", bar_right + 6, 34)

    if state.flags:
        # In place of the fps: a muted buzzer matters more than the frame
        # rate.
        _flags_footer(draw, fonts, state.flags)
    else:
        _at(draw, fonts["small"], f"{state.fps:4.1f}fps", 0, 50)  # rows 50-61
    tag = "CAL" if state.calibrated else "--"
    left, _t, right, _b = draw.textbbox((0, 0), tag, font=fonts["small"])
    _at(draw, fonts["small"], tag, WIDTH - (right - left) - 1, 50)
    return img


# --- the device ---------------------------------------------------------

class StatusDisplay:
    """Owns the panel and a render thread. ``update()`` never blocks."""

    def __init__(self, driver: str = "sh1106", port: int = 1,
                 address: int = 0x3C, rotate: int = 0, hz: float = 5.0,
                 blink: bool = True) -> None:
        try:
            from luma.core.interface.serial import i2c
            from luma.oled.device import sh1106, ssd1306
        except ImportError as exc:  # pip install luma.oled
            raise OledUnavailable(
                "luma.oled is not installed in this environment "
                "(pip install luma.oled). Run without --oled, or install "
                "it -- see tools/pi/HEADLESS_PI5.md section 6."
            ) from exc

        cls = {"sh1106": sh1106, "ssd1306": ssd1306}.get(driver)
        if cls is None:
            raise OledUnavailable(f"unknown OLED driver {driver!r}")

        try:
            serial = i2c(port=port, address=address)
            self._device = cls(serial, width=WIDTH, height=HEIGHT,
                               rotate=rotate)
        except Exception as exc:
            raise OledUnavailable(
                f"could not open {driver} at I2C {address:#04x} on bus "
                f"{port}: {exc}\n"
                "  - is I2C enabled?   sudo raspi-config nonint do_i2c 0\n"
                "  - does it answer?   i2cdetect -y 1   (expect 3c)\n"
                "  - is it wired 3V3 / GND / SDA=pin3 / SCL=pin5?"
            ) from exc

        self._fonts = _fonts()
        self._hz = max(0.5, float(hz))
        self._blink = blink
        self._normal = NORMAL_CONTRAST.get(driver, 0x7F)
        self._dimmed = False
        self._state = DisplayState(banner="GAZE", banner_detail="starting")
        self._dirty = threading.Event()
        self._stop = threading.Event()
        self._errors = 0
        self._thread = threading.Thread(
            target=self._loop, name="oled", daemon=True)
        self._thread.start()

    def update(self, state: DisplayState) -> None:
        """Hand over the newest state. Latest wins; nothing queues."""
        self._state = state
        self._dirty.set()

    def _loop(self) -> None:
        interval = 1.0 / self._hz
        while not self._stop.is_set():
            t0 = time.monotonic()
            state = self._state
            view = choose_view(state)
            phase = flash_on(view, t0) if self._blink else True
            try:
                if state.dim != self._dimmed:
                    self._device.contrast(DIM_CONTRAST if state.dim
                                          else self._normal)
                    self._dimmed = state.dim
                self._device.display(
                    render_frame(state, self._fonts, blink_on=phase))
            except Exception as exc:
                self._errors += 1
                if self._errors == 1:
                    print(f"[oled] display failed ({exc}); continuing "
                          f"without it -- check the I2C wiring")
            # Wake for the next refresh, or sooner for a flash edge, so the
            # flash rate holds whatever --oled-hz is.
            wait = interval - (time.monotonic() - t0)
            edge = next_flash_edge(view, time.monotonic()) if self._blink else None
            if edge is not None:
                wait = min(wait, edge + 0.005)
            self._stop.wait(max(0.0, wait))

    @property
    def error_count(self) -> int:
        return self._errors

    def close(self, final: DisplayState | None = None) -> None:
        """Stop the render thread. With ``final``, leave that image on the
        panel after the process has gone (the menu's shutdown: SAFE TO
        UNPLUG); without it, clear and switch the panel off, so a panel
        still lit never looks like a run still up."""
        self._stop.set()
        self._thread.join(timeout=2.0)
        try:
            if final is not None:
                self._device.contrast(self._normal)
                self._device.display(render_frame(final, self._fonts))
                # luma clears the panel at exit unless told to persist.
                self._device.persist = True
            else:
                self._device.clear()
                self._device.hide()
        except Exception:
            pass


def open_display(driver: str = "sh1106", port: int = 1, address: int = 0x3C,
                 rotate: int = 0, hz: float = 5.0,
                 blink: bool = True) -> StatusDisplay:
    return StatusDisplay(driver=driver, port=port, address=address,
                         rotate=rotate, hz=hz, blink=blink)


def show_once(state: DisplayState, driver: str = "sh1106", port: int = 1,
              address: int = 0x3C, rotate: int = 0) -> bool:
    """Open the panel, leave ``state`` on it, and let go -- no thread.

    For after the teardown (live.py: a refused power-off), when the
    StatusDisplay is already closed. False if the panel could not be
    reached; never raises.
    """
    try:
        from luma.core.interface.serial import i2c
        from luma.oled.device import sh1106, ssd1306
        cls = {"sh1106": sh1106, "ssd1306": ssd1306}[driver]
        dev = cls(i2c(port=port, address=address), width=WIDTH,
                  height=HEIGHT, rotate=rotate)
        dev.display(render_frame(state))
        dev.persist = True
        return True
    except Exception as exc:
        print(f"[oled] could not show {state.banner!r} ({exc})")
        return False


# --- bring-up helpers ---------------------------------------------------

def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--driver", choices=["sh1106", "ssd1306"],
                    default="sh1106")
    ap.add_argument("--address", type=lambda s: int(s, 0), default=0x3C)
    ap.add_argument("--port", type=int, default=1, help="I2C bus number")
    ap.add_argument("--rotate", type=int, default=0, choices=[0, 1, 2, 3],
                    help="90-degree steps, if the module is mounted sideways")
    ap.add_argument("--preview", metavar="PNG",
                    help="render to a PNG instead of a panel (no hardware)")
    ap.add_argument("--view", choices=VIEWS + ("all",), default="detail",
                    help="which view to preview; 'all' renders every one "
                         "in priority order, side by side, lit and unlit")
    ap.add_argument("--word", default=None,
                    help="the urgent or steady word (default EYES CLOSED / "
                         "OFF-ROAD)")
    ap.add_argument("--flags", default="",
                    help="preview the footer flags, comma-separated "
                         "(e.g. MUTE,IR,NOIMU)")
    ap.add_argument("--banner", help="the banner's text (view banner)")
    ap.add_argument("--banner-detail", default="")
    ap.add_argument("--selftest", action="store_true",
                    help="cycle every view on real hardware")
    args = ap.parse_args()

    flags = tuple(f for f in args.flags.split(",") if f)

    def demo(view: str) -> DisplayState:
        base = dict(zone="center_mirror", on_road=True, face=True,
                    perclos=0.12, fps=49.3, calibrated=True, flags=flags)
        extra = {
            "urgent": dict(urgent=args.word or "EYES CLOSED", moving=True),
            "menu": dict(menu=("Buzzer", "ON - hold: mute")),
            "no_face": dict(no_face=True, face=False, moving=True),
            "steady": dict(steady=(args.word or "OFF-ROAD", ""), moving=True),
            "drowsy": dict(drowsy=True, moving=True),
            "banner": dict(banner=args.banner or "MARK 3",
                           banner_detail=args.banner_detail or "logged"),
            "monitoring": dict(moving=True),
            "detail": {},
        }[view]
        state = DisplayState(**{**base, **extra})
        assert choose_view(state) == view, (view, choose_view(state))
        return state

    if args.preview:
        if args.view == "all":
            from PIL import Image
            sheet = Image.new("1", (len(VIEWS) * (WIDTH + 4), 2 * HEIGHT + 4))
            for i, view in enumerate(VIEWS):
                for row, lit in enumerate((True, False)):
                    sheet.paste(render_frame(demo(view), blink_on=lit),
                                (i * (WIDTH + 4), row * (HEIGHT + 4)))
            sheet.save(args.preview)
        else:
            render_frame(demo(args.view)).save(args.preview)
        print(f"wrote {args.preview}")
        return

    disp = open_display(driver=args.driver, port=args.port,
                        address=args.address, rotate=args.rotate)
    try:
        if args.selftest:
            disp.update(DisplayState(banner="GAZE", banner_detail="self test"))
            time.sleep(2.0)
            for view in VIEWS:
                print(f"  {view}", flush=True)
                disp.update(demo(view))
                time.sleep(3.0)
            print("  detail, dimmed", flush=True)
            disp.update(replace(demo("detail"), dim=True))
            time.sleep(3.0)
            print(f"selftest done; display errors: {disp.error_count}")
        else:
            disp.update(demo(args.view))
            time.sleep(5.0)
    finally:
        disp.close()


if __name__ == "__main__":
    main()
