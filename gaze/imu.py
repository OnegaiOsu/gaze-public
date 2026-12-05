"""BMI160 IMU -- tells a stopped vehicle from a moving one.

At a standstill the monitor rests: no alert can fire, and every alert
timer starts again from zero once the vehicle moves. A driver at a red
light who looks at the infotainment screen, or down at a toll booth, is
not distracted in the sense the alerts mean, and an alarm there teaches
the driver that the alarm is noise. The camera keeps running and gaze is
still logged; only the alerting rests.

Wiring: the BMI160 shares I2C bus 1 with the OLED (pins 3 and 5), at
``0x69`` because SAO is pulled high on this breakout (``docs/PINOUT.md``,
FACTS.md "Verified on the board 2026-09-16").

**How a stop is recognised.** There is no GPS and no speed signal, so the
only evidence is vibration and rotation. Over a sliding window of
``window_seconds``:

* ``vibration_g`` -- the spread of the acceleration, sqrt(var ax + var ay +
  var az). Gravity is constant, so it drops out whatever way up the case
  sits; what is left is road and engine shake.
* ``rotation_dps`` -- the same for the gyro. The spread, not the mean, so
  the gyro's zero-rate offset (about 0.3 dps per axis on this part, and up
  to +/-3 dps by the datasheet) does not read as turning.

The vehicle is **stationary** once both have stayed under their thresholds
for ``stop_seconds``, and **moving** again the moment either goes over.
That asymmetry is deliberate: a false "moving" costs one unnecessary
alert, a false "stationary" silences the monitor while someone drives, so
it is slow to rest and quick to wake. For the same reason anything that
goes wrong -- a window not yet full, an I2C error -- reads as moving.

**Known limit.** A vehicle rolling at constant speed on a very smooth road
with no steering input vibrates the least it ever will. If that ever reads
below the thresholds, the monitor would rest while moving. Calibration has
to include the smoothest road the pilot uses.

NOTE ON THE THRESHOLDS: [CALIBRATION NEEDED] -- not [CITATION NEEDED].
No paper can supply these; they belong to this vehicle, this mount and
this engine. The defaults sit about ten times above the sensor's own noise
on the bench (2026-10-22, at rest on the desk: vibration about 2 mg,
rotation about 0.09 dps, at 100 Hz), and that is all they are. To set
them, record the car parked with the engine idling and then crawling in
traffic::

    python -m gaze.imu --watch            # once a second: both numbers

and put each threshold between the two. Every ``--imu`` run also logs
both numbers once a second (``<stem>.motion.csv``, gaze/event_log.py), so
a pilot drive is itself calibration data.

**Calibrated with the camera** (the authors, 2026-10-22: the car is
stopped for a calibration anyway). While the calibrate button's capture
runs, the IMU records its own rest level -- engine idling, in this car,
on this mount -- and each threshold becomes ``rest_margin`` times that,
never below the defaults (:func:`thresholds_from_rest`). A rest reading
too high to be a stopped car is refused and the thresholds stay as they
were. That fixes the floor of the decision to the vehicle; how far a
road lifts the numbers above it is still the margin's guess.

Bring-up, without the rest of the pipeline::

    python -m gaze.imu --watch
    python3 tools/pi/check_imu.py         # does the part sense at all?
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import os
import threading
import time
from collections import deque
from dataclasses import dataclass, replace

try:
    import fcntl
except ImportError:     # Windows: the detector and the tests still import
    fcntl = None

__all__ = ["Bmi160", "ImuUnavailable", "MotionMonitor", "StandstillConfig",
           "StandstillDetector", "VehicleState", "open_imu",
           "thresholds_from_rest", "save_thresholds", "load_thresholds",
           "BREAK_S", "PRESS_HOLD_S", "PRESS_HOLD_MAX_S", "MOVING",
           "STOPPED", "BREAK"]

# Engineering choice: how long after a button is let go the standstill
# verdict stays frozen (StandstillDetector.hold_until). A press and its
# release ring the case for a fraction of that.
PRESS_HOLD_S = 1.0
# Engineering choice: the longest a button held down freezes it. The menu's
# hold is 2 s; a wire that shorts mid-drive reads as a button held for
# ever, and must not keep a stopped verdict -- silenced alerts -- standing
# while the car drives off.
PRESS_HOLD_MAX_S = 5.0


class ImuUnavailable(RuntimeError):
    """Raised with the wire or the address to check."""


# --- thresholds -----------------------------------------------------------

@dataclass(frozen=True)
class StandstillConfig:
    # [CALIBRATION NEEDED] -- see the module docstring. Both about ten
    # times the bench noise floor measured 2026-10-22.
    vibration_g: float = 0.02
    rotation_dps: float = 1.0
    # Long enough to hold about a hundred samples at 100 Hz; the
    # statistics need that many to be steady. An engineering choice.
    window_seconds: float = 1.0
    # How long it must stay quiet before the monitor rests. Longer than a
    # gear change or a pause while creeping in traffic; short enough that
    # the rest starts early in a red light. An engineering choice for this
    # rig, not from the literature: [CITATION NEEDED] if it ever has to be
    # defended as more than that.
    stop_seconds: float = 3.0
    # Calibration (the calibrate button, car stopped, engine running):
    # each threshold becomes rest_margin times the median measured at
    # rest, never lower than the two values above. A rest reading above
    # the max_* values is refused as "the car was moving", and the old
    # thresholds stay. All three are [CALIBRATION NEEDED] like the rest:
    # the margin is a guess at how much a road adds to an idling engine,
    # and the ceilings are five times the defaults.
    rest_margin: float = 2.0
    max_rest_vibration_g: float = 0.1
    max_rest_rotation_dps: float = 5.0


# --- the decision, with no hardware in it --------------------------------

class StandstillDetector:
    """Feed it samples; read ``stationary``. Pure logic, testable anywhere.

    Each sample is ``(t, ax, ay, az, gx, gy, gz)``: seconds, g, dps.
    """

    # How often the window is re-scored. Every sample would cost a hundred
    # passes a second over the window for no better answer.
    EVAL_SECONDS = 0.1
    # A window holding less than this share of window_seconds is not
    # judged; the vehicle counts as moving until it is.
    MIN_FILL = 0.8

    def __init__(self, cfg: StandstillConfig | None = None) -> None:
        self.cfg = cfg or StandstillConfig()
        self._buf: deque[tuple[float, ...]] = deque()
        self._last_eval: float | None = None
        self._quiet_since: float | None = None
        self.stationary = False
        self.vibration_g = 0.0
        self.rotation_dps = 0.0
        # How many times the window has been scored on a full window. A
        # rest capture takes one reading per score, not per sample.
        self.scored = 0
        # A button press shakes the case (see hold_until). Until this time
        # the verdict is frozen; after it, until a window of post-hold
        # samples has filled, it stays frozen too.
        self._hold_until = -math.inf
        self._frozen = False

    def hold_until(self, t: float) -> None:
        """Freeze the verdict, and the quiet timer, until ``t``.

        A hand on the buttons shakes the case far more than an idling
        engine does, so a press at a red light would otherwise read as the
        vehicle moving off. The samples taken during the hold are thrown
        away, and the verdict then waits for a window's worth of samples
        taken after it. That second half matters: this detector reads a
        part-filled window as moving (MIN_FILL), so a hold that only
        dropped samples would flip a stopped car to moving the moment it
        ended. The latest call wins: a press holds until its release, and
        the release sets the end.
        """
        self._hold_until = float(t)

    @property
    def held(self) -> bool:
        """The verdict is frozen: a hold, or the refill after one."""
        return self._frozen

    def update(self, sample: tuple[float, ...]) -> bool:
        t = sample[0]
        if t < self._hold_until:
            if not self._frozen:
                self._frozen = True
            self._buf.clear()
            self._last_eval = None
            return self.stationary
        self._buf.append(sample)
        while self._buf and t - self._buf[0][0] > self.cfg.window_seconds:
            self._buf.popleft()
        if self._last_eval is None or t - self._last_eval >= self.EVAL_SECONDS:
            self._last_eval = t
            self._evaluate(t)
        return self.stationary

    def _evaluate(self, t: float) -> None:
        span = self._buf[-1][0] - self._buf[0][0] if self._buf else 0.0
        if len(self._buf) < 3 or span < self.MIN_FILL * self.cfg.window_seconds:
            if self._frozen:
                # Refilling after a hold: the frozen verdict stands.
                return
            self._quiet_since = None
            self.stationary = False
            return
        self._frozen = False
        self.vibration_g = _spread(self._buf, (1, 2, 3))
        self.rotation_dps = _spread(self._buf, (4, 5, 6))
        self.scored += 1
        quiet = (self.vibration_g < self.cfg.vibration_g
                 and self.rotation_dps < self.cfg.rotation_dps)
        if not quiet:
            self._quiet_since = None
            self.stationary = False
            return
        if self._quiet_since is None:
            self._quiet_since = t
        self.stationary = t - self._quiet_since >= self.cfg.stop_seconds

    def reset(self) -> None:
        self._buf.clear()
        self._last_eval = None
        self._quiet_since = None
        self.stationary = False
        self.vibration_g = 0.0
        self.rotation_dps = 0.0
        self._hold_until = -math.inf
        self._frozen = False


# --- the vehicle's state ---------------------------------------------------

# A stop this long is a break: PERCLOS starts afresh and the IR LEDs look
# again. The PERCLOS window's own length (60 s, DrowsinessConfig), so a
# break clears exactly the history a stop of that length would have
# displaced had the window kept running.
BREAK_S = 60.0

MOVING, STOPPED, BREAK = "moving", "stopped", "break"


class VehicleState:
    """Moving, Stopped or Break, from the standstill verdict. Pure logic.

    Stopped is entered with the verdict (3 s quiet, StandstillDetector);
    Break once a stop has lasted ``break_seconds``; Moving the moment the
    verdict goes. ``moved_at`` is the last Stopped/Break -> Moving
    transition -- the alert policy holds DOUBLE for 3 s after it -- and
    None until the first stop ends: a run that starts moving has not
    pulled away from anything.

    An IMU switched off from the menu, or one that failed, feeds False
    here, so the vehicle counts as Moving and every alert is live.
    """

    def __init__(self, break_seconds: float = BREAK_S) -> None:
        self.break_seconds = float(break_seconds)
        self.state = MOVING
        self.moved_at: float | None = None
        self._stopped_at: float | None = None

    def update(self, stationary: bool, now: float) -> str | None:
        """Feed the frame's verdict. Returns the state entered, if any."""
        if stationary:
            if self.state == MOVING:
                self.state, self._stopped_at = STOPPED, now
                return STOPPED
            if (self.state == STOPPED
                    and now - self._stopped_at >= self.break_seconds):
                self.state = BREAK
                return BREAK
            return None
        if self.state != MOVING:
            self.state, self.moved_at, self._stopped_at = MOVING, now, None
            return MOVING
        return None

    @property
    def moving(self) -> bool:
        return self.state == MOVING

    def since_moving(self, now: float) -> float | None:
        return None if self.moved_at is None else now - self.moved_at

    def stopped_for(self, now: float) -> float:
        return 0.0 if self._stopped_at is None else now - self._stopped_at


def thresholds_from_rest(base: StandstillConfig, vibration: list[float],
                         rotation: list[float]) -> tuple[StandstillConfig, dict]:
    """New thresholds from readings taken at rest, and what was decided.

    ``base`` supplies the floors and the margin -- pass the configured
    thresholds, not ones an earlier calibration already raised, or each
    calibration would ratchet them up. Returns ``base`` itself when the
    readings are refused.
    """
    report: dict = {"samples": len(vibration)}
    # Five readings is half a second of scores; fewer means the capture
    # ran before the window had filled.
    if len(vibration) < 5 or len(rotation) < 5:
        report.update(accepted=False, why="too few IMU readings")
        return base, report
    rest_v = _median(vibration)
    rest_r = _median(rotation)
    report.update(rest_vibration_g=round(rest_v, 5),
                  rest_rotation_dps=round(rest_r, 4))
    if (rest_v > base.max_rest_vibration_g
            or rest_r > base.max_rest_rotation_dps):
        report.update(accepted=False, why="too much motion for a stopped car")
        return base, report
    cfg = replace(base,
                  vibration_g=max(base.vibration_g, base.rest_margin * rest_v),
                  rotation_dps=max(base.rotation_dps,
                                   base.rest_margin * rest_r))
    report.update(accepted=True, vibration_g=round(cfg.vibration_g, 5),
                  rotation_dps=round(cfg.rotation_dps, 4))
    return cfg, report


def save_thresholds(path, cfg: StandstillConfig, report: dict) -> None:
    """Keep an accepted calibration's thresholds across restarts.

    Written to a temporary file and moved into place, so a power cut
    leaves the old file or the new one, never half of one. Raises OSError
    for the caller to print.
    """
    from pathlib import Path
    path = Path(path)
    doc = {"vibration_g": cfg.vibration_g, "rotation_dps": cfg.rotation_dps,
           "saved_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
           "report": report}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def load_thresholds(path, base: StandstillConfig) -> tuple[StandstillConfig, str]:
    """The saved thresholds on top of ``base``, or ``base`` and why not.

    Never raises: a corrupt file must not stop the monitor starting. The
    configured values stay the floor, and a value larger than any accepted
    calibration could have produced (``rest_margin`` times the ceilings)
    is refused -- a threshold that high would rest the alerts while
    driving, which is the one failure this module exists to prevent.
    """
    from pathlib import Path
    path = Path(path)
    if not path.is_file():
        return base, "none saved"
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        vib = float(doc["vibration_g"])
        rot = float(doc["rotation_dps"])
    except Exception as exc:
        return base, f"{path.name} unreadable ({type(exc).__name__}) -- ignored"
    top_v = base.rest_margin * base.max_rest_vibration_g
    top_r = base.rest_margin * base.max_rest_rotation_dps
    if not (math.isfinite(vib) and math.isfinite(rot)
            and 0.0 < vib <= top_v and 0.0 < rot <= top_r):
        return base, (f"{path.name} out of range ({vib:g} g, {rot:g} dps) "
                      "-- ignored")
    cfg = replace(base, vibration_g=max(base.vibration_g, vib),
                  rotation_dps=max(base.rotation_dps, rot))
    return cfg, f"loaded from {path.name}"


def _median(values: list[float]) -> float:
    s = sorted(values)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def _spread(buf, cols: tuple[int, ...]) -> float:
    """sqrt of the summed per-axis variances over ``buf``."""
    n = len(buf)
    total = 0.0
    for c in cols:
        mean = sum(s[c] for s in buf) / n
        total += sum((s[c] - mean) ** 2 for s in buf) / n
    return math.sqrt(total)


# --- the part -------------------------------------------------------------
#
# The same minimal driver as tools/pi/check_imu.py, which stays standalone
# so it runs on a bare Lite image with nothing installed. Every transfer
# goes through I2C_RDWR, so the address travels inside each message and
# nothing depends on smbus.

_I2C_RDWR = 0x0707
_CHIP_ID, _PMU_STATUS = 0x00, 0x03
_DATA_GYR = 0x0C          # GYR_X_L; 12 bytes of gyro then accel, autoincrement
_CMD = 0x7E
_CMD_SOFTRESET, _CMD_ACC_NORMAL, _CMD_GYR_NORMAL = 0xB6, 0x11, 0x15
_EXPECT_CHIP_ID = 0xD1
# Power-on default ranges: accel +/-2 g, gyro +/-2000 dps, 16-bit signed,
# both at 100 Hz.
_ACC_LSB_PER_G = 32768.0 / 2.0
_GYR_LSB_PER_DPS = 32768.0 / 2000.0


class _Msg(ctypes.Structure):
    _fields_ = [("addr", ctypes.c_uint16), ("flags", ctypes.c_uint16),
                ("len", ctypes.c_uint16),
                ("buf", ctypes.POINTER(ctypes.c_uint8))]


class _Data(ctypes.Structure):
    _fields_ = [("msgs", ctypes.POINTER(_Msg)), ("nmsgs", ctypes.c_uint32)]


class Bmi160:
    def __init__(self, bus: str = "/dev/i2c-1", addr: int = 0x69) -> None:
        try:
            if fcntl is None:
                raise OSError("no I2C on this platform")
            self.fd = os.open(bus, os.O_RDWR)
        except OSError as exc:
            raise ImuUnavailable(
                f"cannot open {bus}: {exc}\n"
                "  - is I2C enabled?   grep dtparam=i2c /boot/firmware/config.txt\n"
                "  - are you in the i2c group?   id -nG"
            ) from exc
        self.bus, self.addr = bus, addr

    def _xfer(self, msgs, n: int) -> None:
        fcntl.ioctl(self.fd, _I2C_RDWR, _Data(msgs, n))

    def read(self, reg: int, n: int = 1) -> bytes:
        out = (ctypes.c_uint8 * 1)(reg)
        buf = (ctypes.c_uint8 * n)()
        cast, p8 = ctypes.cast, ctypes.POINTER(ctypes.c_uint8)
        self._xfer((_Msg * 2)(
            _Msg(self.addr, 0, 1, cast(out, p8)),
            _Msg(self.addr, 1, n, cast(buf, p8)),
        ), 2)
        return bytes(buf)

    def write(self, reg: int, val: int) -> None:
        buf = (ctypes.c_uint8 * 2)(reg, val)
        self._xfer((_Msg * 1)(
            _Msg(self.addr, 0, 2,
                 ctypes.cast(buf, ctypes.POINTER(ctypes.c_uint8))),
        ), 1)

    def start(self) -> None:
        """Reset, wake both sensors, and prove they are awake."""
        try:
            cid = self.read(_CHIP_ID)[0]
        except OSError as exc:
            raise ImuUnavailable(
                f"nothing answered at 0x{self.addr:02x} on {self.bus}: {exc}\n"
                "  - check VIN, GND, SDA and SCL\n"
                "  - python3 tools/pi/check_imu.py for the full bring-up"
            ) from exc
        if cid != _EXPECT_CHIP_ID:
            raise ImuUnavailable(
                f"CHIP_ID = 0x{cid:02x}, expected 0x{_EXPECT_CHIP_ID:02x} -- "
                f"something answers at 0x{self.addr:02x}, but not a BMI160")
        self.write(_CMD, _CMD_SOFTRESET)
        time.sleep(0.10)
        self.write(_CMD, _CMD_ACC_NORMAL)
        time.sleep(0.10)
        self.write(_CMD, _CMD_GYR_NORMAL)
        time.sleep(0.15)        # gyro start-up is ~80 ms and must not be rushed
        pmu = self.read(_PMU_STATUS)[0]
        if (pmu >> 4) & 0x03 != 1 or (pmu >> 2) & 0x03 != 1:
            raise ImuUnavailable(
                f"PMU_STATUS 0x{pmu:02x}: accel or gyro not in normal mode. "
                "It would answer every read and return zeros.")

    def sample(self) -> tuple[float, ...]:
        """One burst read: ax, ay, az in g and gx, gy, gz in dps."""
        d = self.read(_DATA_GYR, 12)
        gx, gy, gz = (_s16(d[i], d[i + 1]) / _GYR_LSB_PER_DPS for i in (0, 2, 4))
        ax, ay, az = (_s16(d[i], d[i + 1]) / _ACC_LSB_PER_G for i in (6, 8, 10))
        return ax, ay, az, gx, gy, gz

    def close(self) -> None:
        try:
            os.close(self.fd)
        except OSError:
            pass


def _s16(lo: int, hi: int) -> int:
    v = lo | (hi << 8)
    return v - 65536 if v & 0x8000 else v


# --- the seam the pipeline calls -------------------------------------------

class MotionMonitor:
    """Samples the IMU at its 100 Hz on a thread of its own.

    ``stationary``, ``vibration_g`` and ``rotation_dps`` are plain reads,
    so the inference loop never waits on the I2C bus, which it shares with
    the OLED. After an I2C error the part is given up for the run: printed
    once, and ``stationary`` stays False, so the monitor alerts as if no
    IMU were fitted rather than resting on a dead sensor's silence.
    """

    SAMPLE_SECONDS = 0.01

    def __init__(self, bus: str = "/dev/i2c-1", addr: int = 0x69,
                 cfg: StandstillConfig | None = None) -> None:
        self._dev = Bmi160(bus=bus, addr=addr)
        try:
            self._dev.start()
        except Exception:
            self._dev.close()
            raise
        self.bus, self.addr = bus, addr
        self._det = StandstillDetector(cfg)
        # The thresholds as configured; calibrations start from these.
        self.base_cfg = self._det.cfg
        self.failed = False
        # (vibration_g, rotation_dps) per score while a rest capture runs.
        self._capture: list[tuple[float, float]] | None = None
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, name="imu",
                                        daemon=True)
        self._thread.start()

    @property
    def stationary(self) -> bool:
        return self._det.stationary and not self.failed

    @property
    def vibration_g(self) -> float:
        return self._det.vibration_g

    @property
    def rotation_dps(self) -> float:
        return self._det.rotation_dps

    @property
    def cfg(self) -> StandstillConfig:
        return self._det.cfg

    def hold_until(self, t: float) -> None:
        """Freeze the verdict until ``t`` (a button press; see
        StandstillDetector.hold_until). Safe from any thread: one float
        assignment the sampling thread reads per sample."""
        self._det.hold_until(t)

    def start_rest_capture(self) -> None:
        """Begin recording the rest level. The car must be stopped."""
        self._capture = []

    def use_thresholds(self, cfg: StandstillConfig) -> None:
        """Thresholds from a saved calibration (load_thresholds). The
        configured ones stay ``base_cfg``, the floor the next calibration
        starts from."""
        self._det.cfg = cfg

    def cancel_rest_capture(self) -> None:
        """Drop a rest capture without using it (the vehicle moved)."""
        self._capture = None

    def finish_rest_capture(self) -> dict:
        """Set the thresholds from what was recorded; say what happened."""
        rows, self._capture = self._capture or [], None
        cfg, report = thresholds_from_rest(self.base_cfg,
                                           [v for v, _ in rows],
                                           [r for _, r in rows])
        # One attribute swap; the sampling thread reads cfg per score.
        self._det.cfg = cfg
        return report

    def describe(self) -> str:
        c = self.cfg
        return (f"BMI160 at 0x{self.addr:02x} on {self.bus}; at rest under "
                f"{c.vibration_g:g} g vibration and {c.rotation_dps:g} dps "
                f"rotation for {c.stop_seconds:g} s [CALIBRATION NEEDED]")

    def _loop(self) -> None:
        nxt = time.monotonic()
        while not self._stop.is_set():
            try:
                s = self._dev.sample()
            except OSError as exc:
                print(f"imu: I2C read failed ({exc}) -- standstill detection "
                      "is off for the rest of this run; alerts stay on")
                self.failed = True
                return
            scored = self._det.scored
            self._det.update((time.monotonic(),) + s)
            capture = self._capture
            if capture is not None and self._det.scored != scored:
                capture.append((self._det.vibration_g, self._det.rotation_dps))
            nxt += self.SAMPLE_SECONDS
            delay = nxt - time.monotonic()
            if delay > 0:
                self._stop.wait(delay)
            else:
                # Fell behind (the bus was busy with an OLED frame); do not
                # try to catch up with a burst.
                nxt = time.monotonic()

    def close(self) -> None:
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._dev.close()


def open_imu(bus: str = "/dev/i2c-1", addr: int = 0x69,
             cfg: StandstillConfig | None = None) -> MotionMonitor:
    return MotionMonitor(bus=bus, addr=addr, cfg=cfg)


# --- bring-up helpers ---------------------------------------------------

def main() -> None:
    base = StandstillConfig()
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--watch", action="store_true",
                    help="print both numbers and the verdict once a second")
    ap.add_argument("--bus", default="/dev/i2c-1")
    ap.add_argument("--addr", type=lambda s: int(s, 0), default=0x69)
    ap.add_argument("--vibration-g", type=float, default=base.vibration_g)
    ap.add_argument("--rotation-dps", type=float, default=base.rotation_dps)
    ap.add_argument("--stop-seconds", type=float, default=base.stop_seconds)
    ap.add_argument("--seconds", type=float, default=None,
                    help="stop after this long (default: until ctrl-C)")
    args = ap.parse_args()
    if not args.watch:
        ap.error("pass --watch")

    cfg = StandstillConfig(vibration_g=args.vibration_g,
                           rotation_dps=args.rotation_dps,
                           stop_seconds=args.stop_seconds)
    mon = open_imu(bus=args.bus, addr=args.addr, cfg=cfg)
    print(f"imu: {mon.describe()}")
    print("   t   vibration_g  rotation_dps  verdict", flush=True)
    t0 = time.monotonic()
    try:
        while args.seconds is None or time.monotonic() - t0 < args.seconds:
            time.sleep(1.0)
            print(f"{time.monotonic() - t0:5.0f}   {mon.vibration_g:9.4f}   "
                  f"{mon.rotation_dps:10.3f}    "
                  f"{'STATIONARY' if mon.stationary else 'moving'}",
                  flush=True)
            if mon.failed:
                break
    except KeyboardInterrupt:
        pass
    finally:
        mon.close()


if __name__ == "__main__":
    main()
