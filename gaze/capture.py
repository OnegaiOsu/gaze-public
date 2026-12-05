"""Camera acquisition, abstracted over two incompatible backends.

THESIS-27: ``cv2.VideoCapture`` cannot open a CSI Camera Module on the
current libcamera stack -- there is no V4L2 node it can usefully read
frames from (``/dev/video0`` carries raw Bayer, not decoded frames). The
supported path for a CSI camera is ``picamera2``, which is apt-only (its
libcamera bindings are not on PyPI) and configured before the stream
starts rather than after, unlike ``cv2.VideoCapture``.

Both ``gaze/live.py`` and ``tools/bench_pi.py`` only ever call four
methods on whatever ``cv2.VideoCapture`` gives them: ``isOpened``,
``set``, ``get``, ``read`` and ``release``. ``open_capture`` below
returns either a real ``cv2.VideoCapture`` (unchanged behaviour for a USB
webcam) or ``Picamera2Capture``, which duck-types the same four methods
so nothing downstream has to branch on which backend it got.

Verified on a Pi 5 with a live Camera Module 3 NoIR on 2026-09-01. The
pixel-format choice below is no longer just the manual's word: forcing
``ColourGains`` with AWB off showed a red cast brightening index 2 and a
blue cast brightening index 0, so the array really is (B, G, R). See
``tools/pi/check_byteorder.py``, which reproduces it.
"""

from __future__ import annotations

import sys
from typing import Any

import cv2
import numpy as np


def _v4l2_backend() -> int:
    """Pick a cv2.VideoCapture backend the host actually has.

    ``cv2.CAP_DSHOW`` is DirectShow - Windows only. Requesting it on Linux
    leaves the capture unopened. ``CAP_ANY`` lets OpenCV choose (V4L2 on
    Linux, including the Pi, for a USB webcam).
    """
    return cv2.CAP_DSHOW if sys.platform == "win32" else cv2.CAP_ANY


def _fourcc(a: str) -> int:
    """Pack four characters into the integer cv2 wants.

    Spelled out rather than calling ``cv2.VideoWriter_fourcc``, which has
    moved between OpenCV versions and is a writer API being borrowed for a
    capture property anyway.
    """
    return ord(a[0]) | ord(a[1]) << 8 | ord(a[2]) << 16 | ord(a[3]) << 24


def fourcc_name(code: float) -> str:
    """Decode a FOURCC back to its four characters, for reporting."""
    n = int(code)
    if not n:
        return "?"
    chars = "".join(chr((n >> (8 * i)) & 0xFF) for i in range(4))
    return chars if chars.isprintable() else f"0x{n:08x}"


def _open_v4l2(camera: int, width: int, height: int, fps: float,
               mjpg: bool) -> Any:
    """Open a USB/V4L2 camera, optionally asking for MJPG first.

    THE FPS TRAP: most UVC webcams offer both YUYV (uncompressed) and
    MJPG, and OpenCV takes YUYV unless told otherwise. Uncompressed frames
    saturate USB bandwidth, so the camera answers by dropping the frame
    rate -- often to 10-15 fps at the size we ask for -- and reports no
    error at all. FACTS.md puts the drowsiness floor at one sample per
    blink_min_seconds, about 16.7 fps. Below it a single frame outlasts
    the blink debounce, so one frame of eyelid noise scores as a blink,
    and closures are timed only to the nearest frame against the 0.4 s
    long-closure edge. So a silent YUYV fallback does not look like a
    bug, it looks like the detector being bad.

    Order matters: FOURCC before the size and rate, or the driver applies
    it to the old format and re-negotiates.
    """
    cap = cv2.VideoCapture(camera, _v4l2_backend())
    if mjpg:
        cap.set(cv2.CAP_PROP_FOURCC, _fourcc("MJPG"))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    return cap


def _is_csi(info: dict) -> bool:
    """True for a camera on the CSI bus, false for a USB webcam.

    MEASURED 2026-09-16, the hard way. libcamera enumerates UVC webcams as
    well as CSI sensors, so "libcamera reports a camera" is NOT the same
    claim as "a CSI camera is attached". A Logitech C922 plugged in for a
    demo was therefore routed to picamera2, which died on the first
    Pi-specific control -- "Control FrameDurationLimits is not advertised
    by libcamera" -- and systemd restarted it into a crash loop.

    The ids separate them where it matters: a CSI sensor hangs off an I2C
    node, a webcam off a USB one::

        CSI:  /base/axi/pcie@.../i2c@88000/imx708@1a
        UVC:  /base/axi/pcie@.../usb@300000-1:1.0-046d:085c
    """
    return "usb@" not in str(info.get("Id", "")).lower()


def _picamera2_available() -> bool:
    """True if picamera2 is importable AND libcamera reports an attached
    CSI camera. Every part of that matters: picamera2 is importable on a
    Pi even with no camera plugged in, it is never importable off a Pi at
    all (it needs apt's system packages -- pip alone cannot provide it),
    and a camera it *can* see may still be a USB one that belongs on the
    V4L2 path."""
    try:
        from picamera2 import Picamera2
    except ImportError:
        return False
    try:
        return any(_is_csi(c) for c in Picamera2.global_camera_info())
    except Exception:
        # libcamera present but unhappy (no camera, permissions, a
        # process already holding it) -- fall back rather than crash.
        return False


def _resolve_backend(requested: str) -> str:
    if requested != "auto":
        return requested
    if sys.platform == "win32":
        return "v4l2"
    return "picamera2" if _picamera2_available() else "v4l2"


def _widest_sensor_mode(picam2: Any) -> dict | None:
    """Pick the sensor mode that reads the WHOLE array, fastest first.

    Left to itself, picamera2 chooses a sensor mode from the size of the
    stream you asked for -- and for a small stream on an imx708 it picks
    1536x864, which the mode list marks as a (768,432)/3072x1728 crop of
    the 4608x2592 array. Measured on the board 2026-09-01: that is 67% of
    the width, 45% of the area, thrown away before we ever see a pixel.

    In a cabin the field of view IS the requirement -- a narrow one loses
    the driver's head the moment they lean or turn, which shows up as
    "NO FACE" rather than as an obviously wrong image. Full FOV cost
    nothing measurable: 640x360 output held 30.0 fps either way, because
    the ISP does the downscale regardless of which mode feeds it.

    Chooses by crop area rather than by hardcoding 2304x1296, so a
    different camera module still gets its widest mode.
    """
    try:
        modes = picam2.sensor_modes
    except Exception:
        return None
    if not modes:
        return None

    def crop_area(m: dict) -> int:
        c = m.get("crop_limits")
        return (c[2] * c[3]) if c else 0

    widest = max((crop_area(m) for m in modes), default=0)
    if widest <= 0:
        return None
    # Among the full-array modes take the highest frame rate, which is
    # also the smallest readout -- we downscale to 640x360 anyway, so
    # extra sensor pixels buy nothing and cost frame rate and heat.
    full = [m for m in modes if crop_area(m) == widest]
    best = max(full, key=lambda m: m.get("fps", 0.0))
    return {"output_size": best["size"], "bit_depth": best["bit_depth"]}


class Picamera2Capture:
    """Duck-types the slice of cv2.VideoCapture's interface that live.py
    and bench_pi.py actually call, backed by picamera2 for a CSI camera.

    Resolution and frame rate are fixed at construction -- picamera2
    configures a stream before ``start()``, unlike cv2.VideoCapture where
    ``set()`` can be called any time. ``set()`` is therefore a no-op that
    reports success, and ``get()`` echoes back what was requested rather
    than reading a live property.
    """

    def __init__(self, width: int, height: int, fps: float,
                 camera_num: int = 0, rotate: int = 0,
                 full_fov: bool = True) -> None:
        from picamera2 import Picamera2  # deferred: apt-only, Pi-only

        if rotate not in (0, 90, 180, 270):
            raise ValueError(f"rotate must be 0/90/180/270, got {rotate}")

        # Say it here, in one line, rather than let libcamera say it four
        # frames later as "Control FrameDurationLimits is not advertised".
        # That message names a control nobody asked for and gives no hint
        # that the real mistake was pointing the CSI backend at a webcam.
        infos = Picamera2.global_camera_info()
        if camera_num < len(infos) and not _is_csi(infos[camera_num]):
            model = infos[camera_num].get("Model", "?")
            raise RuntimeError(
                f"camera {camera_num} is {model!r}, a USB camera -- the "
                "picamera2 backend only drives CSI sensors.\n"
                "  Use --camera-backend v4l2 for this camera. libcamera "
                "lists USB cameras too,\n"
                "  which is why 'auto' used to get this wrong.")

        self._picam2 = Picamera2(camera_num=camera_num)
        # Picamera2 manual sec. 4.2.2.2: format name "RGB888" stores each
        # pixel as (B, G, R) in memory -- i.e. it IS the OpenCV-compatible
        # order -- and "BGR888" stores (R, G, B). This is not a typo; it
        # is libcamera's naming, inherited unchanged by picamera2. Do not
        # swap this to "BGR888" because the name looks backwards -- it is
        # backwards on purpose. If the HUD shows a magenta/blue cast on
        # real hardware, that is the thing to re-check first, but per the
        # manual this is the correct choice.
        # A 180 deg mount is just hflip+vflip, which the ISP does for free
        # on the way out. 90/270 needs a real transpose, which libcamera's
        # Transform does not offer here, so those cost a cv2.rotate per
        # frame in read() -- ~0.2 ms at 640x360, but not nothing.
        kwargs = {}
        if rotate == 180:
            from libcamera import Transform
            kwargs["transform"] = Transform(hflip=1, vflip=1)
        if full_fov:
            mode = _widest_sensor_mode(self._picam2)
            if mode is not None:
                kwargs["sensor"] = mode
        config = self._picam2.create_video_configuration(
            main={"size": (int(width), int(height)), "format": "RGB888"},
            controls={"FrameRate": float(fps)},
            **kwargs,
        )
        self._picam2.configure(config)
        self._picam2.start()
        # Camera Module 3 has autofocus, but libcamera starts it in manual
        # mode at the tuning file's default lens position (1 m), so a face at
        # cabin range is soft. Continuous AF (the authors, 2026-10-20).
        # Fixed-focus sensors do not list AfMode, so they skip this.
        if "AfMode" in self._picam2.camera_controls:
            from libcamera import controls
            self._picam2.set_controls({"AfMode": controls.AfModeEnum.Continuous})
        self._rotate_cv = {90: cv2.ROTATE_90_CLOCKWISE,
                           270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(rotate)
        self._width, self._height, self._fps = int(width), int(height), float(fps)
        if self._rotate_cv is not None:      # a quarter turn swaps the axes
            self._width, self._height = self._height, self._width
        self._opened = True

    def isOpened(self) -> bool:  # noqa: N802 (matching cv2's method name)
        return self._opened

    def set(self, prop: int, value: float) -> bool:  # noqa: N802
        return True  # fixed at construction; nothing to reconfigure

    def get(self, prop: int) -> float:  # noqa: N802
        if prop == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self._width)
        if prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self._height)
        if prop == cv2.CAP_PROP_FPS:
            return float(self._fps)
        return 0.0

    def read(self) -> tuple[bool, np.ndarray | None]:
        if not self._opened:
            return False, None
        try:
            frame = self._picam2.capture_array()
        except Exception:
            return False, None
        if self._rotate_cv is not None:
            frame = cv2.rotate(frame, self._rotate_cv)
        return True, frame

    def release(self) -> None:
        if self._opened:
            self._picam2.stop()
            self._picam2.close()
            self._opened = False


def open_capture(camera: int, width: int, height: int, fps: float,
                  backend: str = "auto", rotate: int = 0,
                  full_fov: bool = True) -> Any:
    """Open a camera, USB or CSI, and return something that behaves like
    ``cv2.VideoCapture`` no matter which one it actually is.

    ``backend``: "auto" (default) picks CSI if picamera2 sees a camera
    attached, else falls back to the USB/V4L2 path -- this is what
    existing ``--camera 0`` calls on a laptop or a Pi with only a USB
    webcam keep doing, unchanged. "v4l2" and "picamera2" force one path;
    use "v4l2" to test a USB webcam on a Pi that also has a CSI camera
    attached, since auto would otherwise prefer the CSI one.
    """
    resolved = _resolve_backend(backend)
    if resolved == "picamera2":
        return Picamera2Capture(width, height, fps, camera_num=camera,
                                rotate=rotate, full_fov=full_fov)
    # Ask for MJPG, but prove it works before keeping it: a few cameras
    # (and DirectShow on Windows) accept the property and then deliver
    # nothing. A dead camera at a presentation is worse than a slow one.
    cap = _open_v4l2(camera, width, height, fps, mjpg=True)
    if cap.isOpened() and not cap.read()[0]:
        # Opened, but delivers nothing. That indicts MJPG, not the device
        # -- a few cameras (and DirectShow) accept the property and then
        # go quiet. A camera that never opened at all is a different
        # problem and retrying it only doubles the error spew; leave that
        # for the caller, which reports it properly.
        cap.release()
        cap = _open_v4l2(camera, width, height, fps, mjpg=False)
    return cap if rotate == 0 else _RotatedCapture(cap, rotate)


class _RotatedCapture:
    """Wraps a cv2.VideoCapture and rotates every frame on the way out.

    Only used for the USB/V4L2 path -- the CSI path does 180 deg in the
    ISP and handles 90/270 itself, so it never needs this.
    """

    _CODES = {90: cv2.ROTATE_90_CLOCKWISE,
              180: cv2.ROTATE_180,
              270: cv2.ROTATE_90_COUNTERCLOCKWISE}

    def __init__(self, cap: Any, rotate: int) -> None:
        if rotate not in self._CODES:
            raise ValueError(f"rotate must be 0/90/180/270, got {rotate}")
        self._cap, self._code = cap, self._CODES[rotate]
        self._swapped = rotate in (90, 270)

    def read(self) -> tuple[bool, np.ndarray | None]:
        ok, frame = self._cap.read()
        if not ok or frame is None:
            return ok, frame
        return True, cv2.rotate(frame, self._code)

    def get(self, prop: int) -> float:  # noqa: N802
        if self._swapped and prop == cv2.CAP_PROP_FRAME_WIDTH:
            return self._cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        if self._swapped and prop == cv2.CAP_PROP_FRAME_HEIGHT:
            return self._cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        return self._cap.get(prop)

    def __getattr__(self, name: str) -> Any:   # isOpened, set, release, ...
        return getattr(self._cap, name)
