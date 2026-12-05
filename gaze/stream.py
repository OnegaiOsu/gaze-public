"""MJPEG preview server -- how you see the HUD on a headless board.

The Pi 5 is being migrated to Raspberry Pi OS Lite, so ``cv2.imshow`` has
no window server to draw into and there is no desktop to VNC to. This
module publishes the same HUD frames over HTTP as motion-JPEG, and the
development machine views them through an SSH tunnel::

    # on the Pi
    python -m gaze.live --no-display --stream

    # on the laptop
    ssh -L 8090:127.0.0.1:8090 thesis@thesis.local
    # then open http://localhost:8090

Why MJPEG and not the alternatives:

* **X11 forwarding** ships every frame uncompressed. 640x360 BGR at
  10 fps is ~66 Mbit/s over a link that is also carrying the shell. It
  works on a desk and collapses anywhere else.
* **VNC** needs the desktop session this migration is removing.
* **``rpicam-vid`` piped over TCP** streams the *camera*, not the HUD --
  no landmarks, no zone panel, no alerts, which is precisely the part
  worth looking at.

MJPEG costs one ``cv2.imencode`` per delivered frame and nothing at all
when no browser is attached.

**This server binds to 127.0.0.1 by default**, so the stream is reachable
only through an SSH tunnel and never appears on the cabin network. That
default is deliberate and should survive into the pilot: the frames are a
driver's face, and 3.6.5 promises they are not transmitted anywhere.
``--stream-host 0.0.0.0`` exists for a lab bench, where it is an explicit
choice rather than an accident.

**Benchmark hygiene:** a JPEG encode of a 640x360 frame is a few
milliseconds, paid only while a viewer is attached. Any number that goes
into the thesis is taken with the stream off.

**The web console** (``gaze/web.py``) reads the monitor through this same
loopback server: ``/status.json`` is the state live.py hands to
:meth:`MjpegServer.set_status`, and ``/stream.mjpg`` the HUD. A server
made with ``frames=False`` -- ``--web`` without ``--stream`` or
``--web-frames`` -- answers the status and refuses the frames, so no
face is encoded at all.
"""

from __future__ import annotations

import json
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np

_BOUNDARY = "gazeframe"

_PAGE = """<!doctype html>
<title>GAZE - live</title>
<style>
  body { margin:0; background:#111; color:#ddd;
         font:14px ui-monospace,SFMono-Regular,Menlo,monospace; }
  header { padding:8px 12px; }
  img { display:block; width:100%; height:auto; image-rendering:pixelated; }
</style>
<header>GAZE live &mdash; served from the Pi over your SSH tunnel</header>
<img src="/stream.mjpg" alt="live HUD">
"""


class MjpegServer:
    """Serves the most recent frame handed to :meth:`update` as MJPEG.

    Latest-frame-wins with no queue: a viewer on a slow link drops frames
    instead of applying backpressure to the capture loop. The inference
    path must never wait on a browser.

    JPEG encoding happens on the HTTP thread, not the caller's, so
    :meth:`update` costs one reference assignment and a notify.

    The frame is kept by reference, not copied. Both capture backends
    (``cv2.VideoCapture`` and ``Picamera2Capture``) hand out a freshly
    allocated array per ``read()``, so the encoder is never reading a
    buffer the capture loop is overwriting. A backend that recycles one
    buffer would need a copy here.
    """

    def __init__(self, host: str = "127.0.0.1", port: int = 8090,
                 quality: int = 70, max_fps: float = 10.0,
                 frames: bool = True) -> None:
        self.host, self.port = host, int(port)
        self.quality = int(quality)
        self.min_interval = 1.0 / max_fps if max_fps > 0 else 0.0
        # False: /status.json only. The HUD is then never wanted, so live.py
        # never draws it and no frame of a face leaves the loop.
        self.frames = bool(frames)
        self._cond = threading.Condition()
        self._frame: np.ndarray | None = None
        self._seq = 0
        self._last_accept = 0.0
        self._enc_seq = -1
        self._enc: bytes | None = None
        self._enc_lock = threading.Lock()
        self._clients = 0
        self._snapshot_at = -1e9
        # Replaced whole, never edited, so the HTTP thread can read it
        # without a lock.
        self._status: dict = {}
        self._closing = False
        self._httpd: ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None

    # -- producer side ---------------------------------------------------

    def update(self, frame_bgr: np.ndarray) -> None:
        """Offer a frame. Cheap, non-blocking, safe to call every
        iteration -- frames arriving faster than ``max_fps`` are dropped
        here rather than encoded and then thrown away."""
        now = time.monotonic()
        if self.min_interval and (now - self._last_accept) < self.min_interval:
            return
        self._last_accept = now
        with self._cond:
            self._frame = frame_bgr
            self._seq += 1
            self._cond.notify_all()

    @property
    def clients(self) -> int:
        return self._clients

    @property
    def wanted(self) -> bool:
        """Whether a frame handed in now would be looked at: a viewer is
        attached, or a snapshot was asked for in the last few seconds.
        live.py draws the HUD only then."""
        return self.frames and (
            self._clients > 0 or time.monotonic() - self._snapshot_at < 3.0)

    def set_status(self, status: dict) -> None:
        """The monitor's state for ``/status.json``. Pass a new dict each
        time; it is kept by reference and serialised on request."""
        self._status = status

    # -- consumer side ---------------------------------------------------

    def _wait_for(self, last_seq: int, timeout: float = 2.0):
        with self._cond:
            if self._seq == last_seq:
                self._cond.wait(timeout)
            return self._seq, self._frame

    def _encoded(self, seq: int, frame: np.ndarray) -> bytes | None:
        """Encode once per sequence number, shared across viewers."""
        with self._enc_lock:
            if seq == self._enc_seq and self._enc is not None:
                return self._enc
            ok, buf = cv2.imencode(
                ".jpg", frame,
                [int(cv2.IMWRITE_JPEG_QUALITY), self.quality])
            if not ok:
                return None
            self._enc_seq, self._enc = seq, buf.tobytes()
            return self._enc

    # -- lifecycle -------------------------------------------------------

    def start(self) -> None:
        self._closing = False
        server = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_args) -> None:
                pass  # one line per frame is not logging, it is noise

            def _page(self) -> None:
                body = _PAGE.encode()
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def _status(self) -> None:
                body = json.dumps(server._status).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(body)

            def _snapshot(self) -> None:
                server._snapshot_at = time.monotonic()
                seq, frame = server._seq, server._frame
                if frame is None:
                    self.send_error(503, "no frame yet")
                    return
                jpg = server._encoded(seq, frame)
                if jpg is None:
                    self.send_error(500, "encode failed")
                    return
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(jpg)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(jpg)

            def _stream(self) -> None:
                self.send_response(200)
                self.send_header(
                    "Content-Type",
                    "multipart/x-mixed-replace; boundary=" + _BOUNDARY)
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                server._clients += 1
                last = -1
                try:
                    while not server._closing:
                        seq, frame = server._wait_for(last)
                        if frame is None:
                            continue
                        # If nothing new arrived within the wait, resend
                        # the last frame anyway. A write is the only way
                        # to find out the viewer has gone: without it a
                        # closed tab leaves this thread parked forever on
                        # a stalled pipeline, still counted as a client.
                        last = seq
                        jpg = server._encoded(seq, frame)
                        if jpg is None:
                            continue
                        head = (
                            "--" + _BOUNDARY + "\r\n"
                            "Content-Type: image/jpeg\r\n"
                            "Content-Length: " + str(len(jpg)) + "\r\n\r\n"
                        )
                        self.wfile.write(head.encode())
                        self.wfile.write(jpg)
                        self.wfile.write(b"\r\n")
                except OSError:
                    # The viewer closed the tab. Which errno that raises
                    # is platform-specific -- BrokenPipe on Linux,
                    # WinError 10053 (ConnectionAborted) on Windows -- and
                    # naming a subset lets socketserver print a traceback
                    # for a browser tab closing, which is not an error.
                    pass
                finally:
                    server._clients -= 1
                    # Do not go back and wait for another request on this
                    # socket: the viewer has gone, and the recv that
                    # follows raises inside http.server, which prints a
                    # traceback every time somebody closes a browser tab.
                    self.close_connection = True

            def do_GET(self) -> None:  # noqa: N802 (http.server's name)
                if self.path.startswith("/status.json"):
                    self._status()
                elif not server.frames:
                    self.send_error(404, "frames are off (--web-frames)")
                elif self.path in ("/", "/index.html"):
                    self._page()
                elif self.path.startswith("/stream.mjpg"):
                    self._stream()
                elif self.path.startswith("/snapshot.jpg"):
                    self._snapshot()
                else:
                    self.send_error(404)

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self._httpd.daemon_threads = True
        self._thread = threading.Thread(
            target=self._httpd.serve_forever, name="mjpeg", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._closing = True
        with self._cond:
            self._cond.notify_all()  # wake streaming threads so they exit
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        with self._cond:
            self._cond.notify_all()

    def __enter__(self) -> "MjpegServer":
        self.start()
        return self

    def __exit__(self, *_exc) -> None:
        self.stop()

    def url_hint(self) -> str:
        """The line a headless user needs, printed at startup."""
        if self.host in ("127.0.0.1", "localhost"):
            return (f"stream: http://localhost:{self.port}  "
                    f"(tunnel first: "
                    f"ssh -L {self.port}:127.0.0.1:{self.port} <user>@<host>)")
        return (f"stream: http://<this-board>:{self.port}  "
                f"[bound to {self.host} -- reachable from the network]")
