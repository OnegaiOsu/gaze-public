"""The web console: live view, export and labels over the rig's own Wi-Fi.

A researcher in the car needs four things from the rig, and until now each
took an SSH session: whether it sees the driver, the run's files copied off,
which participant and phase a run was, and the Pi's clock against a real
one. This serves all four to a phone browser on the hotspot
(``tools/pi/hotspot.sh``)::

    menu -> Web -> hold         the OLED shows the Wi-Fi, its passphrase,
                                the address and a PIN
    phone: join GAZE-<host>, open http://10.42.0.1, type the PIN

**Its own process** (``tools/pi/gaze-web.service``), never a thread of
``gaze.live``: building a zip must not take GIL time from the frame loop,
a fault here must not be able to stop the alerts, and the console has to
outlive the menu's SHUTDOWN, which is exactly when the run's files are
complete and worth copying. The monitor's half is :class:`WebSwitch` -- the
menu item, which starts and stops this service through the root helper
(``gaze-hotspot web-on`` / ``web-off``, a narrow sudoers rule) -- and the
loopback ``/status.json`` it already serves (``gaze/stream.py``).

**Where it can be reached.** Bound to the hotspot address only, so it never
appears on a home or campus network the Pi has joined; the firewall opens
the port for that address alone (``tools/pi/harden_pi.sh``). The PIN is new
every time the service starts and is shown only on the panel, so using the
console takes being in the car, not just knowing the passphrase.

**No face by default.** Live view is the monitor's state: zone, face found,
detections, what sounded, standstill, frame rate. The camera picture is
there only if the monitor runs with ``--web-frames``, the authors' call
under section 3.6.5 (Answer Table). Without it the monitor never draws or
encodes a frame for this console.

**What it never does:** delete anything, edit a run's own JSON or CSVs, or
set the clock. Labels go in a sidecar, ``<stem>.labels.csv`` -- CSV, not
JSON, so a ``live-*.json`` glob over a runs folder never sweeps it up with
the metrics files. Archive moves a run's files into ``<runs>-archive/``;
the run still being written cannot be moved.

**The clock.** With no RTC cell and no network in the car the Pi boots with
the last time it saved (FACTS.md). Saving labels from a phone stores the
phone's clock against the Pi's at that moment, so the offset is on record
next to the run and nobody sets the clock under a running service.

Laptop, against copied runs (the PIN is printed)::

    python -m gaze.web --runs runs/rig-bench-20261027 --host 127.0.0.1 \\
        --state-dir %TEMP%/gaze-web

Standard library only: it runs from the Pi's venv with nothing added.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import secrets
import shutil
import signal
import socket
import socketserver
import subprocess
import sys
import tempfile
import threading
import time
import zipfile
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import urlopen

__all__ = ["Console", "WebSwitch", "HOTSPOT_ADDR", "WEB_PORT", "APP_URL",
           "STATE_DIR", "HELPER", "RUN_SUFFIXES", "LABELS_SUFFIX",
           "LABEL_FIELDS", "PHASES", "LIGHTS", "TRAINING_PARTICIPANTS",
           "split_name", "list_runs", "read_labels", "write_labels",
           "run_summary", "archive_run", "write_zip", "decode_throttled"]

# The hotspot's own address (tools/pi/hotspot.sh). Port 80 is redirected
# here by the firewall, so the address alone is the URL.
HOTSPOT_ADDR = "10.42.0.1"
WEB_PORT = 8080
# The monitor's loopback server (gaze/stream.py, --stream-port).
APP_URL = "http://127.0.0.1:8090"
# systemd's RuntimeDirectory for gaze-web.service: it exists exactly while
# the service runs, which is how the monitor tells the console is up.
STATE_DIR = Path("/run/gaze-web")
HELPER = "/usr/local/sbin/gaze-hotspot"
PIN_FILE = "pin"
WIFI_FILE = "wifi"

# What a run leaves (gaze/run_metrics.py, gaze/event_log.py) and what this
# console adds. Longest first, so ".labels.csv" is never read as ".csv".
RUN_SUFFIXES: tuple[str, ...] = (".events.csv", ".motion.csv", ".labels.csv",
                                 ".gaze.csv", ".json")
LABELS_SUFFIX = ".labels.csv"
STEM_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,120}$")

LABEL_FIELDS: tuple[str, ...] = ("participant", "phase", "light", "vehicle",
                                 "tester", "notes")
# Chapter IV's two phases, a researcher's dry run (labelled as one, never
# as Phase 1 data) and the bench.
PHASES: tuple[str, ...] = ("", "phase1", "phase2", "rehearsal", "bench")
LIGHTS: tuple[str, ...] = ("", "day", "night")
# Their clips are in v3.1's training (10% share, FACTS.md), so a drive by
# them cannot serve as pilot validation: same driver in both is identity
# leakage.
TRAINING_PARTICIPANTS: tuple[str, ...] = ("P01",)

# A run whose JSON says complete: false and was written this recently is
# taken as still recording when the monitor cannot be asked. RunMetrics
# rewrites it every minute.
RECORDING_FRESH_S = 90.0
# Logins: this many wrong PINs, then this long with every PIN refused.
LOGIN_TRIES = 5
LOGIN_LOCK_S = 30.0
MAX_BODY = 64 * 1024

_PAGE_PATH = Path(__file__).with_name("web_page.html")

# vcgencmd get_throttled, bit by bit.
_THROTTLE_BITS = {0: "under-voltage now", 1: "frequency capped now",
                  2: "throttled now", 3: "soft temperature limit now",
                  16: "under-voltage since boot",
                  17: "frequency capped since boot",
                  18: "throttled since boot",
                  19: "soft temperature limit since boot"}


# --- the monitor's side: the Web menu item ------------------------------

class WebSwitch:
    """The Web item in gaze.live's menu.

    A hold starts or stops gaze-web.service through the root helper, run
    without waiting (``Popen``): raising the hotspot takes seconds and the
    frame loop must not notice. Whether the console is up is read from its
    state directory, which systemd creates when the service starts and
    removes when it stops, so a console turned off from its own page, or
    one already up when the monitor (re)starts, is seen the same way.
    """

    def __init__(self, state_dir: Path | str = STATE_DIR, helper: str = HELPER,
                 launcher: Callable[[str], list[str]] | None = None,
                 check_every: float = 1.0) -> None:
        self.state_dir = Path(state_dir)
        self.helper = helper
        self._launcher = launcher or (
            lambda action: ["sudo", "-n", self.helper, action])
        self.check_every = float(check_every)
        self._proc: subprocess.Popen | None = None
        self._action = ""
        self._asked_by = ""
        self._error = ""
        self._on: bool | None = None       # None until the first look
        self._next_check = 0.0
        # After a web-on that worked: the console must show up by then.
        self._expect_until: float | None = None
        self.pin = ""
        self.wifi: dict[str, str] = {}

    @property
    def is_on(self) -> bool:
        return bool(self._on)

    @property
    def busy(self) -> bool:
        return self._proc is not None

    def toggle(self, now: float) -> str:
        """The hold. Returns what it did: ``starting``, ``stopping``,
        ``busy`` (the last one has not finished) or ``failed``."""
        if self._proc is not None:
            return "busy"
        action = "web-off" if self.is_on else "web-on"
        try:
            self._proc = subprocess.Popen(
                self._launcher(action), stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        except OSError as exc:
            self._error = f"helper: {exc.strerror or exc}"
            return "failed"
        self._action, self._asked_by, self._error = action, "menu", ""
        self._next_check = now
        return "starting" if action == "web-on" else "stopping"

    def poll(self, now: float) -> tuple[str, str] | None:
        """Call every frame; a stat at most once a ``check_every``. Returns
        ``("on" | "off", who)`` when the console came up or went down --
        ``who`` is ``menu``, ``elsewhere`` (its own page, a shell) or
        ``already`` (up when the monitor started) -- ``("failed", why)``
        when a hold did not work, or None."""
        if self._proc is not None and self._proc.poll() is not None:
            out = (self._proc.communicate()[0] or "").strip()
            failed = self._proc.returncode != 0
            if failed:
                last = out.splitlines()[-1] if out else ""
                self._error = (last or f"exit {self._proc.returncode}")[:40]
                self._asked_by = ""
            elif self._action == "web-on":
                self._expect_until = now + 15.0
            self._proc = None
            self._next_check = now
            if failed:
                return "failed", self._error
        if self._proc is not None:
            # Not until the helper is done: the console's PIN can appear
            # before web-on has written the Wi-Fi details the panel shows.
            return None
        if now < self._next_check:
            return None
        self._next_check = now + self.check_every
        up = (self.state_dir / PIN_FILE).is_file()
        if up:
            self._read_state()
            self._expect_until = None
        elif self._expect_until is not None and now > self._expect_until:
            # The helper started the service, but it never wrote its PIN:
            # it crashed on the way up. Its journal says why.
            self._expect_until = None
            self._asked_by = ""
            self._error = "see journalctl -u gaze-web"
            return "failed", self._error
        was, self._on = self._on, up
        if was is None:
            return ("on", "already") if up else None
        if up == was:
            return None
        who = self._asked_by or "elsewhere"
        if self._proc is None:
            self._asked_by = ""
        return ("on" if up else "off"), who

    def _read_state(self) -> None:
        try:
            self.pin = (self.state_dir / PIN_FILE).read_text().strip()
        except OSError:
            self.pin = ""
        try:
            text = (self.state_dir / WIFI_FILE).read_text()
        except OSError:
            return
        self.wifi = dict(line.split("=", 1) for line in text.splitlines()
                         if "=" in line)

    def view(self) -> tuple[str, str]:
        """(title, detail) for the menu. On, the detail is four lines --
        Wi-Fi, passphrase, address, PIN -- which gaze/oled.py lays out as
        a block."""
        if self._proc is not None:
            return "Web", ("starting..." if self._action == "web-on"
                           else "stopping...")
        if self.is_on:
            lines = [self.wifi.get("ssid", "(hotspot)"),
                     self.wifi.get("psk", ""),
                     self.wifi.get("url", f"http://{HOTSPOT_ADDR}"),
                     f"PIN {self.pin}"]
            return "Web ON - hold: off", "\n".join(l for l in lines if l)
        if self._error:
            return "Web", f"failed: {self._error}"
        return "Web", "OFF - hold: on"

    def close(self) -> None:
        """The run is ending. The console is left as it is -- after a
        SHUTDOWN it is what the files are copied off with."""
        if self._proc is not None and self._proc.poll() is None:
            # Let the helper finish on its own; it is a separate process.
            self._proc = None


# --- runs on disk ----------------------------------------------------------

def split_name(name: str) -> tuple[str, str] | None:
    """``(stem, suffix)`` for a run's file, None for anything else (a
    ``.tmp`` being written, a folder, a stray file)."""
    for suffix in RUN_SUFFIXES:
        if name.endswith(suffix):
            stem = name[:-len(suffix)]
            if STEM_RE.match(stem):
                return stem, suffix
            return None
    return None


def list_runs(runs_dir: Path) -> dict[str, dict[str, Path]]:
    """Every run in ``runs_dir``: stem -> {suffix: path}."""
    runs: dict[str, dict[str, Path]] = {}
    try:
        entries = list(os.scandir(runs_dir))
    except OSError:
        return runs
    for entry in entries:
        if not entry.is_file():
            continue
        parts = split_name(entry.name)
        if parts is not None:
            runs.setdefault(parts[0], {})[parts[1]] = Path(entry.path)
    return runs


def read_labels(path: Path) -> dict:
    """A labels sidecar as a dict: the LABEL_FIELDS, ``marks`` (MARK number
    -> note) and the clock and export stamps. Missing -> empty."""
    labels: dict = {"marks": {}}
    try:
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.reader(fh):
                if len(row) < 2 or row[0] == "key":
                    continue
                key, value = row[0], row[1]
                if key.startswith("mark "):
                    labels["marks"][key[5:]] = value
                else:
                    labels[key] = value
    except OSError:
        pass
    return labels


def write_labels(path: Path, labels: dict) -> None:
    """Write the sidecar whole, through a temporary file, so a power cut
    leaves the old one or the new one and never half of either."""
    rows = [("key", "value")]
    for key in LABEL_FIELDS:
        if labels.get(key):
            rows.append((key, labels[key]))
    for n in sorted(labels.get("marks", {}), key=lambda s: (len(s), s)):
        if labels["marks"][n]:
            rows.append((f"mark {n}", labels["marks"][n]))
    for key in ("clock_pi_iso", "clock_phone_iso", "clock_offset_s",
                "saved_iso", "downloaded_iso"):
        if labels.get(key) not in (None, ""):
            rows.append((key, str(labels[key])))
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w", newline="", encoding="utf-8") as fh:
        csv.writer(fh).writerows(rows)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _local_iso(epoch: float | None = None) -> str:
    return datetime.fromtimestamp(time.time() if epoch is None else epoch
                                  ).astimezone().isoformat(timespec="seconds")


def _read_json(path: Path | None) -> dict | None:
    if path is None:
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _events(path: Path | None) -> tuple[list[dict], Counter]:
    """The MARK rows and a count of every event in an events.csv."""
    marks: list[dict] = []
    counts: Counter = Counter()
    if path is None:
        return marks, counts
    try:
        with open(path, newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                event = row.get("event") or ""
                counts[event] += 1
                if event == "MARK":
                    marks.append({"n": row.get("detail") or "",
                                  "t_s": row.get("start_s") or "",
                                  "iso": row.get("start_iso") or ""})
    except (OSError, csv.Error):
        pass
    return marks, counts


def run_summary(stem: str, files: dict[str, Path], recording: bool,
                detail: bool = False) -> dict:
    """What the console lists for one run; with ``detail``, its MARK rows
    and event counts too."""
    doc = _read_json(files.get(".json"))
    labels = read_labels(files[LABELS_SUFFIX]) if LABELS_SUFFIX in files \
        else {"marks": {}}
    out: dict = {
        "stem": stem,
        "files": [{"name": p.name, "bytes": _size(p)}
                  for _s, p in sorted(files.items())],
        "recording": recording,
        "labels": labels,
        "warnings": [],
    }
    out["bytes"] = sum(f["bytes"] for f in out["files"])
    if doc is None:
        out["unreadable"] = ".json" in files
    else:
        ev = doc.get("event_log") or {}
        drive = doc.get("drive") or {}
        out.update({
            "started": ev.get("t0_local") or doc.get("started_at_utc"),
            "duration_s": doc.get("duration_seconds"),
            "complete": doc.get("complete"),
            "end_cause": doc.get("end_cause"),
            "face_pct": doc.get("face_detected_pct"),
            "fps": doc.get("fps"),
            "throttled": (doc.get("host") or {}).get("throttled"),
            "cues": drive.get("cues") or {},
            "session_events": doc.get("session_events") or {},
        })
        if not recording and doc.get("complete") is False:
            out["warnings"].append("ended without a clean stop (power cut?)")
    who = (labels.get("participant") or "").upper()
    if who in TRAINING_PARTICIPANTS:
        out["warnings"].append(f"{who} is in v3.1's training data -- not "
                               "pilot validation")
    if detail:
        marks, counts = _events(files.get(".events.csv"))
        out["marks"] = marks
        out["event_counts"] = dict(counts)
    else:
        out["marks"] = len(_events(files.get(".events.csv"))[0])
    return out


def _size(path: Path) -> int:
    try:
        return path.stat().st_size
    except OSError:
        return 0


def write_zip(fileobj, runs: dict[str, dict[str, Path]]) -> None:
    """Each run's files into ``fileobj``, in a folder per run. Level 1:
    the CSVs still shrink several times over, for little CPU on a board
    that is also running the monitor."""
    with zipfile.ZipFile(fileobj, "w", compression=zipfile.ZIP_DEFLATED,
                         compresslevel=1) as zf:
        for stem in sorted(runs):
            for _suffix, path in sorted(runs[stem].items()):
                try:
                    zf.write(path, f"{stem}/{path.name}")
                except OSError:
                    continue   # moved or vanished mid-way; the rest still go


def archive_run(runs_dir: Path, archive_dir: Path, stem: str,
                recording: bool) -> Path:
    """Move a run's files into ``archive_dir``. Raises ValueError with the
    reason if it may not be moved."""
    if recording:
        raise ValueError("still recording -- end the run (menu SHUTDOWN) "
                         "first")
    files = list_runs(runs_dir).get(stem)
    if not files:
        raise ValueError("no such run")
    archive_dir.mkdir(parents=True, exist_ok=True)
    for path in files.values():
        if (archive_dir / path.name).exists():
            raise ValueError(f"{path.name} is already in the archive")
    for path in files.values():
        shutil.move(str(path), str(archive_dir / path.name))
    return archive_dir


def decode_throttled(value: str | None) -> list[str]:
    """``0x50000`` -> the conditions it means, in words."""
    if not value:
        return []
    try:
        bits = int(value.split("=")[-1], 16)
    except ValueError:
        return [value]
    return [why for bit, why in _THROTTLE_BITS.items() if bits >> bit & 1]


def _throttled() -> str | None:
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"],
                             capture_output=True, text=True, timeout=2)
    except (OSError, subprocess.TimeoutExpired):
        return None
    if out.returncode != 0:
        return None
    return out.stdout.strip().split("=")[-1] or None


def _cpu_temp() -> float | None:
    try:
        raw = Path("/sys/class/thermal/thermal_zone0/temp").read_text()
        return round(int(raw) / 1000.0, 1)
    except (OSError, ValueError):
        return None


def _uptime() -> float | None:
    try:
        return float(Path("/proc/uptime").read_text().split()[0])
    except (OSError, ValueError, IndexError):
        return None


# --- the console ----------------------------------------------------------

class _Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def server_bind(self) -> None:
        # Bound before the hotspot address exists (or again after the
        # hotspot drops and comes back): Linux's IP_FREEBIND lets the
        # socket wait for it rather than fail.
        if (sys.platform.startswith("linux")
                and self.server_address[0] not in ("", "0.0.0.0",
                                                   "127.0.0.1", "localhost")):
            self.socket.setsockopt(socket.IPPROTO_IP,
                                   getattr(socket, "IP_FREEBIND", 15), 1)
        # HTTPServer.server_bind would also look up the host's name, a
        # reverse DNS query that can hang on a car with no resolver; the PIN
        # (which the panel waits for) is written only after it.
        socketserver.TCPServer.server_bind(self)
        self.server_name, self.server_port = self.server_address[:2]


class Console:
    """The HTTP side. One process, threads per request, nothing cached
    that the disk does not also hold."""

    def __init__(self, runs_dir: Path | str, archive_dir: Path | str | None = None,
                 host: str = HOTSPOT_ADDR, port: int = WEB_PORT,
                 app_url: str = APP_URL, state_dir: Path | str = STATE_DIR,
                 helper: str = HELPER, pin: str | None = None) -> None:
        self.runs_dir = Path(runs_dir)
        self.archive_dir = (Path(archive_dir) if archive_dir is not None
                            else self.runs_dir.with_name(
                                self.runs_dir.name + "-archive"))
        self.host, self.port = host, int(port)
        self.app_url = app_url.rstrip("/")
        self.state_dir = Path(state_dir)
        self.helper = helper
        self.pin = pin or f"{secrets.randbelow(10**6):06d}"
        self._tokens: set[str] = set()
        self._fails = 0
        self._locked_until = 0.0
        self._lock = threading.Lock()
        self._page = _PAGE_PATH.read_bytes()
        self._httpd: _Server | None = None

    # -- state the routes share -------------------------------------------

    def app_status(self) -> dict | None:
        """The monitor's /status.json, or None if it is not running."""
        try:
            with urlopen(self.app_url + "/status.json", timeout=0.8) as r:
                return json.loads(r.read())
        except (OSError, ValueError):
            return None

    def recording_stem(self, status: dict | None = None) -> str | None:
        status = status if status is not None else self.app_status()
        if status and status.get("run"):
            return status["run"]
        # The monitor cannot be asked: the freshest incomplete run.
        now = time.time()
        for stem, files in list_runs(self.runs_dir).items():
            js = files.get(".json")
            if js is None:
                continue
            try:
                fresh = now - js.stat().st_mtime < RECORDING_FRESH_S
            except OSError:
                continue
            doc = _read_json(js)
            if fresh and doc is not None and doc.get("complete") is False:
                return stem
        return None

    def check_login(self, pin: str) -> str | None:
        with self._lock:
            now = time.monotonic()
            if now < self._locked_until:
                return None
            if secrets.compare_digest(str(pin).strip(), self.pin):
                self._fails = 0
                token = secrets.token_urlsafe(24)
                self._tokens.add(token)
                return token
            self._fails += 1
            if self._fails >= LOGIN_TRIES:
                self._fails = 0
                self._locked_until = now + LOGIN_LOCK_S
            return None

    def rig(self) -> dict:
        now = time.time()
        try:
            du = shutil.disk_usage(self.runs_dir)
            disk = {"free_gb": round(du.free / 1e9, 1),
                    "total_gb": round(du.total / 1e9, 1)}
        except OSError:
            disk = None
        throttled = _throttled()
        return {"pi_ms": int(now * 1000), "pi_iso": _local_iso(now),
                "throttled": throttled,
                "throttled_means": decode_throttled(throttled),
                "cpu_temp_c": _cpu_temp(), "uptime_s": _uptime(),
                "disk": disk, "runs_dir": str(self.runs_dir),
                "archive_dir": str(self.archive_dir),
                "can_turn_off": Path(self.helper).is_file()}

    def mark_downloaded(self, runs: dict[str, dict[str, Path]],
                        recording: str | None) -> None:
        """Stamp each run as copied off -- except the one still being
        written, whose copy is only part of it: stamped, it would read as
        safe to archive once the drive ends."""
        stamp = _local_iso()
        for stem, files in runs.items():
            if stem == recording:
                continue
            path = files.get(LABELS_SUFFIX,
                             self.runs_dir / f"{stem}{LABELS_SUFFIX}")
            labels = read_labels(path)
            labels["downloaded_iso"] = stamp
            try:
                write_labels(path, labels)
            except OSError:
                pass

    # -- lifecycle -----------------------------------------------------------

    def start(self) -> None:
        handler = type("Handler", (_Handler,), {"console": self})
        self._httpd = _Server((self.host, self.port), handler)
        self._write_pin()

    def serve_forever(self) -> None:
        assert self._httpd is not None
        self._httpd.serve_forever()

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
        try:
            (self.state_dir / PIN_FILE).unlink()
        except OSError:
            pass

    def _write_pin(self) -> None:
        """For the monitor's panel. 0600: the service and the monitor run
        as the same user, and nobody else needs it."""
        self.state_dir.mkdir(parents=True, exist_ok=True)
        path = self.state_dir / PIN_FILE
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as fh:
            fh.write(self.pin + "\n")

    def url(self) -> str:
        return f"http://{self.host}:{self.port}"


_RUN_RE = re.compile(r"^/api/runs/([A-Za-z0-9_-]+)(/labels|/archive)?$")


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    console: Console

    def log_message(self, *_args) -> None:
        pass   # the actions worth a journal line say so themselves

    # -- plumbing --------------------------------------------------------------

    def _send(self, code: int, body: bytes, ctype: str,
              headers: dict[str, str] | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (headers or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def _json(self, obj, code: int = 200,
              headers: dict[str, str] | None = None) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json",
                   headers)

    def _error(self, code: int, why: str) -> None:
        self._json({"error": why}, code)

    def _authed(self) -> bool:
        raw = self.headers.get("Cookie")
        if not raw:
            return False
        try:
            morsel = SimpleCookie(raw).get("gaze")
        except Exception:   # a malformed cookie is no login, not a crash
            return False
        return morsel is not None and morsel.value in self.console._tokens

    def _body(self) -> dict | None:
        try:
            n = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return None
        if n > MAX_BODY:
            return None
        try:
            obj = json.loads(self.rfile.read(n) or b"{}")
        except ValueError:
            return None
        return obj if isinstance(obj, dict) else None

    def _send_zip(self, runs: dict[str, dict[str, Path]], name: str) -> None:
        recording = self.console.recording_stem()
        with tempfile.SpooledTemporaryFile(max_size=16 * 1024 * 1024) as tmp:
            write_zip(tmp, runs)
            size = tmp.tell()
            tmp.seek(0)
            self.send_response(200)
            self.send_header("Content-Type", "application/zip")
            self.send_header("Content-Length", str(size))
            self.send_header("Content-Disposition",
                             f'attachment; filename="{name}"')
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            shutil.copyfileobj(tmp, self.wfile, 256 * 1024)
        self.console.mark_downloaded(runs, recording)
        print(f"web: downloaded {name} ({size / 1e6:.1f} MB)", flush=True)

    # -- routes ------------------------------------------------------------------

    def do_GET(self) -> None:  # noqa: N802 (http.server's name)
        path = urlsplit(self.path).path
        c = self.console
        if path in ("/", "/index.html"):
            # Which browser asked: the first phone got the page and then
            # sent nothing more (2026-10-28).
            ua = self.headers.get("User-Agent", "?")[:160]
            print(f"web: page to {self.client_address[0]} ({ua})", flush=True)
            self._send(200, c._page, "text/html; charset=utf-8")
            return
        if not self._authed():
            self._error(401, "PIN needed")
            return
        try:
            self._get(path)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            self.close_connection = True

    def _get(self, path: str) -> None:
        c = self.console
        if path == "/api/me":
            self._json({"ok": True})
        elif path == "/api/live":
            status = c.app_status()
            self._json({"running": status is not None, "status": status,
                        "pi_ms": int(time.time() * 1000)})
        elif path == "/api/rig":
            self._json(c.rig())
        elif path == "/api/runs":
            rec = c.recording_stem()
            runs = list_runs(c.runs_dir)
            self._json({"recording": rec, "runs": sorted(
                (run_summary(s, f, s == rec) for s, f in runs.items()),
                key=lambda r: r["stem"], reverse=True)})
        elif m := _RUN_RE.match(path):
            stem, tail = m.group(1), m.group(2)
            files = list_runs(c.runs_dir).get(stem)
            if tail or files is None:
                self._error(404, "no such run")
                return
            self._json(run_summary(stem, files, stem == c.recording_stem(),
                                   detail=True))
        elif path == "/dl/all.zip":
            runs = list_runs(c.runs_dir)
            if not runs:
                self._error(404, "no runs")
                return
            stamp = datetime.now().strftime("%Y%m%d-%H%M")
            self._send_zip(runs, f"gaze-runs-{stamp}-piclock.zip")
        elif path.startswith("/dl/") and path.endswith(".zip"):
            stem = path[4:-4]
            files = list_runs(c.runs_dir).get(stem)
            if files is None:
                self._error(404, "no such run")
                return
            self._send_zip({stem: files}, f"{stem}.zip")
        elif path == "/live.mjpg":
            self._proxy_frames()
        else:
            self._error(404, "not found")

    def do_POST(self) -> None:  # noqa: N802
        path = urlsplit(self.path).path
        c = self.console
        # A page on another origin cannot set this header without a CORS
        # preflight, which this server never answers.
        if self.headers.get("X-Gaze") != "1":
            self._error(403, "missing X-Gaze header")
            return
        body = self._body()
        if body is None:
            self._error(400, "bad body")
            return
        if path == "/api/login":
            token = c.check_login(str(body.get("pin", "")))
            if token is None:
                print("web: wrong PIN", flush=True)
                self._error(403, "wrong PIN (or too many: wait 30 s)")
                return
            print("web: logged in", flush=True)
            self._json({"ok": True}, headers={
                "Set-Cookie": f"gaze={token}; Path=/; HttpOnly; "
                              "SameSite=Strict"})
            return
        if not self._authed():
            self._error(401, "PIN needed")
            return
        if path == "/api/off":
            self._turn_off()
            return
        m = _RUN_RE.match(path)
        if not m or not m.group(2):
            self._error(404, "not found")
            return
        stem, tail = m.group(1), m.group(2)
        files = list_runs(c.runs_dir).get(stem)
        if files is None:
            self._error(404, "no such run")
            return
        if tail == "/labels":
            self._save_labels(stem, files, body)
        else:
            try:
                dest = archive_run(c.runs_dir, c.archive_dir, stem,
                                   stem == c.recording_stem())
            except (ValueError, OSError) as exc:
                self._error(409, str(exc))
                return
            print(f"web: archived {stem} -> {dest}", flush=True)
            self._json({"ok": True, "archive": str(dest)})

    def _save_labels(self, stem: str, files: dict[str, Path],
                     body: dict) -> None:
        c = self.console
        path = files.get(LABELS_SUFFIX, c.runs_dir / f"{stem}{LABELS_SUFFIX}")
        labels = read_labels(path)
        for key in LABEL_FIELDS:
            if key in body:
                labels[key] = " ".join(str(body[key]).split())[
                    :2000 if key == "notes" else 60]
        if labels.get("participant"):
            labels["participant"] = labels["participant"].upper()
        if labels.get("phase", "") not in PHASES:
            self._error(400, f"phase must be one of {PHASES[1:]}")
            return
        if labels.get("light", "") not in LIGHTS:
            self._error(400, f"light must be one of {LIGHTS[1:]}")
            return
        for n, note in (body.get("marks") or {}).items():
            if str(n).isdigit():
                labels["marks"][str(n)] = " ".join(str(note).split())[:300]
        pi_now = time.time()
        phone_ms = body.get("phone_ms")
        if isinstance(phone_ms, (int, float)) and phone_ms > 0:
            labels["clock_pi_iso"] = _local_iso(pi_now)
            labels["clock_phone_iso"] = _local_iso(phone_ms / 1000.0)
            # + 0.0: a phone a few ms behind is "0.0", not "-0.0".
            labels["clock_offset_s"] = (
                f"{round(phone_ms / 1000.0 - pi_now, 1) + 0.0:.1f}")
        labels["saved_iso"] = _local_iso(pi_now)
        try:
            write_labels(path, labels)
        except OSError as exc:
            self._error(500, f"could not save ({exc.strerror})")
            return
        print(f"web: labels saved for {stem}", flush=True)
        self._json({"ok": True, "labels": labels})

    def _turn_off(self) -> None:
        c = self.console
        if not Path(c.helper).is_file():
            self._error(501, "no helper here -- stop the process instead")
            return
        # Answer first: the helper drops the hotspot (if the console raised
        # it) and then stops this service, so nothing is sent after it.
        self._json({"ok": True})
        self.wfile.flush()
        print("web: turned off from the page", flush=True)
        subprocess.Popen(["sudo", "-n", c.helper, "web-off"],
                         stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, start_new_session=True)

    def _proxy_frames(self) -> None:
        """The monitor's HUD, passed through, only if it was started with
        --web-frames. Each viewer is one client of the monitor's stream,
        which is what makes the monitor draw the HUD at all."""
        c = self.console
        status = c.app_status()
        if status is None:
            self._error(503, "the monitor is not running")
            return
        if not status.get("frames"):
            self._error(403, "the camera picture is off (--web-frames)")
            return
        try:
            up = urlopen(c.app_url + "/stream.mjpg", timeout=5)
        except OSError:
            self._error(503, "the monitor's stream did not answer")
            return
        try:
            self.send_response(200)
            self.send_header("Content-Type", up.headers.get("Content-Type"))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            while True:
                chunk = up.read1(64 * 1024)
                if not chunk:
                    break
                self.wfile.write(chunk)
        except OSError:
            pass   # the phone closed the view, or the monitor stopped
        finally:
            up.close()
            self.close_connection = True


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", default="runs/pilot",
                    help="the folder --metrics-json writes to")
    ap.add_argument("--archive", default=None,
                    help="where Archive moves a run (default <runs>-archive)")
    ap.add_argument("--host", default=HOTSPOT_ADDR,
                    help="the hotspot's address; 127.0.0.1 on a laptop")
    ap.add_argument("--port", type=int, default=WEB_PORT)
    ap.add_argument("--app", default=APP_URL,
                    help="the monitor's loopback server")
    ap.add_argument("--state-dir", default=str(STATE_DIR),
                    help="where the PIN is left for the monitor's panel")
    ap.add_argument("--helper", default=HELPER,
                    help="the root helper the Turn off button runs")
    ap.add_argument("--pin", default=None, help="fixed PIN (testing only)")
    args = ap.parse_args(argv)

    console = Console(args.runs, args.archive, host=args.host, port=args.port,
                      app_url=args.app, state_dir=args.state_dir,
                      helper=args.helper, pin=args.pin)
    console.start()
    print(f"web: {console.url()}  runs {console.runs_dir}  PIN {console.pin}",
          flush=True)

    def _term(*_args) -> None:
        # systemctl stop: leave through the finally below.
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, _term)
    try:
        console.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        console.stop()


if __name__ == "__main__":
    main()
