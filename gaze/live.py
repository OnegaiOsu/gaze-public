"""Live inference: webcam -> MediaPipe -> ONNX gaze head + drowsiness rules.

This is the runtime that will be packaged onto the Raspberry Pi 5 in
deployment. It is deliberately written against ``onnxruntime`` (CPU
provider) and a single MediaPipe pass per frame so the laptop demo and
the Pi build use exactly the same code path.

Pipeline per frame:

    1. Capture BGR frame from webcam.
    2. ``FaceFeatureExtractor.extract`` -> 20-D feature vec + full
       blendshape activation map + raw landmarks + head rotation.
    3. Subtract per-user calibration offset, then EMA smooth. The
       offset is kept current from the drive itself (gaze/autocal.py);
       ``--no-autocal`` takes it from a 5 s calibration instead.
    4. ONNX gaze classifier -> softmax -> argmax -> zone label.
    5. OFF-ROAD trips after ``InferenceConfig.off_road_seconds`` of
       sustained gaze away from the road (Thesis Objective 2); only
       0.3 s back on the road ends the episode (gaze/detection.py).
    6. Drowsiness rules over blendshapes (Thesis Objective 3). The eye
       is closed when mean(eyeBlinkL, eyeBlinkR) > eye_closed_thr, unless
       the gaze was already at steering_wheel or infotainment when the
       lids closed -- a look down lowers the lids (the look-down filter
       and its onset rule, gaze/detection.py).
         - long eye closure: closed for ``long_closure_seconds``
           (0.4 s) raises EYES CLOSED.
         - blink: a closure of at least ``blink_min_seconds`` that ends
           before ``long_closure_seconds``, counted when the eye reopens.
         - PERCLOS: share of the trailing 60 s spent in closures of at
           least ``perclos_min_closure_seconds`` -- blinks left out --
           alerting as DROWSY above ``perclos_alert``.
         - yawn: jawOpen > yawn_thr sustained for ``yawn_seconds``.
    7. Those are the detections, logged as episodes. What the driver
       hears, and what the panel shows, is decided from them by
       gaze/alert_policy.py: one-shot cues, one continuous URGENT,
       nothing at a standstill.
    8. HUD overlay with calibrate / reset buttons, "model view" panel
       (3x3 zone map), top-3 probability bars, head-pose triad,
       per-frame latencies, and session-level event counters.

Run with::

    python -m gaze.live                          # default webcam 0
    python -m gaze.live --camera 1 --mirror      # alt webcam, mirrored
    python -m gaze.live --no-display             # headless smoke test

On the Pi 5 running Raspberry Pi OS Lite there is no window server, so
the HUD goes over an SSH tunnel and the state goes to the I2C panel::

    python -m gaze.live --no-display --stream --oled

``--stream`` publishes the same HUD as MJPEG on loopback (``gaze/stream.py``);
``--oled`` mirrors the state onto a 128x64 SH1106 (``gaze/oled.py``). Both
are opt-in, and both are left OFF for any run whose timing is cited --
they sit on the frame budget.

``--web`` adds a Web item to the button menu: a hold starts the web console
on the rig's hotspot (``gaze/web.py``) -- live state, the run files to
download, labels -- and another stops it. The console is its own service;
this process only serves it ``/status.json`` on loopback, and the camera
picture only with ``--web-frames``. That picture carries the face mesh, the
pose axes and the status text; the HUD's right column (model view,
probabilities, latencies, counters, the mouse buttons) is for a window or
``--stream``.

``--buzzer`` is the odd one out and belongs on a pilot run rather than off
it: it plays the policy's cues on a GPIO (``gaze/buzzer.py``), and it is the
only output a driver can take in without looking away from the road.

The rest of the rig, as wired on 2026-10-22 (``docs/PINOUT.md``)::

    --buttons   top to bottom (gaze/buttons.py; keys c, r, n/y, m):
                1 calibrate  start over: a new reference from the next 5 s
                             of face, alerts live; at a stop the IMU too.
                             (--no-autocal: the 5 s calibration, as before)
                2 reset      relax the alerts (end them, restart their
                             timers and PERCLOS, clear the IR latch), then
                             recalibrate the camera quietly while driving.
                             Session counters and logs are kept.
                3 menu       press to step, hold 2 s to choose: buzzer
                             mute, IR forced on, IMU off, shutdown. Opens
                             moving or not (gaze/menu.py)
                4 mark       a numbered row in the event log for whoever
                             rides along
                1, 2 and 4 TICK; a press freezes the IMU's verdict.
    --ir        the 940 nm LEDs in the head: on after 3 s without a face,
                or forced on from the menu; off when the run ends, however
                it ends (gaze/ir.py); re-checked after a 60 s break
    --imu       Moving, Stopped or Break (gaze/imu.py): every alert rests
                at a standstill and times afresh once the vehicle moves
    --test-binds  bench only: the menu gains FORCE STOP. (TEST ALERT gave
                its slot to Web on 2026-10-28; every cue in turn is
                python -m gaze.buzzer --selftest, service stopped)

``--metrics-json PATH`` is what a run leaves behind: the per-minute JSON
(``gaze/run_metrics.py``) and, next to it with the same stem, two CSVs
(``gaze/event_log.py``)::

    <stem>.events.csv  one row per detection episode (OFF-ROAD, EYES
                       CLOSED, YAWN, DROWSY) from the frame it fired to
                       the frame it cleared, a SOUND row per cue heard,
                       and markers (RESET, MARK, MENU OPEN, BREAK, ...)
    <stem>.gaze.csv    one row per gaze classification (10 Hz), and a
                       "<no face>" row at the same rate while there is none

``tools/alert_windows.py`` reads the pair and reports the off-road gaze
share in the 30 s before each alert and the 30 s after it -- or, with
``--on sound``, around each warning the driver heard.
"""

from __future__ import annotations

import argparse
import os
import signal
import time
from collections import deque
from dataclasses import asdict, dataclass, replace
from pathlib import Path

import cv2
import numpy as np

from .autocal import (
    AUTOCAL_SAVE_S,
    START_OVER_MAX_S,
    START_OVER_S,
    AutoCalibrator,
    ReferenceCapture,
    from_front,
)
from .calibration import (
    CALIBRATION_PATH,
    Calibration,
    identity,
    load_dataset_front_mean,
    load_saved,
)
from .capture import fourcc_name, open_capture
from .config import (
    FEATURES,
    FEATURES_V2,
    FeatureConfig,
    GAZE_ZONES,
    INFER,
    MODELS_DIR,
    TRAIN,
    is_on_road,
)
from .alert_policy import AlertPolicy, Inputs
from .buttons import ButtonsUnavailable, open_buttons, request_poweroff
from .buzzer import BuzzerUnavailable, open_buzzer
from .event_log import EventLog
from .features import FEATURE_DIM, DriverCrop, FaceFeatureExtractor
from .imu import (BREAK, MOVING, PRESS_HOLD_MAX_S, PRESS_HOLD_S, STOPPED,
                  ImuUnavailable, StandstillConfig, VehicleState,
                  load_thresholds, open_imu, save_thresholds)
from .ir import NO_FACE_SECONDS, IrPolicy, IrUnavailable, open_ir
from .menu import Menu
from .oled import DisplayState, OledUnavailable, open_display, show_once
from .overlay import (
    Button,
    Counter,
    draw_landmarks,
    draw_metrics_panel,
    draw_pose_axes,
    draw_top_probs,
    draw_zone_panel,
    put,
    softmax,
)
from .detection import Detectors
from .smoothing import EMA
from .run_metrics import RunMetrics
from .stream import MjpegServer
from .web import HELPER as WEB_HELPER, STATE_DIR as WEB_STATE_DIR, WebSwitch


WINDOW_NAME = "VisDrive - live"


# --- drowsiness thresholds ---------------------------------------------

@dataclass(frozen=True)
class DrowsinessConfig:
    # [CALIBRATION NEEDED] -- not [CITATION NEEDED]. No paper can supply
    # this number.
    #
    # This comment used to claim 0.5 was "the dataset-tuned 'eye is
    # closed' boundary that PERCLOS was originally calibrated against".
    # That is false, and FACTS.md says so explicitly. PERCLOS was
    # calibrated in 1994 against eyelid coverage of at least 80% of the
    # pupil -- the P80 criterion -- years before blendshapes existed.
    # This threshold is on a MediaPipe eyeBlink activation, the output of
    # a network trained to drive facial animation, which has no physical
    # units and no published mapping to eyelid coverage. An invented
    # provenance sitting in the source is worse than an uncited number,
    # because it reads as a citation to anyone who opens the file.
    #
    # Making it defensible means calibrating: record subjects with eyes
    # open / half / closed, pick the value that separates them on this
    # model, and report it as a tuned hyperparameter with the procedure
    # stated. Moving to EAR instead would buy a citable threshold
    # (Soukupova & Cech 2016) but is a code change and an authors' call.
    # Lower thresholds inflate PERCLOS and make the alert latch.
    eye_closed_thr: float = 0.5
    # A closure this long raises EYES CLOSED and counts as a long closure.
    #
    # Renamed on 2026-09-30 from microsleep_seconds (alert word MICROSLEEP)
    # with the value unchanged. A 0.4 s closure is not a microsleep: the
    # BERN criteria put microsleeps at 1-15 s, with EEG slowing that a
    # camera cannot see (Hertig-Godeschalk et al. 2020). What 0.4 s *is*
    # citable as is the edge of a blink: "The definitions of fast eyelid
    # closure include <250 ms, <400 ms, or <500 ms" (Abe 2023, SLEEP
    # Advances). A closure that reaches it has stopped being a blink under
    # the 400 ms definition, and that is all this alert claims.
    long_closure_seconds: float = 0.4
    # jawOpen peaks vary by person; 0.35 is conservative enough to avoid
    # false positives during speech but reliably catches a real yawn.
    yawn_thr: float = 0.35
    yawn_seconds: float = 1.2
    perclos_window_seconds: float = 60.0
    # PERCLOS alert thresholds are "usually set at PERCLOS values between
    # 0.050 and 0.150" (Ayoob, Grace & Steinfeld 2005), and Dziuda et al.
    # 2021 put the line "above 0.15". 0.15 is the top of that range. (That
    # Sensors 21(19) 6449 paper was cited as "Bortkiewicz et al." until
    # 2026-09-30; Bortkiewicz is its last author, Dziuda the first.)
    perclos_alert: float = 0.15      # >15% slow-closure time over 60 s
    # Closures shorter than this are left out of the PERCLOS numerator,
    # though their time still counts in the denominator -- see
    # smoothing.TimedPerclosWindow. PERCLOS as Dinges & Grace 1998 define
    # it "reflects slow eyelid closures ('droops') rather than blinks", so
    # a numerator that collected every blink would be measuring something
    # else. 0.4 s is the same blink edge as long_closure_seconds, and the
    # run is timed the same way, so a closure counts toward PERCLOS
    # exactly when it raised EYES CLOSED.
    perclos_min_closure_seconds: float = 0.4
    # How much history the ratio needs before it is allowed to alert.
    #
    # This exists because a trailing window is hypersensitive while it is
    # still filling: the denominator is the span so far, so at 1 s of
    # history a single 0.4 s closure reads as 40% and trips a 15%
    # threshold instantly. The alert then cannot clear for the best part
    # of a minute, because clearing means washing those samples out of a
    # 60 s window. Fires on nothing, then will not let go.
    #
    # The arithmetic sets the floor. A blink no longer reaches the
    # numerator at all (perclos_min_closure_seconds), so the least that
    # can is one 0.4 s closure, and that stays under 15% once the span
    # passes ~2.7 s (0.4 / 0.15); two of them need ~5.3 s. 10 s carries
    # margin over both while still alerting well inside the window it is
    # calibrated on.
    #
    # NOTE: 10 s is an engineering choice for this rig, derived from the
    # threshold above rather than from the literature, unlike the 60 s
    # window and the 15% threshold themselves. [CITATION NEEDED] if it
    # ever has to be defended as more than a guard against thin data.
    perclos_min_span_seconds: float = 10.0
    # A debounce, not the definition of a blink. A blink is a closure of
    # at least this long that ends before long_closure_seconds, counted
    # once, when the eye reopens (smoothing.BlinkCounter). "The eye blink
    # lasts approximately 100-400 ms" (Soukupova & Cech 2016); 0.06 s
    # sits below that floor on purpose, low enough to stay under the
    # shortest real blink and high enough to reject a single frame of
    # eyelid noise (one frame is 0.033 s at 30 fps).
    blink_min_seconds: float = 0.06


# --- headless outputs ---------------------------------------------------
#
# On Raspberry Pi OS Lite there is no window server, so the two ways to
# see what the runtime is doing are an MJPEG stream over an SSH tunnel
# (gaze/stream.py) and the 128x64 I2C panel (gaze/oled.py). Both are off
# unless asked for, and both are OFF for any run whose numbers are cited:
# the stream costs a JPEG encode and the panel costs an I2C write.
#
# The buzzer (gaze/buzzer.py) is not one of those. It is not a way to see
# what the runtime is doing -- it is the only output a driver can receive
# without taking their eyes off the road, so it is the alert path rather
# than a debug surface. It costs a GPIO write on a thread of its own.

@dataclass(frozen=True)
class StreamOptions:
    host: str = "127.0.0.1"
    port: int = 8090
    quality: int = 70
    max_fps: float = 10.0


@dataclass(frozen=True)
class WebOptions:
    # The camera picture in the console's live view. Off: the console gets
    # the state only, and no face is drawn or encoded for it (section 3.6.5).
    frames: bool = False
    state_dir: str = str(WEB_STATE_DIR)
    helper: str = WEB_HELPER


# How often the loopback /status.json is refreshed for the web console.
STATUS_SECONDS = 0.5


@dataclass(frozen=True)
class OledOptions:
    driver: str = "sh1106"
    address: int = 0x3C
    port: int = 1
    rotate: int = 0
    hz: float = 5.0
    blink: bool = True


@dataclass(frozen=True)
class BuzzerOptions:
    pin: int = 18
    # The bench module sounds on a LOW line. See gaze/buzzer.py for why
    # that matters beyond polarity: without a pull-up it also sounds
    # whenever the software is not running.
    active_high: bool = False
    passive: bool = False
    tone_hz: float = 2700.0
    # Bench volume. 1.0 is full drive and is the only value a pilot run
    # may use -- see gaze/buzzer.py.
    level: float = 1.0


@dataclass(frozen=True)
class ButtonOptions:
    """Physical controls. See gaze/buttons.py for the wiring."""
    # None means the module's own default map, top to bottom on the case:
    # calibrate GPIO15, reset GPIO4, menu GPIO24, mark GPIO14.
    pins: tuple[tuple[str, int], ...] | None = None
    # The menu button's hold, which selects.
    hold_seconds: float = 2.0


@dataclass(frozen=True)
class IrOptions:
    """The IR LEDs in the head. See gaze/ir.py for the wiring and when
    AUTO switches them on."""
    pin: int = 12
    no_face_seconds: float = NO_FACE_SECONDS
    # Start FORCED on instead of AUTO; the menu can change it either way.
    always_on: bool = False


@dataclass(frozen=True)
class ImuOptions:
    """Standstill detection. See gaze/imu.py for why and how."""
    bus: str = "/dev/i2c-1"
    address: int = 0x69
    standstill: StandstillConfig = StandstillConfig()


# How long the panel shows "MARK n" or a calibration's result. Long
# enough to read; the alerts take the panel back the moment one fires.
BANNER_SECONDS = 1.5
# The web console's Wi-Fi block after it comes up: long enough to read a
# 19-character passphrase off the panel and type it into a phone.
WEB_BANNER_SECONDS = 60.0
# The reset button's quiet calibration gives up after this long if the
# face has not been seen for long enough. Three times the 5 s capture:
# room for head turns and a dark start while the IR comes on.
QUIET_CAL_MAX_SECONDS = 15.0
# Button 1 at a stop also calibrates the IMU (gaze/imu.py): its rest
# capture starts this long after the button is let go -- the hand off the
# case -- and runs this long. Engineering choices.
IMU_CAPTURE_DELAY_S = 1.0
IMU_CAPTURE_S = 5.0
# Where an accepted IMU calibration is kept between runs (gitignored, like
# the camera's): this vehicle, this mount.
IMU_THRESHOLDS_PATH = MODELS_DIR / "imu_standstill.json"
# The rig's model since 2026-10-27: v3.1 (FACTS.md, "Model performance"),
# trained with footage from the dash mount. It expects calibrated features
# (its JSON says so); v2, the thesis's first canonical run, is
# ``--onnx models/gaze_mlp.onnx`` and v3 ``--onnx models/gaze_mlp_v3.onnx``.
DEFAULT_ONNX = MODELS_DIR / "gaze_mlp_v3_1.onnx"


# --- helpers ------------------------------------------------------------

def _bsh(extras: dict[str, float] | None, name: str) -> float:
    if not extras:
        return 0.0
    return float(extras.get(name, 0.0))


def _load_session(onnx_path: Path):
    import onnxruntime as ort

    so = ort.SessionOptions()
    so.intra_op_num_threads = 2
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(
        str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"]
    )


def _load_model_meta(onnx_path: Path) -> dict:
    """Read the sidecar JSON next to an ONNX file (written by export_onnx)."""
    import json as _json

    meta_path = onnx_path.with_suffix(".json")
    if not meta_path.is_file():
        return {}
    try:
        return _json.loads(meta_path.read_text())
    except Exception:
        return {}


def _feature_config_for(meta: dict) -> FeatureConfig:
    """Pick the FeatureConfig that matches a model's blendshape set."""
    names = tuple(meta.get("blendshape_names") or ())
    if not names:
        return FEATURES
    if names == FEATURES_V2.blendshape_names:
        return FEATURES_V2
    if names == FEATURES.blendshape_names:
        return FEATURES
    # Custom set: construct a matching config so the extractor outputs
    # exactly what the model was trained on.
    return FeatureConfig(blendshape_names=names)


def _calibrate(
    cap: cv2.VideoCapture,
    extractor: FaceFeatureExtractor,
    seconds: float,
    fps: int,
    mirror: bool,
    display: bool,
    t_start: float,
    streamer: "MjpegServer | None" = None,
    panel=None,
    ir: IrPolicy | None = None,
    on_capture=None,
) -> Calibration:
    """Run a 5-second neutral-pose calibration and return a Calibration.

    The user is asked to look straight at the (virtual) road during a
    short countdown plus capture window. Frames where no face is
    detected are skipped. We require at least 30 valid frames before
    accepting; otherwise we fall back to identity (no correction).

    ``ir`` keeps the IR LEDs' AUTO rule running, so a calibration in the
    dark lights the cabin during its countdown. ``on_capture`` is called
    once as the capture window opens -- the IMU's rest capture starts
    there, so both measure the same still seconds.
    """
    dataset_front = load_dataset_front_mean()
    target_frames = max(30, int(round(seconds * fps)))
    samples: list[np.ndarray] = []

    countdown_until = time.monotonic() + 3.0
    capture_until: float | None = None
    last = time.monotonic()

    if display:
        cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break
        if mirror:
            frame_bgr = cv2.flip(frame_bgr, 1)

        now = time.monotonic()
        ts_ms = int(round((now - t_start) * 1000.0))
        ff = extractor.extract(frame_bgr, ts_ms)
        if ir is not None and ir.update(ff.valid, now - last):
            print(f"ir: no face for {ir.no_face_seconds:g} s -- on")
        last = now

        in_countdown = now < countdown_until
        if not in_countdown and capture_until is None:
            capture_until = now + seconds
            if on_capture is not None:
                on_capture()

        if not in_countdown and ff.valid:
            samples.append(ff.vec.copy())

        # Calibration is the one moment the user MUST be able to see
        # themselves, so it renders to the stream and the panel too --
        # otherwise a headless board asks for a neutral pose into a void.
        # Only while someone is looking: a status-only server (--web
        # without --web-frames) never wants a frame.
        if display or (streamer is not None and streamer.wanted):
            hud = frame_bgr
            if in_countdown:
                remaining = countdown_until - now
                put(hud, "CALIBRATION", (16, 40), (0, 200, 255), 1.0, 2)
                put(hud, "Look straight at the road", (16, 80),
                    (255, 255, 255), 0.8, 2)
                put(hud, f"Starting in {remaining:.1f}s", (16, 120),
                    (255, 255, 255), 0.8, 2)
                put(hud, "Press 's' to skip", (16, 160),
                    (180, 180, 180), 0.6, 1)
            else:
                remaining = max(0.0, (capture_until or now) - now)
                put(hud, "CALIBRATION - hold still", (16, 40),
                    (0, 200, 255), 1.0, 2)
                put(hud, f"Capturing... {remaining:.1f}s left", (16, 80),
                    (255, 255, 255), 0.8, 2)
                put(hud, f"valid frames: {len(samples)}/{target_frames}",
                    (16, 120), (255, 255, 255), 0.7, 2)
                if not ff.valid:
                    put(hud, "NO FACE - move into frame", (16, 160),
                        (0, 0, 255), 0.8, 2)
            if streamer is not None:
                streamer.update(hud)
            if display:
                cv2.imshow(WINDOW_NAME, hud)
                key = cv2.waitKey(1) & 0xFF
                if key == ord("s"):
                    print("calibration skipped by user")
                    return identity(extractor.feature_dim)
                if key == ord("q"):
                    raise KeyboardInterrupt

        if panel is not None:
            if in_countdown:
                detail = f"starts in {countdown_until - now:.0f}s"
            else:
                detail = f"{len(samples)}/{target_frames} frames"
            panel.update(DisplayState(banner="CALIBRATING",
                                      banner_detail=detail))

        if capture_until is not None and now >= capture_until:
            break
        if len(samples) >= target_frames * 2:  # safety
            break

    if len(samples) < 30:
        print(f"calibration: only {len(samples)} valid frames - skipping correction")
        return identity(extractor.feature_dim)

    user_front = np.mean(np.stack(samples, axis=0), axis=0).astype(np.float32)
    offset = (user_front - dataset_front).astype(np.float32)
    print(f"calibration: {len(samples)} frames, |offset|={np.linalg.norm(offset):.4f}")
    return Calibration(
        offset=offset,
        n_frames=len(samples),
        user_front_mean=user_front,
        dataset_front_mean=dataset_front,
    )


# --- main loop ----------------------------------------------------------

def run(
    camera: int = 1,
    onnx_path: Path = DEFAULT_ONNX,
    mirror: bool = False,
    display: bool = True,
    max_frames: int | None = None,
    calibrate: bool = True,
    calibration_seconds: float = 5.0,
    load_calibration: Path | None = None,
    save_calibration: bool = True,
    autocal: bool = True,
    camera_backend: str = "auto",
    camera_rotate: int = 0,
    camera_full_fov: bool = True,
    driver_crop: int | None = None,
    stream: StreamOptions | None = None,
    oled: OledOptions | None = None,
    buzzer: BuzzerOptions | None = None,
    gpio_buttons: ButtonOptions | None = None,
    ir: IrOptions | None = None,
    imu: ImuOptions | None = None,
    web: WebOptions | None = None,
    test_binds: bool = False,
    drowsiness: DrowsinessConfig | None = None,
    metrics_json: Path | str | None = None,
) -> str | None:
    drowsy = drowsiness or DrowsinessConfig()
    fps = INFER.fps_target

    sess = _load_session(onnx_path)
    in_name = sess.get_inputs()[0].name
    meta = _load_model_meta(onnx_path)
    feat_cfg = _feature_config_for(meta)
    per_frame_dim = int(meta.get("per_frame_dim", feat_cfg.feature_dim))
    model_in_dim = int(meta.get("feature_dim", per_frame_dim))
    use_deltas = bool(meta.get("use_deltas", model_in_dim == 2 * per_frame_dim))
    print(f"live: model={onnx_path.name}  version={meta.get('version', 'v1')}  "
          f"per_frame_dim={per_frame_dim}  in_dim={model_in_dim}  "
          f"deltas={'ON' if use_deltas else 'OFF'}")

    # None: the whole frame, as trained. A width (0 = the frame's height)
    # searches a square that follows the driver (gaze/features.py).
    extractor = FaceFeatureExtractor(
        cfg=feat_cfg,
        crop=None if driver_crop is None else DriverCrop(width=driver_crop))
    if driver_crop is not None:
        print(f"live: driver crop {driver_crop or 'square'} -- MediaPipe "
              "searches around the driver, not the whole frame")
    ema = EMA(alpha=TRAIN.ema_alpha, dim=per_frame_dim)
    prev_vec: np.ndarray | None = None  # for delta features
    gaze_min_dt = 1.0 / max(1e-3, INFER.gaze_infer_hz)
    last_gaze_t = -1e9
    # Last gaze classifier result, held between throttled inferences so
    # the HUD and hysteresis counters see a stable label every frame.
    last_zone: str = "<no face>"
    last_on_road: bool = True
    last_probs: np.ndarray | None = None

    # OFF-ROAD (with its 0.3 s grace), EYES CLOSED (behind the look-down
    # filter and its onset rule), YAWN, PERCLOS, repeated glances and the
    # blink count, at the thresholds above (gaze/detection.py).
    det = Detectors(drowsy, INFER.off_road_seconds)
    blinks = det.blinks

    # Declared before the try below, because its finally reads them: a
    # startup that fails part-way -- the camera not found, the IMU not
    # answering after the buttons and buzzer were claimed -- must still
    # put back what it had opened.
    streamer = panel = pad = horn = lamp = still = cap = None
    recorder = events = policy = menu = switch = None
    cal = None
    cal_dirty = False
    # Set by the menu's SHUTDOWN. Read after the loop, because teardown
    # has to finish first.
    stop_reason: str | None = None
    # Why the loop ended, for the metrics file. Every exit path sets it;
    # "exception" only survives if something raised past the handler.
    end_cause = "exception"

    try:
        # --- headless outputs, opened before the camera so a wiring mistake
        # surfaces in the first second rather than after calibration --------
        streamer: MjpegServer | None = None
        if stream is not None or web is not None:
            # --web alone: the same loopback server, for /status.json, with
            # the frames refused unless --web-frames.
            opts = stream or StreamOptions()
            streamer = MjpegServer(host=opts.host, port=opts.port,
                                   quality=opts.quality,
                                   max_fps=opts.max_fps,
                                   frames=stream is not None or web.frames)
            try:
                streamer.start()
            except OSError as exc:
                if stream is not None:
                    raise
                # --web only: a port someone else holds must not stop the
                # alerts. The console then shows the monitor as not running.
                print(f"web: status server not started on port "
                      f"{opts.port} ({exc}) -- continuing without it")
                streamer = None
            if stream is not None:
                print(streamer.url_hint())
        switch: WebSwitch | None = None
        if web is not None:
            switch = WebSwitch(web.state_dir, web.helper)
            print("web: Web in the menu starts the console; camera picture "
                  + ("ON (--web-frames)" if web.frames else "off"))
        panel = None
        if oled is not None:
            # open_display raises OledUnavailable with the wire to check;
            # let it propagate. A silently dead panel mid-pilot is worse.
            panel = open_display(driver=oled.driver, port=oled.port,
                                 address=oled.address, rotate=oled.rotate,
                                 hz=oled.hz, blink=oled.blink)
            print(f"oled: {oled.driver} at {oled.address:#04x} on i2c-{oled.port}")
        pad = None
        if gpio_buttons is not None:
            # Same rule again: open_buttons raises with the pin to check. On a
            # headless run these are the only controls that exist, so failing
            # to claim one is worth stopping for rather than discovering at a
            # traffic light.
            pad = open_buttons(
                pins=(dict(gpio_buttons.pins) if gpio_buttons.pins else None),
                hold_seconds=gpio_buttons.hold_seconds)
            print(f"buttons: {pad.describe()}")
            print("  calibrate = camera + IMU (car stopped), reset = relax the "
                  "alerts + quiet calibration,\n  menu = press to step, hold "
                  f"{gpio_buttons.hold_seconds:g} s to choose (shutdown is in "
                  "there), mark = numbered log row")
            if pad.disabled:
                print("  (a pin already low at startup is a short, a miswire or "
                      "a jam -- it is disabled, not obeyed)")
        if test_binds:
            # Said out loud, like a turned-down buzzer: a forced standstill
            # left on would silence a pilot run, and nobody would see why.
            print("test item in the menu: FORCE STOP   *** BENCH ONLY ***")
        horn = None
        if buzzer is not None:
            # Same rule as the panel: open_buzzer raises BuzzerUnavailable
            # with the pin to check, and it propagates. An alerting device
            # that failed silently is the one failure a driver cannot notice.
            horn = open_buzzer(pin=buzzer.pin, active_high=buzzer.active_high,
                               passive=buzzer.passive, tone_hz=buzzer.tone_hz,
                               level=buzzer.level)
            # Say it out loud. A turned-down alarm on a pilot run is the kind of
            # thing nobody notices until the data is already worthless.
            turned_down = ("" if buzzer.level >= 1.0 else
                           f"  *** LEVEL {buzzer.level:.2f} - BENCH ONLY ***")
            print(f"buzzer: GPIO{buzzer.pin} "
                  f"active-{'high' if buzzer.active_high else 'low'}"
                  f"{', passive/PWM' if buzzer.passive else ''}{turned_down}")
        lamp = None
        lamps: IrPolicy | None = None
        if ir is not None:
            # AUTO starts dark and comes on after ir.no_face_seconds without a
            # face (gaze/ir.py). Off in the teardown; if the process dies
            # instead, the released pin turns them off.
            lamp = open_ir(pin=ir.pin)
            lamps = IrPolicy(lamp, no_face_seconds=ir.no_face_seconds,
                             forced=ir.always_on)
            print(f"ir: GPIO{ir.pin}, {lamps.mode} (on after "
                  f"{ir.no_face_seconds:g} s without a face)")
        still = None
        if imu is not None:
            # Raises ImuUnavailable with the wire to check, like the rest: a
            # rig told to rest at standstill that cannot tell would alert at
            # every red light without saying why.
            still = open_imu(bus=imu.bus, addr=imu.address, cfg=imu.standstill)
            # The last accepted calibration's thresholds, never below the
            # configured ones, which stay the floor for the next calibration.
            saved_cfg, why = load_thresholds(IMU_THRESHOLDS_PATH, still.base_cfg)
            if saved_cfg is not still.base_cfg:
                still.use_thresholds(saved_cfg)
            elif why != "none saved":
                print(f"imu: {why}")
            print(f"imu: {still.describe()}"
                  + (f" ({why})" if saved_cfg is not still.base_cfg else ""))
            if pad is not None:
                # Straight from the button thread, the moment a contact moves:
                # the IMU must stop believing its shaken samples before the
                # next frame comes round, or a press at a red light reads as
                # pulling away. Held down, the freeze is capped, so a shorted
                # wire cannot keep a stopped verdict standing.
                pad.on_activity = lambda down, t: still.hold_until(
                    t + (PRESS_HOLD_MAX_S if down else PRESS_HOLD_S))

        cap = open_capture(camera, INFER.capture_width, INFER.capture_height,
                           fps, backend=camera_backend, rotate=camera_rotate,
                           full_fov=camera_full_fov)
        if not cap.isOpened():
            raise RuntimeError(f"could not open camera {camera} "
                                f"(backend={camera_backend})")
        actual_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        pixfmt = fourcc_name(cap.get(cv2.CAP_PROP_FOURCC))
        print(f"camera: {actual_w}x{actual_h} @ {actual_fps:.1f} fps  [{pixfmt}] "
              f"(requested {INFER.capture_width}x{INFER.capture_height} "
              f"@ {fps} fps)")
        # A camera that quietly negotiated a low rate does not look like a
        # fault, it looks like the detector being bad. Below one sample per
        # blink_min_seconds a single frame already lasts longer than the
        # blink debounce, so one frame of eyelid noise scores as a blink, and
        # every closure is timed in coarse whole-frame steps against the
        # 0.4 s long-closure edge. Say so at startup rather than letting a
        # demo run unsound.
        floor_hz = 1.0 / drowsy.blink_min_seconds
        if 0.0 < actual_fps < floor_hz:
            print(f"  WARNING: {actual_fps:.1f} fps is below the {floor_hz:.1f} fps "
                  "drowsiness floor -- one frame outlasts the\n"
                  f"           {drowsy.blink_min_seconds:.2f} s blink debounce, "
                  "so single-frame eyelid noise counts as a blink,\n"
                  "           and closures are timed only to the frame. On a "
                  "USB webcam this usually\n"
                  "           means the camera fell back to uncompressed YUYV. "
                  "Try a smaller frame size,\n"
                  "           or a camera that does MJPG.")

        t_start = time.monotonic()
        fps_window: deque[float] = deque(maxlen=30)
        mp_lat_ms: deque[float] = deque(maxlen=60)
        nn_lat_ms: deque[float] = deque(maxlen=60)
        total_lat_ms: deque[float] = deque(maxlen=60)
        frame_count = 0

        # Edge-triggered session counters.
        off_road_events = Counter()
        long_closure_events = Counter()
        yawn_events = Counter()

        # Opened after the startup calibration, once the run proper starts.
        recorder: RunMetrics | None = None
        events: EventLog | None = None
        # Every IMU calibration's report, for the metrics file. The startup
        # one happens before the recorder exists.
        imu_calibrations: list[dict] = []

        def _calibrate_imu_after() -> str:
            """Finish the IMU's rest capture; the panel's line about it. An
            accepted one is kept for the next start too."""
            if still is None:
                return ""
            report = still.finish_rest_capture()
            imu_calibrations.append(report)
            if recorder is not None:
                recorder.add_context(imu_calibrations=imu_calibrations)
            if report["accepted"]:
                print(f"imu: rest {report['rest_vibration_g']:.4f} g, "
                      f"{report['rest_rotation_dps']:.3f} dps -> stopped under "
                      f"{report['vibration_g']:.4f} g and "
                      f"{report['rotation_dps']:.3f} dps")
                if save_calibration:
                    try:
                        save_thresholds(IMU_THRESHOLDS_PATH, still.cfg, report)
                    except OSError as exc:
                        print(f"imu: could not save {IMU_THRESHOLDS_PATH} ({exc})")
                return "IMU set"
            print(f"imu: calibration refused ({report['why']}) -- thresholds "
                  f"stay at {still.cfg.vibration_g:g} g, "
                  f"{still.cfg.rotation_dps:g} dps")
            return "IMU kept: moving?"

        def _save_cal(c: Calibration) -> bool:
            """Save the reference; a full card is said, never raised."""
            if not save_calibration or c.n_frames <= 0:
                return False
            try:
                c.save(CALIBRATION_PATH)
            except OSError as exc:
                print(f"calibration: could not save {CALIBRATION_PATH} ({exc})")
                return False
            return True

        # --- calibration ----------------------------------------------------
        dataset_front = load_dataset_front_mean()
        cal: Calibration | None = None
        if load_calibration is not None or (autocal and calibrate):
            # A saved reference that cannot be used here -- truncated by a
            # power cut, or from another model -- is said in one line and
            # dropped. It must never crash: under Restart=always that would
            # be a restart loop with the alerts off.
            path = load_calibration or CALIBRATION_PATH
            cal, why = load_saved(path, per_frame_dim)
            if cal is not None:
                print(f"loaded calibration from {path} (n={cal.n_frames}, "
                      f"|offset|={np.linalg.norm(cal.offset):.4f})")
            elif path.is_file() or load_calibration is not None:
                print(f"calibration: {why} -- not used")
        if cal is None and calibrate and not autocal:
            cal = _calibrate(
                cap, extractor, calibration_seconds, fps,
                mirror=mirror, display=display, t_start=t_start,
                streamer=streamer, panel=panel, ir=lamps,
                on_capture=still.start_rest_capture if still is not None else None,
            )
            if _save_cal(cal):
                print(f"saved calibration to {CALIBRATION_PATH}")
            _calibrate_imu_after()
        if cal is None:
            cal = identity(per_frame_dim)
            if autocal:
                # A first install: no correction until the drive gives the
                # auto-calibration its first 30 on-road frames, or button 1
                # takes a reference.
                print("calibration: none yet -- uncorrected until the "
                      "auto-calibration or a start over sets one")
            if meta.get("calibrated_features"):
                # v3 and v3.1 were trained on calibrated features;
                # uncorrected, they read worse than v2 would.
                print(f"calibration: {onnx_path.name} expects calibrated "
                      "features -- press button 1 (start over) facing the road")
        # The rolling reference (gaze/autocal.py); None under --no-autocal.
        auto = AutoCalibrator(cal, dataset_front) if autocal else None
        cal_dirty = False
        last_cal_save = time.monotonic()

        # --- buttons + mouse input -----------------------------------------
        # Anchor the HUD to the frame the camera actually delivered - the
        # capture size is configurable now, so a hardcoded 1280 would put the
        # right-hand column and both buttons off-screen.
        btn_calibrate = Button("CALIBRATE", (actual_w - 16 - 140, 12, 140, 36),
                               color=(60, 130, 200))
        btn_reset = Button("RESET", (actual_w - 16 - 140 - 100, 12, 90, 36),
                           color=(110, 110, 110))
        pending_action: dict[str, bool] = {"calibrate": False, "reset": False,
                                           "mark": False, "menu": False,
                                           "menu_select": False}
        # MARK numbers run for the whole run, through resets, so a number
        # written on paper names one row of the event log.
        mark_count = 0
        # What the panel shows when no alert wants it: a MARK number or a
        # calibration's result, as (banner, detail), until banner_until.
        banner_note: tuple[str, str] = ("", "")
        banner_until = -1.0
        # Moving, Stopped or Break, from the standstill verdict (gaze/imu.py).
        # Alerting rests unless Moving; moved_at is when it last pulled away,
        # for the policy's hold on DOUBLE.
        vehicle = VehicleState()
        breaks = 0
        # What sounds and what the panel shows (gaze/alert_policy.py). The
        # detections still go to the event log unchanged.
        policy = AlertPolicy(off_road_double_s=INFER.off_road_seconds)
        # The startup BEEP goes out once the first frame has been processed.
        beeped = False
        # A reference taken on demand, while it collects face frames: the
        # reset button's quiet calibration ("quiet") or button 1's start over
        # ("start_over"). None otherwise. The newer one supersedes.
        capture: ReferenceCapture | None = None
        capture_kind = ""
        # Button 1 at a stop: the IMU's rest capture waits for the hand to
        # leave the case (imu_cal_pending, the press time), then runs until
        # imu_cal_until.
        imu_cal_pending: float | None = None
        imu_cal_until: float | None = None
        imu_note = ""
        # Whether the IR latch's switch-on has been written to the log yet.
        ir_on_logged = False

        # The menu (gaze/buttons.py: press steps, hold chooses; gaze/menu.py:
        # when it may be open). The settings it changes:
        buzzer_muted = False
        standstill_enabled = True
        # The test item (--test-binds): standstill_override True forces the
        # vehicle stopped. Web sits where TEST ALERT was until 2026-10-28.
        standstill_override: bool | None = None
        menu = Menu(("buzzer", "ir", "standstill")
                    + (("web",) if switch is not None else ())
                    + (("force_stop",) if test_binds else ())
                    + ("shutdown",))
        menu_seconds = 0.0
        # The last cue played and when, for the console's live view.
        last_cue: tuple[str, float] | None = None
        next_status = 0.0
        web_fault_said = False

        def _menu_closed(reason: str, t: float) -> None:
            # Every paused alert times afresh, as on a stop -- except the
            # closure timer when URGENT from closed eyes is what closed it.
            det.reset_timers(eyes=reason != "urgent")
            if events is not None:
                events.marker("MENU CLOSE", t, reason)
            print(f"menu: closed ({reason})")

        def _mouse(event, x, y, flags, _userdata):
            if event != cv2.EVENT_LBUTTONDOWN:
                return
            if btn_calibrate.hit(x, y):
                pending_action["calibrate"] = True
                btn_calibrate.flash(time.monotonic())
            elif btn_reset.hit(x, y):
                pending_action["reset"] = True
                btn_reset.flash(time.monotonic())

        if display:
            cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
            cv2.setMouseCallback(WINDOW_NAME, _mouse)

        print(f"live: gaze={onnx_path.name}  off_road={INFER.off_road_seconds:.2f}s  "
              f"long_closure={drowsy.long_closure_seconds:.2f}s  "
              f"yawn={drowsy.yawn_seconds:.2f}s")
        # "on-screen" rather than "buttons" -- gaze/buttons.py prints a line
        # with that word above, and two different meanings of it two lines
        # apart is how someone ends up looking for a GPIO named CALIBRATE.
        print("on-screen: CALIBRATE / RESET   "
              "keys: q=quit r=reset c=recalibrate m=mark n=menu y=choose")

        def _relax(clear_ir: bool) -> None:
            """Clear the sticky state, so every alert ends and times afresh.

            The reset button (with ``clear_ir``) and the end of a calibration.
            Untouched: the session counters, the logs, the menu's settings.
            The IR latch is sticky too, but a calibration keeps it -- it may
            have just come on for that calibration's sake.
            """
            nonlocal prev_vec, last_gaze_t, last_zone, last_on_road, last_probs
            nonlocal ir_on_logged
            ema.reset()
            prev_vec = None
            last_gaze_t = -1e9
            last_zone = "<no face>"
            last_on_road = True
            last_probs = None
            det.relax()
            if clear_ir and lamps is not None:
                ir_on_logged = False
                if lamps.reset():
                    print("ir: latch cleared -- off until the face is lost again")

        # As many face frames as the full calibration captures.
        quiet_target = max(30, int(round(calibration_seconds * fps)))

        def _menu_view(item: str) -> tuple[str, str]:
            """(banner, detail) for a menu item as it stands now."""
            if item == "buzzer":
                if horn is None:
                    return "Buzzer", "not fitted"
                return "Buzzer", ("MUTED - hold: on" if buzzer_muted
                                  else "ON - hold: mute")
            if item == "ir":
                if lamps is None:
                    return "IR LEDs", "not fitted"
                return "IR LEDs", (f"{lamps.mode} - hold: "
                                   + ("auto" if lamps.forced else "on"))
            if item == "standstill":
                if still is None:
                    return "IMU", "no --imu"
                return "IMU", ("ON - hold: off" if standstill_enabled
                               else "OFF - hold: on")
            if item == "force_stop":
                return "Force stop", ("STOPPED - hold: off" if standstill_override
                                      else "hold: force")
            if item == "web" and switch is not None:
                return switch.view()
            return "Shutdown", "hold: power off"

        def _menu_choose(item: str) -> None:
            """What a hold does to the item on show. Each change is a marker
            row in the event log, so a run's settings can be reconstructed."""
            nonlocal buzzer_muted, standstill_enabled, standstill_override
            nonlocal stop_reason
            t = time.monotonic()
            marker = None
            if item == "buzzer" and horn is not None:
                buzzer_muted = not buzzer_muted
                marker = "BUZZER OFF" if buzzer_muted else "BUZZER ON"
            elif item == "ir" and lamps is not None:
                lamps.set_forced(not lamps.forced)
                marker = "IR FORCED" if lamps.forced else "IR AUTO"
            elif item == "standstill" and still is not None:
                # OFF means the alerts never rest, whatever the IMU says.
                standstill_enabled = not standstill_enabled
                marker = "STANDSTILL ON" if standstill_enabled else "STANDSTILL OFF"
            elif item == "force_stop":
                standstill_override = None if standstill_override else True
                marker = "TEST"
            elif item == "web" and switch is not None:
                # Not logged here: WEB ON / WEB OFF are written when the
                # console is seen to come up or go down, whoever asked.
                print(f"menu: web {switch.toggle(t)}")
                return
            elif item == "shutdown":
                stop_reason = "shutdown"
                print("menu: shutdown")
                return
            if marker is None:
                print(f"menu: {item} is not fitted -- nothing to change")
                return
            if events is not None:
                events.marker(marker, t)
            print(f"menu: {marker.lower()}")

        nonlocal_metrics: dict[str, float] = {
            "session_t0": time.monotonic(),
            "off_road_seconds_total": 0.0,
            "standstill_seconds_total": 0.0,
            "urgent_seconds_total": 0.0,
            "viewer_seconds_total": 0.0,
        }

        if metrics_json is not None:
            recorder = RunMetrics(
                metrics_json,
                context={
                    "model": {"file": onnx_path.name,
                              "version": meta.get("version", "v1"),
                              "in_dim": model_in_dim},
                    "camera": {"index": camera, "backend": camera_backend,
                               "rotate": camera_rotate, "full_fov": camera_full_fov,
                               "driver_crop": driver_crop,
                               "width": actual_w, "height": actual_h,
                               "fps_reported": round(actual_fps, 2),
                               "pixfmt": pixfmt},
                    "outputs": {"display": display, "stream": stream is not None,
                                "oled": panel is not None, "buzzer": horn is not None,
                                "buttons": pad is not None, "ir": lamp is not None,
                                "imu": still is not None,
                                # The console could be switched on from the
                                # menu; WEB ON / WEB OFF rows say whether it
                                # was, drive.viewer_seconds whether anyone
                                # watched the HUD.
                                "web": (None if web is None
                                        else {"frames": web.frames})},
                    "calibration_frames": cal.n_frames,
                    # "auto": the continuous reference (gaze/autocal.py);
                    # "5s": --no-autocal, the 5 s calibration as before.
                    "calibration_mode": "auto" if autocal else "5s",
                    # True means the menu could force a standstill (and,
                    # before 2026-10-28, sound a test alert). The TEST rows
                    # in events.csv say whether anyone did.
                    "test_binds": test_binds,
                    "thresholds": {"off_road_seconds": INFER.off_road_seconds,
                                   "gaze_infer_hz": INFER.gaze_infer_hz,
                                   **asdict(drowsy),
                                   # As configured; each calibration's result
                                   # is in imu_calibrations.
                                   "standstill": (asdict(still.base_cfg)
                                                  if still is not None else None),
                                   "ir_no_face_seconds": (ir.no_face_seconds
                                                          if ir is not None
                                                          else None)},
                    "imu_calibrations": imu_calibrations,
                },
                snapshot=lambda: {
                    "off_road": off_road_events.count,
                    "off_road_seconds": round(
                        nonlocal_metrics["off_road_seconds_total"], 2),
                    "long_closure": long_closure_events.count,
                    "yawn": yawn_events.count,
                    "blink": blinks.count,
                    "standstill_seconds": round(
                        nonlocal_metrics["standstill_seconds_total"], 2),
                },
                # Schema 4: what the driver heard, and how the drive went.
                drive=lambda: {
                    "cues": dict(policy.counts),
                    "urgent_seconds": nonlocal_metrics["urgent_seconds_total"],
                    "menu_seconds": menu_seconds,
                    # Seconds the HUD was drawn for a viewer (stream or
                    # console). Frame times from those seconds carry the
                    # drawing and a JPEG encode.
                    "viewer_seconds": nonlocal_metrics["viewer_seconds_total"],
                    "breaks": breaks,
                    "autocal_updates": auto.updates if auto is not None else 0,
                    "autocal_drift": (round(auto.drift, 4) if auto is not None
                                      else None),
                },
            )
            print(f"metrics: writing {recorder.path} (rewritten each minute)")
            # Named after the path RunMetrics settled on, so a directory
            # argument still gives one stem for all three files. A failure to
            # open is printed and leaves the log off; it never stops the run.
            events = EventLog(recorder.path, gaze_hz=INFER.gaze_infer_hz,
                              motion=still is not None)
            if events.ok:
                recorder.add_context(event_log={
                    "events_csv": events.events_path.name,
                    "gaze_csv": events.gaze_path.name,
                    "motion_csv": (events.motion_path.name
                                   if events.motion_path is not None else None),
                    "t0_local": events.t0_iso,
                })
                print(f"events: writing {events.events_path.name} and "
                      f"{events.gaze_path.name} next to it"
                      + (f", and {events.motion_path.name}"
                         if events.motion_path is not None else ""))

        # The first frame's dt is measured from here, not from before the
        # startup calibration above. Carried across it, that one dt would be
        # the calibration's ~8 s, and a single closed, yawning or off-road
        # first frame would trip its timed alert outright -- and park 8 s of
        # closure in PERCLOS.
        last_frame_time = time.monotonic()

        while True:
            t_iter0 = time.monotonic()
            nn_ms: float | None = None
            ok, frame_bgr = cap.read()
            if not ok:
                end_cause = "camera_read_failed"
                break
            if mirror:
                frame_bgr = cv2.flip(frame_bgr, 1)

            now = time.monotonic()
            dt = now - last_frame_time
            last_frame_time = now
            fps_window.append(1.0 / dt if dt > 0 else 0.0)
            ts_ms = int(round((now - t_start) * 1000.0))

            t_mp0 = time.monotonic()
            ff = extractor.extract(frame_bgr, ts_ms)
            mp_ms = (time.monotonic() - t_mp0) * 1000.0
            mp_lat_ms.append(mp_ms)

            if lamps is not None and lamps.update(ff.valid, dt):
                print(f"ir: no face for {lamps.no_face_seconds:g} s -- on")
            if capture is not None and ff.valid:
                # Raw, before the old reference: the new one replaces it.
                capture.feed(ff.vec, dt)

            zone: str = "<no face>"
            on_road = True
            eye_avg = jaw_open = 0.0
            probs: np.ndarray | None = None
            # (zone, on_road, top_prob) when the classifier ran this frame;
            # written to the event log once frame_ms has been taken.
            gaze_row: tuple[str, bool, float] | None = None

            if ff.valid:
                # Always EMA-smooth so the feature stream is stable even
                # when we don't run the classifier on this tick.
                vec = ema(cal.apply(ff.vec))

                if (now - last_gaze_t) >= gaze_min_dt:
                    if use_deltas:
                        delta = (
                            vec - prev_vec if prev_vec is not None
                            else np.zeros_like(vec)
                        )
                        prev_vec = vec
                        model_in = np.concatenate([vec, delta]).astype(np.float32)
                    else:
                        model_in = vec.astype(np.float32)
                    t_nn0 = time.monotonic()
                    logits = sess.run(None, {in_name: model_in[None, :]})[0]
                    nn_ms = (time.monotonic() - t_nn0) * 1000.0
                    nn_lat_ms.append(nn_ms)
                    last_probs = softmax(logits[0])
                    cls_idx = int(np.argmax(last_probs))
                    last_zone = GAZE_ZONES[cls_idx]
                    last_on_road = is_on_road(last_zone)
                    last_gaze_t = now
                    gaze_row = (last_zone, last_on_road,
                                float(last_probs[cls_idx]))

                zone = last_zone
                on_road = last_on_road
                probs = last_probs

                eye_avg = 0.5 * (_bsh(ff.blendshapes, "eyeBlinkLeft")
                                 + _bsh(ff.blendshapes, "eyeBlinkRight"))
                jaw_open = _bsh(ff.blendshapes, "jawOpen")
            else:
                ema.reset()
                prev_vec = None
                last_gaze_t = -1e9
                last_zone = "<no face>"
                last_on_road = True
                last_probs = None
                zone = last_zone
                on_road = last_on_road
                probs = last_probs

            # Vehicle stopped: alerting rests (gaze/imu.py). The timers are
            # reset on the way in and not fed while it lasts, so nothing
            # carries across a stop: a glance that began at a red light
            # does not count toward OFF-ROAD once the car pulls away.
            # PERCLOS is frozen rather than emptied -- its 60 s window then
            # covers driving time only, and stop-and-go traffic does not
            # keep throwing its history away.
            # The menu can switch the rest off (alerts then never rest),
            # and a test item can force it on. A stop that lasts BREAK_S is
            # a break: PERCLOS starts afresh, and the IR LEDs, unless
            # forced on, go dark and look for the face again -- someone
            # else may be driving off.
            entered = vehicle.update(
                bool(standstill_override if standstill_override is not None
                     else standstill_enabled and still is not None
                     and still.stationary), now)
            stopped = not vehicle.moving
            if entered == STOPPED:
                det.reset_timers()
            if lamps is not None and lamps.probe(vehicle.stopped_for(now)):
                # A stop: nothing can alert, so it is safe to look for the
                # face without the LEDs (gaze/ir.py). Dark? The 3 s rule
                # turns them back on.
                ir_on_logged = False
                if events is not None:
                    events.marker("IR OFF", now, "stop")
                print(f"ir: stopped {lamps.probe_after_s:g} s -- off to "
                      "see whether the face is found without them")
            if entered == BREAK:
                det.perclos.reset()
                breaks += 1
                if events is not None:
                    events.marker("BREAK", now)
                print(f"imu: stopped {vehicle.break_seconds:g} s -- a break; "
                      "PERCLOS starts afresh")
                if lamps is not None and not lamps.forced:
                    ir_on_logged = False
                    if lamps.reset():
                        if events is not None:
                            events.marker("IR OFF", now, "break")
                        print("ir: break -- off until the face is lost again")
            if entered in (STOPPED, MOVING):
                if events is not None:
                    events.standstill(stopped, now)
                print("imu: stopped -- alerts resting" if stopped
                      else "imu: moving -- alerts on")
            if events is not None and still is not None:
                # The IMU's own verdict, not a forced one: this file is
                # calibration data.
                events.motion(now, still.vibration_g, still.rotation_dps,
                              still.stationary)

            if stopped:
                nonlocal_metrics["standstill_seconds_total"] += dt
            if menu.is_open:
                menu_seconds += dt
            # Every timed detector (gaze/detection.py): the look-down
            # filter on the eyes, the grace on OFF-ROAD, repeated glances.
            # The zone is the classifier's held result, so a look down at
            # the wheel keeps filtering the closure between inferences.
            # The open menu pauses everything but EYES CLOSED.
            d = det.update(dt, ff.valid, zone, on_road, eye_avg, jaw_open,
                           resting=stopped, menu_open=menu.is_open)
            if auto is not None and gaze_row is not None:
                # At the classifier's 10 Hz, the raw vector with the
                # on-road call made under the current reference. Not
                # buffered at a stop, in a break or with the menu open.
                auto.feed(now, ff.vec, last_on_road, moving=vehicle.moving,
                          menu_open=menu.is_open)
            perclos = d.perclos
            off_road_alert = d.off_road
            long_closure_alert = d.long_closure
            yawn_alert = d.yawn
            perclos_alert = d.perclos_alert

            # Edge-triggered counters.
            off_road_events.update(off_road_alert)
            long_closure_events.update(long_closure_alert)
            yawn_events.update(yawn_alert)

            if off_road_alert:
                nonlocal_metrics["off_road_seconds_total"] += dt

            frame_ms = (time.monotonic() - t_iter0) * 1000.0
            total_lat_ms.append(frame_ms)
            if recorder is not None:
                recorder.record(mp_ms, nn_ms, frame_ms, ff.valid)

            # The detection set, at the cited thresholds: what the event log
            # records and the HUD lists. What the driver hears and what the
            # panel shows are the policy's call, further down.
            alerts: list[str] = []
            alert_words: list[str] = []
            if off_road_alert:
                alerts.append(f"OFF-ROAD >{INFER.off_road_seconds:.1f}s")
                alert_words.append("OFF-ROAD")
            if long_closure_alert:
                alerts.append(f"EYES CLOSED >{drowsy.long_closure_seconds:.1f}s")
                alert_words.append("EYES CLOSED")
            if yawn_alert:
                alerts.append("YAWN")
                alert_words.append("YAWN")
            if perclos_alert:
                alerts.append("DROWSY (PERCLOS)")
                alert_words.append("DROWSY")
            if not ff.valid:
                alerts.append("NO FACE")
            if stopped:
                alerts.append("STOPPED - alerts resting"
                              + (" (forced)" if standstill_override else ""))

            if not beeped:
                # The monitor is up: one frame has gone all the way through.
                policy.request("BEEP", now)
                beeped = True
            decision = policy.update(now, Inputs(
                off_road_s=d.off_road_s,
                eyes_closed_s=d.eyes_closed_s,
                perclos_alert=perclos_alert,
                glances=d.glances,
                glances_active=d.glances_active,
                face=ff.valid,
                ir_on=lamps.is_on if lamps is not None else None,
                moving=not stopped,
                since_moving=vehicle.since_moving(now),
                menu_open=menu.is_open,
                muted=buzzer_muted,
            ))
            shown = decision.screen
            if decision.urgent:
                nonlocal_metrics["urgent_seconds_total"] += dt
            urgent_on = shown is not None and shown.view == "urgent"
            closed_why = menu.update(now, urgent_on)
            if closed_why is not None:
                _menu_closed(closed_why, now)
            if (auto is not None and vehicle.moving and not menu.is_open
                    and capture is None):
                # Paused at a stop and while the menu is open; a reference
                # being taken on demand outranks it.
                new_cal = auto.update(now)
                if new_cal is not None:
                    cal = new_cal
                    cal_dirty = True
                    # The smoothed features and their deltas were made with
                    # the old offset.
                    ema.reset()
                    prev_vec = None
            if (cal_dirty and save_calibration
                    and now - last_cal_save >= AUTOCAL_SAVE_S):
                # Each minute, so a power cut keeps the last minute's.
                cal_dirty = not _save_cal(cal)
                last_cal_save = now
            menu_view = (_menu_view(menu.item) if menu.is_open else None)
            if menu_view is not None:
                # The Web item's detail is a block of lines on the panel.
                alerts.append(f"MENU {menu_view[0]}: "
                              + menu_view[1].replace("\n", " | "))
            if shown is not None:
                alerts.append(f"PANEL {shown.word}")
            if decision.cue is not None:
                alerts.append(f"SOUND {decision.cue}")
            # What the menu changed, kept in view on the panel's footer.
            flags = tuple(f for f, on in (
                ("MUTE", buzzer_muted),
                ("IR", lamps is not None and lamps.is_on),
                ("NOIMU", still is not None and not standstill_enabled),
            ) if on)

            if events is not None:
                # After frame_ms on purpose: logging must not show up in
                # the latency figures. The detections, not the sounds, so
                # episodes stay comparable with every run before 10-23;
                # the SOUND rows say what the driver heard.
                if gaze_row is not None:
                    events.gaze(now, *gaze_row, eye_avg=eye_avg)
                elif not ff.valid:
                    events.no_face(now)
                events.update_alerts(alert_words, now)
                if d.glances:
                    events.marker("REPEATED GLANCES", now,
                                  f"{det.glances.total:.1f}")
                for snd in decision.ended:
                    events.sound(snd.cue, snd.start, snd.end, snd.how)
                if lamps is not None and lamps.latched and not ir_on_logged:
                    events.marker("IR ON", now)
                    ir_on_logged = True

            if panel is not None:
                # Everything that is true goes in; gaze/oled.py picks the
                # one view to show, in the policy's priority order. The
                # open menu owns the panel (only URGENT outranks it, and
                # URGENT closes it), so a hold acts on the item shown.
                view = shown.view if shown is not None else None
                panel.update(DisplayState(
                    zone=zone if ff.valid else "-",
                    on_road=on_road,
                    face=ff.valid,
                    perclos=perclos,
                    fps=float(np.mean(fps_window)) if fps_window else 0.0,
                    calibrated=cal.n_frames > 0,
                    urgent=shown.word if view == "urgent" else None,
                    no_face=view == "no_face",
                    steady=((shown.word, shown.detail)
                            if view == "steady" else None),
                    drowsy=view == "drowsy",
                    menu=menu_view,
                    banner=banner_note[0] if now < banner_until else None,
                    banner_detail=banner_note[1],
                    # MONITORING while moving; the detail view at a stop,
                    # which is how a tester sees the camera has the driver.
                    moving=not stopped,
                    dim=lamps is not None and lamps.is_on,
                    flags=flags,
                ))

            if horn is not None:
                # One sound at a time, chosen by the policy: the alarm, or
                # the one-shot that starts on this frame. Mute reached the
                # policy, so a muted run is handed nothing here -- which
                # the panel's footer and the event log both say.
                horn.set_urgent(decision.urgent)
                if decision.cue is not None and decision.cue != "URGENT":
                    horn.play(decision.cue)
            if decision.cue is not None:
                last_cue = (decision.cue, now)

            # The web console is a convenience and the alerts are not: any
            # fault in feeding it is said once and the loop carries on, the
            # contract EventLog keeps for a full card.
            try:
                if switch is not None:
                    # A stat a second; the helper it may have started runs
                    # on its own and is only polled here.
                    change = switch.poll(now)
                    if change is not None:
                        kind, who = change
                        if kind == "failed":
                            print(f"web: failed -- {who}")
                        else:
                            # Spelled out, so tests/test_live_static.py can
                            # check both names against MARKERS.
                            if events is not None and kind == "on":
                                events.marker("WEB ON", now, who)
                            elif events is not None:
                                events.marker("WEB OFF", now, who)
                            # On: the Wi-Fi block stays up long enough to
                            # read the passphrase off and type it, which the
                            # menu's 10 s idle close does not allow.
                            banner_note = (("WEB ON", switch.view()[1])
                                           if kind == "on" else ("WEB OFF", who))
                            banner_until = now + (WEB_BANNER_SECONDS
                                                  if kind == "on"
                                                  else BANNER_SECONDS)
                            print(f"web: console {kind} ({who})"
                                  + (f", PIN {switch.pin}" if kind == "on"
                                     else ""))
                if streamer is not None and now >= next_status:
                    # For the console. A new dict each time: the HTTP thread
                    # reads it without a lock.
                    next_status = now + STATUS_SECONDS
                    streamer.set_status({
                        "run": (recorder.path.stem if recorder is not None
                                else None),
                        "t_s": round(now - nonlocal_metrics["session_t0"], 1),
                        "frames": web is not None and web.frames,
                        "viewers": streamer.clients,
                        "face": bool(ff.valid),
                        "zone": zone,
                        "on_road": bool(on_road),
                        "top_prob": (round(float(np.max(probs)), 3)
                                     if probs is not None else None),
                        "detections": list(alert_words),
                        "panel": shown.word if shown is not None else None,
                        "cue": last_cue[0] if last_cue is not None else None,
                        "cue_ago_s": (round(now - last_cue[1], 1)
                                      if last_cue is not None else None),
                        "moving": not stopped,
                        "stopped_s": (round(vehicle.stopped_for(now), 1)
                                      if stopped else 0.0),
                        "menu_open": menu.is_open,
                        "buzzer_muted": (buzzer_muted if horn is not None
                                         else None),
                        "ir": lamps.mode if lamps is not None else None,
                        "standstill": (standstill_enabled if still is not None
                                       else None),
                        "fps": (round(float(np.mean(fps_window)), 1)
                                if fps_window else 0.0),
                        "perclos": round(float(perclos), 4),
                        "calibrated": cal.n_frames,
                        "marks": mark_count,
                        "counts": {"off_road": off_road_events.count,
                                   "long_closure": long_closure_events.count,
                                   "yawn": yawn_events.count,
                                   "blink": blinks.count},
                        "cues": dict(policy.counts),
                    })
            except Exception as exc:   # noqa: BLE001 -- see above
                if not web_fault_said:
                    web_fault_said = True
                    print(f"web: fault feeding the console, carrying on "
                          f"without it ({exc!r})")

            # ---------------- HUD ----------------
            # Drawn for a window, or while a stream or console viewer is
            # attached -- not merely because a server exists, so a console
            # nobody is watching costs the frame loop nothing.
            if streamer is not None and streamer.wanted:
                nonlocal_metrics["viewer_seconds_total"] += dt
            if display or (streamer is not None and streamer.wanted):
                hud = frame_bgr

                if ff.valid and ff.landmarks_xy is not None:
                    draw_landmarks(hud, ff.landmarks_xy)
                    if ff.rotation is not None:
                        draw_pose_axes(hud, ff.landmarks_xy, ff.rotation)

                # Top-left status.
                color_zone = (0, 220, 0) if on_road else (0, 165, 255)
                put(hud, f"gaze: {zone}", (16, 32), color_zone, 0.8, 2)
                put(hud, f"on-road: {'yes' if on_road else 'NO'}", (16, 60), color_zone)
                put(hud, f"PERCLOS: {perclos*100:5.1f}%", (16, 84),
                    (0, 0, 255) if perclos_alert else (255, 255, 255))
                put(hud, f"FPS: {np.mean(fps_window):4.1f}", (16, 108))
                cal_tag = (f"calibrated (n={cal.n_frames})"
                           if cal.n_frames > 0 else "no calibration")
                put(hud, cal_tag, (16, 132), (180, 180, 180), 0.5, 1)

                # Active alerts directly under the status block.
                for i, msg in enumerate(alerts):
                    put(hud, msg, (16, 162 + 28 * i), (0, 0, 255), 0.8, 2)

                # Right column: model view, probabilities, latencies, counters,
                # and the mouse buttons. For a window, or the --stream tunnel a
                # developer watches -- not the web console's picture: at 640 px
                # the column covers the driver (an author, 2026-10-28), and the
                # page shows the same state beside it.
                if display or stream is not None:
                    col_x = actual_w - 16 - 240
                    draw_zone_panel(hud, probs, zone if ff.valid else None,
                                    (col_x, 60))
                    draw_top_probs(hud, probs, (col_x, 60 + 220))

                    session_t = now - nonlocal_metrics["session_t0"]
                    blink_rate = (
                        blinks.count / max(session_t / 60.0, 1e-6)
                        if session_t > 5.0 else 0.0
                    )
                    latency_rows: list[tuple[str, str]] = [
                        ("MediaPipe ms", f"{np.mean(mp_lat_ms):5.1f}" if mp_lat_ms else "-"),
                        ("ONNX ms",      f"{np.mean(nn_lat_ms):5.1f}" if nn_lat_ms else "-"),
                        ("frame ms",     f"{np.mean(total_lat_ms):5.1f}" if total_lat_ms else "-"),
                        ("eye blink",    f"{(_bsh(ff.blendshapes, 'eyeBlinkLeft') + _bsh(ff.blendshapes, 'eyeBlinkRight'))/2:.2f}"),
                        ("jaw open",     f"{_bsh(ff.blendshapes, 'jawOpen'):.2f}"),
                    ]
                    draw_metrics_panel(hud, (col_x, 60 + 220 + 110), 240,
                                       latency_rows, title="latency / signals")

                    metric_rows: list[tuple[str, str]] = [
                        ("session",        f"{session_t:6.1f}s"),
                        ("off-road events", f"{off_road_events.count}"),
                        ("off-road time",  f"{nonlocal_metrics['off_road_seconds_total']:5.1f}s"),
                        ("long closures",  f"{long_closure_events.count}"),
                        ("yawns",          f"{yawn_events.count}"),
                        ("blinks",         f"{blinks.count}"),
                        ("blink/min",      f"{blink_rate:5.1f}"),
                    ]
                    draw_metrics_panel(hud, (col_x, 60 + 220 + 110 + 130), 240,
                                       metric_rows, title="session metrics")

                    btn_calibrate.draw(hud, now)
                    btn_reset.draw(hud, now)

                if streamer is not None:
                    streamer.update(hud)

                if display:
                    cv2.imshow(WINDOW_NAME, hud)
                    key = cv2.waitKey(1) & 0xFF
                    if key == ord("q"):
                        end_cause = "quit_key"
                        break
                    if key == ord("r"):
                        pending_action["reset"] = True
                    if key == ord("c"):
                        pending_action["calibrate"] = True
                    if key == ord("m"):
                        pending_action["mark"] = True
                    if key == ord("n"):
                        pending_action["menu"] = True
                    if key == ord("y"):
                        pending_action["menu_select"] = True

            # The buttons and the action queue sit OUTSIDE the HUD block on
            # purpose. The HUD is skipped on a headless run, which is exactly
            # the run with no keyboard and no window -- so handling actions
            # in there would have made them work everywhere except where
            # they are the only interface there is.
            if pad is not None:
                for action in pad.poll():
                    if action in pending_action:
                        pending_action[action] = True
                    else:
                        # ButtonPanel refuses unknown names at startup, so
                        # this is an action added there and not here. Say
                        # so and carry on -- the old catch-all ended the
                        # run on any name it did not recognise.
                        print(f"button: {action} is not handled here; ignored")

            if pending_action["menu"]:
                pending_action["menu"] = False
                # Closed -> first item -> ... -> last item -> closed, moving
                # or not. Silent either way: a menu press is no TICK.
                t_menu = time.monotonic()
                step = menu.press(t_menu)
                if step == "opened":
                    if events is not None:
                        events.marker("MENU OPEN", t_menu,
                                      "moving" if vehicle.moving else "")
                    print("menu: open")
                elif step == "closed":
                    _menu_closed("button", t_menu)
            if pending_action["menu_select"]:
                pending_action["menu_select"] = False
                item = menu.hold(time.monotonic())
                if item is None:
                    # A hold only chooses inside an open menu. A menu wire
                    # that shorts mid-drive reads as one long hold: it must
                    # not mute the buzzer or power the rig off.
                    print("menu: hold with the menu closed -- ignored")
                else:
                    _menu_choose(item)
            if stop_reason is not None:
                end_cause = f"menu_{stop_reason}"
                break

            if pending_action["mark"]:
                pending_action["mark"] = False
                mark_count += 1
                t_mark = time.monotonic()
                policy.request("TICK", t_mark)
                banner_note = (f"MARK {mark_count}", "logged")
                banner_until = t_mark + BANNER_SECONDS
                if events is not None:
                    events.marker("MARK", t_mark, str(mark_count))
                print(f"mark {mark_count}")

            if pending_action["reset"]:
                pending_action["reset"] = False
                t_reset = time.monotonic()
                policy.request("TICK", t_reset)
                if events is not None:
                    events.marker("RESET", t_reset)
                if recorder is not None:
                    recorder.note_reset()
                _relax(clear_ir=True)
                # Then a quiet calibration: no countdown and no pause, just
                # the next face frames while the drive goes on. It replaces
                # the camera reference only -- the auto-calibration's too --
                # since the IMU's needs a stop.
                capture = ReferenceCapture(t_reset, QUIET_CAL_MAX_SECONDS,
                                           target_frames=quiet_target)
                capture_kind = "quiet"
                banner_note = ("RESET", "recalibrating quietly")
                banner_until = t_reset + BANNER_SECONDS
                print("reset: alerts relaxed; quiet calibration started")

            if capture is not None and capture.done(now):
                n = capture.n
                # The median, not the mean the 5 s calibration uses: the
                # median of a few seconds shrugs off the mirror checks in
                # it, and for the quiet one nobody asked the driver to look
                # ahead at all.
                front = capture.result()
                quiet = capture_kind == "quiet"
                if front is not None:
                    cal = from_front(front, dataset_front, n)
                    if auto is not None:
                        auto.set_reference(cal)
                    cal_dirty = not _save_cal(cal)
                    # The smoothed features and their deltas were made with
                    # the old offset.
                    ema.reset()
                    prev_vec = None
                    if quiet:
                        if events is not None:
                            events.marker("QUIET CALIBRATE", now)
                        if recorder is not None:
                            recorder.note_quiet_recalibration()
                        banner_note = ("CAL UPDATED", f"quiet, {n} frames")
                    else:
                        policy.request("BEEP", now)
                        banner_note = ("CAL SET", f"{n} frames")
                    print(f"{'quiet calibration' if quiet else 'start over'}: "
                          f"{n} frames, |offset|={np.linalg.norm(cal.offset):.4f}")
                else:
                    if events is not None:
                        events.marker("CAL KEPT", now, capture_kind)
                    banner_note = (("CAL KEPT", f"only {n} face frames")
                                   if quiet else ("CAL KEPT", "no face"))
                    print(f"{'quiet calibration' if quiet else 'start over'}: "
                          f"only {n} face frames in "
                          f"{capture.deadline - capture.started:g} s -- kept "
                          "the old one")
                if imu_note:
                    banner_note = (banner_note[0],
                                   f"{banner_note[1]}, {imu_note}")
                    imu_note = ""
                banner_until = now + BANNER_SECONDS
                capture = None
            elif capture is not None and capture_kind == "start_over":
                # Static while it collects: the one instruction that
                # matters.
                banner_note = ("LOOK AT THE ROAD", "")
                banner_until = now + BANNER_SECONDS

            if imu_cal_pending is not None or imu_cal_until is not None:
                if vehicle.moving:
                    # It drove off before the capture was through: the
                    # readings would be road, not idle.
                    if imu_cal_until is not None:
                        still.cancel_rest_capture()
                    imu_cal_pending = imu_cal_until = None
                    print("imu: moved before its calibration -- kept the "
                          "thresholds")
                elif imu_cal_pending is not None:
                    down, last = (pad.last_activity() if pad is not None
                                  else (False, None))
                    let_go = max(imu_cal_pending, last or imu_cal_pending)
                    if not down and now >= let_go + IMU_CAPTURE_DELAY_S:
                        still.start_rest_capture()
                        imu_cal_until = now + IMU_CAPTURE_S
                        imu_cal_pending = None
                elif now >= imu_cal_until:
                    imu_cal_until = None
                    imu_note = _calibrate_imu_after()
                    if capture is None:
                        banner_note = (imu_note, "")
                        banner_until = now + BANNER_SECONDS
                        imu_note = ""
                    # Otherwise it rides on the camera's result below.

            if pending_action["calibrate"] and auto is not None:
                pending_action["calibrate"] = False
                # Start over: a new reference from the next 5 s of face,
                # with the alerts live throughout -- no blackout.
                t_c = time.monotonic()
                policy.request("TICK", t_c)
                if events is not None:
                    events.marker("START OVER", t_c)
                auto.clear()
                capture = ReferenceCapture(t_c, START_OVER_MAX_S,
                                           target_seconds=START_OVER_S)
                capture_kind = "start_over"
                banner_note = ("LOOK AT THE ROAD", "")
                banner_until = t_c + BANNER_SECONDS
                if still is not None and not vehicle.moving:
                    # At a stop the IMU calibrates too, once the hand has
                    # left the case.
                    imu_cal_pending, imu_cal_until = t_c, None
                    still.cancel_rest_capture()
                print("start over: look at the road"
                      + (" (and the IMU, at this stop)"
                         if imu_cal_pending is not None else ""))

            if pending_action["calibrate"]:
                # --no-autocal: the 5 s calibration as it was, alerts off.
                pending_action["calibrate"] = False
                t_cal0 = time.monotonic()
                # Every open alert ends here, in the log and in the cabin
                # alike. The panel switches to its CALIBRATING banner by
                # itself; the buzzer would otherwise keep sounding the last
                # alert for the whole ~8 s capture, which asks the driver
                # to look at the road, not to hear about it.
                if events is not None:
                    events.marker("RECALIBRATE", t_cal0)
                for snd in policy.silence(t_cal0):
                    if events is not None:
                        events.sound(snd.cue, snd.start, snd.end, snd.how)
                if horn is not None:
                    horn.silence()
                capture = None                # this one supersedes it
                new_cal = _calibrate(
                    cap, extractor, calibration_seconds, fps,
                    mirror=mirror, display=display, t_start=t_start,
                    streamer=streamer, panel=panel, ir=lamps,
                    on_capture=(still.start_rest_capture
                                if still is not None else None),
                )
                # A calibration that never saw the face keeps the one in
                # use rather than throwing it away for none at all.
                if new_cal.n_frames > 0:
                    cal = new_cal
                    _save_cal(cal)
                imu_note = _calibrate_imu_after()
                if recorder is not None:
                    recorder.note_recalibration(time.monotonic() - t_cal0)
                _relax(clear_ir=False)
                banner_note = (("CALIBRATED" if new_cal.n_frames > 0
                                else "CAMERA KEPT"),
                               imu_note or f"{new_cal.n_frames} frames")
                # As at startup: the next dt starts now, not before the
                # calibration it would otherwise span.
                last_frame_time = time.monotonic()
                banner_until = last_frame_time + BANNER_SECONDS

            frame_count += 1
            if max_frames is not None and frame_count >= max_frames:
                end_cause = "max_frames"
                break
    except KeyboardInterrupt as exc:
        # Ctrl-C, or SIGTERM from systemd via _die_cleanly.
        end_cause = f"interrupted ({exc})" if str(exc) else "interrupted"
        raise
    except BaseException as exc:
        end_cause = f"exception: {type(exc).__name__}: {exc}"
        raise
    finally:
        # When the alerts stopped, for any still open in the event log:
        # now, as the buzzer goes quiet, not after the teardown below,
        # which can take a couple of seconds of thread joins.
        t_end = time.monotonic()
        shutting_down = stop_reason == "shutdown"
        if shutting_down and panel is not None:
            # Up while the teardown runs; the panel itself is let go last.
            panel.update(DisplayState(banner="SHUTTING DOWN",
                                      banner_detail="do not unplug yet"))
        # Silence first. If we are unwinding from an exception the noise
        # is meaningless, and a buzzer still sounding through a teardown
        # reads to a driver as an alert that outlived its cause.
        if horn is not None:
            horn.close()
        if lamp is not None:
            lamp.close()
        if still is not None:
            still.close()
        if pad is not None:
            pad.close()
        if cap is not None:
            cap.release()
        if display:
            cv2.destroyAllWindows()
        if streamer is not None:
            streamer.stop()
        if switch is not None:
            # The console stays as it is: after a SHUTDOWN it is how the
            # finished files are copied off.
            switch.close()
        if panel is not None and not shutting_down:
            # Clear it, or the last frame stays burnt on the panel after
            # the process is gone and it looks like the run is still up.
            # Ctrl-C, SIGTERM and a crash all end here.
            panel.close()
        extractor.close()
        # Last, after the hardware is safe. A full disk must not stop the
        # camera being released, and must not mask the exception that
        # brought us here. _save_cal never raises.
        if cal_dirty and save_calibration:
            _save_cal(cal)
        if recorder is not None:
            try:
                recorder.write(end_cause=end_cause)
                print(f"metrics: wrote {recorder.path} ({end_cause})")
            except OSError as exc:
                print(f"metrics: FAILED to write {recorder.path}: {exc}")
        if events is not None:
            # Same rule, kept inside EventLog: an OSError there is printed
            # and swallowed, so this cannot mask the exception either.
            # Alerts still open are closed as run_end, and so is a sound
            # and an open menu.
            for snd in policy.finish(t_end):
                events.sound(snd.cue, snd.start, snd.end, snd.how)
            if menu.close():
                events.marker("MENU CLOSE", t_end, "run_end")
            events.close(t_end)
            if events.ok:
                print(f"events: wrote {events.events_path.name} and "
                      f"{events.gaze_path.name}"
                      + (f", and {events.motion_path.name}"
                         if events.motion_path is not None else ""))
        if shutting_down:
            # Everything is written; make sure it is on the card before
            # the panel says so.
            if hasattr(os, "sync"):
                os.sync()
            if panel is not None:
                # Left on the panel after the process has gone.
                panel.close(final=DisplayState(banner="SAFE TO UNPLUG"))

    # After teardown, never during it. The camera, the panel and the
    # buzzer must all be released before the machine goes anywhere --
    # a power-off that races the camera release is how an SD card ends
    # up corrupt, which is the exact failure this button prevents.
    if stop_reason == "shutdown":
        if switch is not None and switch.is_on:
            # The console is up, and this is when its files are complete:
            # stop the monitor but leave the machine running to copy them.
            print("shutdown: web console on -- the Pi stays up for it")
            if oled is not None:
                show_once(DisplayState(banner="STOPPED",
                                       banner_detail="web on: copy files"),
                          driver=oled.driver, port=oled.port,
                          address=oled.address, rotate=oled.rotate)
        elif not request_poweroff() and oled is not None:
            # Refused (no polkit rule): the app has stopped, the machine
            # has not. The panel was let go, so open it once more to say
            # which -- the files are safe either way.
            show_once(DisplayState(banner="STOPPED",
                                   banner_detail="SAFE TO UNPLUG"),
                      driver=oled.driver, port=oled.port,
                      address=oled.address, rotate=oled.rotate)
    return stop_reason


def _die_cleanly(signum, _frame):
    """Turn SIGTERM into the same exception Ctrl-C raises.

    ``systemctl stop`` and ``systemctl restart`` send SIGTERM, whose
    default action kills the process outright -- no ``finally``, so the
    OLED keeps its last frame burnt on, the buzzer keeps whatever state it
    was in, and the camera is released by luck rather than by code. As a
    boot service that is the *normal* way this process ends, not an edge
    case, so it has to unwind properly.
    """
    raise KeyboardInterrupt(f"signal {signum}")


def main() -> None:
    signal.signal(signal.SIGTERM, _die_cleanly)
    # The defaults the PERCLOS help text quotes, and the override below
    # starts from. Read from the dataclass so they cannot drift from it.
    base = DrowsinessConfig()
    ap = argparse.ArgumentParser()
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--camera-cropped-fov", action="store_true",
                    help="let picamera2 pick the sensor mode by stream size. "
                         "On an imx708 that picks a mode cropped to 67%% of "
                         "the width (45%% of the area). Default is the widest "
                         "full-array mode, which measured the same 30 fps.")
    ap.add_argument("--camera-rotate", type=int, default=0,
                    choices=[0, 90, 180, 270],
                    help="rotate frames to match how the camera is mounted. "
                         "180 is free (done in the ISP on a CSI camera); "
                         "90/270 cost a rotate per frame and swap w/h.")
    ap.add_argument("--camera-backend", choices=["auto", "v4l2", "picamera2"],
                    default="auto",
                    help="auto picks picamera2 for an attached CSI camera "
                         "(THESIS-27), else V4L2/DirectShow for a USB "
                         "webcam -- unchanged existing behaviour")
    ap.add_argument("--driver-crop", type=int, nargs="?", const=0,
                    default=None, metavar="WIDTH",
                    help="search a WIDTH-px column around the driver instead "
                         "of the whole frame (no value: a square, the frame's "
                         "height). Keeps far turns that the whole frame loses; "
                         "narrows the view. Off by default.")
    ap.add_argument("--onnx", type=Path, default=DEFAULT_ONNX)
    ap.add_argument("--mirror", action="store_true",
                    help="flip frame horizontally (selfie webcam)")
    ap.add_argument("--no-display", action="store_true")
    ap.add_argument("--max-frames", type=int, default=None,
                    help="stop after N frames (smoke test)")
    ap.add_argument("--no-autocal", action="store_true",
                    help="the 5 s calibration instead of the continuous one: "
                         "at every start and on button 1, alerts off while it "
                         "runs. For Chapter IV's comparison (gaze/autocal.py)")
    ap.add_argument("--no-calibrate", action="store_true",
                    help="start uncorrected: skip the 5 s calibration "
                         "(--no-autocal), or the saved reference (default)")
    ap.add_argument("--calibration-seconds", type=float, default=5.0)
    ap.add_argument("--load-calibration", type=Path, default=None,
                    help="start from this saved calibration .npz instead of "
                         "models/user_calibration.npz (or of capturing one)")

    # -- headless outputs (Pi OS Lite has no window server) --------------
    ap.add_argument("--stream", action="store_true",
                    help="serve the HUD as MJPEG; view it through an SSH "
                         "tunnel (see gaze/stream.py)")
    ap.add_argument("--stream-port", type=int, default=8090)
    ap.add_argument("--stream-host", default="127.0.0.1",
                    help="loopback by default so the stream leaves the "
                         "board only through your SSH tunnel; 0.0.0.0 "
                         "puts a driver's face on the local network")
    ap.add_argument("--stream-fps", type=float, default=10.0,
                    help="cap on delivered frames; the inference loop is "
                         "never throttled to this")
    ap.add_argument("--stream-quality", type=int, default=70)
    ap.add_argument("--oled", action="store_true",
                    help="mirror the state onto a 128x64 I2C panel")
    ap.add_argument("--oled-driver", choices=["sh1106", "ssd1306"],
                    default="sh1106",
                    help="sh1106 is the 1.3in/1in module; ssd1306 the "
                         "0.96in. Wrong one = a 2-pixel column shift")
    ap.add_argument("--oled-address", type=lambda s: int(s, 0), default=0x3C)
    ap.add_argument("--oled-i2c-port", type=int, default=1)
    ap.add_argument("--oled-rotate", type=int, default=0, choices=[0, 1, 2, 3])
    ap.add_argument("--oled-hz", type=float, default=5.0,
                    help="panel refresh rate; the I2C write is off the "
                         "inference thread either way")
    ap.add_argument("--oled-no-blink", action="store_true",
                    help="steady alert screen instead of blinking")
    ap.add_argument("--buzzer", action="store_true",
                    help="sound alerts on a GPIO buzzer (gaze/buzzer.py)")
    ap.add_argument("--buzzer-pin", type=int, default=18,
                    help="BCM number, default 18 (header pin 12)")
    ap.add_argument("--buzzer-active-high", action="store_true",
                    help="module sounds on a HIGH line; the bench module "
                         "is active-low, which is the default")
    ap.add_argument("--buzzer-passive", action="store_true",
                    help="bare element with no oscillator -- drive it "
                         "with PWM instead of a level")
    # PERCLOS is a slow measure on purpose: it is the fraction of time the
    # eyes are closed over a minute, so it does not follow the eyes and
    # must not. These exist so a demo can be made responsive without
    # editing the calibrated defaults, which is what Chapter IV cites.
    ap.add_argument("--perclos-window", type=float, default=None,
                    metavar="SECONDS",
                    help=f"trailing window (default "
                         f"{base.perclos_window_seconds:g}). Shorter reacts "
                         "and clears faster but is no longer the 60 s "
                         "PERCLOS the threshold was calibrated against -- "
                         "demo only")
    ap.add_argument("--perclos-alert", type=float, default=None,
                    metavar="FRACTION",
                    help=f"slow-closure fraction that alerts (default "
                         f"{base.perclos_alert:g}). Closures under "
                         f"{base.perclos_min_closure_seconds:g} s -- blinks "
                         "-- are not counted as closed time")
    ap.add_argument("--perclos-min-span", type=float, default=None,
                    metavar="SECONDS",
                    help=f"history required before alerting (default "
                         f"{base.perclos_min_span_seconds:g}). Below this a "
                         "filling window is hypersensitive")
    ap.add_argument("--buttons", action="store_true",
                    help="physical controls on GPIO (gaze/buttons.py): "
                         "calibrate, reset, menu, mark")
    ap.add_argument("--button-hold-seconds", type=float, default=2.0,
                    help="how long the menu button is held to choose")
    ap.add_argument("--test-binds", action="store_true",
                    help="BENCH ONLY: the menu gains FORCE STOP, which "
                         "forces the vehicle stopped and so silences every "
                         "alert")
    ap.add_argument("--web", action="store_true",
                    help="a Web item in the menu: hold to start or stop the "
                         "web console on the hotspot (gaze/web.py; needs "
                         "tools/pi/hotspot.sh install)")
    ap.add_argument("--web-frames", action="store_true",
                    help="with --web: the console's live view may show the "
                         "camera picture, the driver's face. Off by default "
                         "(section 3.6.5)")
    ap.add_argument("--web-state-dir", default=str(WEB_STATE_DIR),
                    help=argparse.SUPPRESS)
    ap.add_argument("--web-helper", default=WEB_HELPER,
                    help=argparse.SUPPRESS)
    ap.add_argument("--ir", action="store_true",
                    help="the IR LEDs in the head: on after "
                         f"{NO_FACE_SECONDS:g} s without a face (gaze/ir.py)")
    ap.add_argument("--ir-pin", type=int, default=12,
                    help="BCM number, default 12 (header pin 32)")
    ap.add_argument("--ir-always", action="store_true",
                    help="start with the IR LEDs forced on instead of AUTO")
    std = StandstillConfig()
    ap.add_argument("--imu", action="store_true",
                    help="rest the alerts while the vehicle stands still "
                         "(gaze/imu.py)")
    ap.add_argument("--imu-bus", default="/dev/i2c-1")
    ap.add_argument("--imu-address", type=lambda s: int(s, 0), default=0x69)
    ap.add_argument("--standstill-vibration-g", type=float,
                    default=std.vibration_g,
                    help=f"at rest below this (default {std.vibration_g:g}; "
                         "[CALIBRATION NEEDED], see gaze/imu.py)")
    ap.add_argument("--standstill-rotation-dps", type=float,
                    default=std.rotation_dps,
                    help=f"and below this (default {std.rotation_dps:g}; "
                         "[CALIBRATION NEEDED])")
    ap.add_argument("--standstill-seconds", type=float,
                    default=std.stop_seconds,
                    help=f"for this long before alerts rest (default "
                         f"{std.stop_seconds:g})")
    ap.add_argument("--buzzer-level", type=float, default=1.0,
                    help="0.0-1.0 bench volume. BENCH ONLY -- a pilot run "
                         "must leave this at 1.0 (gaze/buzzer.py)")
    ap.add_argument("--buzzer-tone-hz", type=float, default=2700.0,
                    help="passive elements only; active modules have a "
                         "fixed pitch and ignore this")
    ap.add_argument("--no-save-calibration", action="store_true",
                    help="don't persist a freshly-captured calibration")
    ap.add_argument("--metrics-json", default=None, metavar="PATH",
                    help="write per-stage latency, fps, per-minute drift and "
                         "session counters to PATH (a directory gets a "
                         "timestamped file). Rewritten each minute, final at "
                         "exit - the only record a headless run leaves")
    args = ap.parse_args()
    if args.web_frames and not args.web:
        ap.error("--web-frames needs --web")

    # Only build an override if something was actually asked for, so the
    # defaults stay the single source of truth rather than being
    # re-stated here where they could drift apart.
    overrides = {
        k: v for k, v in (
            ("perclos_window_seconds", args.perclos_window),
            ("perclos_alert", args.perclos_alert),
            ("perclos_min_span_seconds", args.perclos_min_span),
        ) if v is not None
    }
    drowsiness = replace(base, **overrides) if overrides else None
    if drowsiness is not None:
        print("PERCLOS overridden: "
              + "  ".join(f"{k}={v}" for k, v in overrides.items())
              + "\n  These are demo knobs. A run reported in Chapter IV "
                f"must use the defaults: a {base.perclos_window_seconds:.0f}s "
                f"window at {base.perclos_alert:.0%}, counting closures of "
                f"{base.perclos_min_closure_seconds:g}s or longer."
                "\n  The window is supported by the literature; the "
                "threshold and the blink exclusion are cited in "
                "DrowsinessConfig (gaze/live.py).")

    try:
        stop_reason = run(
            camera=args.camera,
            camera_backend=args.camera_backend,
            camera_rotate=args.camera_rotate,
            camera_full_fov=not args.camera_cropped_fov,
            driver_crop=args.driver_crop,
            onnx_path=args.onnx,
            mirror=args.mirror,
            display=not args.no_display,
            max_frames=args.max_frames,
            calibrate=not args.no_calibrate,
            autocal=not args.no_autocal,
            calibration_seconds=args.calibration_seconds,
            load_calibration=args.load_calibration,
            save_calibration=not args.no_save_calibration,
            stream=(StreamOptions(host=args.stream_host,
                                  port=args.stream_port,
                                  quality=args.stream_quality,
                                  max_fps=args.stream_fps)
                    if args.stream else None),
            oled=(OledOptions(driver=args.oled_driver,
                              address=args.oled_address,
                              port=args.oled_i2c_port,
                              rotate=args.oled_rotate,
                              hz=args.oled_hz,
                              blink=not args.oled_no_blink)
                  if args.oled else None),
            buzzer=(BuzzerOptions(pin=args.buzzer_pin,
                                  active_high=args.buzzer_active_high,
                                  passive=args.buzzer_passive,
                                  tone_hz=args.buzzer_tone_hz,
                                  level=args.buzzer_level)
                    if args.buzzer else None),
            gpio_buttons=(ButtonOptions(hold_seconds=args.button_hold_seconds)
                          if args.buttons else None),
            ir=(IrOptions(pin=args.ir_pin, always_on=args.ir_always)
                if args.ir else None),
            imu=(ImuOptions(bus=args.imu_bus, address=args.imu_address,
                            standstill=replace(
                                std,
                                vibration_g=args.standstill_vibration_g,
                                rotation_dps=args.standstill_rotation_dps,
                                stop_seconds=args.standstill_seconds))
                 if args.imu else None),
            web=(WebOptions(frames=args.web_frames,
                            state_dir=args.web_state_dir,
                            helper=args.web_helper)
                 if args.web else None),
            test_binds=args.test_binds,
            drowsiness=drowsiness,
            metrics_json=args.metrics_json,
        )
    except KeyboardInterrupt:
        # Ctrl-C at the bench and SIGTERM under systemd arrive here as the
        # same exception, having already unwound run()'s teardown on the
        # way. A traceback would suggest something went wrong; nothing did.
        print("\nstopped")
        return

    # A distinct code so the unit can tell "the operator asked for this"
    # from "it died". gaze.service sets RestartPreventExitStatus=42, or
    # systemd would helpfully relaunch the app while the machine is
    # powering down. Every other ending -- a quit, --max-frames, a camera
    # that stopped delivering, a traceback -- exits 0 or 1, and the unit's
    # Restart=always relaunches it. That relaunch is crash recovery only:
    # since 2026-09-30 there is no button that asks for one.
    if stop_reason == "shutdown":
        raise SystemExit(42)


if __name__ == "__main__":
    main()

