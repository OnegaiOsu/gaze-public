"""Hardware feasibility benchmark for the VisDrive live runtime.

Answers one question: can this machine run ``gaze.live`` fast enough to
be useful? Written to spot-check a borrowed Raspberry Pi 3, but it runs
anywhere the deployment deps install (laptop, Pi 4, Pi 5) so the numbers
are directly comparable across boxes.

It exercises the same code path ``gaze/live.py`` uses -- the same
``FaceFeatureExtractor``, the same ONNX session options, the same 10 Hz
classifier throttle and delta features -- minus the HUD drawing. A pass
here means the real runtime fits in the frame budget with room for the
overlay; a fail here means it never will.

Stages
------
  0  platform    board model, cores, RAM, OS bitness, dep versions
  1  capture     camera / video decode throughput on its own
  2  landmarker  MediaPipe FaceLandmarker per-frame latency
  3  classifier  ONNX MLP batch-1 latency
  4  pipeline    full live-loop cadence, sustained, with thermals
  5  verdict     pass / marginal / fail against what the runtime needs

Usage::

    python3 tools/bench_pi.py --camera 0 --seconds 30    # camera attached
    python3 tools/bench_pi.py --clip bench_clip.npz      # no camera needed
    python3 tools/bench_pi.py --video clip.mp4           # decode in the loop
    python3 tools/bench_pi.py --synthetic                # deps-only smoke

No camera on the board? Cut a clip on a machine that has the dataset::

    python3 tools/bench_pi.py --make-clip some_face_video.mp4 \
        --clip-out bench_clip.npz --clip-frames 300

then copy the (~15 MB) .npz across and run it with ``--clip``. The frames
are decoded into RAM once at startup, so the measured loop is pure
compute: no camera, no codec, and the same frames on every machine you
compare. It is an upper bound -- a real camera adds its own per-frame
cost on top.

A real face must be visible in the frames. ``--synthetic`` feeds noise,
which MediaPipe rejects in the cheap detect path and therefore
*overstates* throughput -- it tells you the deps import and nothing else.

Results are printed and written to ``runs/bench/<host>-<stamp>.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import socket
import struct
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


# --- small helpers ------------------------------------------------------

def _read(path: str) -> str | None:
    try:
        with open(path, "r", errors="replace") as fh:
            return fh.read().strip("\x00").strip()
    except OSError:
        return None


def _run(cmd: list[str]) -> str | None:
    try:
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=5)
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip() if out.returncode == 0 else None


def _pct(values: list[float], q: float) -> float:
    """Percentile, kept dependency-free so it works before numpy loads."""
    if not values:
        return float("nan")
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return s[idx]


def _stats(ms: list[float]) -> dict[str, Any]:
    if not ms:
        return {}
    return {
        "n": len(ms),
        "mean_ms": round(sum(ms) / len(ms), 2),
        "p50_ms": round(_pct(ms, 0.50), 2),
        "p90_ms": round(_pct(ms, 0.90), 2),
        "p95_ms": round(_pct(ms, 0.95), 2),
        "max_ms": round(max(ms), 2),
    }


def _cpu_temp_c() -> float | None:
    raw = _read("/sys/class/thermal/thermal_zone0/temp")
    if raw and raw.lstrip("-").isdigit():
        return round(int(raw) / 1000.0, 1)
    vc = _run(["vcgencmd", "measure_temp"])           # -> temp=48.3'C
    if vc and "=" in vc:
        try:
            return float(vc.split("=")[1].rstrip("'C"))
        except ValueError:
            return None
    return None


# Bits reported by "vcgencmd get_throttled". The low nibble is happening
# right now, bits 16+ happened at some point since boot.
_THROTTLE_BITS = {
    0: "under-voltage NOW",
    1: "arm frequency capped NOW",
    2: "currently throttled NOW",
    3: "soft temperature limit NOW",
    16: "under-voltage since boot",
    17: "arm frequency capped since boot",
    18: "throttled since boot",
    19: "soft temperature limit since boot",
}


def _throttled() -> dict[str, Any] | None:
    """Decode the Pi's throttle word. None on non-Pi hardware.

    Under-voltage matters more than heat on a borrowed board: a weak
    phone charger silently caps the clock and every number below drops
    with no error printed anywhere.
    """
    raw = _run(["vcgencmd", "get_throttled"])
    if not raw or "=" not in raw:
        return None
    try:
        val = int(raw.split("=")[1], 16)
    except ValueError:
        return None
    return {
        "raw": hex(val),
        "flags": [name for bit, name in _THROTTLE_BITS.items() if val & (1 << bit)],
    }


# MediaPipe's VIDEO running mode demands strictly increasing timestamps
# for the lifetime of a landmarker, and we reuse one across stages, so
# every stage draws its timestamps from the same clock.
_TS_BASE = time.monotonic()
_TS_LAST = -1


def _next_ts_ms() -> int:
    global _TS_LAST
    ts = int(round((time.monotonic() - _TS_BASE) * 1000.0))
    if ts <= _TS_LAST:
        ts = _TS_LAST + 1
    _TS_LAST = ts
    return ts


def _peak_rss_mb() -> float | None:
    status = _read("/proc/self/status")
    if not status:
        return None
    for line in status.splitlines():
        if line.startswith("VmHWM:"):
            return round(int(line.split()[1]) / 1024.0, 1)
    return None


def _mem_total_mb() -> float | None:
    info = _read("/proc/meminfo")
    if not info:
        return None
    for line in info.splitlines():
        if line.startswith("MemTotal:"):
            return round(int(line.split()[1]) / 1024.0, 1)
    return None


# --- stage 0: platform + deps ------------------------------------------

def probe_platform() -> dict[str, Any]:
    cpuinfo = _read("/proc/cpuinfo") or ""
    model_name = next(
        (ln.split(":", 1)[1].strip() for ln in cpuinfo.splitlines()
         if ln.lower().startswith(("model name", "hardware"))),
        None,
    )
    max_khz = _read("/sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq")
    return {
        "hostname": socket.gethostname(),
        "board": _read("/proc/device-tree/model"),
        "cpu": model_name,
        "cores": os.cpu_count(),
        "arch": platform.machine(),
        "python_bits": struct.calcsize("P") * 8,
        "python": platform.python_version(),
        "os": platform.platform(),
        "ram_mb": _mem_total_mb(),
        "cpu_max_mhz": (round(int(max_khz) / 1000.0)
                        if max_khz and max_khz.isdigit() else None),
        "temp_c_start": _cpu_temp_c(),
        "throttled_start": _throttled(),
    }


def probe_deps() -> dict[str, Any]:
    """Import the four deployment deps: version, or the import error."""
    deps: dict[str, Any] = {}
    for name in ("numpy", "cv2", "mediapipe", "onnxruntime"):
        try:
            mod = __import__(name)
            deps[name] = getattr(mod, "__version__", "unknown")
        except Exception as exc:                      # ImportError, OSError, ...
            deps[name] = f"MISSING: {type(exc).__name__}: {exc}"
    return deps


# --- frame sources ------------------------------------------------------

class FrameSource:
    """Yields BGR frames. Every source except the camera loops forever.

    ``preloaded`` holds decoded frames in RAM and cycles them, so the
    measured loop is pure compute with no capture or codec inside it.
    That is the mode for a board with no camera attached: the number it
    produces is the ceiling for this hardware, and adding a camera can
    only subtract from it.
    """

    def __init__(self, kind: str, obj: Any, size: tuple[int, int]) -> None:
        self.kind = kind
        self._obj = obj
        self.size = size
        self._i = 0
        self.n_unique = len(obj) if kind == "preloaded" else None

    def read(self):
        import cv2
        import numpy as np

        if self.kind in ("camera", "video"):
            ok, frame = self._obj.read()
            if not ok and self.kind == "video":
                self._obj.set(cv2.CAP_PROP_POS_FRAMES, 0)
                ok, frame = self._obj.read()
            return frame if ok else None
        if self.kind == "preloaded":
            frame = self._obj[self._i % len(self._obj)]
            self._i += 1
            return frame
        w, h = self.size
        return np.random.randint(0, 255, (h, w, 3), dtype=np.uint8)

    def close(self) -> None:
        if self.kind in ("camera", "video"):
            self._obj.release()


def load_clip(path: str, size: tuple[int, int]) -> list:
    """Decode a bench clip written by ``--make-clip`` into RAM.

    Frames are stored JPEG-encoded so the file is small enough to copy
    onto a board (300 raw 640x480 frames are 276 MB; the same frames as
    JPEG are ~15 MB) and so the board needs no video codec at all.
    """
    import cv2
    import numpy as np

    data = np.load(path, allow_pickle=False)
    frames = []
    for i in range(int(data["count"])):
        img = cv2.imdecode(data[f"f{i}"], cv2.IMREAD_COLOR)
        if img is None:
            continue
        if (img.shape[1], img.shape[0]) != size:
            img = cv2.resize(img, size)
        frames.append(np.ascontiguousarray(img))
    if not frames:
        raise SystemExit(f"{path} decoded to zero frames")
    return frames


def preload_video(path: str, n: int, stride: int, size: tuple[int, int]) -> list:
    """Decode ``n`` frames of a video into RAM, sampling every ``stride``."""
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise SystemExit(f"could not open video {path}")
    frames, i = [], 0
    while len(frames) < n:
        ok, frame = cap.read()
        if not ok:
            break
        if i % stride == 0:
            if (frame.shape[1], frame.shape[0]) != size:
                frame = cv2.resize(frame, size)
            frames.append(np.ascontiguousarray(frame))
        i += 1
    cap.release()
    if not frames:
        raise SystemExit(f"no frames decoded from {path}")
    return frames


def make_clip(src: str, out: str, n: int, stride: int,
              size: tuple[int, int], quality: int) -> None:
    """Cut a portable bench clip from a source video. Run on the laptop."""
    import cv2
    import numpy as np

    frames = preload_video(src, n, stride, size)
    payload: dict[str, Any] = {"count": np.int64(len(frames))}
    for i, frame in enumerate(frames):
        ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise SystemExit("JPEG encode failed")
        payload[f"f{i}"] = buf
    out_path = Path(out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **payload)
    mb = out_path.stat().st_size / (1024 * 1024)
    print(f"  wrote {out_path}  ({len(frames)} frames, {size[0]}x{size[1]}, "
          f"{mb:.1f} MB)")
    held = len(frames) * size[0] * size[1] * 3 / 1048576.0
    print(f"  it decodes to {held:.0f} MB of RAM on the board "
          "(keep that under ~20% of its memory)")
    print("  copy it across, then run there:")
    print(f"    python3 tools/bench_pi.py --clip {out_path.name} --seconds 60")


def open_source(args) -> FrameSource:
    import cv2

    from gaze.capture import open_capture

    w, h = args.width, args.height
    if args.camera is not None:
        # THESIS-27: routed through the same backend-selecting factory as
        # gaze/live.py, so a CSI Camera Module benchmarks the same way a
        # USB webcam always did. Previously this called cv2.VideoCapture
        # directly with the platform default backend -- which meant this
        # benchmark could PASS on a board where gaze.live could not even
        # open the camera. Pass --camera-backend to force one side.
        cap = open_capture(args.camera, w, h, 30, backend=args.camera_backend)
        if not cap.isOpened():
            raise SystemExit(f"could not open camera {args.camera} "
                              f"(backend={args.camera_backend})")
        return FrameSource("camera", cap, (w, h))
    if args.clip:
        return FrameSource("preloaded", load_clip(args.clip, (w, h)), (w, h))
    if args.video:
        if args.preload:
            return FrameSource(
                "preloaded",
                preload_video(args.video, args.preload, args.stride, (w, h)),
                (w, h))
        cap = cv2.VideoCapture(args.video)
        if not cap.isOpened():
            raise SystemExit(f"could not open video {args.video}")
        return FrameSource("video", cap, (w, h))
    if args.image:
        img = cv2.imread(args.image)
        if img is None:
            raise SystemExit(f"could not read image {args.image}")
        return FrameSource("preloaded", [cv2.resize(img, (w, h))], (w, h))
    return FrameSource("synthetic", None, (w, h))


# --- stage 1: capture ---------------------------------------------------

def bench_capture(src: FrameSource, n: int) -> dict[str, Any]:
    """Capture/decode cost with nothing else in the loop."""
    if src.kind in ("preloaded", "synthetic"):
        return {"skipped": f"{src.kind} source -- no capture in the loop"}
    for _ in range(5):                                # let the camera settle
        src.read()
    lat: list[float] = []
    t0 = time.monotonic()
    for _ in range(n):
        t = time.monotonic()
        if src.read() is None:
            break
        lat.append((time.monotonic() - t) * 1000.0)
    elapsed = time.monotonic() - t0
    out = _stats(lat)
    out["fps"] = round(len(lat) / elapsed, 2) if elapsed > 0 else 0.0
    return out


# --- stage 2: MediaPipe -------------------------------------------------

def build_extractor():
    """The live runtime's extractor, configured from the model sidecar."""
    from gaze.config import FEATURES, FEATURES_V2, FeatureConfig, MODELS_DIR
    from gaze.features import FaceFeatureExtractor

    meta_path = MODELS_DIR / "gaze_mlp.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    names = tuple(meta.get("blendshape_names") or ())
    if not names or names == FEATURES.blendshape_names:
        cfg = FEATURES
    elif names == FEATURES_V2.blendshape_names:
        cfg = FEATURES_V2
    else:
        cfg = FeatureConfig(blendshape_names=names)
    return FaceFeatureExtractor(cfg), cfg, meta


def bench_landmarker(src: FrameSource, extractor, n: int) -> dict[str, Any]:
    lat: list[float] = []
    valid = 0
    for i in range(n + 5):                            # first 5 = warmup
        frame = src.read()
        if frame is None:
            break
        ts_ms = _next_ts_ms()
        t = time.monotonic()
        ff = extractor.extract(frame, ts_ms)
        dt = (time.monotonic() - t) * 1000.0
        if i >= 5:
            lat.append(dt)
            valid += int(ff.valid)
    out = _stats(lat)
    out["face_detected_pct"] = round(100.0 * valid / max(1, len(lat)), 1)
    return out


# --- stage 3: ONNX classifier ------------------------------------------

def bench_onnx(feature_dim: int, threads: int, n: int) -> dict[str, Any]:
    import numpy as np
    import onnxruntime as ort

    from gaze.config import MODELS_DIR

    onnx_path = MODELS_DIR / "gaze_mlp.onnx"
    if not onnx_path.is_file():
        return {"skipped": f"missing {onnx_path}"}

    so = ort.SessionOptions()                         # same as gaze/live.py
    so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(
        str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"]
    )
    in_name = sess.get_inputs()[0].name
    x = np.zeros((1, feature_dim), dtype=np.float32)
    for _ in range(20):
        sess.run(None, {in_name: x})
    lat: list[float] = []
    for _ in range(n):
        t = time.monotonic()
        sess.run(None, {in_name: x})
        lat.append((time.monotonic() - t) * 1000.0)
    out = _stats(lat)
    out["intra_op_threads"] = threads
    return out


# --- stage 4: the whole live loop --------------------------------------

def bench_pipeline(src: FrameSource, extractor, cfg, meta, threads: int,
                   seconds: float) -> dict[str, Any]:
    """Mirror of the gaze/live.py per-frame path, minus HUD drawing.

    Capture -> extract -> calibration offset -> EMA -> (throttled to
    10 Hz) deltas + ONNX -> per-frame blendshape drowsiness reads.
    """
    import numpy as np
    import onnxruntime as ort

    from gaze.calibration import Calibration, identity
    from gaze.config import GAZE_ZONES, INFER, MODELS_DIR, TRAIN, is_on_road
    from gaze.smoothing import EMA

    use_deltas = bool(meta.get("use_deltas", True))
    per_frame_dim = int(meta.get("per_frame_dim", cfg.feature_dim))
    feature_dim = int(meta.get(
        "feature_dim", per_frame_dim * (2 if use_deltas else 1)))

    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(
        str(MODELS_DIR / "gaze_mlp.onnx"), sess_options=so,
        providers=["CPUExecutionProvider"],
    )
    in_name = sess.get_inputs()[0].name

    try:
        cal = Calibration.load()
        if cal.offset.shape[0] != per_frame_dim:   # stale v1 calibration
            cal = identity(per_frame_dim)
    except Exception:
        cal = identity(per_frame_dim)

    ema = EMA(TRAIN.ema_alpha, per_frame_dim)
    gaze_min_dt = 1.0 / INFER.gaze_infer_hz
    prev_vec: Any = None
    last_gaze_t = -1e9

    frame_lat: list[float] = []
    cls_gaps: list[float] = []
    n_frames = n_cls = n_valid = 0

    t_start = time.monotonic()
    deadline = t_start + seconds
    while time.monotonic() < deadline:
        t_iter = time.monotonic()
        frame = src.read()
        if frame is None:
            break
        now = time.monotonic()
        ff = extractor.extract(frame, _next_ts_ms())
        if ff.valid:
            n_valid += 1
            vec = ema(cal.apply(ff.vec))
            if (now - last_gaze_t) >= gaze_min_dt:
                if use_deltas:
                    delta = (vec - prev_vec if prev_vec is not None
                             else np.zeros_like(vec))
                    prev_vec = vec
                    model_in = np.concatenate([vec, delta]).astype(np.float32)
                else:
                    model_in = vec.astype(np.float32)
                logits = sess.run(None, {in_name: model_in[None, :]})[0]
                _ = is_on_road(GAZE_ZONES[int(np.argmax(logits[0]))])
                if last_gaze_t > 0:
                    cls_gaps.append((now - last_gaze_t) * 1000.0)
                last_gaze_t = now
                n_cls += 1
            # The drowsiness rules read blendshapes on every frame.
            bsh = ff.blendshapes or {}
            _ = 0.5 * (bsh.get("eyeBlinkLeft", 0.0) + bsh.get("eyeBlinkRight", 0.0))
            _ = bsh.get("jawOpen", 0.0)
        n_frames += 1
        frame_lat.append((time.monotonic() - t_iter) * 1000.0)

    elapsed = time.monotonic() - t_start
    out = _stats(frame_lat)
    out.update({
        "seconds": round(elapsed, 2),
        "frames": n_frames,
        "fps": round(n_frames / elapsed, 2) if elapsed > 0 else 0.0,
        "face_detected_pct": round(100.0 * n_valid / max(1, n_frames), 1),
        "classifier_calls": n_cls,
        "classifier_hz": round(n_cls / elapsed, 2) if elapsed > 0 else 0.0,
        "classifier_gap_p95_ms": (round(_pct(cls_gaps, 0.95), 1)
                                  if cls_gaps else None),
        "feature_dim": feature_dim,
        "temp_c_end": _cpu_temp_c(),
        "throttled_end": _throttled(),
        "peak_rss_mb": _peak_rss_mb(),
    })
    return out


# --- stage 5: verdict ---------------------------------------------------

# What the runtime actually needs, and why (see docs/context/FACTS.md):
#   10 Hz     the classifier's own throttle. The v2 delta features were
#             trained on ~100 ms frame gaps; a slower loop hands the
#             model gaps it never saw in training.
#   16.7 fps  blink_min_seconds is 0.06 s. At fewer than one sample per
#             60 ms a single frame outlasts the blink debounce, so one
#             frame of eyelid noise scores as a blink, and closures are
#             timed too coarsely against the 0.4 s long-closure edge.
MIN_FPS_GAZE = 10.0
MIN_FPS_DROWSY = 16.7


def verdict(deps: dict[str, Any], pipe: dict[str, Any],
            plat: dict[str, Any], source: dict[str, Any]) -> dict[str, Any]:
    blockers: list[str] = []
    warnings: list[str] = []
    src_kind = source.get("kind", "none")
    n_unique = source.get("unique_frames")

    for name, ver in deps.items():
        if isinstance(ver, str) and ver.startswith("MISSING"):
            blockers.append(f"{name} does not import: {ver}")
    if blockers:
        return {"grade": "FAIL", "blockers": blockers, "warnings": warnings,
                "summary": "deployment dependencies are not installed"}

    fps = float(pipe.get("fps") or 0.0)
    p95 = float(pipe.get("p95_ms") or 0.0)

    thr = pipe.get("throttled_end") or {}
    now_flags = [f for f in thr.get("flags", []) if f.endswith("NOW")]
    if now_flags:
        blockers.append("board throttled during the run: " + ", ".join(now_flags))
    boot_flags = [f for f in thr.get("flags", []) if f.endswith("since boot")]
    if boot_flags:
        warnings.append("throttle flags set since boot: " + ", ".join(boot_flags)
                        + " (check the PSU before trusting these numbers)")

    if src_kind == "synthetic":
        warnings.append("synthetic frames: no face to track, so MediaPipe took "
                        "its cheap path -- these numbers are an upper bound, "
                        "not a result. Re-run with --clip or --camera.")
    elif src_kind == "preloaded":
        warnings.append("preloaded frames: no camera and no codec in the loop, "
                        "so this is the compute ceiling for this board -- a "
                        "real camera subtracts from it (budget its own stage-1 "
                        "cost on top)")
        held = float(source.get("frames_ram_mb") or 0.0)
        board_ram = float(plat.get("ram_mb") or 0.0)
        if held and board_ram and held > 0.2 * board_ram:
            warnings.append(f"the clip itself holds {held} MB of {board_ram} MB "
                            "RAM -- re-cut it with fewer --clip-frames so the "
                            "benchmark is not competing with itself for memory")
        if n_unique == 1:
            warnings.append("one still frame, repeated: MediaPipe tracks from "
                            "the previous frame and never re-runs the face "
                            "detector, so this is optimistic. Prefer --clip "
                            "with 100+ varied frames.")
        elif n_unique and n_unique < 30:
            warnings.append(f"only {n_unique} unique frames: too little head "
                            "motion to exercise re-detection")
    elif float(pipe.get("face_detected_pct") or 0.0) < 60.0:
        warnings.append(f"face detected in only {pipe.get('face_detected_pct')}% "
                        "of frames -- latency is understated; fix framing and "
                        "lighting, then re-run")

    ram = plat.get("ram_mb") or 0
    rss = pipe.get("peak_rss_mb") or 0
    if ram and rss and rss > 0.6 * ram:
        warnings.append(f"peak RSS {rss} MB of {ram} MB RAM -- close to swapping")
    if plat.get("python_bits") == 32:
        warnings.append("32-bit userland: mediapipe / onnxruntime wheels are "
                        "scarce and slower here; a 64-bit OS is worth a re-test")

    t0, t1 = plat.get("temp_c_start"), pipe.get("temp_c_end")
    if t0 is not None and t1 is not None and t1 - t0 > 15:
        warnings.append(f"CPU rose {round(t1 - t0, 1)} C in a short run -- "
                        "a full drive would throttle without a heatsink")

    if fps < MIN_FPS_GAZE or now_flags:
        grade = "FAIL"
        summary = (f"{fps} fps sustained, under the {MIN_FPS_GAZE} Hz the "
                   "classifier throttle assumes -- the v2 delta features "
                   "would be off-distribution")
    elif fps < MIN_FPS_DROWSY:
        grade = "MARGINAL"
        summary = (f"{fps} fps sustained: gaze and off-road alerting fit, but "
                   f"under {MIN_FPS_DROWSY} fps the blink / long-closure "
                   "rules lose resolution (blink_min is 0.06 s)")
    else:
        grade = "PASS"
        summary = (f"{fps} fps sustained, p95 frame {p95} ms -- runs the full "
                   "runtime")

    if grade != "FAIL" and p95 > 1000.0 / MIN_FPS_GAZE:
        warnings.append(f"p95 frame {p95} ms: the loop stalls past 100 ms often "
                        "enough to jitter the alert timers")

    # A run with no face in it measured MediaPipe's cheap reject path, not
    # the runtime. Never let that report as a pass.
    face_pct = float(pipe.get("face_detected_pct") or 0.0)
    if src_kind == "synthetic" or face_pct < 60.0:
        grade = "INCONCLUSIVE"
        summary = (f"{fps} fps, but a face was tracked in only {face_pct}% of "
                   "frames -- this measured the no-face path, not the runtime")

    return {"grade": grade, "summary": summary,
            "blockers": blockers, "warnings": warnings,
            "min_fps_gaze": MIN_FPS_GAZE, "min_fps_drowsy": MIN_FPS_DROWSY}


# --- reporting ----------------------------------------------------------

def _print_kv(title: str, d: dict[str, Any]) -> None:
    print(f"\n--- {title} " + "-" * max(0, 58 - len(title)))
    for k, v in d.items():
        print(f"  {k:<22} {v}")


def _write(results: dict[str, Any], args) -> None:
    host = results["platform"].get("hostname") or "unknown"
    out = Path(args.json) if args.json else (
        REPO_ROOT / "runs" / "bench" / f"{host}-{results['stamp']}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2, default=str))
    print(f"\n  written: {out}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    srcg = ap.add_mutually_exclusive_group()
    srcg.add_argument("--camera", type=int, help="webcam index (best signal)")
    ap.add_argument("--camera-backend", choices=["auto", "v4l2", "picamera2"],
                     default="auto",
                     help="auto picks picamera2 for an attached CSI camera "
                          "(THESIS-27), else V4L2/DirectShow for a USB "
                          "webcam -- only relevant with --camera")
    srcg.add_argument("--video", help="video file, looped")
    srcg.add_argument("--image", help="still image with a face, repeated")
    srcg.add_argument("--clip", help="bench clip .npz from --make-clip "
                                     "(no camera or codec needed)")
    srcg.add_argument("--synthetic", action="store_true",
                      help="random noise -- deps smoke test only")
    ap.add_argument("--preload", type=int, default=0, metavar="N",
                    help="with --video: decode N frames into RAM first so "
                         "the codec stays out of the measured loop")
    ap.add_argument("--stride", type=int, default=1,
                    help="frame stride when preloading or cutting a clip")
    ap.add_argument("--seconds", type=float, default=20.0,
                    help="length of the sustained pipeline run (default 20)")
    ap.add_argument("--frames", type=int, default=60,
                    help="frames per micro-benchmark (default 60)")
    ap.add_argument("--onnx-iters", type=int, default=300)
    ap.add_argument("--threads", type=int, default=2,
                    help="onnxruntime intra-op threads (live.py uses 2)")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--json", help="write results here (default runs/bench/...)")
    clipg = ap.add_argument_group("clip building (run on a machine with the "
                                  "dataset, not on the Pi)")
    clipg.add_argument("--make-clip", metavar="SRC_VIDEO",
                       help="cut a portable bench clip from this video and exit")
    clipg.add_argument("--clip-out", default="bench_clip.npz")
    clipg.add_argument("--clip-frames", type=int, default=300)
    clipg.add_argument("--jpeg-quality", type=int, default=90)
    args = ap.parse_args(argv)

    if args.make_clip:
        make_clip(args.make_clip, args.clip_out, args.clip_frames,
                  args.stride, (args.width, args.height), args.jpeg_quality)
        return 0

    results: dict[str, Any] = {
        "stamp": datetime.now().strftime("%Y%m%d-%H%M%S"),
        "argv": sys.argv[1:],
    }

    print("=" * 66)
    print(" VisDrive hardware benchmark")
    print("=" * 66)

    results["platform"] = probe_platform()
    _print_kv("0. platform", results["platform"])

    results["deps"] = probe_deps()
    _print_kv("0b. deployment deps", results["deps"])

    if any(isinstance(v, str) and v.startswith("MISSING")
           for v in results["deps"].values()):
        results["verdict"] = verdict(
            results["deps"], {}, results["platform"], {"kind": "none"})
        print("\n" + "=" * 66)
        print(f" VERDICT: FAIL -- {results['verdict']['summary']}")
        for b in results["verdict"]["blockers"]:
            print(f"   [blocker] {b}")
        print("=" * 66)
        _write(results, args)
        return 1

    src = open_source(args)
    results["source"] = {
        "kind": src.kind,
        "size": f"{args.width}x{args.height}",
        "unique_frames": src.n_unique,
        "path": args.clip or args.video or args.image,
    }
    if src.n_unique:
        held_mb = round(src.n_unique * args.width * args.height * 3 / 1048576.0, 1)
        results["source"]["frames_ram_mb"] = held_mb
        print(f"\n  frame source: {src.kind} "
              f"({src.n_unique} frames in RAM, {held_mb} MB)")
    else:
        print(f"\n  frame source: {src.kind}")

    try:
        results["capture"] = bench_capture(src, args.frames)
        _print_kv("1. capture", results["capture"])

        t_build = time.monotonic()
        extractor, cfg, meta = build_extractor()
        results["landmarker_init_s"] = round(time.monotonic() - t_build, 2)
        print(f"\n  FaceLandmarker init: {results['landmarker_init_s']} s")

        results["landmarker"] = bench_landmarker(src, extractor, args.frames)
        _print_kv("2. mediapipe landmarker", results["landmarker"])

        results["onnx"] = bench_onnx(
            int(meta.get("feature_dim", cfg.feature_dim)), args.threads,
            args.onnx_iters)
        _print_kv("3. onnx classifier", results["onnx"])

        print(f"\n  running the full loop for {args.seconds} s ...")
        results["pipeline"] = bench_pipeline(
            src, extractor, cfg, meta, args.threads, args.seconds)
        _print_kv("4. full pipeline", results["pipeline"])
        extractor.close()
    finally:
        src.close()

    results["verdict"] = verdict(
        results["deps"], results["pipeline"], results["platform"],
        results["source"])

    v = results["verdict"]
    print("\n" + "=" * 66)
    print(f" VERDICT: {v['grade']} -- {v['summary']}")
    for b in v.get("blockers", []):
        print(f"   [blocker] {b}")
    for w in v.get("warnings", []):
        print(f"   [warn]    {w}")
    print("=" * 66)

    _write(results, args)
    return {"PASS": 0, "MARGINAL": 0, "INCONCLUSIVE": 2}.get(v["grade"], 1)


if __name__ == "__main__":
    raise SystemExit(main())
