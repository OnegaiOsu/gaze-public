"""View-invariant feature extraction with MediaPipe FaceLandmarker.

For each frame we produce a fixed-length float32 vector composed of
features that are continuous and invariant to translation, scale, and
moderate camera placement changes:

    * 6 numbers     : first two columns of the head rotation matrix
                      (the "6D rotation" representation; continuous,
                      no gimbal lock, no PnP needed - we read the
                      ``facial_transformation_matrix`` MediaPipe
                      already computes internally).
    * 4 numbers     : iris-relative-to-eye-corner gaze vectors
                      (x, y for each eye), normalised by eye width.
    * 10 numbers    : selected eye-related blendshape activations
                      (look in/out/up/down for both eyes + blink).

Total = 20 features. All values live in roughly [-1, 1] without any
further normalisation, which keeps the downstream MLP small and stable.

The extractor is *deliberately* PnP-free: thesis discussion noted past
issues with jittery Euler angles. MediaPipe's facial-transformation
matrix is solved jointly with the landmarks and is far more stable than
a per-frame ``cv2.solvePnP`` call.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from .config import FEATURES, FeatureConfig

# MediaPipe FaceMesh landmark indices (468-point topology).
# Eye corners follow Google's official annotation map.
LEFT_EYE_INNER = 133
LEFT_EYE_OUTER = 33
LEFT_EYE_TOP = 159
LEFT_EYE_BOTTOM = 145
LEFT_IRIS_CENTER = 468

RIGHT_EYE_INNER = 362
RIGHT_EYE_OUTER = 263
RIGHT_EYE_TOP = 386
RIGHT_EYE_BOTTOM = 374
RIGHT_IRIS_CENTER = 473

# Default (v1) feature dim. v2 callers should use ``cfg.feature_dim``
# from their FeatureConfig instance; this constant is kept for backward
# compatibility with code that imports it directly.
FEATURE_DIM = 6 + 4 + 10  # rotation (6) + iris (4) + blendshapes (10) = 20


@dataclass
class FrameFeatures:
    vec: np.ndarray  # shape (FEATURE_DIM,), float32
    valid: bool      # False if no face detected
    score: float     # face presence score, 0 if invalid
    blendshapes: dict[str, float] | None = None  # full activation map (live use)
    landmarks_xy: np.ndarray | None = None  # (468, 2) normalised [0,1], live use
    rotation: np.ndarray | None = None      # (3, 3) head rotation matrix


class DriverCrop:
    """A square around the driver, fed to MediaPipe instead of the frame.

    The landmarker's face detector sees the whole frame shrunk to a small
    fixed input, so a 640x360 cabin view leaves the face a few dozen
    pixels wide, and a face turned far from the camera is not found at
    that size. On P01's footage (2026-10-27: mirrored, 640x360, every
    frame, five 3,000-frame stretches per clip) this square kept the face
    in 47.1% of Passenger Window frames against 4.6% for the whole frame,
    and 99.7% of Passenger mirror against 91.7%. Wider is worse (380 px:
    25.0%, 480 px: 16.8%). Lower confidence thresholds (0.3, 0.1) and
    CLAHE did not help. On frames both found,
    v2's on/off-road call agreed on 95.8-100% per clip and head yaw moved
    1-3.5 deg, mostly a constant the calibration absorbs.

    The square follows the face, but only once its centre has drifted
    ``recentre`` of the width: every move shifts the image under the
    tracker. With no face for ``lost_seconds`` it goes back to the whole
    frame, so a driver who leaned out of it is found again. The cost is a
    narrower view -- 360 of 640 is 56% of the width -- which is why it is
    opt-in.
    """

    def __init__(self, width: int = 0, recentre: float = 1 / 6,
                 lost_seconds: float = 2.0) -> None:
        self.width = width            # 0: the frame's height, a square
        self.recentre = recentre
        self.lost_seconds = lost_seconds
        self.centre: float | None = None   # face centre x, frame pixels
        self._lost_since_ms: int | None = None
        self._x0 = 0                       # the last cut's offset and width
        self._cw = 0

    def cut(self, frame: np.ndarray) -> np.ndarray:
        """The part of ``frame`` to search; the whole frame until a face."""
        h, w = frame.shape[:2]
        cw = self.width or h
        if self.centre is None or cw >= w:
            self._x0, self._cw = 0, w
            return frame
        x0 = max(0, min(w - cw, int(round(self.centre - cw / 2))))
        self._x0, self._cw = x0, cw
        return frame[:, x0:x0 + cw]

    def to_frame(self, lm_xy: np.ndarray, frame_w: int) -> np.ndarray:
        """Landmarks normalised to the last cut -> normalised to the frame."""
        out = lm_xy.copy()
        out[:, 0] = (self._x0 + lm_xy[:, 0] * self._cw) / frame_w
        return out

    def update(self, lm_xy: np.ndarray | None, frame_w: int,
               timestamp_ms: int) -> None:
        """Follow the face (frame-normalised landmarks), or note its loss."""
        if lm_xy is None:
            if self.centre is None:
                return
            if self._lost_since_ms is None:
                self._lost_since_ms = timestamp_ms
            elif timestamp_ms - self._lost_since_ms >= self.lost_seconds * 1000:
                self.centre, self._lost_since_ms = None, None
            return
        self._lost_since_ms = None
        cx = float(lm_xy[:, 0].mean()) * frame_w
        if (self.centre is None
                or abs(cx - self.centre) > self.recentre * self._cw):
            self.centre = cx


class FaceFeatureExtractor:
    """Wraps MediaPipe FaceLandmarker for offline batch use (VIDEO mode).

    Use one instance per video so timestamps stay monotonic.

    ``num_faces`` above 1 looks for that many faces and keeps the largest,
    for footage with a passenger in frame (the primary clips). The driver
    sits nearest the camera, so the largest face is theirs.

    ``crop`` searches a square around the driver instead of the whole
    frame (``DriverCrop``). Landmarks still come back normalised to the
    whole frame.
    """

    def __init__(self, cfg: FeatureConfig = FEATURES, num_faces: int = 1,
                 crop: DriverCrop | None = None) -> None:
        # Imported lazily so importing the module is cheap.
        from mediapipe.tasks import python as mp_python
        from mediapipe.tasks.python import vision as mp_vision

        if not cfg.landmarker_task.is_file():
            raise FileNotFoundError(
                f"FaceLandmarker task not found at {cfg.landmarker_task}. "
                "Download it before extracting features."
            )

        base = mp_python.BaseOptions(model_asset_path=str(cfg.landmarker_task))
        opts = mp_vision.FaceLandmarkerOptions(
            base_options=base,
            running_mode=mp_vision.RunningMode.VIDEO,
            num_faces=num_faces,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=True,
            min_face_detection_confidence=cfg.min_face_score,
            min_face_presence_confidence=cfg.min_face_score,
            min_tracking_confidence=0.5,
        )
        self._landmarker = mp_vision.FaceLandmarker.create_from_options(opts)
        self._blendshape_names = cfg.blendshape_names
        self.feature_dim = 6 + 4 + len(cfg.blendshape_names)
        self.crop = crop

    # -- main API --------------------------------------------------------

    def extract(self, frame_bgr: np.ndarray, timestamp_ms: int) -> FrameFeatures:
        """Run landmarker on one BGR (or grayscale) frame.

        IR videos in DMD are encoded as 3-channel MP4s where each channel
        carries the same grayscale signal, so the BGR->RGB swap is a no-op
        and MediaPipe processes them normally. If a true 2-D grayscale
        frame is passed in, it is broadcast to 3 channels first.
        """
        import mediapipe as mp

        frame_w = frame_bgr.shape[1]
        if self.crop is not None:
            # A column slice; cvtColor below copies it out contiguous.
            frame_bgr = self.crop.cut(frame_bgr)

        # MediaPipe expects a contiguous RGB buffer. ``cv2.cvtColor`` does
        # this in one vectorised pass (NEON on the Pi). The equivalent
        # numpy expression - ``np.ascontiguousarray(frame_bgr[:, :, ::-1])``
        # - copies through a negative innermost stride, which defeats
        # vectorisation and prefetch: it measured ~6.5x slower than a plain
        # contiguous copy of the very same bytes, while cvtColor matches
        # memcpy speed. Output is bit-for-bit identical either way.
        if frame_bgr.ndim == 2 or frame_bgr.shape[2] == 1:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_GRAY2RGB)
        else:
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._landmarker.detect_for_video(mp_image, timestamp_ms)

        if not result.face_landmarks:
            if self.crop is not None:
                self.crop.update(None, frame_w, timestamp_ms)
            return FrameFeatures(
                np.zeros(self.feature_dim, dtype=np.float32), False, 0.0,
                None, None, None,
            )

        i = _largest_face(result.face_landmarks)
        landmarks = result.face_landmarks[i]
        matrix = result.facial_transformation_matrixes[i]
        blendshapes = result.face_blendshapes[i]

        rot6d = _rotation_6d(matrix)
        iris = _iris_features(landmarks)
        bsh = _selected_blendshapes(blendshapes, self._blendshape_names)

        vec = np.concatenate([rot6d, iris, bsh]).astype(np.float32, copy=False)
        bsh_map = {b.category_name: float(b.score) for b in blendshapes}
        lm_xy = np.array([[p.x, p.y] for p in landmarks], dtype=np.float32)
        if self.crop is not None:
            lm_xy = self.crop.to_frame(lm_xy, frame_w)
            self.crop.update(lm_xy, frame_w, timestamp_ms)
        rot =np.asarray(matrix, dtype=np.float32)[:3, :3]
        return FrameFeatures(vec, True, 1.0, bsh_map, lm_xy, rot)

    def close(self) -> None:
        self._landmarker.close()

    def __enter__(self) -> "FaceFeatureExtractor":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()


# --- pure-numpy helpers -------------------------------------------------

def _largest_face(faces) -> int:
    """Index of the face whose landmarks span the largest box."""
    if len(faces) == 1:
        return 0
    areas = []
    for lms in faces:
        xs = [p.x for p in lms]
        ys = [p.y for p in lms]
        areas.append((max(xs) - min(xs)) * (max(ys) - min(ys)))
    return int(np.argmax(areas))


def _rotation_6d(matrix: np.ndarray) -> np.ndarray:
    """Take MediaPipe's 4x4 transform, return first two columns of R.

    The 6D rotation representation (Zhou et al. 2019) is continuous and
    avoids gimbal lock and quaternion sign ambiguity, which is exactly
    what we need to feed into a small MLP.
    """
    m = np.asarray(matrix, dtype=np.float32)
    r = m[:3, :3]
    # Columns 0 and 1 of the rotation matrix.
    return np.concatenate([r[:, 0], r[:, 1]])


def _iris_features(landmarks) -> np.ndarray:
    """Iris position relative to the eye box, normalised per eye.

    Returns ``[gx_left, gy_left, gx_right, gy_right]``. Each component
    lives roughly in [-1, 1] - 0 means the iris is centred in its eye.
    """
    def lm(idx: int) -> np.ndarray:
        p = landmarks[idx]
        return np.array([p.x, p.y], dtype=np.float32)

    feats = np.zeros(4, dtype=np.float32)
    for i, (iris, inner, outer, top, bottom) in enumerate([
        (LEFT_IRIS_CENTER, LEFT_EYE_INNER, LEFT_EYE_OUTER,
         LEFT_EYE_TOP, LEFT_EYE_BOTTOM),
        (RIGHT_IRIS_CENTER, RIGHT_EYE_INNER, RIGHT_EYE_OUTER,
         RIGHT_EYE_TOP, RIGHT_EYE_BOTTOM),
    ]):
        iris_p = lm(iris)
        eye_center = 0.5 * (lm(inner) + lm(outer))
        width = float(np.linalg.norm(lm(outer) - lm(inner)) + 1e-6)
        height = float(np.linalg.norm(lm(top) - lm(bottom)) + 1e-6)
        delta = iris_p - eye_center
        feats[2 * i + 0] = 2.0 * delta[0] / width   # gaze_x
        feats[2 * i + 1] = 2.0 * delta[1] / height  # gaze_y
    return feats


def _selected_blendshapes(blendshape_list, names: tuple[str, ...]) -> np.ndarray:
    """Pull the configured blendshape activations in deterministic order."""
    by_name = {b.category_name: b.score for b in blendshape_list}
    return np.array([by_name.get(n, 0.0) for n in names], dtype=np.float32)
