"""Per-user calibration for the live gaze classifier.

A single 5-second neutral pose ("look straight at the road") is enough
to remove most of the cross-subject bias that hurts our test metric.

Mechanics
---------

At training time we cached the mean feature vector of every class on
the training split (``gaze.compute_class_means``). The ``front`` class
mean is the population's "looking at the road" centroid in feature
space.

During calibration we collect the user's own feature vectors while
they stare at the road for ``seconds`` seconds, average them, and
compute::

    offset = user_front_mean - dataset_front_mean

At runtime every incoming feature vector is corrected by::

    vec_calibrated = vec - offset

This is a translation in feature space - cheap, reversible, and
mathematically benign for the iris and blendshape components. The
6D rotation block is *not* a Euclidean quantity but for the small
person-to-person posture deltas we see in DMD-style seated drivers
the linear correction is a good first-order fix.
"""

from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import GAZE_ZONES, MODELS_DIR


CALIBRATION_PATH = MODELS_DIR / "user_calibration.npz"
CLASS_MEANS_PATH = MODELS_DIR / "gaze_class_means.npz"


@dataclass
class Calibration:
    offset: np.ndarray            # (D,) float32, subtract from raw feature vec
    n_frames: int                 # how many frames went into the user mean
    user_front_mean: np.ndarray   # (D,) float32
    dataset_front_mean: np.ndarray  # (D,) float32

    def apply(self, vec: np.ndarray) -> np.ndarray:
        return (vec - self.offset).astype(np.float32, copy=False)

    def save(self, path: Path = CALIBRATION_PATH) -> None:
        """Write atomically: a temporary file, synced, then moved into
        place. The ignition is the normal way a drive ends, so a power cut
        mid-save must leave the old file or the new one, never half of
        one. Raises OSError for the caller to report."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        try:
            # A file object, not a name: np.savez would append ".npz" to
            # the temporary name.
            with open(tmp, "wb") as f:
                np.savez(
                    f,
                    offset=self.offset,
                    n_frames=np.int64(self.n_frames),
                    user_front_mean=self.user_front_mean,
                    dataset_front_mean=self.dataset_front_mean,
                )
                f.flush()
                os.fsync(f.fileno())
            os.replace(tmp, path)
        except BaseException:
            try:
                tmp.unlink()
            except OSError:
                pass
            raise

    @classmethod
    def load(cls, path: Path = CALIBRATION_PATH) -> "Calibration":
        data = np.load(path, allow_pickle=False)
        return cls(
            offset=data["offset"].astype(np.float32, copy=False),
            n_frames=int(data["n_frames"]),
            user_front_mean=data["user_front_mean"].astype(np.float32, copy=False),
            dataset_front_mean=data["dataset_front_mean"].astype(np.float32, copy=False),
        )


def load_saved(path: Path, dim: int) -> tuple[Calibration | None, str]:
    """A saved calibration if it is usable here, else None and why.

    Never raises. The runtime is a boot service with ``Restart=always``, so
    a calibration file truncated by a power cut that crashed every start
    would be a restart loop with the alerts off; and one saved under a
    model with a different feature size would crash the first frame
    instead. Both fall back to no correction, said in one line.
    """
    path = Path(path)
    if not path.is_file():
        return None, f"no saved calibration at {path}"
    try:
        cal = Calibration.load(path)
    except Exception as exc:     # truncated zip, bad CRC, missing key, ...
        return None, f"{path.name} unreadable ({type(exc).__name__}: {exc})"
    for name in ("offset", "user_front_mean", "dataset_front_mean"):
        arr = getattr(cal, name)
        if arr.shape != (dim,):
            return None, (f"{path.name} is for a {arr.shape[0] if arr.ndim else 0}-D "
                          f"feature, this model takes {dim}")
        if not np.all(np.isfinite(arr)):
            return None, f"{path.name} holds non-finite values"
    if cal.n_frames < 0:
        return None, f"{path.name} has a negative frame count"
    return cal, "ok"


def load_dataset_front_mean(path: Path = CLASS_MEANS_PATH) -> np.ndarray:
    """Return the population mean feature vector of the ``front`` class."""
    if not path.is_file():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m gaze.compute_class_means` first."
        )
    data = np.load(path, allow_pickle=False)
    means = data["means"]
    front_idx = GAZE_ZONES.index("front")
    return means[front_idx].astype(np.float32, copy=False)


# Rows per calibration window when training on recorded sessions: the live
# capture is 5 s, and the training data is sampled at ~10 Hz.
SESSION_CAL_FRAMES = 50


def calibrate_sessions(
    features: np.ndarray,
    labels: np.ndarray,
    sessions: np.ndarray,
    reference: np.ndarray,
    n_frames: int = SESSION_CAL_FRAMES,
) -> tuple[np.ndarray, np.ndarray]:
    """The live calibration applied to recorded sessions, for training.

    Each session's rows become ``vec - (session_front - reference)``, where
    ``session_front`` is the mean of its first ``n_frames`` ``front`` rows
    - the recorded stand-in for "look at the road for 5 s" - and
    ``reference`` is the dataset front mean live calibrates against. A
    model trained on these sees what the rig feeds it after calibration.

    Returns the calibrated features and a mask of the rows that formed a
    window, which a test score leaves out. A session with no ``front`` row
    is left as it is.
    """
    front = GAZE_ZONES.index("front")
    out = features.astype(np.float32, copy=True)
    window = np.zeros(len(features), dtype=bool)
    for s in np.unique(sessions):
        rows = np.flatnonzero(sessions == s)
        cal = rows[labels[rows] == front][:n_frames]
        if cal.size == 0:
            continue
        out[rows] -= features[cal].mean(axis=0) - reference
        window[cal] = True
    return out, window


def identity(dim: int) -> Calibration:
    z = np.zeros(dim, dtype=np.float32)
    return Calibration(offset=z, n_frames=0, user_front_mean=z, dataset_front_mean=z)
