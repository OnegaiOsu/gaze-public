"""Primary-data infusion: the authors' own in-car clips -> v2 features.

Each clip holds one gaze zone and is named for it ("Straight ahead.mp4",
"Driver-Side mirror.mp4", ...). Every sampled frame of a clip carries the
clip's zone. Features are the v2 set (24 per frame), taken the way the rig
takes them:

  * every ``stride``-th frame (~10 Hz on 30 fps, like DMD), so the delta
    features keep their ~100 ms gap;
  * downscaled to the rig's 640x360 capture before MediaPipe;
  * the largest face only, since a passenger is in some clips;
  * mirrored left-right when the footage is (``--mirror``). The 2026-10-23
    clips are: their driver's door is on the image's left, opposite to DMD
    and to an LHD car seen from the dashboard. On the raw frames v2 calls
    the rear-view clip ``left``/``left_mirror``; mirrored it calls it
    ``center_mirror`` (95% of sampled frames).

Clips named by the phone (``20261027_113414.mp4``) carry no zone; a JSON
file mapping each file stem to its zone (``--zones``) names them instead.

Each delivery is filmed from one camera position, its ``--mount``. The same
driver filmed from two positions is two calibrations, as on the rig, where
each drive starts with its own: re-extracting a (subject, mount) replaces
only those rows.

Calibration is applied when the v3 cache is built, not stored: each
(subject, mount) gets the offset the rig would give it, the mean of five
seconds of its first "Straight ahead" clip (after a 3 s countdown, as in
``live._calibrate``) minus the DMD training split's ``front`` mean. Live
inference always calibrates, so uncalibrated primary features would teach
the model a phone mount it never sees at runtime.

    python -m gaze.infusion extract "Dataset/Infusion/car vids" --subject P01 --mirror
    python -m gaze.infusion extract "Dataset/Infusion/Right Angle" --subject P01 --mirror \\
        --mount dash --zones "Dataset/Infusion/Right Angle/zones.json" --trim 3 \\
        --out data_cache/infusion_features_v3_1.npz   # a copy of infusion_features.npz
    python -m gaze.infusion eval runs/gaze_mlp_v2
"""

from __future__ import annotations

import argparse
import json
import time
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from .config import (
    FEATURES_NPZ_INFUSION,
    FEATURES_NPZ_V2,
    FEATURES_NPZ_V3,
    FEATURES_V2,
    GAZE_ZONES,
    ON_ROAD_ZONES,
    PRIMARY_GROUP,
    TRAIN,
)
from .dataset import (
    GazeArrays,
    build_delta_features,
    load_arrays,
    make_subject_splits,
)

# File stem (lower case) -> DMD zone, for an LHD cabin: the driver's side is
# their left. Mirrored footage is mapped after mirroring, so the same table
# holds for it.
CLIP_ZONES: dict[str, str] = {
    "straight ahead": "front",
    "driver-side mirror": "left_mirror",
    "driver-side window": "left",
    "rear-view mirror": "center_mirror",
    "passenger mirror": "right_mirror",
    "passenger window": "right",
    "infotainment": "infotainment",
    "wheel": "steering_wheel",
}

RIG_SIZE = (640, 360)
CAL_SKIP_S = 3.0
CAL_SECONDS = 5.0


def clip_zone(path: Path, zones: dict[str, str] | None = None) -> str:
    """The clip's zone: from ``zones`` (file stem -> a zone or a clip name
    such as "Passenger mirror") when given, else from the file name."""
    if zones is not None:
        if path.stem not in zones:
            raise ValueError(f"clip {path.name!r} is not in the zones file")
        zone = zones[path.stem]
        zone = CLIP_ZONES.get(" ".join(zone.lower().split()), zone)
        if zone not in GAZE_ZONES:
            raise ValueError(f"{path.name!r}: {zones[path.stem]!r} is not a zone; "
                             f"known: {list(GAZE_ZONES)} or {sorted(CLIP_ZONES)}")
        return zone
    key = " ".join(path.stem.lower().split())
    if key not in CLIP_ZONES:
        raise ValueError(f"no zone for clip {path.name!r}; known: {sorted(CLIP_ZONES)}")
    return CLIP_ZONES[key]


def trim_mask(times: np.ndarray, duration: float, zone: str, seconds: float) -> np.ndarray:
    """Rows to keep once ``seconds`` are cut from each end of a clip, where
    the recording is started and stopped by hand. A straight-ahead clip
    keeps its start: the calibration window (3-8 s) lies there, and the
    rig's countdown already covers the start of a calibration."""
    keep = times <= duration - seconds
    if zone != "front":
        keep &= times >= seconds
    return keep


# --- extraction ---------------------------------------------------------

def _extract_clip(job: tuple[str, str, int, bool]) -> dict:
    """Features of one clip. Runs in a worker process."""
    import cv2

    from .features import FaceFeatureExtractor

    video, zone, stride, mirror = job
    path = Path(video)
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    feats, frames = [], []
    sampled = 0
    t0 = time.time()
    with FaceFeatureExtractor(FEATURES_V2, num_faces=2) as extractor:
        idx = 0
        while True:
            if idx % stride:
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, frame = cap.read()
            if not ok:
                break
            sampled += 1
            frame = cv2.resize(frame, RIG_SIZE, interpolation=cv2.INTER_AREA)
            if mirror:
                frame = cv2.flip(frame, 1)
            res = extractor.extract(frame, int(round(idx * 1000.0 / fps)))
            if res.valid:
                feats.append(res.vec)
                frames.append(idx)
            idx += 1
    cap.release()
    print(f"  {path.name}: {len(feats)}/{sampled} frames with a face "
          f"({zone}, {time.time() - t0:.0f} s)", flush=True)
    return {
        "clip": path.stem,
        "zone": zone,
        "fps": fps,
        "sampled": sampled,
        "features": np.asarray(feats, dtype=np.float32).reshape(-1, FEATURES_V2.feature_dim),
        "frames": np.asarray(frames, dtype=np.int64),
    }


def extract_clips(
    clip_dir: Path,
    subject: str,
    mirror: bool,
    out_npz: Path = FEATURES_NPZ_INFUSION,
    stride: int = FEATURES_V2.frame_stride,
    workers: int = 8,
    mount: str = "",
    zones: dict[str, str | None] | None = None,
    trim: float = 0.0,
) -> Path:
    """Extract every clip in ``clip_dir`` for one subject at one camera
    ``mount`` and write (or extend) ``out_npz``. That (subject, mount) is
    replaced if already in the cache. A clip ``zones`` maps to null is
    skipped."""
    clips = sorted(clip_dir.glob("*.mp4"))
    if zones is not None:
        skipped = [c.name for c in clips if c.stem in zones and zones[c.stem] is None]
        clips = [c for c in clips if c.name not in skipped]
        if skipped:
            print(f"skipping {len(skipped)} clips the zones file maps to null: {skipped}")
    if not clips:
        raise FileNotFoundError(f"no .mp4 clips in {clip_dir}")
    clip_zones = {c: clip_zone(c, zones) for c in clips}  # fail before any decoding
    print(f"extracting {len(clips)} clips for {subject} at mount {mount!r} "
          f"(stride {stride}, mirror {mirror}, trim {trim:g} s, {workers} workers)")
    jobs = [(str(c), clip_zones[c], stride, mirror) for c in clips]
    with Pool(min(workers, len(jobs))) as pool:
        results = pool.map(_extract_clip, jobs)

    rows: dict[str, list[np.ndarray]] = {k: [] for k in (
        "features", "labels", "groups", "subjects", "sessions", "frames",
        "times", "mounts")}
    for r in results:
        times = (r["frames"] / r["fps"]).astype(np.float32)
        keep = trim_mask(times, (r["sampled"] - 1) * stride / r["fps"], r["zone"], trim)
        r["kept"] = int(keep.sum())
        n = r["kept"]
        rows["features"].append(r["features"][keep])
        rows["labels"].append(np.full(n, GAZE_ZONES.index(r["zone"]), np.int64))
        rows["groups"].append(np.full(n, PRIMARY_GROUP, "<U2"))
        rows["subjects"].append(np.full(n, subject, "<U4"))
        rows["sessions"].append(np.full(n, f"{subject}__{r['clip']}", "<U64"))
        rows["frames"].append(r["frames"][keep])
        rows["times"].append(times[keep])
        rows["mounts"].append(np.full(n, mount, "<U16"))
    new = {k: np.concatenate(v) for k, v in rows.items()}
    meta = {r["clip"]: {"zone": r["zone"], "fps": r["fps"], "sampled": r["sampled"],
                        "with_face": int(len(r["frames"])), "kept": r["kept"]}
            for r in results}

    old_meta: dict = {}
    if out_npz.is_file():
        old = dict(np.load(out_npz, allow_pickle=False))
        old_meta = json.loads(str(old.pop("meta")))
        old.setdefault("mounts", np.full(len(old["labels"]), "", "<U16"))
        keep = ~((old["subjects"] == subject) & (old["mounts"] == mount))
        new = {k: np.concatenate([old[k][keep], new[k]]) for k in new}
        old_meta = {k: v for k, v in old_meta.items()
                    if (v.get("subject"), v.get("mount", "")) != (subject, mount)}
    for m in meta.values():
        m.update(subject=subject, mount=mount, mirrored=mirror, stride=stride,
                 size=list(RIG_SIZE), trim_s=trim)
    old_meta.update({f"{subject}__{k}": v for k, v in meta.items()})

    on_road = np.array([GAZE_ZONES[i] in ON_ROAD_ZONES for i in new["labels"]], np.int8)
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_npz, on_road=on_road, meta=json.dumps(old_meta), **new)
    print(f"saved {out_npz}  N={len(new['labels'])}")
    for sk, m in meta.items():
        print(f"  {sk:<26} {m['zone']:<15} {m['with_face']:>6}/{m['sampled']:<6} "
              f"kept {m['kept']}")
    return out_npz


# --- calibration and the v3 cache ---------------------------------------

def dmd_front_mean(dmd_npz: Path = FEATURES_NPZ_V2) -> np.ndarray:
    """Mean ``front`` feature vector over the DMD training split - the same
    reference ``gaze.compute_class_means`` writes for live calibration."""
    arr = load_arrays(dmd_npz)
    train = make_subject_splits(arr, TRAIN)["train"]
    sel = train[arr.labels[train] == GAZE_ZONES.index("front")]
    return arr.features[sel].mean(axis=0).astype(np.float32)


def _mounts(inf: dict) -> np.ndarray:
    """Each row's camera mount; a cache written before mounts existed is one."""
    if "mounts" in inf:
        return inf["mounts"]
    return np.full(len(inf["labels"]), "", "<U16")


def cal_key(subject: str, mount: str) -> str:
    return f"{subject}@{mount}" if mount else str(subject)


def front_offsets(inf: dict, reference: np.ndarray) -> dict[str, np.ndarray]:
    """Calibration offset per (subject, mount), as the rig computes it: the
    mean of ``CAL_SECONDS`` of looking at the road after a ``CAL_SKIP_S``
    countdown, minus the dataset's ``front`` mean. The window comes from the
    (subject, mount)'s first straight-ahead clip by name - one calibration,
    as at the start of a drive."""
    front = GAZE_ZONES.index("front")
    mounts = _mounts(inf)
    offsets = {}
    for subject, mount in sorted({(str(s), str(m)) for s, m in zip(inf["subjects"], mounts)}):
        mine = (inf["subjects"] == subject) & (mounts == mount)
        fronts = sorted(set(inf["sessions"][mine & (inf["labels"] == front)].tolist()))
        if not fronts:
            raise ValueError(f"{cal_key(subject, mount)}: no straight-ahead clip to "
                             f"calibrate against")
        sel = (mine & (inf["sessions"] == fronts[0]) & (inf["times"] >= CAL_SKIP_S)
               & (inf["times"] < CAL_SKIP_S + CAL_SECONDS))
        if sel.sum() < 30:
            raise ValueError(f"{cal_key(subject, mount)}: {int(sel.sum())} straight-ahead "
                             f"frames in the calibration window, need 30")
        offsets[cal_key(subject, mount)] = (
            inf["features"][sel].mean(axis=0) - reference).astype(np.float32)
    return offsets


def load_calibrated(inf_npz: Path = FEATURES_NPZ_INFUSION,
                    dmd_npz: Path = FEATURES_NPZ_V2) -> tuple[dict, dict[str, np.ndarray]]:
    inf = dict(np.load(inf_npz, allow_pickle=False))
    offsets = front_offsets(inf, dmd_front_mean(dmd_npz))
    feats = inf["features"].copy()
    keys = np.array([cal_key(s, m) for s, m in zip(inf["subjects"], _mounts(inf))])
    for key, off in offsets.items():
        feats[keys == key] -= off
    inf["features"] = feats
    return inf, offsets


def build_v3_cache(
    dmd_npz: Path = FEATURES_NPZ_V2,
    inf_npz: Path = FEATURES_NPZ_INFUSION,
    out_npz: Path = FEATURES_NPZ_V3,
) -> Path:
    """v2's DMD cache, untouched, followed by the calibrated primary rows."""
    dmd = dict(np.load(dmd_npz, allow_pickle=False))
    inf, offsets = load_calibrated(inf_npz, dmd_npz)
    out = {}
    for k in ("features", "labels", "on_road", "groups", "subjects", "sessions"):
        a, b = dmd[k], inf[k]
        if a.dtype.kind == "U":
            width = max(a.dtype.itemsize, b.dtype.itemsize) // 4
            a, b = a.astype(f"<U{width}"), b.astype(f"<U{width}")
        out[k] = np.concatenate([a, b.astype(a.dtype, copy=False)])
    np.savez_compressed(out_npz, **out)
    print(f"saved {out_npz}  DMD {len(dmd['labels'])} + primary {len(inf['labels'])}")
    for subject, off in offsets.items():
        print(f"  {subject} calibration |offset| {np.linalg.norm(off):.3f} "
              f"(rotation {np.linalg.norm(off[:6]):.3f})")
    return out_npz


# --- a trained run on the primary clips ---------------------------------

def evaluate_run(run_dir: Path, inf_npz: Path = FEATURES_NPZ_INFUSION,
                 calibrate: bool = True) -> dict:
    """Score a run's ``best.pt`` on every primary clip. Only meaningful for a
    run that did not train on these subjects (v2, or a held-out cohort)."""
    from .model import GazeMLP

    ck = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    if calibrate:
        inf, _ = load_calibrated(inf_npz)
    else:
        inf = dict(np.load(inf_npz, allow_pickle=False))
    arr = GazeArrays(inf["features"], inf["labels"], inf["groups"],
                     inf["subjects"], inf["sessions"])
    x = build_delta_features(arr) if ck.get("use_deltas") else arr.features
    x = ((x - ck["mean"]) / ck["std"]).astype(np.float32)
    model = GazeMLP(in_dim=ck["in_dim"], hidden=tuple(ck["hidden"]), dropout=0.0)
    model.load_state_dict(ck["state_dict"])
    model.eval()
    with torch.inference_mode():
        pred = model(torch.from_numpy(x)).argmax(1).numpy()

    on_road = np.array([GAZE_ZONES[i] in ON_ROAD_ZONES for i in range(len(GAZE_ZONES))])
    report: dict = {"run": run_dir.name, "calibrated": calibrate, "clips": {}}
    for sk in np.unique(arr.sessions):
        sel = arr.sessions == sk
        y, p = arr.labels[sel], pred[sel]
        counts = np.bincount(p, minlength=len(GAZE_ZONES))
        report["clips"][str(sk)] = {
            "zone": GAZE_ZONES[int(y[0])],
            "n": int(sel.sum()),
            "acc": float((p == y).mean()),
            "binary_acc": float((on_road[p] == on_road[y]).mean()),
            "predicted": {GAZE_ZONES[i]: round(float(c) / sel.sum(), 3)
                          for i, c in enumerate(counts) if c},
        }
    report["acc"] = float((pred == arr.labels).mean())
    report["binary_acc"] = float((on_road[pred] == on_road[arr.labels]).mean())
    report["n"] = int(len(pred))
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = ap.add_subparsers(dest="cmd", required=True)

    ex = sub.add_parser("extract", help="clips -> primary feature cache")
    ex.add_argument("clip_dir", type=Path)
    ex.add_argument("--subject", required=True,
                    help="pseudonymous id of the one driver in these clips, e.g. P01")
    ex.add_argument("--mirror", action=argparse.BooleanOptionalAction, required=True,
                    help="mirror frames left-right (footage whose driver's door is on "
                         "the image's left)")
    ex.add_argument("--mount", default="",
                    help="name of the camera position these clips were filmed from; "
                         "each (subject, mount) is calibrated on its own")
    ex.add_argument("--zones", type=Path, default=None,
                    help="JSON mapping each clip's file stem to its zone (null skips "
                         "the clip), for clips not named after their zone")
    ex.add_argument("--trim", type=float, default=0.0,
                    help="seconds cut from each end of a clip (a straight-ahead clip "
                         "keeps its start, where the calibration window lies)")
    ex.add_argument("--stride", type=int, default=FEATURES_V2.frame_stride)
    ex.add_argument("--workers", type=int, default=8)
    ex.add_argument("--out", type=Path, default=FEATURES_NPZ_INFUSION)

    ev = sub.add_parser("eval", help="score a trained run on the primary clips")
    ev.add_argument("run_dir", type=Path)
    ev.add_argument("--no-calibrate", action="store_true")
    ev.add_argument("--features", type=Path, default=FEATURES_NPZ_INFUSION)
    ev.add_argument("--json", type=Path, default=None, help="also write the report here")

    args = ap.parse_args()
    if args.cmd == "extract":
        zones = json.loads(args.zones.read_text()) if args.zones else None
        extract_clips(args.clip_dir, args.subject, args.mirror, args.out,
                      args.stride, args.workers, args.mount, zones, args.trim)
    else:
        rep = evaluate_run(args.run_dir, args.features, not args.no_calibrate)
        for sk, r in rep["clips"].items():
            top = sorted(r["predicted"].items(), key=lambda kv: -kv[1])[:3]
            print(f"{sk:<28} {r['zone']:<15} n={r['n']:>5}  acc {r['acc']:.3f}  "
                  f"binary {r['binary_acc']:.3f}   " + "  ".join(f"{k} {v:.2f}" for k, v in top))
        print(f"all {rep['n']} frames: acc {rep['acc']:.4f}  binary {rep['binary_acc']:.4f}")
        if args.json:
            args.json.write_text(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
