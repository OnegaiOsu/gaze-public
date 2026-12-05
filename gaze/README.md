# Gaze pipeline

GAZE's gaze-zone classifier: a small MLP trained on view-invariant
MediaPipe features extracted from the
[DMD gaze-estimation subset](https://dmd.vicomtech.org/), deployed on a
Raspberry Pi 5.

> Numbers in this file are copied from `runs/gaze_mlp_v2/metrics.json`,
> which is the source of truth. If they ever disagree, the JSON wins.
> The full module map is `docs/context/MAP.md`.

## Why this design

Pixel-based CNNs over-fit to backgrounds and lighting and are too heavy
for an embedded target. We feed only **geometric features** that
MediaPipe FaceLandmarker already computes:

* **6D rotation** (first two columns of the head rotation matrix) -
  continuous, no gimbal lock, no `solvePnP` jitter.
* **Iris-relative-to-eye-corner** vectors (x, y per eye) - the gaze
  signal, invariant to face position and scale.
* **14 blendshapes** - look in/out/up/down and blink for both eyes, plus
  eyeSquint and browDown L/R, added in v2 to separate mirror checks.

That is **24 floats per frame**. v2 appends the frame-to-frame delta,
`[v_t | v_t - v_(t-1)]`, so the model input is **48 floats**. The MLP
(hidden 64, 64) has **7,881 parameters**; MediaPipe dominates the frame
budget, not the classifier.

## Canonical results

Subject-disjoint test split (group gC, 5 subjects, 10,157 frames).

| Run | in_dim | Test acc | Macro-F1 | Binary on/off-road acc |
|---|---|---|---|---|
| `runs/gaze_mlp_v2` (shipped) | 48 | 0.7473 | 0.7105 | 0.8954 |
| `runs/ablation_no_deltas` | 24 | 0.7261 | 0.6975 | 0.8749 |
| `runs/ablation_rgb_only` | 48 | 0.7205 | 0.6980 | 0.8713 |

The rgb-only row is scored on a different, RGB-only test set (7,009
frames), so it is not directly comparable to the v2 row; see
`_THESIS RELATED DOC/CH4-EVIDENCE-PACK.md` §6. `models/gaze_mlp.onnx`
reproduces the v2 row to ten decimal places. Since 2026-10-27 `gaze.live`
loads `models/gaze_mlp_v3_1.onnx` by default (calibrated features, trained
with dash-mount footage; see FACTS.md); `--onnx models/gaze_mlp.onnx` runs v2.

## Pipeline

```
Dataset/DMD/dmd/g{A,B,C}/*/s6/*_{rgb,ir}_ann_gaze.json
         │
         │  gaze.train_v2  (builds the manifest and extracts features
         │                  over RGB + IR videos unless --skip-extract)
         ▼
data_cache/dmd_gaze_manifest_v2.csv   one row per labelled frame
data_cache/dmd_gaze_features_v2.npz   features (N, 24), labels, groups
         │
         │  gaze.train_v2  (deltas built in gaze.dataset → 48 dims)
         ▼
runs/gaze_mlp_v2/best.pt + metrics.json   best checkpoint by val macro-F1
         │
         │  gaze.export_onnx --ckpt runs/gaze_mlp_v2/best.pt
         ▼
models/gaze_mlp.onnx + gaze_mlp.json      normaliser baked in; raw 48-dim input
```

`gaze/train.py` and `runs/gaze_mlp/` are the superseded v1 pipeline
(20-dim, RGB only), kept for reproducibility under `archive/v1/`.

## Run from scratch

```powershell
# 1. Extract v2 features (RGB + IR) and train. Reuse the cache with --skip-extract.
.venv\Scripts\python.exe -m gaze.train_v2

#    Ablations use --no-deltas and --rgb-only, each with its own --run-dir.
#    --rgb-only re-extracts: give it its own --features and --manifest paths,
#    or it overwrites the canonical v2 cache.

# 2. Re-evaluate on the test split (the v2 cache is picked from the checkpoint).
.venv\Scripts\python.exe -m gaze.evaluate --ckpt runs\gaze_mlp_v2\best.pt

# 3. Export ONNX. Both defaults still point at v1, so pass --ckpt.
.venv\Scripts\python.exe -m gaze.export_onnx --ckpt runs\gaze_mlp_v2\best.pt

# 4. Per-class feature means used by calibration.
.venv\Scripts\python.exe -m gaze.compute_class_means --features data_cache\dmd_gaze_features_v2.npz

# 5. Run live (webcam or Pi camera). Check --help for the full flag set.
.venv\Scripts\python.exe -m gaze.live
```

## Splits

We split **by subject**, never by frame (`gaze.config.TrainConfig`):

* test  = group `gC` (subjects 11-15, 5 people)
* val   = 15% of `gA` + `gB` subjects, seed 42 - **2 people** (gB_6, gB_10)
* train = the remaining 8 people

Training and testing on the same person inflates accuracy badly. The
2-person validation set is a known limitation: it is why validation
macro-F1 (0.6064) sits below test (0.7105), and early stopping fired at
epoch 9 on that signal.

## On-road zones

`center_mirror`, `front`, `front_right`, `left_mirror`, `right_mirror`.
`front_right` moved to on-road in v2. That raises binary accuracy by
8.90 points because the model's weakest class (front_right F1 0.245)
mostly confuses with other on-road zones - report the two together.

## Runtime knobs

* `INFER.off_road_seconds` (1.5 s) - how long gaze must stay off-road
  before the distraction alert.
* `TRAIN.ema_alpha` (0.3) - EMA on the feature vector before
  classification (`gaze.smoothing`).
* A per-driver feature offset (`gaze.calibration`) absorbs mount and seat
  differences. Since 2026-10-23 it is kept current from the drive
  (`gaze.autocal`: the median of recent on-road frames); `--no-autocal`
  takes it from the 5-second neutral calibration instead.

## Drowsiness

Drowsiness is rule-based and lives in `gaze/live.py` (`DrowsinessConfig`),
from the same MediaPipe pass. The eye counts as closed when the mean
`eyeBlink` blendshape exceeds `eye_closed_thr`, and every rule below is
timed in seconds, not frames.

| Rule | Default | Alert word | Basis |
|---|---|---|---|
| Long eye closure: closed continuously | `long_closure_seconds` 0.4 s | EYES CLOSED | fast-closure (blink) edge, Abe 2023 |
| Blink: a closure of at least `blink_min_seconds`, ending before 0.4 s, counted when the eye reopens | `blink_min_seconds` 0.06 s (a debounce) | — | under the 100-400 ms blink of Soukupová & Čech 2016 |
| PERCLOS: share of the last 60 s spent in closures of 0.4 s or more | `perclos_alert` 0.15, `perclos_min_closure_seconds` 0.4 s | DROWSY | Dinges & Grace 1998; Ayoob, Grace & Steinfeld 2005; Dziuda et al. 2021 |
| Yawn: `jawOpen` > `yawn_thr`, sustained | `yawn_thr` 0.35, `yawn_seconds` 1.2 s | YAWN | not yet sourced |

EYES CLOSED was called MICROSLEEP (`microsleep_seconds`) until
2026-09-30. The value did not change; the name did, because a 0.4 s
closure is not a microsleep by the BERN criteria (1-15 s with EEG
slowing, Hertig-Godeschalk et al. 2020). PERCLOS leaves blinks out of the
numerator, so a closure counts toward it exactly when it raised EYES
CLOSED. `eye_closed_thr` itself is a calibration target, not a
citation - see the comment on it, and `docs/context/FACTS.md`, before
quoting it.

Since 2026-10-23 a closure in `steering_wheel` or `infotainment` is
excused (looking down lowers the lids) - since 2026-10-24 only if the
gaze was already there 0.3 s before the lids closed, because closed eyes
facing the road read as `steering_wheel` too. These are detections, not warnings: `gaze/alert_policy.py` decides what
the buzzer sounds (one-shot cues, a continuous URGENT from 1.0 s of closed
eyes or 5 s off the road) and what the panel shows. The rules and their
replay over DMD are in FACTS.md, "Alert rework".

## Run logs

`--metrics-json PATH` writes the per-minute JSON (`gaze/run_metrics.py`)
and, next to it with the same stem, two CSVs (`gaze/event_log.py`):

* `<stem>.events.csv` - `event,start_iso,start_s,end_iso,end_s,duration_s,ended_by,detail`.
  One row per detection episode (OFF-ROAD, EYES CLOSED, YAWN, DROWSY), from
  the frame it fired to the frame it cleared; a `SOUND` row per cue the
  driver heard (the cue in `detail`); zero-length markers (RESET, MARK,
  MENU OPEN / CLOSE, BREAK, START OVER, ...) and STANDSTILL spans.
  `gaze/event_log.py` lists every row type and `ended_by` value.
* `<stem>.gaze.csv` - `t_s,zone,on_road,top_prob,face,eye_avg`. One row
  per gaze classification (10 Hz), a `<no face>` row at the same rate
  while there is no face, and a `<calibrating>` row when a recalibration
  starts. `eye_avg` (mean `eyeBlink`, before any filter) since 2026-10-24;
  older files have five columns and still read.

`*_s` columns are seconds from `time.monotonic()` and are the ones to
compute with; `*_iso` is the board's wall clock, which an offline Pi can
have wrong. Then:

```powershell
.venv\Scripts\python.exe tools\alert_windows.py runs\<stem>.events.csv --window 30
```

reports, per alert, the time-weighted off-road share of face-visible time
in the 30 s before it started and the 30 s after it ended, with face
coverage and a `complete` flag for windows wholly inside the run.
`--on sound` measures around the warning cues heard instead.

## Tests

```powershell
.venv\Scripts\python.exe tests\run_all.py        # no pytest needed
.venv\Scripts\python.exe -m pytest -q tests      # if pytest is installed
```

The suite needs only numpy (and Pillow for the OLED check, which skips
without it) - not cv2, MediaPipe, onnxruntime or gpiozero, which
`run_all.py --no-hw` proves by blocking them. live.py itself cannot be
imported without those, so its `DrowsinessConfig` is checked from source.
