# GAZE: training code and rig runtime

Driver gaze-zone monitoring on a Raspberry Pi 5, fully offline. MediaPipe
FaceLandmarker turns each frame into face geometry, a small MLP (GazeMLP,
7,881 parameters) classifies it into 9 gaze zones, and rules on top decide
the on-road/off-road and drowsiness alerts.

Snapshot of the repository at commit `a3befb9` (16 Nov 2026).

## How the pieces connect

```
TRAINING (laptop)

DMD face videos + gaze annotations
  gaze/dmd_parser.py          one manifest row per labelled frame
  gaze/extract_features.py    runs gaze/features.py over the videos:
                              24 floats per frame (6D head rotation,
                              4 iris offsets, 14 blendshapes)
  gaze/dataset.py             subject-disjoint split; adds frame-to-frame
                              deltas, so the model input is 48 floats
  gaze/train_v2.py            trains gaze/model.py   -> runs/gaze_mlp_v2/
  gaze/evaluate.py            test-split report
  gaze/export_onnx.py         normaliser baked in    -> models/gaze_mlp.onnx

Own in-car clips (not included)
  gaze/infusion.py            same features, calibrated per driver and mount
  gaze/train_v3.py            DMD + own footage      -> runs/gaze_mlp_v3_1/
  gaze/export_onnx.py                                -> models/gaze_mlp_v3_1.onnx

RUNTIME (rig):  python -m gaze.live

camera -> FaceLandmarker -> 24 features -> calibration offset -> EMA
       -> 10 times a second: append delta -> ONNX MLP -> gaze zone
       -> detection.py     off-road, eye closure, blinks, PERCLOS, yawn
       -> alert_policy.py  what the driver hears and sees
       -> buzzer / OLED / HUD, and CSV + JSON run logs
```

## What is in here

| Part | Files |
|---|---|
| Settings: paths, zones, hyperparameters | `gaze/config.py` |
| Dataset preparation | `gaze/dmd_parser.py`, `gaze/dataset.py`, `gaze/infusion.py` |
| Feature extraction | `gaze/features.py`, `gaze/extract_features.py` |
| Model | `gaze/model.py` |
| Training | `gaze/train_v2.py`, `gaze/train_v3.py`, `gaze/train.py` (v1, superseded) |
| Evaluation | `gaze/evaluate.py`, `tools/recipe_study/` (cross-validation behind the v3 recipe), `tools/replay_alerts.py` (alert rules replayed over DMD), `tools/bench_pi.py` (speed on a board) |
| Export and calibration reference | `gaze/export_onnx.py`, `gaze/compute_class_means.py` |
| Main runtime loop | `gaze/live.py` (`run()` holds the loop) |
| Runtime logic | `detection.py`, `alert_policy.py`, `smoothing.py`, `calibration.py`, `autocal.py`, all in `gaze/` |
| Runtime hardware and I/O | `capture.py`, `buzzer.py`, `buttons.py`, `oled.py`, `ir.py`, `imu.py`, `menu.py`, `overlay.py`, `stream.py`, `web.py`, `event_log.py`, `run_metrics.py`, all in `gaze/` |
| How the rig starts it | `tools/pi/gaze.service`, `tools/pi/gaze.env` |
| Requirements | `requirements.txt` (laptop), `tools/pi/requirements-pi*.txt` (Pi) |
| Trained weights | `models/` (ONNX for v2 and v3.1, class means, MediaPipe's `face_landmarker.task`), `runs/*/best.pt` for v2 and v3.1 |
| Recorded results | `runs/*/metrics.json` |

`gaze/README.md` has the design reasoning, the alert thresholds and
where they come from.

## Running it

```powershell
pip install -r requirements.txt
pip install torch --index-url https://download.pytorch.org/whl/cu128   # or plain: pip install torch

python -m gaze.live            # webcam demo; needs no dataset
```

Training needs the [DMD](https://dmd.vicomtech.org/) gaze subset placed at
`Dataset/DMD/dmd/`:

```powershell
python -m gaze.train_v2                                     # manifest, features, training
python -m gaze.evaluate --ckpt runs/gaze_mlp_v2/best.pt     # test-split report
python -m gaze.export_onnx --ckpt runs/gaze_mlp_v2/best.pt  # always pass --ckpt
```

`train_v2` overwrites the included `runs/gaze_mlp_v2/` unless you give it
`--run-dir`. v3.1 also needs the authors' own clips, which are not shared:

```powershell
python -m gaze.train_v3 --infusion data_cache/infusion_features_v3_1.npz --features data_cache/gaze_features_v3_1.npz --run-dir runs/gaze_mlp_v3_1 --version v3.1 --share 0.1
```

The rig's own command line (buttons, buzzer, OLED, IR, IMU, CSI camera) is
in `tools/pi/gaze.env`. Those flags need the Pi hardware.

## Results (test group gC, subjects never trained on)

| Run | 9-class acc | Macro-F1 | On/off-road acc |
|---|---|---|---|
| v2 | 0.7473 | 0.7105 | 0.8954 |
| v2 without deltas | 0.7261 | 0.6975 | 0.8749 |
| v2 RGB only (smaller RGB-only test set) | 0.7205 | 0.6980 | 0.8713 |
| v3 | 0.7712 | 0.7692 | 0.9102 |
| v3.1 (rig default) | 0.7838 | 0.7796 | 0.9129 |

Read these with care:

* v2 was a single unseeded run. Reruns do not reach 0.8954: five seeds gave
  on/off-road 0.8796 ± 0.0088.
* v3 and v3.1 are not like-for-like with v2: a different training protocol,
  and each test session is calibrated on its first 50 `front` frames, which
  are then left out of the score. Their rows are the saved seed 0; v3.1 over
  five seeds is 0.9077 ± 0.0040.
* `tools/replay_alerts.py` and `tools/bench_pi.py` load the v2 model.

## Not included

The DMD dataset, the authors' footage, feature caches and manifests, run and
field-pilot logs, tests, Pi setup scripts, CAD and thesis documents.

Some older docstrings still say 20 features or about 5K parameters. That was
v1; v2 onward uses 24 per frame (48 with deltas).

## Licences and data

* The code in this repository is released under the licence in `LICENSE`.
* `models/face_landmarker.task` is Google's MediaPipe FaceLandmarker model,
  redistributed under its own Apache 2.0 licence. It is not the authors' work.
* The DMD dataset is not included and is governed by its own terms. See
  <https://dmd.vicomtech.org/>. The v2 and v3.1 weights were trained on features
  extracted from it, so check those terms before reusing the weights.
* No video, images, face crops or participant identifiers are in this repository.
  The one pseudonymous training-participant id in `runs/*/metrics.json` is `P01`.
