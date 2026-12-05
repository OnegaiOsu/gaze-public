"""v3: DMD plus the primary (infusion) footage, on the recipe chosen by CV.

Does not touch v2. The recipe (FACTS.md, "The training protocol, not the
data, was the bottleneck") was chosen by subject-wise 5-fold
cross-validation on gA+gB (``tools/recipe_study/cv.py``), never on gC:

  * every non-test DMD subject trains - no validation subjects;
  * a fixed 12 epochs of v2's 40-epoch cosine schedule, from CV;
  * features calibrated per session the way ``live.py`` calibrates a driver
    (``calibration.calibrate_sessions``), against the same reference file;
  * no class weights; dropout, weight decay and label smoothing as v2;
  * primary rows thinned to 20% of the training set (the 15 Aug target).

gC is scored with each session calibrated on its first 50 ``front`` rows,
and those rows are left out of the score. Five seeds train; seed 0 is the
one saved, so no seed is picked on gC. ``best.pt`` is the last epoch (the
name keeps ``export_onnx`` and ``infusion eval`` working).

    python -m gaze.infusion extract "Dataset/Infusion/car vids" --subject P01 --mirror
    python -m gaze.train_v3
    python -m gaze.export_onnx --ckpt runs/gaze_mlp_v3/best.pt --out models/gaze_mlp_v3.onnx

v3.1 adds the 27 Oct dash-mount clips (``gaze.infusion`` docstring) to a copy
of the primary cache, same recipe and share:

    python -m gaze.train_v3 --infusion data_cache/infusion_features_v3_1.npz \
        --features data_cache/gaze_features_v3_1.npz --run-dir runs/gaze_mlp_v3_1 --version v3.1

``--study`` reruns the 2026-10-23 share study on the v2 protocol (8 train /
2 val subjects, early stopping, raw DMD features) behind FACTS.md's first
v3 table.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import classification_report, confusion_matrix, f1_score

from .calibration import SESSION_CAL_FRAMES, calibrate_sessions, load_dataset_front_mean
from .config import (
    FEATURES_NPZ_INFUSION,
    FEATURES_NPZ_V2,
    FEATURES_NPZ_V3,
    FEATURES_V2,
    GAZE_ZONES,
    ON_ROAD_ZONES,
    PRIMARY_GROUP,
    TRAIN,
    V3_RUN_DIR,
)
from .dataset import GazeArrays, build_delta_features, load_arrays, make_recipe_split
from .infusion import build_v3_cache, dmd_front_mean
from .model import GazeMLP
from .train_v2 import train

H1_TARGET = 0.90
ON_ROAD = np.array([z in ON_ROAD_ZONES for z in GAZE_ZONES])

RECIPE = {
    "epochs": 12,
    "schedule_epochs": 40,
    "class_weights": False,
    "dropout": 0.4,
    "weight_decay": 1e-3,
    "label_smoothing": 0.1,
    "primary_share": 0.2,
    "session_cal_frames": SESSION_CAL_FRAMES,
}


def _fit(x: np.ndarray, y: np.ndarray, train_idx: np.ndarray, seed: int,
         recipe: dict, device: torch.device):
    torch.manual_seed(seed)
    mean = x[train_idx].mean(axis=0).astype(np.float32)
    std = x[train_idx].std(axis=0).astype(np.float32)
    std = np.where(std < 1e-6, 1.0, std).astype(np.float32)
    xt = torch.from_numpy((x[train_idx] - mean) / std).to(device)
    yt = torch.from_numpy(y[train_idx]).to(device)
    weight = None
    if recipe["class_weights"]:
        counts = np.maximum(np.bincount(y[train_idx], minlength=len(GAZE_ZONES)), 1)
        weight = torch.tensor(counts.sum() / (len(GAZE_ZONES) * counts),
                              dtype=torch.float32, device=device)
    model = GazeMLP(in_dim=x.shape[1], hidden=TRAIN.hidden,
                    dropout=recipe["dropout"]).to(device)
    criterion = torch.nn.CrossEntropyLoss(weight=weight,
                                          label_smoothing=recipe["label_smoothing"])
    optim = torch.optim.AdamW(model.parameters(), lr=TRAIN.lr,
                              weight_decay=recipe["weight_decay"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=recipe["schedule_epochs"])
    n, bs = len(train_idx), TRAIN.batch_size
    for _ in range(recipe["epochs"]):
        model.train()
        perm = torch.randperm(n, device=device)
        for b in range(0, n - bs + 1, bs):
            i = perm[b:b + bs]
            loss = criterion(model(xt[i]), yt[i])
            optim.zero_grad(set_to_none=True)
            loss.backward()
            optim.step()
        sched.step()
    model.eval()
    return model, mean, std


def _predict(model, x: np.ndarray, mean: np.ndarray, std: np.ndarray,
             device: torch.device) -> np.ndarray:
    with torch.inference_mode():
        return model(torch.from_numpy((x - mean) / std).to(device)).argmax(1).cpu().numpy()


def _scores(pred: np.ndarray, y: np.ndarray) -> dict:
    on_true, on_pred = ON_ROAD[y], ON_ROAD[pred]
    return {
        "acc": float((pred == y).mean()),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "binary_acc": float((on_true == on_pred).mean()),
        "missed_off_road": float(on_pred[~on_true].mean()),
        "false_off_road": float((~on_pred[on_true]).mean()),
        "n": int(len(y)),
    }


def train_recipe(features_npz: Path, run_dir: Path, recipe: dict,
                 seeds: tuple[int, ...], version: str = "v3") -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    reference = load_dataset_front_mean()
    if not np.allclose(reference, dmd_front_mean(FEATURES_NPZ_V2), atol=1e-5):
        raise RuntimeError("models/gaze_class_means.npz no longer holds the DMD front "
                           "mean the primary rows were calibrated against")

    arr = load_arrays(features_npz)
    # Primary rows arrive calibrated (infusion.build_v3_cache); DMD rows are
    # calibrated here, per session, against the same reference.
    dmd = np.flatnonzero(arr.groups != PRIMARY_GROUP)
    feats = arr.features.copy()
    feats[dmd], win = calibrate_sessions(arr.features[dmd], arr.labels[dmd],
                                         arr.sessions[dmd], reference,
                                         recipe["session_cal_frames"])
    cal_rows = np.zeros(len(feats), dtype=bool)
    cal_rows[dmd[win]] = True
    x = build_delta_features(GazeArrays(feats, arr.labels, arr.groups,
                                        arr.subjects, arr.sessions))

    split = make_recipe_split(arr, TRAIN, (PRIMARY_GROUP,), recipe["primary_share"])
    train_idx, test_idx = split["train"], split["test"]
    scored = test_idx[~cal_rows[test_idx]]
    primary = arr.groups[train_idx] == PRIMARY_GROUP
    print(f"[v3] device {device}  train {len(train_idx)} rows "
          f"({int(primary.sum())} primary, share {primary.mean():.3f})  "
          f"test {len(test_idx)} rows, {len(scored)} scored "
          f"({len(test_idx) - len(scored)} calibration rows left out)")

    per_seed, saved = [], None
    t0 = time.perf_counter()
    for seed in seeds:
        model, mean, std = _fit(x, arr.labels, train_idx, seed, recipe, device)
        pred = _predict(model, x[scored], mean, std, device)
        s = _scores(pred, arr.labels[scored])
        s["binary_acc_all_test_rows"] = _scores(
            _predict(model, x[test_idx], mean, std, device), arr.labels[test_idx])["binary_acc"]
        s["seed"] = seed
        per_seed.append(s)
        print(f"[v3] seed {seed}: binary {s['binary_acc']:.4f}  9-class {s['acc']:.4f}  "
              f"macro-F1 {s['macro_f1']:.4f}  missed off-road {s['missed_off_road']:.3f}  "
              f"false off-road {s['false_off_road']:.3f}")
        if saved is None:
            saved = (model, mean, std, pred, seed)
    train_seconds = time.perf_counter() - t0

    model, mean, std, pred, seed = saved
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "state_dict": {k: v.cpu() for k, v in model.state_dict().items()},
        "mean": mean,
        "std": std,
        "labels": list(GAZE_ZONES),
        "in_dim": int(x.shape[1]),
        "hidden": list(TRAIN.hidden),
        "dropout": recipe["dropout"],
        "temporal_window": 1,
        "per_frame_dim": int(arr.features.shape[1]),
        "use_deltas": True,
        "blendshape_names": list(FEATURES_V2.blendshape_names),
        "version": version,
        "recipe": recipe,
        "calibrated_features": True,
        "calib_reference": reference.tolist(),
        "seed": seed,
    }, run_dir / "best.pt")

    y = arr.labels[scored]
    print(f"\n[v3] seed {seed} (saved) on gC without calibration rows:")
    print(classification_report(y, pred, labels=range(len(GAZE_ZONES)),
                                target_names=list(GAZE_ZONES), zero_division=0))
    summary = {}
    for key in ("binary_acc", "acc", "macro_f1", "missed_off_road", "false_off_road"):
        v = np.array([s[key] for s in per_seed])
        summary[key] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                        "min": float(v.min()), "max": float(v.max())}
    summary["seeds_at_or_above_h1"] = int(sum(s["binary_acc"] >= H1_TARGET for s in per_seed))
    saved_scores = per_seed[0]
    metrics = {
        "version": version,
        "test_acc": saved_scores["acc"],
        "test_macro_f1": saved_scores["macro_f1"],
        "test_binary_acc": saved_scores["binary_acc"],
        "test_scope": "gC, sessions calibrated on their first "
                      f"{recipe['session_cal_frames']} front rows, those rows not scored",
        "seed_saved": seed,
        "seeds": per_seed,
        "summary_over_seeds": summary,
        "confusion_matrix_seed_saved": confusion_matrix(
            y, pred, labels=range(len(GAZE_ZONES))).tolist(),
        "recipe": recipe,
        "n_train": int(len(train_idx)),
        "n_train_primary": int(primary.sum()),
        "primary_subjects": sorted(set(arr.subjects[train_idx][primary].tolist())),
        "train_subjects_dmd": sorted(set((arr.groups[train_idx][~primary] + "_"
                                          + arr.subjects[train_idx][~primary]).tolist())),
        "n_test": int(len(test_idx)),
        "n_test_scored": int(len(scored)),
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "in_dim": int(x.shape[1]),
        "on_road_zones": sorted(ON_ROAD_ZONES),
        "blendshape_names": list(FEATURES_V2.blendshape_names),
        "features_npz": features_npz.name,
        "calib_reference": "models/gaze_class_means.npz front row",
        "train_seconds_all_seeds": round(train_seconds, 2),
        "train_device": (torch.cuda.get_device_name(0) if device.type == "cuda"
                         else platform.processor() or platform.machine()),
        "torch_version": torch.__version__,
    }
    (run_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))
    b = summary["binary_acc"]
    print(f"[v3] binary over {len(seeds)} seeds: {b['mean']:.4f} ± {b['sd']:.4f} "
          f"(min {b['min']:.4f}); {summary['seeds_at_or_above_h1']}/{len(seeds)} at or above "
          f"{H1_TARGET}")
    print(f"[v3] saved {run_dir / 'best.pt'} and metrics.json (seed {seed})")
    return metrics


def _summary(runs: list[dict]) -> dict:
    out = {"n_runs": len(runs)}
    for key in ("test_binary_acc", "test_acc", "test_macro_f1", "best_epoch"):
        v = np.array([r[key] for r in runs], dtype=float)
        out[key] = {"mean": float(v.mean()), "sd": float(v.std(ddof=1)) if len(v) > 1 else 0.0,
                    "min": float(v.min()), "max": float(v.max())}
    out["runs_at_or_above_h1"] = int(sum(r["test_binary_acc"] >= H1_TARGET for r in runs))
    return out


def share_study(args) -> None:
    """The v2-protocol share study: shares 0 / 0.2 / 0.5 over seeds."""
    def run(share: float, seed: int, run_dir: Path) -> dict:
        return train(
            use_deltas=True, epochs=TRAIN.epochs, dropout=0.4, weight_decay=1e-3,
            label_smoothing=0.1, patience=args.patience, features_npz=args.features,
            run_dir=run_dir, train_only_groups=(PRIMARY_GROUP,), primary_share=share,
            seed=seed, version="v3",
        )

    study: dict = {"h1_target": H1_TARGET, "seeds": list(range(args.seeds)), "shares": {}}
    for share in (0.0, 0.2, 0.5):
        runs = [run(share, seed, args.run_dir / "study" / f"share{share:g}_seed{seed}")
                for seed in range(args.seeds)]
        study["shares"][f"{share:g}"] = {"summary": _summary(runs), "runs": runs}
    out = args.run_dir / "study" / "study.json"
    out.write_text(json.dumps(study, indent=2))
    print(f"\nshare  binary acc (mean ± sd, min-max)     9-class acc   macro-F1   >= {H1_TARGET}")
    for share, block in study["shares"].items():
        s = block["summary"]
        b = s["test_binary_acc"]
        print(f"{share:>5}  {b['mean']:.4f} ± {b['sd']:.4f} ({b['min']:.4f}-{b['max']:.4f})  "
              f"{s['test_acc']['mean']:.4f}        {s['test_macro_f1']['mean']:.4f}     "
              f"{s['runs_at_or_above_h1']}/{s['n_runs']}")
    print(f"saved {out}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--share", type=float, default=RECIPE["primary_share"],
                    help="primary rows as a fraction of the training set")
    ap.add_argument("--seeds", type=int, default=5)
    ap.add_argument("--skip-cache", action="store_true",
                    help="reuse the v3 cache instead of rebuilding it")
    ap.add_argument("--study", action="store_true",
                    help="the v2-protocol share study instead of the recipe")
    ap.add_argument("--patience", type=int, default=5, help="--study only")
    ap.add_argument("--dmd", type=Path, default=FEATURES_NPZ_V2)
    ap.add_argument("--infusion", type=Path, default=FEATURES_NPZ_INFUSION)
    ap.add_argument("--features", type=Path, default=FEATURES_NPZ_V3)
    ap.add_argument("--run-dir", type=Path, default=V3_RUN_DIR)
    ap.add_argument("--version", default="v3",
                    help="label written into best.pt and metrics.json")
    args = ap.parse_args()

    if not (args.skip_cache and args.features.is_file()):
        build_v3_cache(args.dmd, args.infusion, args.features)
    if args.study:
        share_study(args)
    else:
        train_recipe(args.features, args.run_dir, dict(RECIPE, primary_share=args.share),
                     tuple(range(args.seeds)), args.version)


if __name__ == "__main__":
    main()
