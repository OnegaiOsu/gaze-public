"""(a) score calibrated configs on gC without the frames used to calibrate;
(b) the best recipe with P01 at 20% of training, P01 calibrated the rig's way."""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
from cv import prep, train_eval, score, FRONT
from gaze.dataset import load_arrays
from gaze.config import FEATURES_NPZ_V2, FEATURES_NPZ_INFUSION, GAZE_ZONES

arr = load_arrays(FEATURES_NPZ_V2)
X = prep(arr, calib=True, ema=False)
y = arr.labels
cal_rows = np.zeros(len(y), bool)
for s in np.unique(arr.sessions):
    m = np.flatnonzero(arr.sessions == s)
    cal_rows[m[np.flatnonzero(y[m] == FRONT)[:50]]] = True
tr = np.flatnonzero(arr.groups != "gC"); te = np.flatnonzero(arr.groups == "gC")
keep = ~cal_rows[te]
print(f"gC rows {len(te)}, calibration rows excluded {int((~keep).sum())}")

# P01, calibrated as the rig would: minus the mean of 5 s of Straight ahead after 3 s
inf = dict(np.load(FEATURES_NPZ_INFUSION, allow_pickle=False))
w = (inf["labels"] == FRONT) & (inf["times"] >= 3) & (inf["times"] < 8)
fp = inf["features"] - inf["features"][w].mean(0)
Xp = np.empty((len(fp), 48), np.float32)
for s in np.unique(inf["sessions"]):
    m = np.flatnonzero(inf["sessions"] == s); v = fp[m]
    d = np.zeros_like(v); d[1:] = v[1:] - v[:-1]; Xp[m] = np.concatenate([v, d], 1)
target = int(round(0.2 / 0.8 * len(tr)))
frac = target / len(Xp)
pick = np.concatenate([np.flatnonzero(inf["sessions"] == s)[np.linspace(0, (inf["sessions"] == s).sum() - 1,
        int(round((inf["sessions"] == s).sum() * frac))).round().astype(int)] for s in np.unique(inf["sessions"])])
X2 = np.concatenate([X, Xp[pick]]); y2 = np.concatenate([y, inf["labels"][pick]])
tr2 = np.concatenate([tr, len(X) + np.arange(len(pick))])
print(f"P01 rows {len(pick)} = {len(pick) / len(tr2):.3f} of training")

out = {}
for name, XX, yy, trn, cw, ep in [("calib:8", X, y, tr, True, 8),
                                  ("calib_noweights:12", X, y, tr, False, 12),
                                  ("calib_noweights:12 +P01 20%", X2, y2, tr2, False, 12)]:
    ps = [train_eval(XX, yy, trn, te, seed, class_weights=cw, epochs=40, at=(ep,))[ep] for seed in range(5)]
    full = [score(p, y[te])["bin_argmax"] for p in ps]
    strict = [score(p[keep], y[te][keep]) for p in ps]
    ens = score(np.mean(ps, 0)[keep], y[te][keep])
    out[name] = {"bin_all": full, "strict": strict, "ensemble_strict": ens}
    sb = [s["bin_argmax"] for s in strict]; ss = [s["bin_sum"] for s in strict]; s9 = [s["acc9"] for s in strict]
    print(f"{name:<30} all rows {np.mean(full):.4f} | without cal rows: argmax {np.mean(sb):.4f}±{np.std(sb, ddof=1):.4f} "
          f"(min {np.min(sb):.4f})  sum {np.mean(ss):.4f}  9cls {np.mean(s9):.4f} | ens {ens['bin_argmax']:.4f}/{ens['bin_sum']:.4f}", flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
