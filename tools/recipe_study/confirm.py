"""One look at gC for configurations chosen on CV: train on all 10 non-test
subjects (no validation subjects, fixed epochs), 5 seeds, score gC.

    python confirm.py OUT.json variant:epochs [variant:epochs ...]
"""
import json, sys, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())
from cv import VARIANTS, prep, train_eval, score
from gaze.dataset import load_arrays
from gaze.config import FEATURES_NPZ_V2

arr = load_arrays(FEATURES_NPZ_V2)
out_path = sys.argv[1]
results = json.load(open(out_path)) if os.path.exists(out_path) else {}
cache = {}
for spec in sys.argv[2:]:
    name, ep = spec.split(":"); ep = int(ep)
    cfg = dict(VARIANTS[name]); calib, ema = cfg.pop("calib", False), cfg.pop("ema", False)
    if (calib, ema) not in cache:
        cache[(calib, ema)] = prep(arr, calib, ema)
    X = cache[(calib, ema)]
    tr = np.flatnonzero(arr.groups != "gC"); te = np.flatnonzero(arr.groups == "gC")
    ps = [train_eval(X, arr.labels, tr, te, seed, epochs=40, at=(ep,), **cfg)[ep] for seed in range(5)]
    singles = [score(p, arr.labels[te]) for p in ps]
    ens = score(np.mean(ps, 0), arr.labels[te])
    r = {"epochs": ep,
         "single_mean": {k: float(np.mean([s[k] for s in singles])) for k in singles[0]},
         "single_sd": {k: float(np.std([s[k] for s in singles], ddof=1)) for k in singles[0]},
         "single_min": {k: float(np.min([s[k] for s in singles])) for k in singles[0]},
         "ensemble": ens}
    results[spec] = r
    json.dump(results, open(out_path, "w"), indent=1)
    print(f"{spec:<20} single bin argmax {r['single_mean']['bin_argmax']:.4f}±{r['single_sd']['bin_argmax']:.4f}  "
          f"sum {r['single_mean']['bin_sum']:.4f}±{r['single_sd']['bin_sum']:.4f} (min {r['single_min']['bin_sum']:.4f})  "
          f"9cls {r['single_mean']['acc9']:.4f} | ens argmax {ens['bin_argmax']:.4f} sum {ens['bin_sum']:.4f} 9cls {ens['acc9']:.4f}",
          flush=True)
