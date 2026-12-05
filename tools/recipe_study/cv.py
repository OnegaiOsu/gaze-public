"""Subject-wise 5-fold CV on the 10 DMD non-test subjects (gC never touched).

Each variant: 5 folds x N seeds, 40-epoch cosine run (v2's schedule), scored on
the held-out fold at several epochs. Reports pooled binary accuracy with the
argmax-then-collapse rule (v2's) and the summed-probability rule, single models
and the seed ensemble.

    python cv.py OUT.json variant [variant ...]

The 2026-10-23 study, from the repo root (results in runs/recipe_study/):

    python tools/recipe_study/cv.py runs/recipe_study/cv.json base noweights aux wide \
        calib ema calib_ema calib_aux calib_ema_aux calib_noweights
    python tools/recipe_study/confirm.py runs/recipe_study/confirm.json \
        base:5 noweights:5 calib:8 calib_noweights:12
    python tools/recipe_study/strict.py runs/recipe_study/strict.json

Epoch counts for confirm.py come from cv.json; gC is scored only there and in
strict.py, never while choosing.
"""
import json, sys, os, time
import numpy as np, torch
sys.path.insert(0, os.getcwd())
from gaze.dataset import load_arrays
from gaze.config import FEATURES_NPZ_V2, GAZE_ZONES, ON_ROAD_ZONES

DEV = torch.device("cuda")
EPOCHS_AT = (3, 5, 8, 12, 20, 30, 40)
ONR = torch.tensor([z in ON_ROAD_ZONES for z in GAZE_ZONES], device=DEV)
FRONT = GAZE_ZONES.index("front")

VARIANTS = {
    "base":      dict(),
    "noweights": dict(class_weights=False),
    "aux":       dict(aux=1.0),
    "wide":      dict(hidden=(128, 128), dropout=0.3),
    "calib":     dict(calib=True),
    "ema":       dict(ema=True),
    "calib_ema": dict(calib=True, ema=True),
    "calib_aux": dict(calib=True, aux=1.0),
    "calib_ema_aux": dict(calib=True, ema=True, aux=1.0),
    "calib_noweights": dict(calib=True, class_weights=False),
}

ALPHA_10HZ = 1 - (1 - 0.3) ** 3   # live: alpha 0.3 per ~30 fps frame


def prep(arr, calib, ema):
    """Per-session: subtract the mean of the first 50 front frames (the rig's
    5 s look-at-the-road), then EMA, then deltas - live's order."""
    x = arr.features.copy()
    out = np.empty((len(x), 2 * x.shape[1]), np.float32)
    for s in np.unique(arr.sessions):
        m = np.flatnonzero(arr.sessions == s)
        v = x[m]
        if calib:
            f = np.flatnonzero(arr.labels[m] == FRONT)
            if len(f):
                v = v - v[f[:50]].mean(0)
        if ema:
            sm = np.empty_like(v); st = v[0]
            for i in range(len(v)):
                st = v[i] if i == 0 else ALPHA_10HZ * v[i] + (1 - ALPHA_10HZ) * st
                sm[i] = st
            v = sm
        d = np.zeros_like(v); d[1:] = v[1:] - v[:-1]
        out[m] = np.concatenate([v, d], 1)
    return out


def mlp(in_dim, hidden, dropout):
    layers, last = [], in_dim
    for h in hidden:
        layers += [torch.nn.Linear(last, h), torch.nn.GELU(), torch.nn.Dropout(dropout)]
        last = h
    layers.append(torch.nn.Linear(last, len(GAZE_ZONES)))
    return torch.nn.Sequential(*layers).to(DEV)


def train_eval(X, y, tr, te, seed, hidden=(64, 64), dropout=0.4, class_weights=True,
               aux=0.0, epochs=40, at=EPOCHS_AT):
    torch.manual_seed(seed)
    mean, std = X[tr].mean(0), X[tr].std(0); std[std < 1e-6] = 1
    Xt = torch.tensor((X[tr] - mean) / std, device=DEV); yt = torch.tensor(y[tr], device=DEV)
    Xe = torch.tensor((X[te] - mean) / std, device=DEV)
    cnt = np.maximum(np.bincount(y[tr], minlength=9), 1)
    w = torch.tensor(cnt.sum() / (9 * cnt), dtype=torch.float32, device=DEV) if class_weights else None
    model = mlp(X.shape[1], hidden, dropout)
    crit = torch.nn.CrossEntropyLoss(weight=w, label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    probs = {}
    n = len(tr)
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(n, device=DEV)
        for b in range(0, n - 255, 256):
            i = perm[b:b + 256]
            logits = model(Xt[i]); loss = crit(logits, yt[i])
            if aux:
                p_on = (logits.softmax(1) * ONR).sum(1).clamp(1e-6, 1 - 1e-6)
                loss = loss + aux * torch.nn.functional.binary_cross_entropy(p_on, ONR[yt[i]].float())
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
        sched.step()
        if ep in at:
            model.eval()
            with torch.no_grad():
                probs[ep] = model(Xe).softmax(1).cpu().numpy()
    return probs


def score(p, y):
    onr = ONR.cpu().numpy()
    yb = onr[y]
    return {"acc9": float((p.argmax(1) == y).mean()),
            "bin_argmax": float((onr[p.argmax(1)] == yb).mean()),
            "bin_sum": float(((p[:, onr].sum(1) >= 0.5) == yb).mean())}


def main():
    out_path, names = sys.argv[1], sys.argv[2:]
    seeds = int(os.environ.get("SEEDS", 3))
    arr = load_arrays(FEATURES_NPZ_V2)
    pair = np.char.add(np.char.add(arr.groups, "_"), arr.subjects)
    dev_pairs = np.array(sorted(set(pair[arr.groups != "gC"].tolist())))
    rng = np.random.default_rng(0); rng.shuffle(dev_pairs)
    folds = [dev_pairs[i::5] for i in range(5)]
    results = json.load(open(out_path)) if os.path.exists(out_path) else {}
    cache = {}
    for name in names:
        cfg = dict(VARIANTS[name]); calib, ema = cfg.pop("calib", False), cfg.pop("ema", False)
        if (calib, ema) not in cache:
            cache[(calib, ema)] = prep(arr, calib, ema)
        X = cache[(calib, ema)]
        t0 = time.time()
        P = {ep: np.zeros((len(arr.labels), 9), np.float32) for ep in EPOCHS_AT}   # ensemble
        single = {ep: [] for ep in EPOCHS_AT}
        for fold in folds:
            te = np.flatnonzero(np.isin(pair, fold)); tr = np.flatnonzero(~np.isin(pair, fold) & (arr.groups != "gC"))
            for seed in range(seeds):
                pr = train_eval(X, arr.labels, tr, te, seed, **cfg)
                for ep, p in pr.items():
                    P[ep][te] += p / seeds
                    single[ep].append((te, p))
        dev = arr.groups != "gC"
        res = {}
        for ep in EPOCHS_AT:
            # single models: pool each seed's fold predictions, then average the per-seed scores
            per_seed = []
            for s in range(seeds):
                pp = np.zeros((len(arr.labels), 9), np.float32)
                for k, (te, p) in enumerate(single[ep]):
                    if k % seeds == s:
                        pp[te] = p
                per_seed.append(score(pp[dev], arr.labels[dev]))
            res[ep] = {"single": {k: float(np.mean([d[k] for d in per_seed])) for k in per_seed[0]},
                       "single_sd_bin_argmax": float(np.std([d["bin_argmax"] for d in per_seed], ddof=1)),
                       "ensemble": score(P[ep][dev], arr.labels[dev])}
        results[name] = res
        json.dump(results, open(out_path, "w"), indent=1)
        best = max(EPOCHS_AT, key=lambda e: res[e]["single"]["bin_argmax"])
        print(f"{name:<14} best ep {best:>2}: single bin {res[best]['single']['bin_argmax']:.4f} "
              f"(sum {res[best]['single']['bin_sum']:.4f}, 9cls {res[best]['single']['acc9']:.4f})  "
              f"ens bin {res[best]['ensemble']['bin_argmax']:.4f} (sum {res[best]['ensemble']['bin_sum']:.4f})  "
              f"[{time.time() - t0:.0f}s]", flush=True)


if __name__ == "__main__":
    main()
