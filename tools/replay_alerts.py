"""Replay DMD through the deployed model and the real alert classes.

A regression check for the 2026-10-23 alert rework (gaze/alert_policy.py,
gaze/detection.py), not a measure of driving: DMD drivers were alert and
following scripted gaze, so per-zone shares are reliable but per-hour
rates are not driving rates.

It feeds ``data_cache/dmd_gaze_features_v2.npz`` through
``models/gaze_mlp.onnx`` at the cache's 10 Hz, the way the rig's
classifier runs, for the held-out group gC's rgb sessions, and compares
the detectors as built at 9a6c49b ("before") with the ones the runtime
now uses ("after"):

* the test set's binary accuracy, as a sanity check that the replay
  reproduces the reported number (no calibration, no smoothing: the
  features as the model was scored on them);
* EYES CLOSED trips on these alert drivers -- the raw eye signal before,
  the look-down filter after -- and where the false ones began; and the
  closures that last ``SOUND_EYES_CLOSED_S`` (the eyes-closed URGENT),
  under the raw signal, the filter as merged on 2026-10-23 and the filter
  with its onset rule (2026-10-24, gaze/detection.py);
* OFF-ROAD time-to-alert on true glances of 3 s or more, slowest tenth:
  the plain 1.5 s counter before, the 0.3 s grace after;
* false OFF-ROAD starts: trips on a frame the label calls on-road, per
  minute of on-road gaze;
* a scripted 1.4 s off / 0.3 s on pattern for 34 s: OFF-ROAD never trips
  either way; only the repeated-glance trigger catches it;
* a scripted microsleep from the road whose closed lids read as
  steering_wheel, as on the rig, and a scripted look down at the wheel:
  seconds to URGENT under the merged filter and under the onset rule.
  DMD's gaze set has no real closures, so this is the only check that the
  eyes-closed alarm still fires;
* how long the buzzer sounds per hour: the as-built loops against the
  policy's cues.

Usage::

    python tools/replay_alerts.py                 # the table
    python tools/replay_alerts.py --json out.json

Needs numpy and onnxruntime, not cv2 or MediaPipe: the thresholds are read
from gaze/live.py's source, as the tests read them.
"""

from __future__ import annotations

import argparse
import ast
import json
import sys
import types
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from gaze.alert_policy import (SOUND_EYES_CLOSED_S, AlertPolicy,  # noqa: E402
                               Inputs)
from gaze.buzzer import CUES  # noqa: E402
from gaze.config import (FEATURES_NPZ_V2, GAZE_ZONES, INFER,  # noqa: E402
                         MODELS_DIR, ON_ROAD_ZONES)
from gaze.detection import LOOK_DOWN_LEAD_S, Detectors  # noqa: E402
from gaze.smoothing import (TimedHysteresisCounter,  # noqa: E402
                            TimedPerclosWindow)

DT = 1.0 / INFER.gaze_infer_hz           # the cache is sampled at ~10 Hz
TEST_GROUP = "gC"
# eyeBlinkLeft / eyeBlinkRight in the v2 per-frame vector: 6 rotation +
# 4 iris, then the blendshapes in FEATURES_V2 order.
BLINK_COLS = (18, 19)
ON_IDX = np.array([GAZE_ZONES.index(z) for z in ON_ROAD_ZONES])

# The buzzer as built at 9a6c49b: each alert word looped its own rhythm,
# the most urgent winning. Kept here only to measure what it cost.
AS_BUILT_PATTERNS = {
    "EYES CLOSED": ((0.60, 0.12),),
    "DROWSY": ((0.25, 0.25), (0.25, 0.75)),
    "OFF-ROAD": ((0.07, 0.09), (0.07, 0.70)),
}
AS_BUILT_PRIORITY = ("EYES CLOSED", "DROWSY", "OFF-ROAD")

# The planning replay, 2026-10-23: where "about" in the spec comes from.
PLANNED = {
    "binary_acc": (0.8954, 0.8954),
    "eyes_closed_trips": (22, 0),
    "off_road_tta_p90_s": (3.7, 2.3),
    "false_off_road_starts": (8, 11),
    "buzzer_s_per_hour": (276, 122),
}


def drowsiness_config():
    """DrowsinessConfig's defaults from gaze/live.py's source."""
    tree = ast.parse((ROOT / "gaze" / "live.py").read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "DrowsinessConfig":
            return types.SimpleNamespace(**{
                s.target.id: ast.literal_eval(s.value) for s in node.body
                if isinstance(s, ast.AnnAssign) and s.value})
    raise SystemExit("DrowsinessConfig not found in gaze/live.py")


# --- data ---------------------------------------------------------------------

def load(npz: Path, onnx: Path):
    import onnxruntime as ort
    d = np.load(npz, allow_pickle=False)
    feats, sessions = d["features"], d["sessions"]
    n = len(feats)
    start = np.empty(n, dtype=bool)
    start[0] = True
    start[1:] = sessions[1:] != sessions[:-1]
    prev = np.arange(n) - 1
    prev[start] = np.flatnonzero(start)       # delta 0 at a session start
    x = np.concatenate([feats, feats - feats[prev]], axis=1).astype(np.float32)
    sess = ort.InferenceSession(str(onnx), providers=["CPUExecutionProvider"])
    pred = sess.run(None, {sess.get_inputs()[0].name: x})[0].argmax(axis=1)
    return d, pred


def runs(mask: np.ndarray):
    """(start, stop) of each run of True."""
    m = np.concatenate([[False], mask, [False]]).astype(np.int8)
    edges = np.flatnonzero(np.diff(m))
    return list(zip(edges[::2], edges[1::2]))


# --- the measures -------------------------------------------------------------

def _loop_on_time(pattern, seconds: float) -> float:
    """Seconds sounding while a looped pattern plays for ``seconds``."""
    on, t, k = 0.0, 0.0, 0
    while t < seconds:
        a, b = pattern[k % len(pattern)]
        on += min(a, seconds - t)
        t += a + b
        k += 1
    return on


def _cue_on_time(cue: str) -> float:
    return sum(a for a, _ in CUES[cue])


def replay_session(cfg, pred_zone, label_on, eye_avg):
    """Both detector sets over one session. Returns per-row arrays."""
    n = len(pred_zone)
    pred_on = np.isin(pred_zone, [GAZE_ZONES[i] for i in ON_IDX])
    old_off = TimedHysteresisCounter(INFER.off_road_seconds)
    old_eye = TimedHysteresisCounter(cfg.long_closure_seconds)
    old_perclos = TimedPerclosWindow(
        cfg.perclos_window_seconds,
        min_closure_seconds=cfg.perclos_min_closure_seconds)
    det = Detectors(cfg, INFER.off_road_seconds)
    merged = Detectors(cfg, INFER.off_road_seconds, look_down_lead_s=0.0)
    policy = AlertPolicy(off_road_double_s=INFER.off_road_seconds)
    out = {k: np.zeros(n, dtype=bool) for k in
           ("old_off", "new_off", "old_eye", "new_eye", "merged_eye",
            "old_long", "new_long", "merged_long", "glances")}
    old_words: list[str | None] = []
    cues: list[tuple[float, str]] = []
    urgent_s = 0.0
    for i in range(n):
        raw = eye_avg[i] > cfg.eye_closed_thr
        out["old_off"][i] = old_off.update(not pred_on[i], DT)
        out["old_eye"][i] = old_eye.update(raw, DT)
        out["old_long"][i] = old_eye.elapsed >= SOUND_EYES_CLOSED_S
        pc = old_perclos.update(raw, DT)
        drowsy = (pc > cfg.perclos_alert
                  and old_perclos.span >= cfg.perclos_min_span_seconds)
        words = {w for w, on in (("EYES CLOSED", out["old_eye"][i]),
                                 ("DROWSY", drowsy),
                                 ("OFF-ROAD", out["old_off"][i])) if on}
        old_words.append(next((w for w in AS_BUILT_PRIORITY if w in words),
                              None))

        d = det.update(DT, True, pred_zone[i], bool(pred_on[i]),
                       float(eye_avg[i]), 0.0)
        out["new_off"][i] = d.off_road
        out["new_eye"][i] = d.long_closure
        out["new_long"][i] = d.eyes_closed_s >= SOUND_EYES_CLOSED_S
        out["glances"][i] = d.glances
        m = merged.update(DT, True, pred_zone[i], bool(pred_on[i]),
                          float(eye_avg[i]), 0.0)
        out["merged_eye"][i] = m.long_closure
        out["merged_long"][i] = m.eyes_closed_s >= SOUND_EYES_CLOSED_S
        t = i * DT
        dec = policy.update(t, Inputs(
            off_road_s=d.off_road_s, eyes_closed_s=d.eyes_closed_s,
            perclos_alert=d.perclos_alert, glances=d.glances,
            glances_active=d.glances_active))
        if dec.cue is not None:
            cues.append((t, dec.cue))
        if dec.urgent:
            urgent_s += DT
    # Buzzer time, as built: each run of one winning word loops its rhythm.
    old_on = 0.0
    k = 0
    while k < n:
        w = old_words[k]
        j = k
        while j < n and old_words[j] == w:
            j += 1
        if w is not None:
            old_on += _loop_on_time(AS_BUILT_PATTERNS[w], (j - k) * DT)
        k = j
    duty = _cue_on_time("URGENT") / sum(a + b for a, b in CUES["URGENT"])
    new_on = (sum(_cue_on_time(c) for _, c in cues if c != "URGENT")
              + urgent_s * duty)
    return out, cues, old_on, new_on


def glance_tta(label_on, tripped) -> list[float | None]:
    """Seconds from each true glance's start (>= 3 s off-road by label) to
    the first trip inside it; None if it never trips there."""
    out = []
    for a, b in runs(~label_on):
        if (b - a) * DT < 3.0 - 1e-9:
            continue
        hit = np.flatnonzero(tripped[a:b])
        out.append(None if hit.size == 0 else (hit[0] + 1) * DT)
    return out


def rising(flags) -> np.ndarray:
    f = flags.astype(np.int8)
    return np.flatnonzero(np.diff(np.concatenate([[0], f])) == 1)


def scripted_glances(cfg, off_s=1.4, on_s=0.3, seconds=34.0) -> dict:
    """The 1.4 s off / 0.3 s on pattern, through both off-road counters."""
    old = TimedHysteresisCounter(INFER.off_road_seconds)
    det = Detectors(cfg, INFER.off_road_seconds)
    old_trips = new_trips = triggers = 0
    t, prev_old, prev_new = 0.0, False, False
    first = None
    while t < seconds - 1e-9:
        for off, length in ((True, off_s), (False, on_s)):
            for _ in range(int(round(length / DT))):
                t = round(t + DT, 6)
                o = old.update(off, DT)
                d = det.update(DT, True, "left" if off else "front",
                               not off, 0.1, 0.0)
                old_trips += o and not prev_old
                new_trips += d.off_road and not prev_new
                prev_old, prev_new = o, d.off_road
                if d.glances:
                    triggers += 1
                    first = first if first is not None else t
    return {"off_road_trips_before": old_trips,
            "off_road_trips_after": new_trips,
            "repeated_glance_triggers": triggers,
            "first_trigger_s": first}


def _seconds_to_urgent(det, frames, eyes_only=False) -> float | None:
    """Feed (zone, eye_avg, seconds) runs at 10 Hz after 5 s of open eyes
    on the road; seconds from the end of that lead-in to the first
    URGENT (``eyes_only``: to the eyes-closed URGENT's condition), None
    if it never comes."""
    policy = AlertPolicy(off_road_double_s=INFER.off_road_seconds)
    t = 0.0
    for k, (zone, eye, seconds) in enumerate([("front", 0.1, 5.0)]
                                             + list(frames)):
        on = zone == "front"
        for _ in range(int(round(seconds / DT))):
            t = round(t + DT, 6)
            d = det.update(DT, True, zone, on, eye, 0.0)
            dec = policy.update(t, Inputs(
                off_road_s=d.off_road_s, eyes_closed_s=d.eyes_closed_s,
                perclos_alert=d.perclos_alert, glances=d.glances,
                glances_active=d.glances_active))
            if k and (d.eyes_closed_s >= SOUND_EYES_CLOSED_S if eyes_only
                      else dec.urgent):
                return round(t - 5.0, 2)
    return None


def scripted_closures(cfg, closed_s=8.0) -> dict:
    """Seconds from the lids closing to URGENT: (the filter as merged on
    2026-10-23, the onset rule).

    ``microsleep_<early>``: the lids shut while facing the road and the
    held zone reads steering_wheel from ``early`` s before they cross the
    threshold (0: with them), as on the rig on 2026-10-24.
    ``look_down``: 1 s at the wheel with the eyes open, then the lids low
    there; to the eyes-closed URGENT, which should never come (OFF-ROAD's
    own URGENT does, 5 s after the gaze went down)."""
    half = cfg.eye_closed_thr - 0.1      # lids lowering, not yet "closed"
    leads = (0.0, LOOK_DOWN_LEAD_S)

    def run(frames, before, eyes_only=False):
        out = []
        for lead in leads:
            t = _seconds_to_urgent(
                Detectors(cfg, INFER.off_road_seconds,
                          look_down_lead_s=lead), frames, eyes_only)
            out.append(None if t is None else round(t - before, 2))
        return tuple(out)

    res: dict = {}
    for early in (0.0, 0.2):
        frames = (([("steering_wheel", half, early)] if early else [])
                  + [("steering_wheel", 0.9, closed_s)])
        res[f"microsleep_{early:.1f}"] = run(frames, early)
    res["look_down"] = run([("steering_wheel", 0.1, 1.0),
                            ("steering_wheel", 0.7, closed_s)], 1.0,
                           eyes_only=True)
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--features", type=Path, default=FEATURES_NPZ_V2)
    ap.add_argument("--onnx", type=Path, default=MODELS_DIR / "gaze_mlp.onnx")
    ap.add_argument("--json", type=Path, default=None,
                    help="also write the numbers here")
    args = ap.parse_args(argv)
    cfg = drowsiness_config()

    d, pred = load(args.features, args.onnx)
    labels, groups, sessions = d["labels"], d["groups"], d["sessions"]
    feats = d["features"]
    test = groups == TEST_GROUP
    y_on = np.isin(labels, ON_IDX)
    p_on = np.isin(pred, ON_IDX)
    res: dict = {
        "test_rows": int(test.sum()),
        "test_acc_9": round(float((pred[test] == labels[test]).mean()), 4),
        "binary_acc": round(float((p_on[test] == y_on[test]).mean()), 4),
    }

    rgb = test & np.char.endswith(sessions, "__rgb")
    eye = feats[:, BLINK_COLS].mean(axis=1)
    zones = np.array(GAZE_ZONES)
    old_eye_trips = new_eye_trips = merged_eye_trips = 0
    long_closures = {"raw": 0, "merged": 0, "onset": 0}
    old_eye_zones: dict[str, int] = {}
    tta_old: list = []
    tta_new: list = []
    false_old = false_new = 0
    old_on = new_on = 0.0
    cue_counts: dict[str, int] = {}
    triggers = 0
    for s in sorted(set(sessions[rgb])):
        idx = np.flatnonzero(sessions == s)
        pz = zones[pred[idx]]
        out, cues, o_on, n_on = replay_session(cfg, pz, y_on[idx], eye[idx])
        for r in rising(out["old_eye"]):
            old_eye_trips += 1
            # Where the closure began: the first closed frame of the run.
            k = r
            while k > 0 and eye[idx][k - 1] > cfg.eye_closed_thr:
                k -= 1
            z = str(pz[k])
            old_eye_zones[z] = old_eye_zones.get(z, 0) + 1
        new_eye_trips += len(rising(out["new_eye"]))
        merged_eye_trips += len(rising(out["merged_eye"]))
        for key, flags in (("raw", "old_long"), ("merged", "merged_long"),
                           ("onset", "new_long")):
            long_closures[key] += len(rising(out[flags]))
        tta_old += glance_tta(y_on[idx], out["old_off"])
        tta_new += glance_tta(y_on[idx], out["new_off"])
        false_old += int(sum(y_on[idx][r] for r in rising(out["old_off"])))
        false_new += int(sum(y_on[idx][r] for r in rising(out["new_off"])))
        old_on += o_on
        new_on += n_on
        triggers += int(out["glances"].sum())
        for _, c in cues:
            cue_counts[c] = cue_counts.get(c, 0) + 1

    minutes = rgb.sum() * DT / 60.0
    on_minutes = (rgb & y_on).sum() * DT / 60.0
    hours = minutes / 60.0

    def p90(v):
        v = [x for x in v if x is not None]
        return round(float(np.percentile(v, 90)), 2) if v else None

    res.update({
        "rgb_minutes": round(float(minutes), 2),
        "on_road_minutes": round(float(on_minutes), 2),
        "eyes_closed_trips": (old_eye_trips, new_eye_trips),
        "eyes_closed_per_hour": (round(old_eye_trips / hours, 1),
                                 round(new_eye_trips / hours, 1)),
        "eyes_closed_before_by_start_zone": dict(
            sorted(old_eye_zones.items(), key=lambda kv: -kv[1])),
        "eyes_closed_trips_merged": merged_eye_trips,
        # Closures that reach SOUND_EYES_CLOSED_S, i.e. the eyes-closed
        # URGENT on these alert drivers (all false).
        "eyes_closed_urgent_starts": long_closures,
        "eyes_closed_urgent_per_hour": {
            k: round(v / hours, 1) for k, v in long_closures.items()},
        "glances_3s": len(tta_old),
        "off_road_tta_p90_s": (p90(tta_old), p90(tta_new)),
        "off_road_missed": (sum(x is None for x in tta_old),
                            sum(x is None for x in tta_new)),
        "false_off_road_starts": (false_old, false_new),
        "repeated_glance_triggers": triggers,
        "buzzer_s_per_hour": (round(old_on / hours), round(new_on / hours)),
        "cues": dict(sorted(cue_counts.items())),
        "scripted_1p4_off_0p3_on": scripted_glances(cfg),
        "scripted_closures": scripted_closures(cfg),
    })

    print(f"replay: {args.onnx.name} on {args.features.name}, {TEST_GROUP} "
          f"rgb, {res['rgb_minutes']} min ({res['on_road_minutes']} on-road)")
    print(f"  test: {res['test_rows']} rows, 9-zone {res['test_acc_9']}, "
          f"binary {res['binary_acc']}")
    rows = [
        ("binary accuracy (sanity)", (res["binary_acc"], res["binary_acc"]),
         PLANNED["binary_acc"]),
        ("EYES CLOSED trips", res["eyes_closed_trips"],
         PLANNED["eyes_closed_trips"]),
        ("OFF-ROAD time-to-alert p90, s", res["off_road_tta_p90_s"],
         PLANNED["off_road_tta_p90_s"]),
        ("false OFF-ROAD starts", res["false_off_road_starts"],
         PLANNED["false_off_road_starts"]),
        ("buzzer, s per hour", res["buzzer_s_per_hour"],
         PLANNED["buzzer_s_per_hour"]),
    ]
    print(f"  {'':32s}{'before':>9s}{'after':>9s}   planned")
    for name, (b, a), (pb, pa) in rows:
        print(f"  {name:32s}{b!s:>9s}{a!s:>9s}   {pb} -> {pa}")
    sg = res["scripted_1p4_off_0p3_on"]
    print(f"  1.4 s off / 0.3 s on, 34 s: OFF-ROAD trips "
          f"{sg['off_road_trips_before']} -> {sg['off_road_trips_after']}, "
          f"repeated-glance triggers {sg['repeated_glance_triggers']} "
          f"(first at {sg['first_trigger_s']} s)")
    print(f"  EYES CLOSED before, by start zone: "
          f"{res['eyes_closed_before_by_start_zone']}")
    lc = res["eyes_closed_urgent_starts"]
    print(f"  closures >= {SOUND_EYES_CLOSED_S:g} s (eyes-closed URGENT): raw "
          f"{lc['raw']}, merged filter {lc['merged']}, onset rule "
          f"{lc['onset']}; EYES CLOSED under the merged filter "
          f"{res['eyes_closed_trips_merged']}")
    for name, (m, o) in res["scripted_closures"].items():
        print(f"  scripted {name}: URGENT after {m} s merged, {o} s onset "
              f"rule ({LOOK_DOWN_LEAD_S:g} s)")
    print(f"  {res['glances_3s']} glances of 3 s+; missed "
          f"{res['off_road_missed'][0]} -> {res['off_road_missed'][1]}; "
          f"cues after: {res['cues']}")
    if args.json is not None:
        args.json.write_text(json.dumps(res, indent=2))
        print(f"wrote {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
