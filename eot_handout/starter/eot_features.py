"""Single shared feature-extraction path for train.py and predict.py, so
training and inference always compute features identically.

Top-10 contextual feature set (see context_triage.py for the triage that
selected it): base audio features from audio[0:pause_start], plus within-turn
context computed only from EARLIER pauses in the same turn.

CAUSALITY: base_feats() only touches audio[0:pause_start]. rel_*/dprev_*/
n_prior only look at EARLIER pauses in the same turn (never pause_end, never
a later pause).
"""
import csv
import os
import warnings
from collections import defaultdict

import numpy as np

warnings.filterwarnings("ignore")

from features import load_wav, speech_before, frame_energy_db

HOP_MS = 10.0

FEATURES = [
    "energy_std", "mfcc1_last", "centroid_last", "energy_slope", "pause_index",
    "n_prior", "dprev_mfcc1_last", "energy_slope_short", "centroid_slope",
    "quiet_frac_last",
]

# which absolute features get a within-turn relative version
REL_KEYS = ["energy_std", "energy_slope", "e_drop_immediate", "mfcc1_last",
            "centroid_last", "final_voiced_dur", "energy_slope_short"]


def base_feats(x, sr, ps):
    """Absolute audio features from audio[0:ps]. One pyin call. Returns dict,
    or None if there's too little pre-pause audio."""
    seg = speech_before(x, sr, ps, 1.5)
    if len(seg) < sr // 10:
        return None
    d = {}
    e = frame_energy_db(seg, sr)
    d["energy_std"] = float(e[-min(15, len(e)):].std())
    d["energy_slope"] = float(np.polyfit(np.arange(min(15, len(e))), e[-min(15, len(e)):], 1)[0]) if len(e) >= 6 else 0.0
    # multi-scale: immediate drop (last ~0.2s vs the 0.2-0.6s before it)
    f_last = max(1, int(200 / HOP_MS))
    f_prev = max(1, int(400 / HOP_MS))
    if len(e) >= f_last + f_prev:
        d["e_drop_immediate"] = float(e[-f_last:].mean() - e[-(f_last + f_prev):-f_last].mean())
    else:
        d["e_drop_immediate"] = 0.0
    # short-window energy slope (~0.4s)
    fs = min(40, len(e))
    d["energy_slope_short"] = float(np.polyfit(np.arange(fs), e[-fs:], 1)[0]) if fs >= 6 else 0.0
    thr = e.max() - 25.0
    d["quiet_frac_last"] = float((e[-20:] < thr).mean()) if len(e) >= 5 else 0.0
    # spectral / mfcc + final voiced duration (single pyin)
    try:
        import librosa
        segf = seg.astype(float)
        logS = librosa.power_to_db(librosa.feature.melspectrogram(y=segf, sr=sr, n_mels=40) + 1e-10)
        mfcc = librosa.feature.mfcc(S=logS, n_mfcc=13)
        d["mfcc1_last"] = float(mfcc[1, -1]); d["mfcc2_last"] = float(mfcc[2, -1])
        d["mfcc1_slope"] = float(np.polyfit(np.arange(min(15, mfcc.shape[1])), mfcc[1, -min(15, mfcc.shape[1]):], 1)[0]) if mfcc.shape[1] >= 6 else 0.0
        cen = librosa.feature.spectral_centroid(y=segf, sr=sr)[0]
        d["centroid_last"] = float(cen[-1])
        d["centroid_slope"] = float(np.polyfit(np.arange(min(15, len(cen))), cen[-min(15, len(cen)):], 1)[0]) if len(cen) >= 6 else 0.0
        f0, vflag, vprob = librosa.pyin(segf, fmin=65, fmax=300, sr=sr, frame_length=1024)
        # final contiguous voiced run length (final lengthening proxy)
        vf = np.nan_to_num(vflag, nan=0.0).astype(bool) if vflag is not None else np.zeros(1, bool)
        run = 0
        for b in vf[::-1]:
            if b: run += 1
            else: break
        d["final_voiced_dur"] = float(run)          # in frames
        v = f0[~np.isnan(f0)]
        d["voiced_frac"] = float(len(v) / max(1, len(f0)))
    except Exception:
        for k in ["mfcc1_last", "mfcc2_last", "mfcc1_slope", "centroid_last",
                   "centroid_slope", "final_voiced_dur", "voiced_frac"]:
            d[k] = 0.0
    return d


def _assemble(data_dir):
    """Group pauses by turn_id, process in pause_index order, and for each
    pause build base_feats() plus within-turn context vs EARLIER pauses only.
    Returns (feat_dicts, y, groups, keys) -- one entry per row in labels.csv."""
    rows = list(csv.DictReader(open(os.path.join(data_dir, "labels.csv"))))
    byturn = defaultdict(list)
    for r in rows:
        byturn[r["turn_id"]].append(r)

    cache = {}
    FR, y, g, keys = [], [], [], []
    for tid, trows in byturn.items():
        trows = sorted(trows, key=lambda r: int(r["pause_index"]))
        history = []  # base_feats dicts of earlier pauses in this turn (or None)
        for r in trows:
            p = os.path.join(data_dir, r["audio_file"])
            if p not in cache:
                cache[p] = load_wav(p)
            x, sr = cache[p]
            b = base_feats(x, sr, float(r["pause_start"]))
            if b is None:
                # too little pre-pause audio: emit a neutral row so every
                # labels.csv row still gets a prediction (predict.py must
                # cover every key the scorer expects)
                feat = {"pause_index": float(r["pause_index"])}
                history.append(None)
            else:
                feat = dict(b)
                feat["pause_index"] = float(r["pause_index"])
                prior = [h for h in history if h is not None]
                for k in REL_KEYS:
                    if prior:
                        m = np.mean([h[k] for h in prior])
                        feat["rel_" + k] = float(b[k] - m)              # vs turn mean-so-far
                        feat["dprev_" + k] = float(b[k] - prior[-1][k])  # vs immediately previous pause
                    else:
                        feat["rel_" + k] = 0.0
                        feat["dprev_" + k] = 0.0
                feat["n_prior"] = float(len(prior))
                history.append(b)
            FR.append(feat)
            y.append(1 if r["label"] == "eot" else 0)
            g.append(tid)
            keys.append((r["turn_id"], r["pause_index"]))
    return FR, y, g, keys


def build_features(data_dir):
    """Returns (X, y, groups, keys, feature_names).

    Reads data_dir/labels.csv, groups pauses by turn_id, sorts by
    pause_index, and for each pause computes base_feats(...) plus within-turn
    context (rel_* = value minus running mean of EARLIER pauses in the turn,
    dprev_* = value minus the immediately previous pause, n_prior,
    pause_index). Keeps only the 10 features in FEATURES, in that order.
    """
    FR, y, g, keys = _assemble(data_dir)
    X = np.array([[fr.get(n, 0.0) for n in FEATURES] for fr in FR], dtype=np.float32)
    return X, np.array(y), np.array(g), keys, list(FEATURES)
