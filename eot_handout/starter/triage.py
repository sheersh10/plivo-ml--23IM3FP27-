"""Feature triage: compute many candidate features, rank each by standalone AUC.
Run: python triage.py --data_dir ../eot_data/english
Only uses audio[0:pause_start] (causal). librosa pyin for pitch.
"""
import argparse, csv, os, warnings
import numpy as np
warnings.filterwarnings("ignore")
from features import load_wav, speech_before, frame_energy_db

def auc(scores, y):
    o = np.argsort(scores); rk = np.empty_like(o, float); rk[o] = np.arange(1, len(scores)+1)
    n1 = y.sum(); n0 = len(y) - n1
    if n1 == 0 or n0 == 0: return 0.5
    a = (rk[y==1].sum() - n1*(n1+1)/2) / (n1*n0)
    return a

def feats(x, sr, ps):
    seg = speech_before(x, sr, ps, 1.5)
    out = {}
    if len(seg) < sr//10:
        return None
    # --- energy features ---
    e = frame_energy_db(seg, sr)                       # per-frame energy dB
    out["energy_mean_last5"] = float(e[-5:].mean())
    out["energy_mean_all"]   = float(e.mean())
    # energy slope over last ~15 frames (decay into pause)
    if len(e) >= 6:
        k = min(15, len(e)); ee = e[-k:]
        out["energy_slope"] = float(np.polyfit(np.arange(k), ee, 1)[0])
        out["energy_std"]   = float(ee.std())
    else:
        out["energy_slope"] = 0.0; out["energy_std"] = 0.0
    # fraction of trailing window that is "quiet" (below -50 dB), causal silence
    thr = e.max() - 25.0
    out["quiet_frac_last"] = float((e[-20:] < thr).mean()) if len(e) >= 5 else 0.0
    # how many frames from the end until the last "loud" frame (trailing silence length)
    loud = np.where(e > thr)[0]
    out["trail_quiet_frames"] = float(len(e) - 1 - loud[-1]) if len(loud) else float(len(e))
    # --- spectral / mfcc features (librosa) ---
    try:
        import librosa
        S = librosa.feature.melspectrogram(y=seg.astype(float), sr=sr, n_mels=40)
        logS = librosa.power_to_db(S + 1e-10)
        mfcc = librosa.feature.mfcc(S=logS, n_mfcc=13)
        # last-frame mfcc summary + slope of mfcc1 (spectral tilt proxy)
        out["mfcc1_last"] = float(mfcc[1, -1])
        out["mfcc2_last"] = float(mfcc[2, -1])
        if mfcc.shape[1] >= 6:
            k = min(15, mfcc.shape[1])
            out["mfcc1_slope"] = float(np.polyfit(np.arange(k), mfcc[1, -k:], 1)[0])
        else:
            out["mfcc1_slope"] = 0.0
        # spectral centroid trend (brightness dropping into a pause)
        cen = librosa.feature.spectral_centroid(y=seg.astype(float), sr=sr)[0]
        out["centroid_last"] = float(cen[-1])
        if len(cen) >= 6:
            k = min(15, len(cen))
            out["centroid_slope"] = float(np.polyfit(np.arange(k), cen[-k:], 1)[0])
        else:
            out["centroid_slope"] = 0.0
        # zero crossing rate last frame (voicing/fricative cue)
        zcr = librosa.feature.zero_crossing_rate(seg)[0]
        out["zcr_last"] = float(zcr[-5:].mean())
    except Exception as ex:
        for kk in ["mfcc1_last","mfcc2_last","mfcc1_slope","centroid_last","centroid_slope","zcr_last"]:
            out[kk] = 0.0
    # --- pyin pitch features ---
    try:
        import librosa
        f0, vf, vp = librosa.pyin(seg.astype(float), fmin=65, fmax=300, sr=sr, frame_length=1024)
        v = f0[~np.isnan(f0)]
        if len(v) >= 4:
            lv = np.log(v[-12:])
            out["f0_slope"] = float(np.polyfit(np.arange(len(lv)), lv, 1)[0])
            out["f0_last"]  = float(v[-1])
            out["f0_range"] = float(v.max() - v.min())
            out["voiced_frac"] = float(len(v)/len(f0))
        else:
            out["f0_slope"]=0.0; out["f0_last"]=0.0; out["f0_range"]=0.0; out["voiced_frac"]=0.0
    except Exception:
        out["f0_slope"]=0.0; out["f0_last"]=0.0; out["f0_range"]=0.0; out["voiced_frac"]=0.0
    return out

def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--data_dir", required=True)
    args = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(args.data_dir, "labels.csv"))))
    cache = {}
    feat_rows = []; y = []; meta = []
    for i, r in enumerate(rows):
        p = os.path.join(args.data_dir, r["audio_file"])
        if p not in cache: cache[p] = load_wav(p)
        x, sr = cache[p]
        f = feats(x, sr, float(r["pause_start"]))
        if f is None: continue
        # add causal position features
        f["pause_index"] = float(r["pause_index"])
        f["pause_start_t"] = float(r["pause_start"])
        feat_rows.append(f); y.append(1 if r["label"]=="eot" else 0)
        if (i+1) % 40 == 0: print(f"  ...{i+1}/{len(rows)} processed")
    y = np.array(y)
    names = list(feat_rows[0].keys())
    X = np.array([[fr[n] for n in names] for fr in feat_rows])
    print(f"\n{len(y)} pauses, {len(names)} features. Standalone AUC (|.| shows power):\n")
    ranked = []
    for j, n in enumerate(names):
        a = auc(X[:, j], y); ranked.append((max(a, 1-a), a, n))
    for power, raw, n in sorted(ranked, reverse=True):
        print(f"  {n:22s} AUC={power:.3f}  (raw {raw:.3f})")

if __name__ == "__main__":
    main()