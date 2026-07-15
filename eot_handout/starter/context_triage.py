"""Expanded features WITH per-turn (speaker-relative) context, then AUC triage
+ GroupKFold CV. Everything causal: a pause only sees audio[0:pause_start] and
EARLIER pauses in the same turn.

Run: python context_triage.py --data_dir ../eot_data/english
"""
import argparse, csv, os, warnings
import numpy as np
warnings.filterwarnings("ignore")
from features import load_wav, speech_before, frame_energy_db
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

HOP_MS = 10.0

def base_feats(x, sr, ps):
    """Absolute audio features from audio[0:ps]. One pyin call. Returns dict."""
    seg = speech_before(x, sr, ps, 1.5)
    d = {}
    if len(seg) < sr // 10:
        return None
    e = frame_energy_db(seg, sr)
    d["energy_std"] = float(e[-min(15,len(e)):].std())
    d["energy_slope"] = float(np.polyfit(np.arange(min(15,len(e))), e[-min(15,len(e)):], 1)[0]) if len(e) >= 6 else 0.0
    # multi-scale: immediate drop (last ~0.2s vs the 0.2-0.6s before it)
    f_last = max(1, int(200/HOP_MS))          # ~0.2s in frames
    f_prev = max(1, int(400/HOP_MS))          # ~0.4s
    if len(e) >= f_last + f_prev:
        d["e_drop_immediate"] = float(e[-f_last:].mean() - e[-(f_last+f_prev):-f_last].mean())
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
        d["mfcc1_slope"] = float(np.polyfit(np.arange(min(15,mfcc.shape[1])), mfcc[1,-min(15,mfcc.shape[1]):],1)[0]) if mfcc.shape[1] >= 6 else 0.0
        cen = librosa.feature.spectral_centroid(y=segf, sr=sr)[0]
        d["centroid_last"] = float(cen[-1])
        d["centroid_slope"] = float(np.polyfit(np.arange(min(15,len(cen))), cen[-min(15,len(cen)):],1)[0]) if len(cen) >= 6 else 0.0
        f0, vflag, vprob = librosa.pyin(segf, fmin=65, fmax=300, sr=sr, frame_length=1024)
        # final contiguous voiced run length (final lengthening proxy)
        vf = np.nan_to_num(vflag, nan=0.0).astype(bool) if vflag is not None else np.zeros(1, bool)
        run = 0
        for b in vf[::-1]:
            if b: run += 1
            else: break
        d["final_voiced_dur"] = float(run)          # in frames
        v = f0[~np.isnan(f0)]
        d["voiced_frac"] = float(len(v)/max(1,len(f0)))
    except Exception:
        for k in ["mfcc1_last","mfcc2_last","mfcc1_slope","centroid_last","centroid_slope","final_voiced_dur","voiced_frac"]:
            d[k] = 0.0
    return d

# which absolute features get a within-turn relative version
REL_KEYS = ["energy_std","energy_slope","e_drop_immediate","mfcc1_last",
            "centroid_last","final_voiced_dur","energy_slope_short"]

def build(data_dir):
    rows = list(csv.DictReader(open(os.path.join(data_dir,"labels.csv"))))
    # group by turn, sort by pause_index (causal order)
    from collections import defaultdict
    byturn = defaultdict(list)
    for r in rows: byturn[r["turn_id"]].append(r)
    cache = {}
    FR=[]; y=[]; g=[]
    for tid, trows in byturn.items():
        trows = sorted(trows, key=lambda r: int(r["pause_index"]))
        history = []   # base dicts of earlier pauses in this turn
        for r in trows:
            p = os.path.join(data_dir, r["audio_file"])
            if p not in cache: cache[p] = load_wav(p)
            x, sr = cache[p]
            b = base_feats(x, sr, float(r["pause_start"]))
            if b is None:
                history.append(None); continue
            feat = dict(b)
            feat["pause_index"] = float(r["pause_index"])
            # within-turn relative features vs running mean of earlier pauses
            prior = [h for h in history if h is not None]
            for k in REL_KEYS:
                if prior:
                    m = np.mean([h[k] for h in prior])
                    feat["rel_"+k] = float(b[k] - m)               # vs turn mean-so-far
                    feat["dprev_"+k] = float(b[k] - prior[-1][k])  # vs immediately previous pause
                else:
                    feat["rel_"+k] = 0.0; feat["dprev_"+k] = 0.0
            feat["n_prior"] = float(len(prior))
            FR.append(feat); y.append(1 if r["label"]=="eot" else 0); g.append(tid)
            history.append(b)
    names = sorted(FR[0].keys())
    X = np.array([[fr.get(n,0.0) for n in names] for fr in FR])
    return X, np.array(y), np.array(g), names

def auc1(s,y):
    o=np.argsort(s); rk=np.empty_like(o,float); rk[o]=np.arange(1,len(s)+1)
    n1=y.sum(); n0=len(y)-n1
    return 0.5 if (n1==0 or n0==0) else (rk[y==1].sum()-n1*(n1+1)/2)/(n1*n0)

def cv_auc(X,y,g,clf,folds=5):
    gkf=GroupKFold(n_splits=folds); a=[]
    for tr,te in gkf.split(X,y,g):
        clf.fit(X[tr],y[tr]); s=clf.predict_proba(X[te])[:,1]; a.append(auc1(s,y[te]))
    return np.mean(a), np.std(a)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data_dir",required=True); a=ap.parse_args()
    print("building features (per-turn context, one pyin per pause)...")
    X,y,g,names = build(a.data_dir)
    print(f"{len(y)} pauses, {len(names)} features\n")
    ranked = sorted([(max(auc1(X[:,j],y),1-auc1(X[:,j],y)), names[j]) for j in range(len(names))], reverse=True)
    print("Top 15 features by standalone AUC:")
    for pw,n in ranked[:15]: print(f"  {n:26s} {pw:.3f}")
    print()
    order = [names.index(n) for _,n in ranked]
    lr = lambda: make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))
    for k in [6,8,10,12,15]:
        idx = order[:k]
        m,s = cv_auc(X[:,idx],y,g,lr())
        print(f"  LogReg top-{k:<2d} feats:  CV AUC {m:.3f} +/- {s:.3f}")
    # save the chosen top-10 names for convenience
    print("\nTop-10 feature names:", [n for _,n in ranked[:10]])

if __name__=="__main__":
    main()