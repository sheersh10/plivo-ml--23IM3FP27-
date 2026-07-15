"""Test whether the top features COMBINE into a strong model, with honest
group-held-out CV (never split a turn across train/test). Reuses triage feats."""
import csv, os, warnings
import numpy as np
warnings.filterwarnings("ignore")
from features import load_wav, speech_before, frame_energy_db
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import GroupKFold

import triage  # reuse the exact feats() function

def build(data_dir):
    rows = list(csv.DictReader(open(os.path.join(data_dir,"labels.csv"))))
    cache={}; F=[]; y=[]; g=[]
    for r in rows:
        p=os.path.join(data_dir,r["audio_file"])
        if p not in cache: cache[p]=load_wav(p)
        x,sr=cache[p]; f=triage.feats(x,sr,float(r["pause_start"]))
        if f is None: continue
        f["pause_index"]=float(r["pause_index"]); f["pause_start_t"]=float(r["pause_start"])
        F.append(f); y.append(1 if r["label"]=="eot" else 0); g.append(r["turn_id"])
    names=list(F[0].keys())
    X=np.array([[fr[n] for n in names] for fr in F])
    return X,np.array(y),np.array(g),names

def cv_auc(X,y,g,clf):
    gkf=GroupKFold(n_splits=5); aucs=[]
    for tr,te in gkf.split(X,y,g):
        clf.fit(X[tr],y[tr]); s=clf.predict_proba(X[te])[:,1]
        o=np.argsort(s); rk=np.empty_like(o,float); rk[o]=np.arange(1,len(s)+1)
        yt=y[te]; n1=yt.sum(); n0=len(yt)-n1
        if n1 and n0: aucs.append((rk[yt==1].sum()-n1*(n1+1)/2)/(n1*n0))
    return np.mean(aucs), np.std(aucs)

X,y,g,names=build("../eot_data/english")
top=["energy_std","mfcc1_last","centroid_last","energy_slope","pause_index",
     "centroid_slope","quiet_frac_last","mfcc1_slope"]
idx=[names.index(n) for n in top]
Xt=X[:,idx]

print("Group-5fold CV AUC (held-out turns):\n")
lr=make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000,class_weight="balanced"))
m,s=cv_auc(Xt,y,g,lr); print(f"  LogReg (8 top feats)      {m:.3f} +/- {s:.3f}")

gb=GradientBoostingClassifier(n_estimators=150,max_depth=3,learning_rate=0.05,subsample=0.8)
m,s=cv_auc(Xt,y,g,gb); print(f"  GradBoost (8 top feats)   {m:.3f} +/- {s:.3f}")

# all features
m,s=cv_auc(X,y,g,make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000,class_weight="balanced")))
print(f"  LogReg (all 18 feats)     {m:.3f} +/- {s:.3f}")
m,s=cv_auc(X,y,g,GradientBoostingClassifier(n_estimators=150,max_depth=3,learning_rate=0.05,subsample=0.8))
print(f"  GradBoost (all 18 feats)  {m:.3f} +/- {s:.3f}")