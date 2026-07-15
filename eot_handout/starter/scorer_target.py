"""Attack the METRIC, not AUC. Short holds are free (user resumes before the
delay elapses), so we weight training toward LONG holds. We evaluate with the
REAL official scorer on out-of-fold predictions (each pause predicted by a model
that never saw its turn) — the honest number.

Causality note: pause DURATION is used ONLY as a training sample-weight (offline
label-shaping). It never enters the model as a feature; inference uses only
causal audio+position features. So the causality rule is respected.

Run: python scorer_target.py --data_dir ../eot_data/english
"""
import argparse, csv, os, tempfile, warnings
import numpy as np
warnings.filterwarnings("ignore")
from collections import defaultdict
from features import load_wav
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

import context_triage as ct   # reuse base_feats, REL_KEYS, auc1
import score as official       # the real scorer

def build(data_dir):
    rows = list(csv.DictReader(open(os.path.join(data_dir,"labels.csv"))))
    byturn = defaultdict(list)
    for r in rows: byturn[r["turn_id"]].append(r)
    cache={}; FR=[]; y=[]; g=[]; keys=[]; dur=[]
    for tid, trows in byturn.items():
        trows = sorted(trows, key=lambda r: int(r["pause_index"]))
        history=[]
        for r in trows:
            p=os.path.join(data_dir, r["audio_file"])
            if p not in cache: cache[p]=load_wav(p)
            x,sr=cache[p]; b=ct.base_feats(x,sr,float(r["pause_start"]))
            if b is None: history.append(None); continue
            feat=dict(b); feat["pause_index"]=float(r["pause_index"])
            prior=[h for h in history if h is not None]
            for k in ct.REL_KEYS:
                if prior:
                    m=np.mean([h[k] for h in prior])
                    feat["rel_"+k]=float(b[k]-m); feat["dprev_"+k]=float(b[k]-prior[-1][k])
                else:
                    feat["rel_"+k]=0.0; feat["dprev_"+k]=0.0
            feat["n_prior"]=float(len(prior))
            FR.append(feat); y.append(1 if r["label"]=="eot" else 0); g.append(tid)
            keys.append((r["turn_id"], r["pause_index"]))
            dur.append(float(r["pause_end"])-float(r["pause_start"]))
            history.append(b)
    names=sorted(FR[0].keys())
    X=np.array([[fr.get(n,0.0) for n in names] for fr in FR])
    return X, np.array(y), np.array(g), names, keys, np.array(dur)

def topk_idx(X,y,names,k):
    r=sorted(range(len(names)), key=lambda j: max(ct.auc1(X[:,j],y),1-ct.auc1(X[:,j],y)), reverse=True)
    return r[:k]

def oof_preds(X,y,g,weights,C=1.0):
    oof=np.zeros(len(y)); gkf=GroupKFold(n_splits=5)
    for tr,te in gkf.split(X,y,g):
        clf=make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000, class_weight="balanced", C=C))
        clf.fit(X[tr],y[tr], logisticregression__sample_weight=weights[tr])
        oof[te]=clf.predict_proba(X[te])[:,1]
    return oof

def run_scorer(keys, oof, labels_csv):
    fd,path=tempfile.mkstemp(suffix=".csv"); os.close(fd)
    with open(path,"w",newline="") as f:
        w=csv.writer(f); w.writerow(["turn_id","pause_index","p_eot"])
        for (tid,pi),p in zip(keys,oof): w.writerow([tid,pi,f"{p:.5f}"])
    res=official.score(labels_csv, path); os.remove(path); return res

def main():
    ap=argparse.ArgumentParser(); ap.add_argument("--data_dir",required=True); a=ap.parse_args()
    labels=os.path.join(a.data_dir,"labels.csv")
    print("building features (one pyin per pause)...")
    X,y,g,names,keys,dur=build(a.data_dir)
    idx=topk_idx(X,y,names,10); Xk=X[:,idx]
    print(f"{len(y)} pauses, using top-10 features by AUC\n")

    ishold = (y==0)
    schemes={}
    schemes["baseline (all=1)"]        = np.ones(len(y))
    # long-hold emphasis: holds weighted by how far their duration exceeds ~0.4s
    for kmul in [2.0,4.0,8.0]:
        w=np.ones(len(y)); w[ishold]=1.0+kmul*np.maximum(0.0,dur[ishold]-0.4)
        schemes[f"longhold_linear k={kmul}"]=w
    # step: downweight short holds (they're free), upweight long holds
    w=np.ones(len(y)); w[ishold]=np.where(dur[ishold]>0.6,4.0,0.3); schemes["longhold_step"]=w

    print(f"{'scheme':26s} {'OOF AUC':>8s} {'delay(ms)':>10s} {'cut%':>6s}  op(thr,delay)")
    results=[]
    for name,w in schemes.items():
        oof=oof_preds(Xk,y,g,w)
        r=run_scorer(keys,oof,labels)
        results.append((r['latency'],name,r))
        print(f"{name:26s} {r['auc']:8.3f} {r['latency']*1000:10.0f} {r['cutoff']*100:6.1f}  "
              f"thr={r['threshold']}, d={r['delay']*1000:.0f}ms")

    best=min(results, key=lambda t:t[0])
    print(f"\nBEST OOF delay: {best[1]}  ->  {best[0]*1000:.0f} ms")
    print("(baseline silence = 1600ms; your current train-fit model = 1108ms)")

if __name__=="__main__":
    main()