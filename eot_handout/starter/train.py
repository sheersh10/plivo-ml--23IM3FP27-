"""Final training script.

Top-10 contextual feature set selected via triage (see context_triage.py).
Features are computed by eot_features.build_features(), the single shared
path also used by predict.py, so train and inference never compute features
differently.

--data_dir is repeatable: pass it multiple times to train one pipeline on
several languages/folders combined (each is a separate call to
build_features(), so turn grouping and per-turn context stay within their
own folder -- rows are only concatenated afterward for fitting/CV).

    python train.py --data_dir eot_data/english --out predictions.csv
    python train.py --data_dir eot_data/english --data_dir eot_data/hindi --out predictions.csv
"""
import argparse
import csv
import warnings

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

from eot_features import build_features


def _auc(scores, y):
    o = np.argsort(scores)
    rk = np.empty_like(o, dtype=float)
    rk[o] = np.arange(1, len(scores) + 1)
    n1, n0 = y.sum(), len(y) - y.sum()
    if n1 == 0 or n0 == 0:
        return 0.5
    return (rk[y == 1].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)


def cv_auc(X, y, groups, n_splits=5):
    """GroupKFold CV AUC (never splits a turn across folds)."""
    gkf = GroupKFold(n_splits=n_splits)
    aucs = []
    for tr, te in gkf.split(X, y, groups):
        clf = make_pipeline(StandardScaler(),
                             LogisticRegression(max_iter=3000, class_weight="balanced"))
        clf.fit(X[tr], y[tr])
        s = clf.predict_proba(X[te])[:, 1]
        aucs.append(_auc(s, y[te]))
    return float(np.mean(aucs)), float(np.std(aucs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True, action="append",
                     help="repeatable -- pass multiple times to combine folders")
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--model", default="model.pkl")
    args = ap.parse_args()

    Xs, ys, gs, keys, feature_names = [], [], [], [], None
    for d in args.data_dir:
        Xd, yd, gd, kd, names = build_features(d)
        if feature_names is None:
            feature_names = names
        elif names != feature_names:
            raise SystemExit(f"feature mismatch: {d} produced different feature names")
        Xs.append(Xd); ys.append(yd); gs.append(gd); keys.extend(kd)
        print(f"  {d}: {len(yd)} pauses")
    X = np.concatenate(Xs, axis=0)
    y = np.concatenate(ys, axis=0)
    groups = np.concatenate(gs, axis=0)
    print(f"combined {len(args.data_dir)} data dir(s), {len(y)} pauses total")

    mean_auc, std_auc = cv_auc(X, y, groups)
    print(f"GroupKFold(5) CV AUC: {mean_auc:.3f} +/- {std_auc:.3f} "
          f"(n={len(y)} pauses, {len(feature_names)} features)")

    # fit on ALL rows -- this is the model predict.py will load
    pipeline = make_pipeline(StandardScaler(),
                              LogisticRegression(max_iter=3000, class_weight="balanced"))
    pipeline.fit(X, y)
    joblib.dump({"pipeline": pipeline, "features": feature_names}, args.model)
    print(f"saved fitted pipeline -> {args.model}")

    # predictions for this data_dir too (train-fit, not a held-out number)
    p = pipeline.predict_proba(X)[:, 1]
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), pi_p in zip(keys, p):
            w.writerow([tid, pi, f"{pi_p:.4f}"])
    print(f"wrote {len(keys)} predictions -> {args.out}")
    print("NOTE: these predictions are TRAIN-FIT (same data the model saw). "
          "Use predict.py on a held-out data_dir for the honest number.")


if __name__ == "__main__":
    main()
