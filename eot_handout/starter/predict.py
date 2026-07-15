"""Predict p_eot for a folder using a SAVED model. Never retrains.

    python predict.py --data_dir eot_data/hindi --out predictions.csv

Must work on an unseen data_dir with the same labels.csv schema. Features
come from eot_features.build_features() -- the same path train.py uses.
"""
import argparse
import csv
import warnings

import joblib

warnings.filterwarnings("ignore")

from eot_features import build_features


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--out", default="predictions.csv")
    ap.add_argument("--model", default="model.pkl")
    args = ap.parse_args()

    bundle = joblib.load(args.model)
    pipeline, features = bundle["pipeline"], bundle["features"]

    X, y, groups, keys, feature_names = build_features(args.data_dir)
    assert feature_names == features, (
        "model.pkl was trained on a different feature set than "
        "eot_features.py currently defines -- retrain before predicting"
    )

    p = pipeline.predict_proba(X)[:, 1]
    with open(args.out, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["turn_id", "pause_index", "p_eot"])
        for (tid, pi), pi_p in zip(keys, p):
            w.writerow([tid, pi, f"{pi_p:.4f}"])
    print(f"wrote {len(keys)} predictions -> {args.out}")


if __name__ == "__main__":
    main()
