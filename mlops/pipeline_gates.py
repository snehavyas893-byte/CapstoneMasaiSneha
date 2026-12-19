"""Release gates: data, model and output. Exits with a non-zero status if any gate fails.

Run: PYTHONPATH=. python mlops/pipeline_gates.py [--train path/to/train.csv]
"""
import argparse
import json
import sys

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, mean_squared_error

from src.features import CATEGORICAL, NUMERIC, build_features

EXPECTED_FEATURES = len(NUMERIC) + len(CATEGORICAL)
# The minority share is configurable: cancellation is naturally rare (about 6.5%), so a fixed high
# threshold would block a healthy dataset, while a real collapse of the rare class must still be caught.
MIN_MINORITY_SHARE = 0.05


def data_gate(train, min_minority=MIN_MINORITY_SHARE):
    reasons = []
    features = build_features(train, joblib.load("models/cancel_pipeline.joblib").steps[0][1].kw_args["freq_counts"])
    prepared = joblib.load("models/cancel_pipeline.joblib")[:-1].transform(train)
    if np.isnan(np.asarray(prepared, dtype=float)).any():
        reasons.append("missing values remain after the pipeline's imputation")
    if features.shape[1] != EXPECTED_FEATURES:
        reasons.append(f"feature count {features.shape[1]}, expected {EXPECTED_FEATURES}")
    if not set(train["cancelled"].unique()) <= {0, 1}:
        reasons.append("cancelled is not binary")
    constant = [c for c in features.columns if features[c].nunique(dropna=True) <= 1]
    if constant:
        reasons.append(f"constant feature(s): {', '.join(constant)}")
    share = min(train["cancelled"].mean(), 1 - train["cancelled"].mean())
    if share < min_minority:
        reasons.append(f"minority-class share {share:.3f} is below {min_minority}")
    return not reasons, reasons or [f"{len(train)} rows, {features.shape[1]} features, minority share {share:.3f}"]


def model_gate(test, train_mean):
    reasons = []
    eta = joblib.load("models/eta_pipeline.joblib").predict(test)
    rmse = np.sqrt(mean_squared_error(test["delivery_time_min"], eta))
    base = np.sqrt(mean_squared_error(test["delivery_time_min"], np.full(len(test), train_mean)))
    if rmse > 0.7 * base:
        reasons.append(f"ETA RMSE {rmse:.2f} is not 30% below baseline {base:.2f}")
    prob = joblib.load("models/cancel_pipeline.joblib").predict_proba(test)[:, 1]
    if np.isnan(prob).any():
        reasons.append("cancel probabilities contain NaN")
    else:
        pr_auc, rate = average_precision_score(test["cancelled"], prob), test["cancelled"].mean()
        if pr_auc < 2 * rate:
            reasons.append(f"cancel PR AUC {pr_auc:.3f} is below twice the positive rate {rate:.3f}")
    return not reasons, reasons or [f"ETA RMSE {rmse:.2f} vs baseline {base:.2f}; cancel PR AUC {pr_auc:.3f} "
                                    f"(positive rate {rate:.3f})"]


def output_gate(test):
    reasons = []
    prob = joblib.load("models/cancel_pipeline.joblib").predict_proba(test)[:, 1]
    threshold = json.load(open("models/cancel_threshold.json"))["threshold"]
    labels = set(np.unique((prob >= threshold).astype(int)))
    if not labels <= {0, 1}:
        reasons.append(f"cancel labels outside 0/1: {labels}")
    eta = joblib.load("models/eta_pipeline.joblib").predict(test)
    if not (eta > 0).all():
        reasons.append(f"{int((eta <= 0).sum())} ETA predictions are not positive")
    return not reasons, reasons or ["labels are 0/1 and all ETA predictions are positive"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", default="data/train.csv")
    args = parser.parse_args()
    train, test = pd.read_csv(args.train), pd.read_csv("data/test.csv")
    results = {"data gate": data_gate(train),
               "model gate": model_gate(test, pd.read_csv("data/train.csv")["delivery_time_min"].mean()),
               "output gate": output_gate(test)}
    for name, (ok, reasons) in results.items():
        print(f"{name}: {'PASS' if ok else 'FAIL'}")
        for reason in reasons:
            print(f"  - {reason}")
    failed = [n for n, (ok, _) in results.items() if not ok]
    print("RESULT:", "all gates passed" if not failed else "release blocked by " + ", ".join(failed))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
