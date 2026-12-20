"""Check that key numbers printed in the reports are the ones the code recomputes from the repo.

Run after the part scripts: PYTHONPATH=. python scripts/partE_reproduce_check.py
Exits with a non-zero status if any number in a report does not match.
"""
import hashlib
import json
import sys

import numpy as np
import pandas as pd

from src.cleaning import clean_orders, load_raw

checks = []


def read(path):
    return open(path).read()


def check(name, expected, report):
    ok = expected in read(report)
    checks.append(ok)
    print(f"{'OK  ' if ok else 'FAIL'} {name}: '{expected}' in {report}")


train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")

# Part A
cleaned = len(clean_orders(load_raw()))
check("cleaned rows", f"| 4 remove impossible values | {cleaned} |", "reports/partA_data_audit.md")
check("split sizes", f"{len(train)} train rows, {len(test)} test rows", "reports/partA_data_audit.md")

# Part B stage 1
baseline = float(np.sqrt(np.mean((test["delivery_time_min"] - train["delivery_time_min"].mean()) ** 2)))
check("ETA baseline RMSE", f"{baseline:.3f} min", "reports/partB_eta_model.md")
log = pd.read_csv("experiments/experiment_log.csv")
final = log[log["run_id"] == "FINAL"]
assert len(final) == 1 and log["test_rmse"].notna().sum() == 1, "test metrics must appear in the FINAL row only"
check("ETA final test RMSE", f"Final test RMSE {float(final['test_rmse'].iloc[0]):.3f}", "reports/partB_eta_model.md")
digest = hashlib.sha256(open("data/train.csv", "rb").read()).hexdigest()
ok = (log["data_version"] == digest).all()
checks.append(ok)
print(f"{'OK  ' if ok else 'FAIL'} data_version in every log row equals the SHA-256 of data/train.csv")
check("ETA model hash", hashlib.sha256(open("models/eta_pipeline.joblib", "rb").read()).hexdigest(),
      "reports/partB_eta_model.md")

# Part B stage 2
check("dummy accuracy", f"{1 - test['cancelled'].mean():.4f} accuracy", "reports/partB_cancel_risk.md")
threshold = json.load(open("models/cancel_threshold.json"))["threshold"]
check("cancel threshold", f"**{threshold:.2f}**", "reports/partB_cancel_risk.md")

# Part C
ratings = pd.read_csv("data/interactions.csv")
sparsity = 1 - len(ratings) / (ratings.user_id.nunique() * ratings.restaurant_id.nunique())
check("recommender sparsity", f"sparsity {sparsity:.4f}", "reports/partC_customer_intelligence.md")

print(f"\n{sum(checks)} of {len(checks)} checks passed")
sys.exit(0 if all(checks) else 1)
