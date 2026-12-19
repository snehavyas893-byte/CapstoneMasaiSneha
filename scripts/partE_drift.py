"""Part E task 5: KS test and PSI on test data and on a deliberately shifted copy."""
import numpy as np
import pandas as pd

from mlops.drift import drift_table
from src.report import table, write_section

REPORT_ORDER = ["api", "packaging", "gates", "logging", "drift", "fairness", "privacy", "documentation",
                "oversight", "git"]
reference, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")

shifted = test.copy()
shifted["distance_km"] = shifted["distance_km"] + 4
target = round(0.25 * len(shifted))
heavy = int((shifted["weather"] == "heavy_rain").sum())
others = np.flatnonzero((shifted["weather"] != "heavy_rain").to_numpy())      # includes missing weather
chosen = np.random.default_rng(42).choice(others, target - heavy, replace=False)
shifted.loc[shifted.index[chosen], "weather"] = "heavy_rain"
assert int((shifted["weather"] == "heavy_rain").sum()) == target
print(f"heavy_rain rows: {heavy} -> {target} ({target - heavy} relabelled)")

headers = ["feature", "KS statistic", "KS p-value", "bins used", "PSI", "flag"]
plain, moved = drift_table(reference, test), drift_table(reference, shifted)
for label, rows in [("test", plain), ("shifted", moved)]:
    print(label, [(r[0], r[4], r[5]) for r in rows])
assert all(float(r[4]) <= 0.2 for r in plain), "unshifted test data should show no PSI above 0.2"
assert float(next(r[4] for r in moved if r[0] == "distance_km")) > 0.2

lines = ["## 5. Drift detection", "",
         f"Reference: data/train.csv ({len(reference)} rows). PSI uses 10 bins whose edges are reference "
         "quantiles (duplicate edges dropped, 1e-4 added to empty bins). Missing values are ignored for numeric "
         "inputs; for weather, missing is its own fourth category. All six numeric inputs are model features "
         "in this project's leakage register, so none is marked as not a model feature. Flags: PSI below 0.1 no "
         "drift, 0.1 to 0.2 monitor, above 0.2 significant drift.", "",
         "### (a) Reference against data/test.csv", ""] + table(headers, plain) + [
         f"### (b) Reference against a shifted copy of the test set", "",
         f"distance_km increased by 4; non-heavy-rain rows (including missing weather) relabelled heavy_rain "
         f"at random with seed 42 until heavy_rain is 25% of rows: {heavy} to {target} of {len(shifted)} rows "
         f"({target - heavy} relabelled).", ""] + table(headers, moved) + [
         "Retraining rule: retrain and re-run the release gates when any model input shows a PSI above 0.2 for "
         "two consecutive weekly checks, or when cancel-risk precision-recall AUC on recently labelled orders "
         "falls below twice the positive rate. A PSI between 0.1 and 0.2 only triggers a closer look.", ""]
write_section("reports/partE_serving_and_responsible_ai.md", "drift", lines, order=REPORT_ORDER,
              title="# Part E: Serving, MLOps and responsible AI")
print("section written")
