"""Part B Stage 2: cancellation risk (rare event). Writes the report, model and threshold."""
import json
import os

import joblib
import numpy as np
import pandas as pd
import shap
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src.features import CATEGORICAL, NUMERIC, build_features, make_pipeline

SEED = 42
np.random.seed(SEED)
FN_COST, FP_COST = 120, 15
os.makedirs("reports", exist_ok=True)
os.makedirs("models", exist_ok=True)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
y, y_test = train["cancelled"], test["cancelled"]
freq_counts = train["restaurant_id"].value_counts().to_dict()
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
report = ["# Part B Stage 2: Cancellation-risk classifier", ""]


def table(headers, rows):
    lines = ["| " + " | ".join(map(str, headers)) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return lines + [""]


def cost_per_1000(actual, flagged):
    tn, fp, fn, tp = confusion_matrix(actual, flagged).ravel()
    return (FN_COST * fn + FP_COST * fp) / len(actual) * 1000


# ---- 9. framing ----
dummy = DummyClassifier(strategy="constant", constant=0).fit(train, y)
dummy_acc = accuracy_score(y_test, dummy.predict(test))
no_skill = y_test.mean()
print(f"dummy accuracy {dummy_acc:.4f} | no-skill PR AUC {no_skill:.4f}")
report += ["## 9. Framing and imbalance", "", "Positive class: the order is cancelled (`cancelled` = 1).", ""]
report += table(["set", "not cancelled", "cancelled"],
                [("train", int((y == 0).sum()), int(y.sum())),
                 ("test", int((y_test == 0).sum()), int(y_test.sum()))])
report += [f"A 'never cancelled' dummy scores {dummy_acc:.4f} accuracy. A no-skill classifier has PR AUC "
           f"{no_skill:.4f}, the positive rate.", "",
           "Accuracy is high even when no cancellation is caught, and ROC-AUC can look good because the many "
           "true negatives keep the false-positive rate low. Precision-recall AUC looks only at how well the "
           "rare cancellations are found and how often a flag is right.", ""]

# ---- 10. leakage demonstration ----
leak_cols = ["refund_issued", "delivery_time_min"]
x_leak = build_features(train, freq_counts).join(train[leak_cols])
x_leak_test = build_features(test, freq_counts).join(test[leak_cols])
leaky = Pipeline([
    ("prep", ColumnTransformer([
        ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]),
         NUMERIC + leak_cols),
        ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(drop="first", handle_unknown="ignore"))]), CATEGORICAL),
    ])),
    ("model", LogisticRegression(max_iter=1000)),
]).fit(x_leak, y)
leak_auc = roc_auc_score(y_test, leaky.predict_proba(x_leak_test)[:, 1])
print(f"leaky logistic test ROC-AUC {leak_auc:.4f}")
report += ["## 10. Leakage audit", "",
           f"With refund_issued and delivery_time_min as features, test ROC-AUC is {leak_auc:.4f}. Both are "
           "known only after the order outcome, so neither exists at order time. They are removed from here on.", ""]
report += table(["column", "used?", "reason"], [
    ("refund_issued", "no", "recorded after the outcome; almost gives away the answer"),
    ("delivery_time_min", "no", "known only after delivery"),
    ("prep_time_min", "yes", "assumption: the kitchen's estimate is available at order time"),
    ("rider_load", "yes", "assumption: a rider is assigned when the risk is scored"),
])

# ---- 11. logistic regression ----
plain = make_pipeline(LogisticRegression(), freq_counts, linear=True).fit(train, y)
weighted = make_pipeline(LogisticRegression(class_weight="balanced"), freq_counts, linear=True).fit(train, y)
report += ["## 11. Logistic regression at threshold 0.5", ""]
for label, model in [("Default", plain), ("Class weighted", weighted)]:
    pred = model.predict(test)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    assert np.isclose(precision, precision_score(y_test, pred, zero_division=0))
    assert np.isclose(recall, recall_score(y_test, pred))
    assert np.isclose(f1, f1_score(y_test, pred, zero_division=0))
    print(f"{label}: precision {precision:.4f} recall {recall:.4f} F1 {f1:.4f} (hand = library)")
    report += [f"### {label}", ""]
    report += table(["", "predicted 0", "predicted 1"], [("actual 0", tn, fp), ("actual 1", fn, tp)])
    report += [f"Precision {precision:.4f}, recall {recall:.4f}, F1 {f1:.4f}. "
               "Hand calculations match the library.", ""]
five = test.head(5)
report += ["Class prediction versus probability, default model:", ""]
report += table(["order_id", "predicted class", "probability of cancellation"],
                [(o, c, f"{p:.4f}") for o, c, p in
                 zip(five.order_id, plain.predict(five), plain.predict_proba(five)[:, 1])])

# ---- 12. five approaches ----
ratio = (y == 0).sum() / (y == 1).sum()
base = make_pipeline(LogisticRegression(), freq_counts, linear=True)
smote = ImbPipeline([base.steps[0], base.steps[1], ("smote", SMOTE(random_state=SEED)), base.steps[2]])
approaches = {
    "(a) logistic, default": base,
    "(b) logistic, class weights": make_pipeline(
        LogisticRegression(class_weight="balanced"), freq_counts, linear=True),
    "(c) logistic + SMOTE in folds": smote,
    "(d) random forest, class weights": make_pipeline(
        RandomForestClassifier(n_estimators=200, min_samples_leaf=10, class_weight="balanced",
                               random_state=SEED, n_jobs=-1), freq_counts, linear=False),
    "(e) XGBoost, scale_pos_weight": make_pipeline(
        XGBClassifier(n_estimators=200, max_depth=3, learning_rate=0.03, scale_pos_weight=ratio,
                      random_state=SEED, n_jobs=1), freq_counts, linear=False),
}
metrics = ["precision", "recall", "f1", "average_precision", "roc_auc"]
rows, means, stds = [], {}, {}
for name, pipe in approaches.items():
    with np.errstate(all="ignore"):
        cv = cross_validate(pipe, train, y, cv=folds, scoring=metrics)
    means[name] = cv["test_average_precision"].mean()
    stds[name] = cv["test_average_precision"].std()
    rows.append((name, *[f"{cv['test_' + m].mean():.4f}" for m in metrics], f"{stds[name]:.4f}"))
    print(f"{name}: CV PR AUC {means[name]:.4f} +/- {stds[name]:.4f}")
ranked = sorted(means, key=means.get, reverse=True)
best_name, second = ranked[0], ranked[1]
tie = means[best_name] - means[second] < stds[best_name]
print("chosen:", best_name)
report += ["## 12. Five approaches (stratified 5-fold CV on training data)", ""]
report += table(["approach", "precision", "recall", "F1", "PR AUC", "ROC-AUC", "PR AUC std"], rows)
report += ["SMOTE sits inside an imbalanced-learn pipeline, so only training folds are oversampled.", "",
           f"Chosen by mean PR AUC: **{best_name}**. "
           + (f"The gap to {second} is smaller than one fold standard deviation, so this is a near-tie."
              if tie else f"The gap to {second} is larger than one fold standard deviation."), ""]

# ---- 13. trees ----
report += ["## 13. Decision tree and pruning", ""]
tree_rows = []
for label, params in [("unlimited", {}), ("pruned (depth 4, leaf 50)", {"max_depth": 4, "min_samples_leaf": 50})]:
    pipe = make_pipeline(DecisionTreeClassifier(criterion="gini", random_state=SEED, **params),
                         freq_counts, linear=False)
    pipe.set_params(prep__num__scale="passthrough")   # rules then read in real units
    pipe.fit(train, y)
    tr = average_precision_score(y, pipe.predict_proba(train)[:, 1])
    te = average_precision_score(y_test, pipe.predict_proba(test)[:, 1])
    tree_rows.append((label, f"{tr:.4f}", f"{te:.4f}", f"{tr - te:.4f}"))
    print(f"tree {label}: train PR AUC {tr:.4f} test PR AUC {te:.4f}")
tree = pipe.named_steps["model"]
p1 = y.mean()
gini = 1 - p1 ** 2 - (1 - p1) ** 2
assert abs(gini - tree.tree_.impurity[0]) < 1e-9
print(f"root Gini by hand {gini:.10f} = library {tree.tree_.impurity[0]:.10f}")
report += table(["tree", "train PR AUC", "test PR AUC", "gap"], tree_rows)
report += [f"Root Gini by hand: {gini:.10f}; library: {tree.tree_.impurity[0]:.10f}.", "", "```",
           export_text(tree, feature_names=list(pipe.named_steps["prep"].get_feature_names_out())),
           "```", ""]

# ---- 14. threshold by business cost ----
best = approaches[best_name]
oof = cross_val_predict(best, train, y, cv=folds, method="predict_proba")[:, 1]
grid = np.round(np.arange(0.05, 0.951, 0.01), 2)
costs = [cost_per_1000(y, (oof >= t).astype(int)) for t in grid]
threshold = float(grid[int(np.argmin(costs))])
final = best.fit(train, y)
prob = final.predict_proba(test)[:, 1]
report += ["## 14. Threshold chosen by business cost", "",
           f"A missed cancellation costs INR {FN_COST}; a needless call costs INR {FP_COST}. The threshold "
           f"with the lowest out-of-fold cost on training data is **{threshold:.2f}** "
           f"(INR {min(costs):.0f} per 1,000 orders).", ""]
report += table(["threshold", "OOF cost per 1,000 (INR)"],
                [(f"{t:.2f}", f"{c:.0f}") for t, c in zip(grid, costs)])
rows = []
for t in [threshold, 0.5]:
    flag = (prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, flag).ravel()
    rows.append((f"{t:.2f}", f"{cost_per_1000(y_test, flag):.0f}", f"{recall_score(y_test, flag):.4f}",
                 f"{precision_score(y_test, flag, zero_division=0):.4f}", tn, fp, fn, tp))
    print(f"test at {t:.2f}: cost {cost_per_1000(y_test, flag):.0f} per 1000, recall {recall_score(y_test, flag):.4f}")
report += ["Test set results:", ""]
report += table(["threshold", "cost per 1,000 (INR)", "recall", "precision", "TN", "FP", "FN", "TP"], rows)
with open("models/cancel_threshold.json", "w") as f:
    json.dump({"threshold": threshold}, f)

# ---- 15. SHAP ----
xgb_pipe = approaches["(e) XGBoost, scale_pos_weight"].fit(train, y)
booster = xgb_pipe.named_steps["model"]
x_test = xgb_pipe[:-1].transform(test)
names = [n.split("__", 1)[1] for n in xgb_pipe.named_steps["prep"].get_feature_names_out()]
explainer = shap.TreeExplainer(booster)
values = explainer.shap_values(x_test)
base_value = float(np.ravel(explainer.expected_value)[0])
margin = booster.predict(x_test, output_margin=True)
xgb_prob = booster.predict_proba(x_test)[:, 1]
report += ["## 15. SHAP explanation (XGBoost)", "",
           "SHAP needs a tree model, so the XGBoost candidate is explained here.", "", "Values are in log-odds: positive raises the risk.", ""]
importance = np.abs(values).mean(axis=0)
report += table(["rank", "feature", "mean absolute SHAP"],
                [(r + 1, names[i], f"{importance[i]:.4f}") for r, i in
                 enumerate(np.argsort(-importance)[:5])])
order = np.argsort(xgb_prob)
for label, i in [("highest risk", order[-1]), ("median risk", order[len(order) // 2]), ("lowest risk", order[0])]:
    total = base_value + values[i].sum()
    assert abs(total - margin[i]) < 1e-4
    top = np.argsort(-np.abs(values[i]))[:3]
    raw = build_features(test.iloc[[i]], freq_counts).iloc[0]
    reasons = []
    for j in top:
        column = next((c for c in CATEGORICAL if names[j].startswith(c + "_")), names[j])
        shown = "missing" if pd.isna(raw[column]) else raw[column]
        reasons.append(f"{column} = {shown} {'raises' if values[i][j] > 0 else 'lowers'} the risk")
    report += [f"### Order {test.order_id.iloc[i]} ({label})", "",
               f"Base value {base_value:.4f}; raw output {margin[i]:.4f}; base plus SHAP sum {total:.4f}.", ""]
    report += table(["feature", "contribution"], [(names[j], f"{values[i][j]:+.4f}") for j in top])
    report += [f"In plain words: this is the {label} order, and the biggest reasons are that " + "; ".join(reasons) + ".", ""]
print("SHAP additivity passed for 3 orders")

# ---- 16. artefact ----
path = "models/cancel_pipeline.joblib"
joblib.dump(final, path, compress=3)
size = os.path.getsize(path) / 1024
assert size < 25 * 1024
assert np.allclose(joblib.load(path).predict_proba(test.head())[:, 1], prob[:5])
report += ["## 16. Saved model", "", f"`{path}` ({size:.1f} KB), threshold in `models/cancel_threshold.json`.", ""]
with open("reports/partB_cancel_risk.md", "w") as f:
    f.write("\n".join(report))
print(f"saved {path} | threshold {threshold:.2f} | report written: reports/partB_cancel_risk.md")
