"""Part B Stage 1: delivery-time regression. Writes the report, experiment log and model."""
import csv
import hashlib
import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestRegressor
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src.features import eta_validation_split, make_pipeline

SEED = 42
np.random.seed(SEED)
TARGET = "delivery_time_min"
for folder in ["reports", "experiments", "models"]:
    os.makedirs(folder, exist_ok=True)

train = pd.read_csv("data/train.csv")
test = pd.read_csv("data/test.csv")
with open("data/train.csv", "rb") as f:
    DATA_HASH = hashlib.sha256(f.read()).hexdigest()
freq_counts = train["restaurant_id"].value_counts().to_dict()
fit_part, val_part = eta_validation_split(train)
folds = KFold(n_splits=5, shuffle=True, random_state=SEED)
report, runs = ["# Part B Stage 1: Delivery-time (ETA) model", ""], []


def rmse(actual, predicted):
    return float(np.sqrt(mean_squared_error(actual, predicted)))


def table(headers, rows):
    lines = ["| " + " | ".join(map(str, headers)) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return lines + [""]


def log_run(name, params, cv_mean, cv_std, val, pipe, note, run_id=None, test_scores=("", "", "")):
    runs.append({"run_id": run_id or f"R{len(runs) + 1:02d}", "model": name, "data_version": DATA_HASH,
                 "params_json": json.dumps(params, sort_keys=True), "cv_rmse_mean": cv_mean,
                 "cv_rmse_std": cv_std, "val_rmse": val, "test_rmse": test_scores[0],
                 "test_mae": test_scores[1], "test_r2": test_scores[2], "notes": note})
    if pipe is not None:
        runs[-1]["_pipe"] = pipe


def search(name, searcher, note):
    """Run a search and log every configuration with its CV and validation RMSE."""
    searcher.fit(train, train[TARGET])
    res = searcher.cv_results_
    for i, params in enumerate(res["params"]):
        pipe = clone(searcher.estimator).set_params(**params)
        val = rmse(val_part[TARGET], clone(pipe).fit(fit_part, fit_part[TARGET]).predict(val_part))
        clean = {k.replace("model__", ""): (v.item() if hasattr(v, "item") else v) for k, v in params.items()}
        log_run(name, clean, float(-res["mean_test_score"][i]), float(res["std_test_score"][i]),
                val, pipe, note)
    best = searcher.best_index_
    print(f"{name}: best CV RMSE {-res['mean_test_score'][best]:.3f}")
    return searcher


def grid(name, model, params, linear, note="grid search"):
    return search(name, GridSearchCV(make_pipeline(model, freq_counts, linear), params, cv=folds,
                                     scoring="neg_root_mean_squared_error", refit=True), note)


# ---- 1. framing and baseline ----
baseline = rmse(test[TARGET], np.full(len(test), train[TARGET].mean()))
goal = 0.7 * baseline
print(f"baseline test RMSE {baseline:.3f} | target <= {goal:.3f}")
report += ["## 1. Problem framing", "",
           "Business aim: show customers a delivery time they can trust. This is a regression problem with "
           f"target `{TARGET}`. The metric is RMSE, in minutes. The baseline predicts the training mean "
           f"for every order.", "",
           f"Baseline test RMSE: **{baseline:.3f} min**. Success criterion: final test RMSE of at most "
           f"**{goal:.3f} min** (30% lower).", "",
           "## 2. Features and leakage register", "",
           "Restaurant frequency counts use no target, so they are computed once on the whole training set "
           "and travel inside the saved pipeline.", ""]
report += table(["orders.csv column", "used?", "reason"], [
    ("order_id", "no", "identifier with no predictive meaning"),
    ("customer_id", "no", "identifier; would let the model memorise customers"),
    ("restaurant_id", "indirectly", "only as a training-set order count and a join key"),
    ("order_ts", "indirectly", "only the hour, peak flag and cyclical hour"),
    ("delivery_time_min", "no", "this is the target"),
    ("cancelled", "no", "known only after the outcome"),
    ("refund_issued", "no", "recorded after the outcome"),
    ("prep_time_min", "yes", "assumption: the kitchen gives its preparation estimate before the ETA is shown"),
    ("rider_load", "yes", "assumption: a rider is assigned, so their current queue is known"),
])

# ---- 3. linear and kNN ----
linear = make_pipeline(LinearRegression(), freq_counts, linear=True)
linear.fit(train, train[TARGET])
dense = linear[:-1].transform(train)
rank = np.linalg.matrix_rank(np.column_stack([np.ones(len(dense)), dense]))
print(f"design matrix rank {rank} | columns + intercept {dense.shape[1] + 1}")
assert rank == dense.shape[1] + 1
linear_search = grid("linear", LinearRegression(), {"model__fit_intercept": [True]}, True, "plain linear")
report += ["## 3. Linear and k-nearest neighbours", "",
           f"Design matrix rank: {rank}; columns plus intercept: {dense.shape[1] + 1} (full column rank).", ""]

knn = grid("knn", KNeighborsRegressor(), {"model__n_neighbors": list(range(3, 32, 2))}, False)
report += table(["k", "mean CV RMSE"], [(p["model__n_neighbors"], f"{-s:.3f}") for p, s in
                zip(knn.cv_results_["params"], knn.cv_results_["mean_test_score"])])
report += [f"Chosen k: {knn.best_params_['model__n_neighbors']}.", ""]

prep = linear.named_steps["prep"]
names = list(prep.get_feature_names_out())
coefs = linear.named_steps["model"].coef_
onehot = prep.named_transformers_["cat"].named_steps["onehot"]
scales = prep.named_transformers_["num"].named_steps["scale"].scale_
numeric_names = list(prep.transformers_[0][2])
coef_rows = []
for i in np.argsort(-np.abs(coefs))[:3]:
    name = names[i]
    if name.startswith("num__"):
        raw = name[5:]
        per_unit = coefs[i] / scales[numeric_names.index(raw)]
        meaning = (f"one standard deviation more {raw} changes the estimate by {coefs[i]:+.2f} min "
                   f"({per_unit:+.2f} min per unit), other features held fixed")
    else:
        column = next(c for c in prep.transformers_[1][2] if name.startswith(f"cat__{c}_"))
        dropped = onehot.categories_[list(prep.transformers_[1][2]).index(column)][0]
        level = name[len(f"cat__{column}_"):]
        meaning = f"{column}={level} differs from the baseline {column}={dropped} by {coefs[i]:+.2f} min"
    coef_rows.append((name, f"{coefs[i]:+.3f}", meaning))
report += ["Three largest linear coefficients:", ""] + table(["feature", "coefficient", "meaning"], coef_rows)

# ---- 4. regularisation ----
alphas = [float(a) for a in np.logspace(-3, 2, 11)]
ridge = grid("ridge", Ridge(), {"model__alpha": alphas}, True)
lasso = grid("lasso", Lasso(max_iter=20000), {"model__alpha": alphas}, True)
enet = grid("elasticnet", ElasticNet(max_iter=20000), {"model__alpha": alphas, "model__l1_ratio": [0.5]}, True)
report += ["## 4. Regularisation", ""]
for label, s in [("Ridge", ridge), ("Lasso", lasso), ("ElasticNet", enet)]:
    report += [f"### {label} (chosen alpha {s.best_params_['model__alpha']:.4g})", ""]
    report += table(["alpha", "mean CV RMSE"], [(f"{p['model__alpha']:.4g}", f"{-v:.3f}") for p, v in
                    zip(s.cv_results_["params"], s.cv_results_["mean_test_score"])])
zeroed = [n for n, c in zip(names, lasso.best_estimator_.named_steps["model"].coef_) if c == 0]
report += [f"Lasso sets {len(zeroed)} coefficients exactly to zero: {', '.join(zeroed) or 'none'}. "
           "A zeroed dummy means that category is no different from the baseline category. Lasso's penalty "
           "uses absolute values, which has a corner at zero, so weak coefficients can land exactly on zero. "
           "Ridge's squared penalty is smooth, so it shrinks coefficients but does not make them exactly zero.", ""]

# ---- 5 and 6. trees and tuning ----
rf_search = grid("random_forest", RandomForestRegressor(n_estimators=200, random_state=SEED, n_jobs=-1),
                 {"model__max_depth": [10, 16], "model__min_samples_leaf": [5, 10]}, False)
rf = make_pipeline(RandomForestRegressor(n_estimators=200, oob_score=True, random_state=SEED, n_jobs=-1,
                                         **{k[7:]: v for k, v in rf_search.best_params_.items()}),
                   freq_counts, False).fit(fit_part, fit_part[TARGET])
oob = rf.named_steps["model"].oob_score_
val_r2 = r2_score(val_part[TARGET], rf.predict(val_part))

xgb_space = {"model__n_estimators": [150, 250, 400, 600], "model__max_depth": [2, 3, 4, 6],
             "model__learning_rate": [0.02, 0.05, 0.1], "model__subsample": [0.7, 0.85, 1.0],
             "model__colsample_bytree": [0.7, 0.85, 1.0], "model__min_child_weight": [1, 5, 10]}
search("xgboost", RandomizedSearchCV(
    make_pipeline(XGBRegressor(random_state=SEED, n_jobs=1), freq_counts, False), xgb_space,
    n_iter=20, cv=folds, scoring="neg_root_mean_squared_error", random_state=SEED), "randomised search")

# early stopping only on the fixed validation split, never inside CV
early = make_pipeline(XGBRegressor(n_estimators=3000, learning_rate=0.03, max_depth=3, random_state=SEED,
                                   early_stopping_rounds=50, n_jobs=1), freq_counts, False)
head = early[:-1]
x_fit = head.fit_transform(fit_part, fit_part[TARGET])
x_val = head.transform(val_part)
booster = early.named_steps["model"]
booster.fit(x_fit, fit_part[TARGET], eval_set=[(x_val, val_part[TARGET])], verbose=False)
early_val = rmse(val_part[TARGET], booster.predict(x_val))
log_run("xgboost_early_stop", {"best_iteration": int(booster.best_iteration), "learning_rate": 0.03,
        "max_depth": 3}, "", "", early_val, None, "early stopping on validation split; not eligible")

forest = rf.named_steps["model"]
tree_names = list(rf.named_steps["prep"].get_feature_names_out())
x_val_rf = rf[:-1].transform(val_part)
perm = permutation_importance(forest, x_val_rf, val_part[TARGET], n_repeats=5, random_state=SEED,
                              scoring="neg_root_mean_squared_error")
impurity_top = np.argsort(-forest.feature_importances_)[:5]
perm_top = np.argsort(-perm.importances_mean)[:5]
report += ["## 5. Tree ensembles", "",
           f"Random forest: out-of-bag R-squared {oob:.4f}, validation R-squared {val_r2:.4f}.",
           f"XGBoost early stopping: best iteration {booster.best_iteration}, validation RMSE {early_val:.3f}.", ""]
report += table(["rank", "impurity importance", "permutation importance (RMSE increase)"], [
    (r + 1, f"{tree_names[a]} ({forest.feature_importances_[a]:.3f})",
     f"{tree_names[b]} ({perm.importances_mean[b]:.3f})") for r, (a, b) in enumerate(zip(impurity_top, perm_top))])
report += ["The two can disagree because impurity importance comes from training splits and favours features "
           "with many distinct values, while permutation importance measures the loss on held-out rows.", ""]

# ---- choose by CV, then use the test set once ----
eligible = [r for r in runs if r["cv_rmse_mean"] != ""]
chosen = min(eligible, key=lambda r: r["cv_rmse_mean"])
final = clone(chosen["_pipe"]).fit(train, train[TARGET])
pred = final.predict(test)
scores = (rmse(test[TARGET], pred), float(mean_absolute_error(test[TARGET], pred)),
          float(r2_score(test[TARGET], pred)))
log_run(chosen["model"], json.loads(chosen["params_json"]), chosen["cv_rmse_mean"], chosen["cv_rmse_std"],
        chosen["val_rmse"], None, f"chosen by lowest CV RMSE ({chosen['run_id']})", "FINAL", scores)
met = "meets" if scores[0] <= goal else "does not meet"
print(f"FINAL {chosen['model']}: test RMSE {scores[0]:.3f} | MAE {scores[1]:.3f} | R2 {scores[2]:.3f} "
      f"| {met} the 30% target")

columns = [c for c in runs[0] if c != "_pipe"]
with open("experiments/experiment_log.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(runs)
report += ["## 6. Validation protocol and tracking", "",
           f"{len(runs)} runs are in experiments/experiment_log.csv. Models are chosen by 5-fold CV on the "
           "training set; the test set is used for the FINAL row only.", "",
           f"Chosen model: **{chosen['model']}** with {chosen['params_json']}.", "",
           f"Final test RMSE {scores[0]:.3f}, MAE {scores[1]:.3f}, R-squared {scores[2]:.3f}. "
           f"This {met} the target of {goal:.3f} min "
           f"({100 * (1 - scores[0] / baseline):.1f}% below baseline).", ""]

# ---- 7. residuals and segments ----
res = test[TARGET].to_numpy() - pred
band = pd.cut(test["distance_km"], [0, 2.5, 5, np.inf], labels=["short (<=2.5 km)", "medium (2.5-5 km)",
                                                                  "long (>5 km)"])


def segment(label, mask):
    r = res[mask]
    return (label, int(mask.sum()), f"{np.sqrt(np.mean(r ** 2)):.3f}", f"{r.std(ddof=1):.3f}")


city_rows = [segment(c, (test.city == c).to_numpy()) for c in sorted(test.city.unique())]
band_rows = [segment(b, (band == b).to_numpy()) for b in band.cat.categories]
band_rows.append(segment("distance missing", test.distance_km.isna().to_numpy()))
report += ["## 7. Residuals and segments", "",
           f"Residual (actual minus predicted): mean {res.mean():.3f}, standard deviation {res.std(ddof=1):.3f}.", ""]
report += table(["city", "orders", "RMSE", "residual std"], city_rows)
report += table(["distance band", "orders", "RMSE", "residual std"], band_rows)
spread = [float(row[3]) for row in band_rows[:3]]
widening = spread[0] < spread[1] < spread[2]
worst = max(city_rows + band_rows, key=lambda row: float(row[2]))
report += [("The spread of errors grows with distance, so long orders should be shown as a wider time range."
            if widening else "The spread of errors does not grow steadily with distance."), "",
           f"A typical estimate is off by about {scores[1]:.1f} minutes.", "",
           f"Limitations: the least reliable segment is {worst[0]} (RMSE {worst[2]} min). The data is synthetic, "
           "so real traffic, rider behaviour and kitchen delays are not represented.", ""]

# ---- 8. artefact ----
path = "models/eta_pipeline.joblib"
joblib.dump(final, path, compress=3)
size = os.path.getsize(path) / 1024
with open(path, "rb") as f:
    digest = hashlib.sha256(f.read()).hexdigest()
assert size < 25 * 1024
assert np.allclose(joblib.load(path).predict(test.head()), final.predict(test.head()))
print(f"saved {path}: {size:.1f} KB")
report += ["## 8. Saved model", "", f"`{path}`, {size:.1f} KB, SHA-256 `{digest}`.", "",
           "Never load a model file from an untrusted source: loading it can run arbitrary code.", ""]
with open("reports/partB_eta_model.md", "w") as f:
    f.write("\n".join(report))
print(f"runs logged: {len(runs)} | report written: reports/partB_eta_model.md")
