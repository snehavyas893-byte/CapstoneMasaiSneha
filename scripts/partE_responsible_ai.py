"""Part E task 6: fairness, privacy, model cards, decision records and human-oversight bands."""
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import (average_precision_score, confusion_matrix, mean_absolute_error,
                             mean_squared_error, r2_score)
from sklearn.model_selection import StratifiedKFold, cross_val_predict

from src.report import table, write_section

SEED = 42
np.random.seed(SEED)
REPORT_ORDER = ["api", "packaging", "gates", "logging", "drift", "fairness", "privacy", "documentation",
                "oversight", "git"]
REPORT = "reports/partE_serving_and_responsible_ai.md"


def section(key, lines):
    write_section(REPORT, key, lines, order=REPORT_ORDER, title="# Part E: Serving, MLOps and responsible AI")


train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
cancel = joblib.load("models/cancel_pipeline.joblib")
eta = joblib.load("models/eta_pipeline.joblib")
threshold = json.load(open("models/cancel_threshold.json"))["threshold"]
prob = cancel.predict_proba(test)[:, 1]
flag = (prob >= threshold).astype(int)
y = test["cancelled"].to_numpy()

# ---- (i) fairness by city ----
rows, rates, tprs = [], {}, {}
for city in sorted(test["city"].unique()):
    m = (test["city"] == city).to_numpy()
    tn, fp, fn, tp = confusion_matrix(y[m], flag[m], labels=[0, 1]).ravel()
    sel, tpr, fpr = (tp + fp) / m.sum(), tp / (tp + fn), fp / (fp + tn)
    precision = tp / (tp + fp) if tp + fp else float("nan")
    rates[city], tprs[city] = sel, tpr
    rows.append((city, int(m.sum()), int(y[m].sum()), f"{sel:.3f}", f"{tpr:.3f}", f"{fpr:.3f}", f"{precision:.3f}"))
dp_diff = max(rates.values()) - min(rates.values())
eo_diff = max(tprs.values()) - min(tprs.values())
ratio = min(rates.values()) / max(rates.values())
low, high = min(rates, key=rates.get), max(rates, key=rates.get)
print(f"parity diff {dp_diff:.3f} | equal-opportunity diff {eo_diff:.3f} | selection ratio {ratio:.3f}")
section("fairness", [
    "## 6(i). Fairness by city", "", f"Cancel-risk threshold {threshold:.2f}, test set.", ""]
    + table(["city", "orders", "positives", "selection rate", "true-positive rate", "false-positive rate",
             "precision"], rows)
    + table(["measure", "value"], [("demographic parity difference", f"{dp_diff:.3f}"),
                                   ("equal-opportunity difference", f"{eo_diff:.3f}"),
                                   ("selection ratio (lowest / highest)", f"{ratio:.3f}"
                                    + (" (below 0.80: flagged)" if ratio < 0.8 else " (not below 0.80)"))])
    + [f"Interpretation: selection rates run from {rates[low]:.3f} in {low} to {rates[high]:.3f} in {high}. "
       f"Each city has only about {int(min(r[2] for r in rows))} to {int(max(r[2] for r in rows))} real "
       "cancellations in the test set, so the true-positive rates are very noisy and differences of this size "
       "can arise by chance. The generator does not use city to decide cancellations, so a real gap would be "
       "surprising, but this is not proof of fairness.", "",
       "Mitigation: choose a separate cost-based threshold per city. The trade-off is that customers in different "
       "cities are then treated by different rules, and with so few positives per city each threshold would "
       "itself be unstable.", ""])

# ---- (ii) privacy ----
ID, QI, NON = "direct identifier", "quasi-identifier", "non-identifying"
P = {
    "orders.csv": {"order_id": (ID, "unique id of one order"), "customer_id": (ID, "links to one person's history"),
                   "restaurant_id": (QI, "identifies a business; combined with time it can single out an order"),
                   "order_ts": (QI, "exact time helps re-identify"), "city": (QI, "location"),
                   "items": (NON, "basket size"), "order_value_inr": (NON, "amount"),
                   "distance_km": (QI, "distance plus city narrows a home location"),
                   "prep_time_min": (NON, "kitchen time"), "rider_load": (NON, "rider queue"),
                   "weather": (NON, "public information"), "payment_mode": (NON, "payment type only"),
                   "promo_used": (NON, "flag"), "delivery_time_min": (NON, "outcome"),
                   "cancelled": (NON, "outcome"), "refund_issued": (NON, "outcome")},
    "customers.csv": {"customer_id": (ID, "person identifier"), "city": (QI, "location"),
                      "monthly_orders": (QI, "behaviour pattern"), "avg_order_value_inr": (QI, "behaviour pattern"),
                      "promo_share": (QI, "behaviour pattern"), "late_night_share": (QI, "behaviour pattern")},
    "restaurants.csv": {"restaurant_id": (QI, "business identifier"), "cuisine": (NON, "category"),
                        "rating": (NON, "public"), "avg_prep_min": (NON, "business statistic"),
                        "price_tier": (NON, "category")},
    "interactions.csv": {"user_id": (ID, "panel user identifier"), "restaurant_id": (QI, "taste signal"),
                         "rating": (QI, "preferences can identify a person across datasets")},
    "tickets.csv": {"ticket_id": (ID, "ticket identifier"),
                    "text": (QI, "free text may contain names, phone numbers or addresses"),
                    "category": (NON, "label")},
    "anomaly_truth.csv": {"order_id": (ID, "order identifier")},
    "help_center.json": {"doc_id": (NON, "policy id"), "text": (NON, "public policy")},
    "golden_set.json": {"question": (NON, "synthetic question"), "expected_doc_id": (NON, "policy id")},
}
DECISION = {ID: "never stored in prediction logs; pseudonymise only where a join is required",
            QI: "keep out of logs; coarsen before any sharing", NON: "may be logged in aggregate"}
privacy_rows = []
for name, columns in P.items():
    actual = (list(pd.read_csv(f"data/{name}").columns) if name.endswith(".csv")
              else list(json.load(open(f"data/{name}"))[0]))
    assert set(actual) == set(columns), f"{name}: columns differ {set(actual) ^ set(columns)}"
    privacy_rows += [(name, c, *P[name][c], DECISION[P[name][c][0]]) for c in actual]
section("privacy", ["## 6(ii). Privacy", ""] + table(["file", "column or key", "class", "reason", "decision"],
                                                      privacy_rows)
        + ["Pseudonymisation replaces an identifier with a code (for example a salted hash), so the data can "
           "still be linked back by whoever holds the key. Anonymisation removes the link so that no one can "
           "identify the person again.", "",
           "Decision for prediction logs: store no identifiers at all, neither pseudonymised nor raw. The logs "
           "only need timestamp, model version, endpoint, prediction, confidence and latency to monitor the "
           "service, and a pseudonym could still be linked back, so storing nothing is safer.", ""])

# ---- (iv) oversight bands from the cost sweep ----
folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
oof = cross_val_predict(clone(cancel), train, train["cancelled"], cv=folds, method="predict_proba")[:, 1]
ytr = train["cancelled"].to_numpy()
upper = next((round(t, 2) for t in np.arange(0.05, 0.96, 0.01)
              if (oof >= t).sum() >= 30 and ytr[oof >= t].mean() >= 0.35), 0.50)
bands = [("low risk", prob < threshold, f"below {threshold:.2f}", "no action"),
         ("medium risk", (prob >= threshold) & (prob < upper), f"{threshold:.2f} to below {upper:.2f}",
          "proactive confirmation message"),
         ("high risk", prob >= upper, f"{upper:.2f} and above", "human support call")]
oversight_rows = []
for name, mask, span, action in bands:
    orders, cancels = mask.mean() * 1000, y[mask].sum() / len(y) * 1000
    cost = cancels * 120 if action == "no action" else orders * 15
    oversight_rows.append((name, span, action, f"{orders:.0f}", f"{cancels:.0f}", f"{cost:.0f}"))
print("oversight upper edge:", upper, oversight_rows)
section("oversight", [
    "## 6(iv). Human oversight", "",
    f"The lower edge is the cost-optimal threshold {threshold:.2f} from the Stage 2 cost sweep. The upper edge "
    f"{upper:.2f} is the lowest probability at which at least 35% of out-of-fold flagged training orders really "
    "cancelled (and at least 30 orders qualify), so a person's time goes where a flag is most likely right.", ""]
    + table(["band", "probability", "action", "orders per 1,000", "real cancellations per 1,000",
             "cost per 1,000 (INR)"], oversight_rows)
    + ["Cost implication: in the low band the cost is the missed cancellations at INR 120 each; in the other "
       "bands it is the cost of one contact per order, taken as INR 15 (the brief gives one price for a "
       "confirmation call, so a human call is assumed to cost the same, which understates a real call).", ""])

# ---- model cards ----
pred = eta.predict(test)
rmse = float(np.sqrt(mean_squared_error(test["delivery_time_min"], pred)))
mae, r2 = mean_absolute_error(test["delivery_time_min"], pred), r2_score(test["delivery_time_min"], pred)
res = test["delivery_time_min"].to_numpy() - pred
city_lines = [f"| {c} | {np.sqrt(np.mean(res[(test.city == c).to_numpy()] ** 2)):.3f} |" for c in sorted(test.city.unique())]
tn, fp, fn, tp = confusion_matrix(y, flag).ravel()
cost = (120 * fn + 15 * fp) / len(y) * 1000
cancel_lines = [f"| {r[0]} | {r[3]} | {r[4]} | {r[6]} |" for r in rows]
open("docs/model_card_eta.md", "w").write("\n".join([
    "# Model card: delivery-time (ETA) model", "",
    "## Intended use", "Estimate the delivery time shown to a customer at order time. Not for staff "
    "performance reviews or pricing.", "",
    "## Training data", f"{len(train)} cleaned synthetic orders (data/train.csv). Features come from "
    "`build_features`; prep_time_min and rider_load are assumed known when the estimate is shown.", "",
    "## Metrics (test set)", f"RMSE {rmse:.3f} min, MAE {mae:.3f} min, R-squared {r2:.3f}. See "
    "reports/partB_eta_model.md for the baseline comparison and the distance-band table.", "",
    "By city:", "", "| city | RMSE (min) |", "|---|---|"] + city_lines + ["",
    "## Limitations", "Trained on synthetic data without real traffic, road closures or rider behaviour. Errors "
    "grow with distance, so long orders should be shown as a range. Orders with missing distance are the least "
    "reliable.", "",
    "## Ethical considerations", "An over-optimistic estimate misleads customers and can unfairly penalise "
    "riders. Monitor errors by city and by distance, and retrain when drift is flagged.", ""]))
open("docs/model_card_cancel_risk.md", "w").write("\n".join([
    "# Model card: cancellation-risk model", "",
    "## Intended use", "Flag orders likely to be cancelled so operations can confirm them proactively. A flag "
    "triggers a contact, never an automatic penalty for the customer.", "",
    "## Training data", f"{len(train)} cleaned synthetic orders; about 6.5% are cancellations. refund_issued and "
    "delivery_time_min are excluded because they are only known after the outcome.", "",
    "## Metrics (test set)", f"Precision-recall AUC {average_precision_score(y, prob):.3f} (no-skill "
    f"{y.mean():.3f}). At threshold {threshold:.2f}: recall {tp / (tp + fn):.3f}, precision "
    f"{tp / (tp + fp):.3f}, cost INR {cost:.0f} per 1,000 orders.", "",
    "By city (selection rate, true-positive rate, precision):", "",
    "| city | selection rate | true-positive rate | precision |", "|---|---|---|---|"] + cancel_lines + ["",
    "## Limitations", "Most flags are false alarms (precision is low), so the action must be cheap. Few real "
    "cancellations per city make segment metrics noisy. The data are synthetic.", "",
    "## Ethical considerations", "Do not use the flag to refuse service or to treat a customer worse. Keep "
    "personal identifiers out of logs, and review fairness by city regularly.", ""]))
open("docs/decisions.md", "w").write("""# Decision records and risk register

## DR-1: Keep prep_time_min and rider_load as features
Context: both could be unknown when the estimate is shown.
Decision: keep them, assuming the kitchen estimate and rider assignment exist at order time.
Consequence: better accuracy, but the live system must supply both values or the estimate degrades.

## DR-2: Serve the logistic regression, not the neural network
Context: the network did not beat the simple model on the test set (see reports/partB_neural_challenger.md).
Decision: serve the logistic regression with a cost-based threshold.
Consequence: readable coefficients and no PyTorch needed at serving time, with a possible small accuracy loss.

## DR-3: Choose the cancel threshold by business cost
Context: a missed cancellation costs INR 120 and a needless contact costs INR 15.
Decision: use the lowest out-of-fold cost threshold instead of 0.5.
Consequence: many more flags and a low precision, which is acceptable only while contacts stay cheap.

## DR-4: No identifiers in prediction logs
Context: logs help monitoring but can leak personal data.
Decision: log only timestamp, model version, endpoint, prediction, confidence and latency.
Consequence: individual predictions cannot be traced to a customer when debugging.

## Risk register
| risk | likelihood | impact | mitigation |
|---|---|---|---|
| input drift (new city, monsoon season) | medium | wrong ETAs | PSI checks and the retraining rule |
| low precision causes contact fatigue | high | annoyed customers | keep contacts cheap, review bands |
| small positives per city hide unfairness | medium | unequal treatment | monitor with more data |
| untrusted model file loaded | low | code execution | load only files produced by this repository |
| assistant gives a wrong policy answer | medium | customer harm | similarity threshold, refusal and human escalation |
""")
section("documentation", ["## 6(iii). Documentation", "",
                          "- docs/model_card_eta.md: intended use, training data, metrics overall and by city, "
                          "limitations, ethics.",
                          "- docs/model_card_cancel_risk.md: the same for the cancellation model, with fairness "
                          "numbers by city.",
                          "- docs/decisions.md: four decision records and a risk register.", ""])
print("model cards, decisions and report sections written")
