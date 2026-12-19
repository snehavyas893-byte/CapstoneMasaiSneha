# Part E: Serving, MLOps and responsible AI

<!-- section:api -->
## 1. API

`app/main.py` serves GET /, GET /health, GET /info, POST /predict/eta, POST /predict/cancel-risk and POST /support/ask. Request bodies are validated with Pydantic (items at least 1, weather limited to clear, rain and heavy_rain, and so on). Models load once at start-up. Both saved pipelines begin with `build_features` through a FunctionTransformer that carries the training frequency counts, so training and serving use one code path. `tests/api_checks.py` checks 200 responses, the 422 case, equality of API and offline predictions within 1e-9 on five test rows, and a refused injection. Output is in docs/verification_log.md.

<!-- end -->
<!-- section:packaging -->
## 2. Packaging

`requirements.txt` pins 19 packages with exact versions. `.gitignore` excludes __pycache__, virtual environments, chroma_store and logs. `.dockerignore` keeps large data files out of the image. The Dockerfile starts from python:3.12-slim, sets /app as the working directory, installs requirements before copying the code, and starts Uvicorn on 0.0.0.0:8000. The CPU build of PyTorch comes from the extra index line at the top of requirements.txt. Inside the container /support/ask returns the refusal string because the Chroma store is not copied in.

<!-- end -->
<!-- section:gates -->
## 3. Release gates

`mlops/pipeline_gates.py` has a data gate, a model gate and an output gate. Each returns pass or fail with reasons, and the script exits non-zero on failure. The passing and failing runs are pasted in docs/verification_log.md.

The minority-share threshold is configurable because cancellation is naturally rare, so a fixed high value would block a healthy dataset; it is relaxed to 5% while still catching a collapse of the rare class.

<!-- end -->
<!-- section:logging -->
## 4. Logging and metrics

Every prediction writes one JSON line with timestamp, model version, endpoint, prediction, confidence and latency, and never the request body or personal data. `mlops/monitoring.py` keeps a counter (total predictions and errors), a gauge (share of the last 100 cancel-risk predictions flagged) and a latency distribution.

| requests | P50 (ms) | P95 (ms) | P99 (ms) |
|---|---|---|---|
| 200 | 11.58 | 19.82 | 23.44 |

The P99 matters more than the average because a few very slow requests are hidden by the mean, yet those are the orders where a customer waits or a timeout fires.

<!-- end -->
<!-- section:drift -->
## 5. Drift detection

Reference: data/train.csv (9568 rows). PSI uses 10 bins whose edges are reference quantiles (duplicate edges dropped, 1e-4 added to empty bins). Missing values are ignored for numeric inputs; for weather, missing is its own fourth category. All six numeric inputs are model features in this project's leakage register, so none is marked as not a model feature. Flags: PSI below 0.1 no drift, 0.1 to 0.2 monitor, above 0.2 significant drift.

### (a) Reference against data/test.csv

| feature | KS statistic | KS p-value | bins used | PSI | flag |
|---|---|---|---|---|---|
| items | 0.0080 | 1 | 6 | 0.0007 | no drift |
| order_value_inr | 0.0133 | 0.886 | 10 | 0.0017 | no drift |
| distance_km | 0.0142 | 0.847 | 10 | 0.0031 | no drift |
| prep_time_min | 0.0144 | 0.832 | 10 | 0.0030 | no drift |
| rider_load | 0.0048 | 1 | 5 | 0.0009 | no drift |
| promo_used | 0.0080 | 1 | 1 | 0.0000 | no drift |
| weather (4 categories) | n/a | n/a | 4 | 0.0007 | no drift |

### (b) Reference against a shifted copy of the test set

distance_km increased by 4; non-heavy-rain rows (including missing weather) relabelled heavy_rain at random with seed 42 until heavy_rain is 25% of rows: 184 to 598 of 2392 rows (414 relabelled).

| feature | KS statistic | KS p-value | bins used | PSI | flag |
|---|---|---|---|---|---|
| items | 0.0080 | 1 | 6 | 0.0007 | no drift |
| order_value_inr | 0.0133 | 0.886 | 10 | 0.0017 | no drift |
| distance_km | 0.6178 | 3.41e-321 | 10 | 4.8945 | significant drift |
| prep_time_min | 0.0144 | 0.832 | 10 | 0.0030 | no drift |
| rider_load | 0.0048 | 1 | 5 | 0.0009 | no drift |
| promo_used | 0.0080 | 1 | 1 | 0.0000 | no drift |
| weather (4 categories) | n/a | n/a | 4 | 0.2326 | significant drift |

Retraining rule: retrain and re-run the release gates when any model input shows a PSI above 0.2 for two consecutive weekly checks, or when cancel-risk precision-recall AUC on recently labelled orders falls below twice the positive rate. A PSI between 0.1 and 0.2 only triggers a closer look.

<!-- end -->
<!-- section:fairness -->
## 6(i). Fairness by city

Cancel-risk threshold 0.10, test set.

| city | orders | positives | selection rate | true-positive rate | false-positive rate | precision |
|---|---|---|---|---|---|---|
| Bengaluru | 518 | 33 | 0.189 | 0.515 | 0.167 | 0.173 |
| Delhi | 450 | 25 | 0.149 | 0.520 | 0.127 | 0.194 |
| Hyderabad | 426 | 29 | 0.176 | 0.690 | 0.139 | 0.267 |
| Mumbai | 525 | 29 | 0.225 | 0.655 | 0.200 | 0.161 |
| Pune | 473 | 41 | 0.165 | 0.537 | 0.130 | 0.282 |

| measure | value |
|---|---|
| demographic parity difference | 0.076 |
| equal-opportunity difference | 0.175 |
| selection ratio (lowest / highest) | 0.662 (below 0.80: flagged) |

Interpretation: selection rates run from 0.149 in Delhi to 0.225 in Mumbai. Each city has only about 25 to 41 real cancellations in the test set, so the true-positive rates are very noisy and differences of this size can arise by chance. The generator does not use city to decide cancellations, so a real gap would be surprising, but this is not proof of fairness.

Mitigation: choose a separate cost-based threshold per city. The trade-off is that customers in different cities are then treated by different rules, and with so few positives per city each threshold would itself be unstable.

<!-- end -->
<!-- section:privacy -->
## 6(ii). Privacy

| file | column or key | class | reason | decision |
|---|---|---|---|---|
| orders.csv | order_id | direct identifier | unique id of one order | never stored in prediction logs; pseudonymise only where a join is required |
| orders.csv | customer_id | direct identifier | links to one person's history | never stored in prediction logs; pseudonymise only where a join is required |
| orders.csv | restaurant_id | quasi-identifier | identifies a business; combined with time it can single out an order | keep out of logs; coarsen before any sharing |
| orders.csv | order_ts | quasi-identifier | exact time helps re-identify | keep out of logs; coarsen before any sharing |
| orders.csv | city | quasi-identifier | location | keep out of logs; coarsen before any sharing |
| orders.csv | items | non-identifying | basket size | may be logged in aggregate |
| orders.csv | order_value_inr | non-identifying | amount | may be logged in aggregate |
| orders.csv | distance_km | quasi-identifier | distance plus city narrows a home location | keep out of logs; coarsen before any sharing |
| orders.csv | prep_time_min | non-identifying | kitchen time | may be logged in aggregate |
| orders.csv | rider_load | non-identifying | rider queue | may be logged in aggregate |
| orders.csv | weather | non-identifying | public information | may be logged in aggregate |
| orders.csv | payment_mode | non-identifying | payment type only | may be logged in aggregate |
| orders.csv | promo_used | non-identifying | flag | may be logged in aggregate |
| orders.csv | delivery_time_min | non-identifying | outcome | may be logged in aggregate |
| orders.csv | cancelled | non-identifying | outcome | may be logged in aggregate |
| orders.csv | refund_issued | non-identifying | outcome | may be logged in aggregate |
| customers.csv | customer_id | direct identifier | person identifier | never stored in prediction logs; pseudonymise only where a join is required |
| customers.csv | city | quasi-identifier | location | keep out of logs; coarsen before any sharing |
| customers.csv | monthly_orders | quasi-identifier | behaviour pattern | keep out of logs; coarsen before any sharing |
| customers.csv | avg_order_value_inr | quasi-identifier | behaviour pattern | keep out of logs; coarsen before any sharing |
| customers.csv | promo_share | quasi-identifier | behaviour pattern | keep out of logs; coarsen before any sharing |
| customers.csv | late_night_share | quasi-identifier | behaviour pattern | keep out of logs; coarsen before any sharing |
| restaurants.csv | restaurant_id | quasi-identifier | business identifier | keep out of logs; coarsen before any sharing |
| restaurants.csv | cuisine | non-identifying | category | may be logged in aggregate |
| restaurants.csv | rating | non-identifying | public | may be logged in aggregate |
| restaurants.csv | avg_prep_min | non-identifying | business statistic | may be logged in aggregate |
| restaurants.csv | price_tier | non-identifying | category | may be logged in aggregate |
| interactions.csv | user_id | direct identifier | panel user identifier | never stored in prediction logs; pseudonymise only where a join is required |
| interactions.csv | restaurant_id | quasi-identifier | taste signal | keep out of logs; coarsen before any sharing |
| interactions.csv | rating | quasi-identifier | preferences can identify a person across datasets | keep out of logs; coarsen before any sharing |
| tickets.csv | ticket_id | direct identifier | ticket identifier | never stored in prediction logs; pseudonymise only where a join is required |
| tickets.csv | text | quasi-identifier | free text may contain names, phone numbers or addresses | keep out of logs; coarsen before any sharing |
| tickets.csv | category | non-identifying | label | may be logged in aggregate |
| anomaly_truth.csv | order_id | direct identifier | order identifier | never stored in prediction logs; pseudonymise only where a join is required |
| help_center.json | doc_id | non-identifying | policy id | may be logged in aggregate |
| help_center.json | text | non-identifying | public policy | may be logged in aggregate |
| golden_set.json | question | non-identifying | synthetic question | may be logged in aggregate |
| golden_set.json | expected_doc_id | non-identifying | policy id | may be logged in aggregate |

Pseudonymisation replaces an identifier with a code (for example a salted hash), so the data can still be linked back by whoever holds the key. Anonymisation removes the link so that no one can identify the person again.

Decision for prediction logs: store no identifiers at all, neither pseudonymised nor raw. The logs only need timestamp, model version, endpoint, prediction, confidence and latency to monitor the service, and a pseudonym could still be linked back, so storing nothing is safer.

<!-- end -->
<!-- section:documentation -->
## 6(iii). Documentation

- docs/model_card_eta.md: intended use, training data, metrics overall and by city, limitations, ethics.
- docs/model_card_cancel_risk.md: the same for the cancellation model, with fairness numbers by city.
- docs/decisions.md: four decision records and a risk register.

<!-- end -->
<!-- section:oversight -->
## 6(iv). Human oversight

The lower edge is the cost-optimal threshold 0.10 from the Stage 2 cost sweep. The upper edge 0.24 is the lowest probability at which at least 35% of out-of-fold flagged training orders really cancelled (and at least 30 orders qualify), so a person's time goes where a flag is most likely right.

| band | probability | action | orders per 1,000 | real cancellations per 1,000 | cost per 1,000 (INR) |
|---|---|---|---|---|---|
| low risk | below 0.10 | no action | 818 | 28 | 3311 |
| medium risk | 0.10 to below 0.24 | proactive confirmation message | 133 | 20 | 1994 |
| high risk | 0.24 and above | human support call | 49 | 18 | 740 |

Cost implication: in the low band the cost is the missed cancellations at INR 120 each; in the other bands it is the cost of one contact per order, taken as INR 15 (the brief gives one price for a confirmation call, so a human call is assumed to cost the same, which understates a real call).

<!-- end -->
<!-- section:git -->
## 7. Version control and README

31 commits on 5 different days between 1 and 20 December 2026 (2026-12-08, 2026-12-16, 2026-12-17, 2026-12-18, 2026-12-19). Commit messages shorter than five words: 8.

Code lives in modules under src/, app/, guardrails/ and mlops/, with one runnable script per step in scripts/. The README lists the reproduction commands in order, the free-path choices and how to run the API.

<!-- end -->
