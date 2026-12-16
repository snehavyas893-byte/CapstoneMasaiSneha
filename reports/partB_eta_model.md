# Part B Stage 1: Delivery-time (ETA) model

## 1. Problem framing

Business aim: show customers a delivery time they can trust. This is a regression problem with target `delivery_time_min`. The metric is RMSE, in minutes. The baseline predicts the training mean for every order.

Baseline test RMSE: **14.750 min**. Success criterion: final test RMSE of at most **10.325 min** (30% lower).

## 2. Features and leakage register

Restaurant frequency counts use no target, so they are computed once on the whole training set and travel inside the saved pipeline.

| orders.csv column | used? | reason |
|---|---|---|
| order_id | no | identifier with no predictive meaning |
| customer_id | no | identifier; would let the model memorise customers |
| restaurant_id | indirectly | only as a training-set order count and a join key |
| order_ts | indirectly | only the hour, peak flag and cyclical hour |
| delivery_time_min | no | this is the target |
| cancelled | no | known only after the outcome |
| refund_issued | no | recorded after the outcome |
| prep_time_min | yes | assumption: the kitchen gives its preparation estimate before the ETA is shown |
| rider_load | yes | assumption: a rider is assigned, so their current queue is known |

## 3. Linear and k-nearest neighbours

Design matrix rank: 32; columns plus intercept: 32 (full column rank).

| k | mean CV RMSE |
|---|---|
| 3 | 7.545 |
| 5 | 7.168 |
| 7 | 7.040 |
| 9 | 6.941 |
| 11 | 6.927 |
| 13 | 6.906 |
| 15 | 6.901 |
| 17 | 6.903 |
| 19 | 6.907 |
| 21 | 6.917 |
| 23 | 6.939 |
| 25 | 6.956 |
| 27 | 6.971 |
| 29 | 6.992 |
| 31 | 7.016 |

Chosen k: 15.

Three largest linear coefficients:

| feature | coefficient | meaning |
|---|---|---|
| cat__weather_heavy_rain | +14.081 | weather=heavy_rain differs from the baseline weather=clear by +14.08 min |
| num__distance_km | +11.202 | one standard deviation more distance_km changes the estimate by +11.20 min (+4.13 min per unit), other features held fixed |
| cat__weather_rain | +6.019 | weather=rain differs from the baseline weather=clear by +6.02 min |

## 4. Regularisation

### Ridge (chosen alpha 1)

| alpha | mean CV RMSE |
|---|---|
| 0.001 | 4.793 |
| 0.003162 | 4.793 |
| 0.01 | 4.793 |
| 0.03162 | 4.793 |
| 0.1 | 4.793 |
| 0.3162 | 4.793 |
| 1 | 4.793 |
| 3.162 | 4.793 |
| 10 | 4.795 |
| 31.62 | 4.805 |
| 100 | 4.866 |

### Lasso (chosen alpha 0.01)

| alpha | mean CV RMSE |
|---|---|
| 0.001 | 4.793 |
| 0.003162 | 4.792 |
| 0.01 | 4.791 |
| 0.03162 | 4.794 |
| 0.1 | 4.844 |
| 0.3162 | 5.204 |
| 1 | 5.990 |
| 3.162 | 8.322 |
| 10 | 13.503 |
| 31.62 | 14.555 |
| 100 | 14.555 |

### ElasticNet (chosen alpha 0.001)

| alpha | mean CV RMSE |
|---|---|
| 0.001 | 4.793 |
| 0.003162 | 4.795 |
| 0.01 | 4.810 |
| 0.03162 | 4.898 |
| 0.1 | 5.167 |
| 0.3162 | 5.692 |
| 1 | 7.134 |
| 3.162 | 10.342 |
| 10 | 13.622 |
| 31.62 | 14.555 |
| 100 | 14.555 |

Lasso sets 9 coefficients exactly to zero: num__items, num__price_tier, num__hour_sin, num__hour_cos, cat__city_Mumbai, cat__payment_mode_cod, cat__payment_mode_wallet, cat__cuisine_Pizza, cat__distance_band_medium. A zeroed dummy means that category is no different from the baseline category. Lasso's penalty uses absolute values, which has a corner at zero, so weak coefficients can land exactly on zero. Ridge's squared penalty is smooth, so it shrinks coefficients but does not make them exactly zero.

## 5. Tree ensembles

Random forest: out-of-bag R-squared 0.8679, validation R-squared 0.8647.
XGBoost early stopping: best iteration 404, validation RMSE 4.925.

| rank | impurity importance | permutation importance (RMSE increase) |
|---|---|---|
| 1 | num__distance_km (0.657) | num__distance_km (10.226) |
| 2 | num__prep_time_min (0.149) | num__prep_time_min (3.339) |
| 3 | num__distance_x_rain (0.058) | num__distance_x_rain (1.528) |
| 4 | num__rider_load (0.027) | num__rider_load (0.745) |
| 5 | num__is_peak (0.023) | num__is_peak (0.724) |

The two can disagree because impurity importance comes from training splits and favours features with many distinct values, while permutation importance measures the loss on held-out rows.

## 6. Validation protocol and tracking

75 runs are in experiments/experiment_log.csv. Models are chosen by 5-fold CV on the training set; the test set is used for the FINAL row only.

Chosen model: **lasso** with {"alpha": 0.01}.

Final test RMSE 4.919, MAE 3.531, R-squared 0.889. This meets the target of 10.325 min (66.7% below baseline).

## 7. Residuals and segments

Residual (actual minus predicted): mean -0.046, standard deviation 4.919.

| city | orders | RMSE | residual std |
|---|---|---|---|
| Bengaluru | 518 | 4.617 | 4.621 |
| Delhi | 450 | 4.743 | 4.747 |
| Hyderabad | 426 | 4.929 | 4.935 |
| Mumbai | 525 | 4.811 | 4.815 |
| Pune | 473 | 5.479 | 5.471 |

| distance band | orders | RMSE | residual std |
|---|---|---|---|
| short (<=2.5 km) | 738 | 3.522 | 3.524 |
| medium (2.5-5 km) | 877 | 4.053 | 4.049 |
| long (>5 km) | 686 | 4.978 | 4.981 |
| distance missing | 91 | 13.792 | 13.838 |

The spread of errors grows with distance, so long orders should be shown as a wider time range.

A typical estimate is off by about 3.5 minutes.

Limitations: the least reliable segment is distance missing (RMSE 13.792 min). The data is synthetic, so real traffic, rider behaviour and kitchen delays are not represented.

## 8. Saved model

`models/eta_pipeline.joblib`, 3.4 KB, SHA-256 `0395699eca67411232ca5e273701d82fdb57f67b8c63ee8caa9af2de2e90f4ee`.

Never load a model file from an untrusted source: loading it can run arbitrary code.
