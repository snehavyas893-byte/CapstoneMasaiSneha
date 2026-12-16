# Part B Stage 2: Cancellation-risk classifier

## 9. Framing and imbalance

Positive class: the order is cancelled (`cancelled` = 1).

| set | not cancelled | cancelled |
|---|---|---|
| train | 8942 | 626 |
| test | 2235 | 157 |

A 'never cancelled' dummy scores 0.9344 accuracy. A no-skill classifier has PR AUC 0.0656, the positive rate.

Accuracy is high even when no cancellation is caught, and ROC-AUC can look good because the many true negatives keep the false-positive rate low. Precision-recall AUC looks only at how well the rare cancellations are found and how often a flag is right.

## 10. Leakage audit

With refund_issued and delivery_time_min as features, test ROC-AUC is 0.9978. Both are known only after the order outcome, so neither exists at order time. They are removed from here on.

| column | used? | reason |
|---|---|---|
| refund_issued | no | recorded after the outcome; almost gives away the answer |
| delivery_time_min | no | known only after delivery |
| prep_time_min | yes | assumption: the kitchen's estimate is available at order time |
| rider_load | yes | assumption: a rider is assigned when the risk is scored |

## 11. Logistic regression at threshold 0.5

### Default

|  | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 | 2227 | 8 |
| actual 1 | 144 | 13 |

Precision 0.6190, recall 0.0828, F1 0.1461. Hand calculations match the library.

### Class weighted

|  | predicted 0 | predicted 1 |
|---|---|---|
| actual 0 | 1652 | 583 |
| actual 1 | 42 | 115 |

Precision 0.1648, recall 0.7325, F1 0.2690. Hand calculations match the library.

Class prediction versus probability, default model:

| order_id | predicted class | probability of cancellation |
|---|---|---|
| 100376 | 0 | 0.0192 |
| 105045 | 0 | 0.1943 |
| 105272 | 0 | 0.0118 |
| 104708 | 0 | 0.0072 |
| 101619 | 1 | 0.5340 |

## 12. Five approaches (stratified 5-fold CV on training data)

| approach | precision | recall | F1 | PR AUC | ROC-AUC | PR AUC std |
|---|---|---|---|---|---|---|
| (a) logistic, default | 0.5077 | 0.0543 | 0.0974 | 0.2617 | 0.7791 | 0.0332 |
| (b) logistic, class weights | 0.1528 | 0.6838 | 0.2497 | 0.2513 | 0.7765 | 0.0311 |
| (c) logistic + SMOTE in folds | 0.1537 | 0.6886 | 0.2512 | 0.2535 | 0.7751 | 0.0305 |
| (d) random forest, class weights | 0.2066 | 0.5160 | 0.2946 | 0.2459 | 0.7689 | 0.0279 |
| (e) XGBoost, scale_pos_weight | 0.1617 | 0.6486 | 0.2585 | 0.2612 | 0.7802 | 0.0255 |

SMOTE sits inside an imbalanced-learn pipeline, so only training folds are oversampled.

Chosen by mean PR AUC: **(a) logistic, default**. The gap to (e) XGBoost, scale_pos_weight is smaller than one fold standard deviation, so this is a near-tie.

## 13. Decision tree and pruning

| tree | train PR AUC | test PR AUC | gap |
|---|---|---|---|
| unlimited | 1.0000 | 0.0777 | 0.9223 |
| pruned (depth 4, leaf 50) | 0.2033 | 0.2041 | -0.0008 |

Root Gini by hand: 0.1222916096; library: 0.1222916096.

```
|--- num__distance_km <= 8.27
|   |--- cat__payment_mode_cod <= 0.50
|   |   |--- num__order_value_inr <= 1073.50
|   |   |   |--- num__rider_load <= 2.50
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  2.50
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  1073.50
|   |   |   |--- num__rider_load <= 3.50
|   |   |   |   |--- class: 0
|   |   |   |--- num__rider_load >  3.50
|   |   |   |   |--- class: 0
|   |--- cat__payment_mode_cod >  0.50
|   |   |--- num__rider_load <= 4.50
|   |   |   |--- num__order_value_inr <= 1150.00
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  1150.00
|   |   |   |   |--- class: 0
|   |   |--- num__rider_load >  4.50
|   |   |   |--- class: 0
|--- num__distance_km >  8.27
|   |--- num__rider_load <= 2.50
|   |   |--- cat__payment_mode_cod <= 0.50
|   |   |   |--- num__order_value_inr <= 1013.50
|   |   |   |   |--- class: 0
|   |   |   |--- num__order_value_inr >  1013.50
|   |   |   |   |--- class: 0
|   |   |--- cat__payment_mode_cod >  0.50
|   |   |   |--- class: 0
|   |--- num__rider_load >  2.50
|   |   |--- num__order_value_inr <= 580.50
|   |   |   |--- num__avg_prep_min <= 18.45
|   |   |   |   |--- class: 0
|   |   |   |--- num__avg_prep_min >  18.45
|   |   |   |   |--- class: 0
|   |   |--- num__order_value_inr >  580.50
|   |   |   |--- num__hour <= 14.50
|   |   |   |   |--- class: 0
|   |   |   |--- num__hour >  14.50
|   |   |   |   |--- class: 0

```

## 14. Threshold chosen by business cost

A missed cancellation costs INR 120; a needless call costs INR 15. The threshold with the lowest out-of-fold cost on training data is **0.10** (INR 5652 per 1,000 orders).

| threshold | OOF cost per 1,000 (INR) |
|---|---|
| 0.05 | 6893 |
| 0.06 | 6352 |
| 0.07 | 6064 |
| 0.08 | 5868 |
| 0.09 | 5689 |
| 0.10 | 5652 |
| 0.11 | 5739 |
| 0.12 | 5700 |
| 0.13 | 5714 |
| 0.14 | 5791 |
| 0.15 | 5871 |
| 0.16 | 5920 |
| 0.17 | 5935 |
| 0.18 | 6026 |
| 0.19 | 6117 |
| 0.20 | 6214 |
| 0.21 | 6302 |
| 0.22 | 6352 |
| 0.23 | 6417 |
| 0.24 | 6404 |
| 0.25 | 6436 |
| 0.26 | 6486 |
| 0.27 | 6559 |
| 0.28 | 6621 |
| 0.29 | 6628 |
| 0.30 | 6660 |
| 0.31 | 6744 |
| 0.32 | 6749 |
| 0.33 | 6807 |
| 0.34 | 6898 |
| 0.35 | 6962 |
| 0.36 | 7025 |
| 0.37 | 7083 |
| 0.38 | 7122 |
| 0.39 | 7165 |
| 0.40 | 7183 |
| 0.41 | 7204 |
| 0.42 | 7244 |
| 0.43 | 7260 |
| 0.44 | 7302 |
| 0.45 | 7321 |
| 0.46 | 7345 |
| 0.47 | 7365 |
| 0.48 | 7400 |
| 0.49 | 7450 |
| 0.50 | 7483 |
| 0.51 | 7528 |
| 0.52 | 7577 |
| 0.53 | 7599 |
| 0.54 | 7619 |
| 0.55 | 7613 |
| 0.56 | 7647 |
| 0.57 | 7683 |
| 0.58 | 7676 |
| 0.59 | 7699 |
| 0.60 | 7719 |
| 0.61 | 7719 |
| 0.62 | 7727 |
| 0.63 | 7752 |
| 0.64 | 7752 |
| 0.65 | 7763 |
| 0.66 | 7788 |
| 0.67 | 7799 |
| 0.68 | 7796 |
| 0.69 | 7795 |
| 0.70 | 7795 |
| 0.71 | 7795 |
| 0.72 | 7795 |
| 0.73 | 7807 |
| 0.74 | 7807 |
| 0.75 | 7807 |
| 0.76 | 7807 |
| 0.77 | 7807 |
| 0.78 | 7806 |
| 0.79 | 7817 |
| 0.80 | 7815 |
| 0.81 | 7815 |
| 0.82 | 7815 |
| 0.83 | 7815 |
| 0.84 | 7815 |
| 0.85 | 7814 |
| 0.86 | 7814 |
| 0.87 | 7814 |
| 0.88 | 7826 |
| 0.89 | 7826 |
| 0.90 | 7826 |
| 0.91 | 7851 |
| 0.92 | 7851 |
| 0.93 | 7851 |
| 0.94 | 7851 |
| 0.95 | 7851 |

Test set results:

| threshold | cost per 1,000 (INR) | recall | precision | TN | FP | FN | TP |
|---|---|---|---|---|---|---|---|
| 0.10 | 5474 | 0.5796 | 0.2087 | 1890 | 345 | 66 | 91 |
| 0.50 | 7274 | 0.0828 | 0.6190 | 2227 | 8 | 144 | 13 |

## 15. SHAP explanation (XGBoost)

SHAP needs a tree model, so the XGBoost candidate is explained here.

Values are in log-odds: positive raises the risk.

| rank | feature | mean absolute SHAP |
|---|---|---|
| 1 | rider_load | 0.4123 |
| 2 | distance_km | 0.3937 |
| 3 | payment_mode_cod | 0.3788 |
| 4 | order_value_inr | 0.3711 |
| 5 | promo_used | 0.2033 |

### Order 107570 (highest risk)

Base value 0.0004; raw output 2.6690; base plus SHAP sum 2.6690.

| feature | contribution |
|---|---|
| distance_km | +0.7013 |
| weather_heavy_rain | +0.6485 |
| payment_mode_cod | +0.4936 |

In plain words: this is the highest risk order, and the biggest reasons are that distance_km = 10.66 raises the risk; weather = heavy_rain raises the risk; payment_mode = cod raises the risk.

### Order 106702 (median risk)

Base value 0.0004; raw output -0.7400; base plus SHAP sum -0.7400.

| feature | contribution |
|---|---|
| payment_mode_cod | +0.5379 |
| rider_load | -0.4746 |
| avg_prep_min | -0.4511 |

In plain words: this is the median risk order, and the biggest reasons are that payment_mode = cod raises the risk; rider_load = 1.0 lowers the risk; avg_prep_min = 28.1 lowers the risk.

### Order 104266 (lowest risk)

Base value 0.0004; raw output -3.3325; base plus SHAP sum -3.3325.

| feature | contribution |
|---|---|
| rider_load | -1.0162 |
| promo_used | -0.6942 |
| distance_km | -0.4041 |

In plain words: this is the lowest risk order, and the biggest reasons are that rider_load = 0.0 lowers the risk; promo_used = 1 lowers the risk; distance_km = missing lowers the risk.

## 16. Saved model

`models/cancel_pipeline.joblib` (3.5 KB), threshold in `models/cancel_threshold.json`.
