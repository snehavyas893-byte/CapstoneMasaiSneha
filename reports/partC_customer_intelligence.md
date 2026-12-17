# Part C: Customer intelligence

## 1. Segmentation

Four behaviour columns, standardised; K-Means with 10 initialisations and seed 42. The Dunn index is the smallest distance between points in different clusters divided by the largest distance between two points in one cluster.

| K | within-cluster SS | Dunn index |
|---|---|---|
| 2 | 3587.0 | 0.1740 |
| 3 | 900.6 | 0.3342 |
| 4 | 811.8 | 0.0108 |
| 5 | 741.8 | 0.0138 |
| 6 | 702.1 | 0.0282 |
| 7 | 667.2 | 0.0282 |

Chosen K = 3. The sum of squares bends most sharply at K = 3. The Dunn index is also highest at K = 3, so both columns agree.

## 2. Segment profiles and PCA

| segment | name | size | monthly_orders | avg_order_value_inr | promo_share | late_night_share | action |
|---|---|---|---|---|---|---|---|
| 0 | Premium late-night diners | 338 | 5.08 | 647.27 | 0.15 | 0.40 | Keep premium restaurants and enough riders available late at night. |
| 1 | Occasional budget customers | 842 | 3.06 | 280.62 | 0.10 | 0.05 | Send a low-value second-order nudge to raise monthly orders. |
| 2 | Frequent deal seekers | 620 | 9.01 | 421.31 | 0.45 | 0.10 | Offer a loyalty pass with a capped discount instead of open promo codes. |

| component | explained variance ratio |
|---|---|
| PC1 | 0.5341 |
| PC2 | 0.4046 |
| PC3 | 0.0337 |
| PC4 | 0.0276 |

Sum of ratios: 1.000000. Components needed for 95% of variance: 3.

| segment | PC1 | PC2 |
|---|---|---|
| 0 | 1.434 | 2.230 |
| 1 | -1.511 | 0.040 |
| 2 | 1.270 | -1.270 |

Limitation: PCA keeps directions of greatest variance using straight-line combinations, which need not be the directions that separate segments. Its components also mix the four behaviours, so they are harder to explain to a marketing team than the original columns.

## 3. Anomaly detection

120 injected anomalies; 120 of them are in the cleaned orders. Recall is measured against all injected ids.

| method | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| z-score (absolute z above 3) | 120 | 120 | 1.0000 | 1.0000 | 1.0000 |
| interquartile range | 156 | 120 | 0.7692 | 1.0000 | 0.8696 |
| isolation forest (0.01) | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |

## 4. Sensitivity and limits

| contamination | flagged | true positives | precision | recall | F1 |
|---|---|---|---|---|---|
| 0.005 | 60 | 60 | 1.0000 | 0.5000 | 0.6667 |
| 0.01 | 120 | 117 | 0.9750 | 0.9750 | 0.9750 |
| 0.02 | 240 | 120 | 0.5000 | 1.0000 | 0.6667 |

Deploy the z-score (absolute z above 3): it has the highest F1 (1.000). A z-score rule fails when values are strongly skewed, or when many extreme values inflate the mean and standard deviation and hide each other. Order value skew here is 10.6, so the data are strongly skewed. The z-score rule still reached precision 1.0000 and recall 1.0000, so masking is not a serious problem here.

## 5. Item-based recommender

Matrix: 2996 users by 80 restaurants, sparsity 0.9178.

Neighbour rule: restaurants the user rated in the training data with positive similarity to the target; keep at most 10 with the highest similarity, ties broken by smaller restaurant_id.

| predictor | test RMSE |
|---|---|
| global mean | 1.1751 |
| item-based | 1.0055 |

The item-based predictor is lower. With 91.8% of cells empty each user has few ratings, but using that user's own mean and similar restaurants still captures taste that one global average cannot.

Top 5 per user (similarities refitted on all ratings, rated restaurants excluded):

### User 1

| rank | restaurant_id | predicted rating |
|---|---|---|
| 1 | 71 | 2.4691 |
| 2 | 58 | 2.3439 |
| 3 | 56 | 2.2886 |
| 4 | 46 | 2.2824 |
| 5 | 6 | 2.2787 |

### User 2

| rank | restaurant_id | predicted rating |
|---|---|---|
| 1 | 42 | 4.7815 |
| 2 | 68 | 4.7236 |
| 3 | 10 | 4.6988 |
| 4 | 8 | 4.6801 |
| 5 | 59 | 4.6446 |

### User 3

| rank | restaurant_id | predicted rating |
|---|---|---|
| 1 | 1 | 4.0000 |
| 2 | 11 | 4.0000 |
| 3 | 12 | 4.0000 |
| 4 | 13 | 4.0000 |
| 5 | 14 | 4.0000 |
