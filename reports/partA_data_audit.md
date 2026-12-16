# Part A: Data audit

## Cleaning log

| step | rows | missing cells |
|---|---|---|
| raw | 12400 | 1245 |
| 1 remove duplicates | 12000 | 1200 |
| 2 standardise strings | 12000 | 1440 |
| 3 correct types | 12000 | 1440 |
| 4 remove impossible values | 11960 | 1437 |
| outlier flag (train + test) | 11960 | 1437 |
| imputation (train + test) | 11960 | 0 |

Missing cells are counted over distance_km, prep_time_min, rider_load and weather.

## Split, outliers and imputation

Stratified 80/20 split (seed 42): 9568 train rows, 2392 test rows. Every statistic below is learned from the training set only.

IQR fences for order_value_inr (training): -589.00 to 2059.00. Flagged rows are kept: 124 in train, 30 in test.

| column | fill value (from train) |
|---|---|
| distance_km | 3.56 |
| prep_time_min | 18.2 |
| rider_load | 2.0 |
| weather | clear |

## Merged tables

Both left joins matched every row.

| city | weather | mean delivery (min) | orders | cancel rate |
|---|---|---|---|---|
| Bengaluru | clear | 51.68 | 1332 | 0.0593 |
| Bengaluru | heavy_rain | 65.62 | 140 | 0.1643 |
| Bengaluru | rain | 57.99 | 420 | 0.0524 |
| Delhi | clear | 51.39 | 1304 | 0.0521 |
| Delhi | heavy_rain | 64.71 | 149 | 0.1342 |
| Delhi | rain | 57.21 | 409 | 0.0465 |
| Hyderabad | clear | 51.42 | 1249 | 0.0568 |
| Hyderabad | heavy_rain | 65.84 | 119 | 0.1176 |
| Hyderabad | rain | 56.65 | 365 | 0.0630 |
| Mumbai | clear | 51.50 | 1502 | 0.0732 |
| Mumbai | heavy_rain | 64.61 | 186 | 0.1344 |
| Mumbai | rain | 58.15 | 431 | 0.0742 |
| Pune | clear | 51.62 | 1372 | 0.0510 |
| Pune | heavy_rain | 67.69 | 162 | 0.1605 |
| Pune | rain | 57.22 | 428 | 0.0561 |

| city | % orders above 60 min |
|---|---|
| Bengaluru | 30.29 |
| Delhi | 30.72 |
| Hyderabad | 29.20 |
| Mumbai | 30.11 |
| Pune | 30.02 |

## NumPy check

Maximum absolute difference from pandas: 0.00e+00 (percentage above 60), 1.07e-13 (5 by 3 matrix).

## Exploratory analysis

| column | skew | skew after log |
|---|---|---|
| delivery_time_min | 0.717 | -0.089 |
| order_value_inr | 10.576 | 0.667 |

Top three numeric order-time features by absolute Pearson correlation with delivery_time_min:

| feature | correlation |
|---|---|
| distance_km | 0.782 |
| prep_time_min | 0.370 |
| rider_load | 0.191 |

| dimension | defect | affected rows | fixed by |
|---|---|---|---|
| accuracy | items equal to 0 or negative distance (rows removed before the split) | 40 | cleaning step 4 |
| completeness | training rows with a missing value, including weather stored as text NA | 1101 | cleaning step 2 exposes NA; imputation fills |
| consistency | training rows with a city variant, day-first date or text order value | 3550 | cleaning steps 2 and 3 |
| timeliness | timestamps outside 2026-01-01 to 2026-04-30 (none found) | 0 | checked by assertion after cleaning |

## Hypothesis tests

### 1a. Shapiro-Wilk, clear weather (500 rows)

- H0: delivery time is normally distributed
- H1: delivery time is not normally distributed
- Test statistic (W): 0.9658
- p-value: 2.17e-09
- Significance level: 0.05
- Decision: reject H0. Delivery times in clear weather do not follow a normal curve.

### 1a. Shapiro-Wilk, rain weather (500 rows)

- H0: delivery time is normally distributed
- H1: delivery time is not normally distributed
- Test statistic (W): 0.9823
- p-value: 9.23e-06
- Significance level: 0.05
- Decision: reject H0. Delivery times in rain weather do not follow a normal curve.

The Mann-Whitney U test is used because at least one sample failed the normality check. Means: clear 51.52 min, rain 57.47 min.

### 1b. Mann-Whitney U test

- H0: delivery times in clear and rain come from the same distribution
- H1: one group tends to have longer delivery times
- Test statistic (U): 5216525.0000
- p-value: 3.27e-65
- Significance level: 0.05
- Decision: reject H0. Rain is associated with a different delivery time, so the estimate should account for weather.

The Kruskal-Wallis test is chosen from the normality result in step 1.

### 2. Kruskal-Wallis test across cities

- H0: all five cities share one delivery-time distribution
- H1: at least one city differs
- Test statistic (H): 2.9936
- p-value: 0.559
- Significance level: 0.05
- Decision: fail to reject H0. No city difference is shown, so city-specific delivery promises are not justified by this data.

### 3. Chi-square test of independence (dof 3)

- H0: payment_mode and cancelled are independent
- H1: they are associated
- Test statistic (chi-square): 182.2249
- p-value: 2.92e-39
- Significance level: 0.05
- Decision: reject H0. Cancellation rate differs by payment mode.

Observed:

| payment_mode | not cancelled | cancelled |
|---|---|---|
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

Expected:

| payment_mode | not cancelled | cancelled |
|---|---|---|
| card | 1810.3 | 126.7 |
| cod | 1701.9 | 119.1 |
| upi | 4577.5 | 320.5 |
| wallet | 852.3 | 59.7 |

An association does not prove that payment mode causes cancellation: another factor, such as the kind of customer who picks that mode, could drive both.

### 4. 95% confidence interval of mean delivery time

n = 9568, mean = 53.917, s = 14.557, interval = 53.625 to 54.208 minutes.

Interpretation: if we repeated the sampling many times and built an interval each time, about 95% of those intervals would contain the true mean.

For test 1, a Type I error means concluding that rain and clear delivery times differ when they do not. A Type II error means missing a real difference between them.
