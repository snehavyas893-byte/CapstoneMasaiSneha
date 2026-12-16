"""Part A: clean, split, impute, audit and test. Writes reports/partA_data_audit.md."""
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src.cleaning import (CITIES, assert_clean, clean_orders, flag_outliers,
                          impute_train_test, load_raw, log_row)

SEED = 42
np.random.seed(SEED)
WEATHERS = ["clear", "rain", "heavy_rain"]
report = ["# Part A: Data audit", ""]


def table(headers, rows):
    lines = ["| " + " | ".join(map(str, headers)) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return lines + [""]


def fmt_p(p):
    return f"{p:.3g}"


def decide(p):
    return "reject H0" if p < 0.05 else "fail to reject H0"


def test_block(title, h0, h1, stat_name, stat, p, sentence):
    return [f"### {title}", "", f"- H0: {h0}", f"- H1: {h1}", f"- Test statistic ({stat_name}): {stat:.4f}",
            f"- p-value: {fmt_p(p)}", "- Significance level: 0.05",
            f"- Decision: {decide(p)}. {sentence}", ""]


# ---- cleaning ----
raw = load_raw()
log = []
clean = clean_orders(raw, log)
assert_clean(clean)
print("cleaned rows:", len(clean))

# ---- split first, then learn everything from train ----
train, test = train_test_split(clean, test_size=0.2, random_state=SEED, stratify=clean["cancelled"])
train, test, (low, high) = flag_outliers(train, test)
log_row(log, "outlier flag (train + test)", pd.concat([train, test]))
train.to_csv("data/train.csv", index=False)
test.to_csv("data/test.csv", index=False)
train_i, test_i, fill = impute_train_test(train, test)
log_row(log, "imputation (train + test)", pd.concat([train_i, test_i]))
train_i.to_csv("data/train_imputed.csv", index=False)
test_i.to_csv("data/test_imputed.csv", index=False)

report += ["## Cleaning log", ""] + table(["step", "rows", "missing cells"], log)
report += ["Missing cells are counted over distance_km, prep_time_min, rider_load and weather.", "",
           "## Split, outliers and imputation", "",
           f"Stratified 80/20 split (seed 42): {len(train)} train rows, {len(test)} test rows. "
           "Every statistic below is learned from the training set only.", "",
           f"IQR fences for order_value_inr (training): {low:.2f} to {high:.2f}. Flagged rows are kept: "
           f"{int(train.is_value_outlier.sum())} in train, {int(test.is_value_outlier.sum())} in test.", ""]
report += table(["column", "fill value (from train)"], list(fill.items()))

# ---- merge ----
restaurants = pd.read_csv("data/restaurants.csv")
customers = pd.read_csv("data/customers.csv")
merged = train_i.merge(restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant")
merged = merged.merge(customers.drop(columns="city"), on="customer_id", how="left", indicator="_merge_customer")
assert (merged["_merge_restaurant"] != "left_only").all()
assert (merged["_merge_customer"] != "left_only").all()

by_cw = merged.groupby(["city", "weather"]).agg(
    mean_delivery=("delivery_time_min", "mean"), orders=("order_id", "count"),
    cancel_rate=("cancelled", "mean")).reset_index()
over60 = (merged.assign(over=merged.delivery_time_min > 60).groupby("city")["over"].mean() * 100)

report += ["## Merged tables", "", "Both left joins matched every row.", ""]
report += table(["city", "weather", "mean delivery (min)", "orders", "cancel rate"],
                [(r.city, r.weather, f"{r.mean_delivery:.2f}", r.orders, f"{r.cancel_rate:.4f}")
                 for r in by_cw.itertuples()])
report += table(["city", "% orders above 60 min"], [(c, f"{v:.2f}") for c, v in over60.items()])

# ---- NumPy recomputation (no loops over rows) ----
minutes = train_i["delivery_time_min"].to_numpy()
city = train_i["city"].to_numpy().astype(str)
weather = train_i["weather"].to_numpy().astype(str)
city_mask = city[:, None] == np.array(CITIES)[None, :]
weather_mask = weather[:, None] == np.array(WEATHERS)[None, :]
np_over60 = (city_mask & (minutes > 60)[:, None]).sum(axis=0) / city_mask.sum(axis=0) * 100
sums = (city_mask * minutes[:, None]).T @ weather_mask.astype(float)
counts = city_mask.T.astype(float) @ weather_mask.astype(float)
np_matrix = sums / counts
pd_matrix = by_cw.pivot(index="city", columns="weather", values="mean_delivery").loc[CITIES, WEATHERS].to_numpy()
diff_pct = np.abs(np_over60 - over60.loc[CITIES].to_numpy()).max()
diff_mat = np.abs(np_matrix - pd_matrix).max()
assert diff_pct < 1e-6 and diff_mat < 1e-6
print("max abs difference, over-60 %:", diff_pct, "| city-weather matrix:", diff_mat)
report += ["## NumPy check", "",
           f"Maximum absolute difference from pandas: {diff_pct:.2e} (percentage above 60), "
           f"{diff_mat:.2e} (5 by 3 matrix).", ""]

# ---- EDA (train only) ----
skew_rows = [(c, f"{stats.skew(train_i[c]):.3f}", f"{stats.skew(np.log(train_i[c])):.3f}")
             for c in ["delivery_time_min", "order_value_inr"]]
report += ["## Exploratory analysis", ""] + table(["column", "skew", "skew after log"], skew_rows)
features = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
corr = train_i[features].corrwith(train_i["delivery_time_min"])
top = corr.reindex(corr.abs().sort_values(ascending=False).index)[:3]
report += ["Top three numeric order-time features by absolute Pearson correlation with delivery_time_min:", ""]
report += table(["feature", "correlation"], [(f, f"{v:.3f}") for f, v in top.items()])

# data-quality counts, measured on the de-duplicated raw training orders and removed rows
dedup = raw.drop_duplicates()
impossible = int(((dedup["items"] == 0) | (dedup["distance_km"] < 0)).sum())
train_raw = dedup[dedup["order_id"].isin(train["order_id"])]
missing_rows = int((train[["distance_km", "prep_time_min", "rider_load", "weather"]].isna().any(axis=1)).sum())
inconsistent = ((~train_raw["city"].isin(CITIES))
                | train_raw["order_ts"].str.contains("/")
                | train_raw["order_value_inr"].astype(str).str.startswith("INR"))
late = int((~train["order_ts"].between("2026-01-01 00:00", "2026-04-30 23:59")).sum())
report += table(["dimension", "defect", "affected rows", "fixed by"], [
    ("accuracy", "items equal to 0 or negative distance (rows removed before the split)", impossible, "cleaning step 4"),
    ("completeness", "training rows with a missing value, including weather stored as text NA", missing_rows,
     "cleaning step 2 exposes NA; imputation fills"),
    ("consistency", "training rows with a city variant, day-first date or text order value",
     int(inconsistent.sum()), "cleaning steps 2 and 3"),
    ("timeliness", "timestamps outside 2026-01-01 to 2026-04-30" + (" (none found)" if late == 0 else ""),
     late, "checked by assertion after cleaning"),
])

# ---- hypothesis tests (imputed train) ----
report += ["## Hypothesis tests", ""]
clear = train_i.loc[train_i.weather == "clear", "delivery_time_min"]
rain = train_i.loc[train_i.weather == "rain", "delivery_time_min"]
normal = []
for name, group in [("clear", clear), ("rain", rain)]:
    w, p = stats.shapiro(group.sample(500, random_state=SEED))
    normal.append(p >= 0.05)
    report += test_block(f"1a. Shapiro-Wilk, {name} weather (500 rows)", "delivery time is normally distributed",
                         "delivery time is not normally distributed", "W", w, p,
                         f"Delivery times in {name} weather " +
                         ("look consistent with a normal curve." if p >= 0.05 else "do not follow a normal curve."))
if all(normal):
    name1, stat_name = "independent two-sample t-test (Welch)", "t"
    res = stats.ttest_ind(clear, rain, equal_var=False)
    why = "both samples passed the normality check"
    h0, h1 = "mean delivery time is equal in clear and rain", "mean delivery time differs"
else:
    name1, stat_name = "Mann-Whitney U test", "U"
    res = stats.mannwhitneyu(clear, rain, alternative="two-sided")
    why = "at least one sample failed the normality check"
    h0 = "delivery times in clear and rain come from the same distribution"
    h1 = "one group tends to have longer delivery times"
report += [f"The {name1} is used because {why}. Means: clear {clear.mean():.2f} min, rain {rain.mean():.2f} min.", ""]
report += test_block(f"1b. {name1}", h0, h1, stat_name, res.statistic, res.pvalue,
                     "Rain is associated with a different delivery time, so the estimate should account for weather."
                     if res.pvalue < 0.05 else "The data do not show that rain changes delivery time.")

groups = [train_i.loc[train_i.city == c, "delivery_time_min"] for c in CITIES]
if all(normal):
    name2, stat_name, res = "One-way ANOVA", "F", stats.f_oneway(*groups)
    h0, h1 = "all five city means are equal", "at least one city mean differs"
else:
    name2, stat_name, res = "Kruskal-Wallis test", "H", stats.kruskal(*groups)
    h0, h1 = "all five cities share one delivery-time distribution", "at least one city differs"
report += [f"The {name2} is chosen from the normality result in step 1.", ""]
report += test_block(f"2. {name2} across cities", h0, h1, stat_name, res.statistic, res.pvalue,
                     "At least one city differs, so operations should look at city-level causes."
                     if res.pvalue < 0.05 else
                     "No city difference is shown, so city-specific delivery promises are not justified by this data.")

observed = pd.crosstab(train_i.payment_mode, train_i.cancelled)
chi2, p, dof, expected = stats.chi2_contingency(observed)
report += test_block(f"3. Chi-square test of independence (dof {dof})", "payment_mode and cancelled are independent",
                     "they are associated", "chi-square", chi2, p,
                     "Cancellation rate differs by payment mode." if p < 0.05
                     else "No link between payment mode and cancellation is shown.")
report += ["Observed:", ""] + table(["payment_mode", "not cancelled", "cancelled"],
                                    [(m, *observed.loc[m]) for m in observed.index])
report += ["Expected:", ""] + table(["payment_mode", "not cancelled", "cancelled"],
                                    [(m, *[f"{v:.1f}" for v in row]) for m, row in zip(observed.index, expected)])
report += ["An association does not prove that payment mode causes cancellation: another factor, such as "
           "the kind of customer who picks that mode, could drive both.", ""]

x = train_i["delivery_time_min"]
mean, half = x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))
report += ["### 4. 95% confidence interval of mean delivery time", "",
           f"n = {len(x)}, mean = {mean:.3f}, s = {x.std(ddof=1):.3f}, interval = "
           f"{mean - half:.3f} to {mean + half:.3f} minutes.", "",
           "Interpretation: if we repeated the sampling many times and built an interval each time, "
           "about 95% of those intervals would contain the true mean.", "",
           "For test 1, a Type I error means concluding that rain and clear delivery times differ when they "
           "do not. A Type II error means missing a real difference between them.", ""]

with open("reports/partA_data_audit.md", "w") as f:
    f.write("\n".join(report))
print(f"train {len(train)} | test {len(test)} | outliers {int(train.is_value_outlier.sum())}/{int(test.is_value_outlier.sum())}")
print("report written: reports/partA_data_audit.md")
