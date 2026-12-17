"""Part C: segmentation, anomaly detection and item-based recommendation."""
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import skew
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

SEED = 42
np.random.seed(SEED)
report = ["# Part C: Customer intelligence", ""]


def table(headers, rows):
    lines = ["| " + " | ".join(map(str, headers)) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(map(str, r)) + " |" for r in rows]
    return lines + [""]


# ---- 1. segmentation ----
COLS = ["monthly_orders", "avg_order_value_inr", "promo_share", "late_night_share"]
customers = pd.read_csv("data/customers.csv")
z = StandardScaler().fit_transform(customers[COLS])
distances = cdist(z, z)


def dunn(labels):
    same = labels[:, None] == labels[None, :]
    return distances[~same].min() / distances[same].max()


results = {}
for k in range(2, 8):
    km = KMeans(n_clusters=k, n_init=10, random_state=SEED).fit(z)
    results[k] = (km, km.inertia_, dunn(km.labels_))
    print(f"K={k}: WCSS {km.inertia_:.1f} Dunn {km.inertia_ and results[k][2]:.4f}")
# elbow: the K where the improvement drops off most sharply
elbow = max(range(3, 7), key=lambda k: (results[k - 1][1] - results[k][1]) - (results[k][1] - results[k + 1][1]))
best_dunn = max(results, key=lambda k: results[k][2])
chosen = elbow
model = results[chosen][0]
print(f"elbow K={elbow} | highest Dunn K={best_dunn} | chosen K={chosen}")
report += ["## 1. Segmentation", "",
           "Four behaviour columns, standardised; K-Means with 10 initialisations and seed 42. The Dunn index is "
           "the smallest distance between points in different clusters divided by the largest distance between "
           "two points in one cluster.", ""]
report += table(["K", "within-cluster SS", "Dunn index"],
                [(k, f"{w:.1f}", f"{d:.4f}") for k, (_, w, d) in results.items()])
report += [f"Chosen K = {chosen}. The sum of squares bends most sharply at K = {elbow}. "
           + (f"The Dunn index is also highest at K = {best_dunn}, so both columns agree."
              if best_dunn == chosen else
              f"The Dunn index is highest at K = {best_dunn}; at K = {chosen} it is {results[chosen][2]:.4f}. "
              f"The elbow is preferred because it keeps distinct, usable groups."), ""]

# ---- 2. profiles and PCA ----
customers["segment"] = model.labels_
means = customers.groupby("segment")[COLS].mean()
sizes = customers["segment"].value_counts()
deal = means["promo_share"].idxmax()
premium = means["avg_order_value_inr"].idxmax()


def describe(s):
    if s == deal:
        return "Frequent deal seekers", "Offer a loyalty pass with a capped discount instead of open promo codes."
    if s == premium:
        return "Premium late-night diners", "Keep premium restaurants and enough riders available late at night."
    return "Occasional budget customers", "Send a low-value second-order nudge to raise monthly orders."


report += ["## 2. Segment profiles and PCA", ""]
report += table(["segment", "name", "size", *COLS, "action"],
                [(s, describe(s)[0], sizes[s], *[f"{means.loc[s, c]:.2f}" for c in COLS], describe(s)[1])
                 for s in means.index])
pca = PCA().fit(z)
ratio = pca.explained_variance_ratio_
assert abs(ratio.sum() - 1) < 1e-6
needed = int(np.argmax(np.cumsum(ratio) >= 0.95) + 1)
centres = pca.transform(model.cluster_centers_)[:, :2]
report += table(["component", "explained variance ratio"],
                [(f"PC{i + 1}", f"{v:.4f}") for i, v in enumerate(ratio)])
report += [f"Sum of ratios: {ratio.sum():.6f}. Components needed for 95% of variance: {needed}.", ""]
report += table(["segment", "PC1", "PC2"], [(s, f"{a:.3f}", f"{b:.3f}") for s, (a, b) in enumerate(centres)])
report += ["Limitation: PCA keeps directions of greatest variance using straight-line combinations, which need "
           "not be the directions that separate segments. Its components also mix the four behaviours, so they "
           "are harder to explain to a marketing team than the original columns.", ""]

# ---- 3 and 4. anomalies ----
orders = pd.concat([pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")], ignore_index=True)
features = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load"]
x = orders[features].fillna(orders[features].median())
truth_ids = set(pd.read_csv("data/anomaly_truth.csv")["order_id"])
truth = orders["order_id"].isin(truth_ids).to_numpy()


def score(flag):
    tp = int((flag & truth).sum())
    precision = tp / flag.sum() if flag.sum() else 0.0
    recall = tp / len(truth_ids)
    f1 = 2 * precision * recall / (precision + recall) if tp else 0.0
    return (int(flag.sum()), tp, f"{precision:.4f}", f"{recall:.4f}", f"{f1:.4f}"), f1


value = x["order_value_inr"]
q1, q3 = value.quantile([0.25, 0.75])


def forest(contamination):
    return IsolationForest(contamination=contamination, random_state=SEED).fit_predict(x) == -1


methods = {
    "z-score (absolute z above 3)": ((value - value.mean()) / value.std()).abs().to_numpy() > 3,
    "interquartile range": ((value < q1 - 1.5 * (q3 - q1)) | (value > q3 + 1.5 * (q3 - q1))).to_numpy(),
    "isolation forest (0.01)": forest(0.01),
}
scored = {name: score(flag) for name, flag in methods.items()}
headers = ["flagged", "true positives", "precision", "recall", "F1"]
report += ["## 3. Anomaly detection", "",
           f"{len(truth_ids)} injected anomalies; {int(truth.sum())} of them are in the cleaned orders. "
           "Recall is measured against all injected ids.", ""]
report += table(["method", *headers], [(n, *row) for n, (row, _) in scored.items()])
sens = {c: score(forest(c)) for c in [0.005, 0.01, 0.02]}
report += ["## 4. Sensitivity and limits", ""]
report += table(["contamination", *headers], [(c, *row) for c, (row, _) in sens.items()])
candidates = {**{n: f for n, (_, f) in scored.items()},
              **{f"isolation forest ({c})": f for c, (_, f) in sens.items()}}
deploy = max(candidates, key=candidates.get)
value_skew = skew(pd.read_csv("data/train_imputed.csv")["order_value_inr"])
z_row = scored["z-score (absolute z above 3)"][0]
advice = (f"Deploy the {deploy}: it has the highest F1 ({candidates[deploy]:.3f}). A z-score rule fails when "
          "values are strongly skewed, or when many extreme values inflate the mean and standard deviation and "
          f"hide each other. Order value skew here is {value_skew:.1f}, so the data are strongly skewed. The "
          f"z-score rule still reached precision {z_row[2]} and recall {z_row[3]}, "
          + ("so masking is not a serious problem here." if float(z_row[3]) > 0.9
             else "so it is missing anomalies here."))
assert len(advice.split()) <= 120
report += [advice, ""]
for n, (row, _) in scored.items():
    print(n, row)
print("deploy:", deploy)

# ---- 5. item-based collaborative filtering ----
ratings = pd.read_csv("data/interactions.csv")
items = np.sort(ratings["restaurant_id"].unique())
users = np.sort(ratings["user_id"].unique())
sparsity = 1 - len(ratings) / (len(users) * len(items))


def fit(frame):
    matrix = frame.pivot(index="user_id", columns="restaurant_id", values="rating").reindex(
        index=users, columns=items)
    user_mean = matrix.mean(axis=1)
    centred = matrix.sub(user_mean, axis=0).fillna(0).to_numpy()
    norms = np.linalg.norm(centred, axis=0)
    norms[norms == 0] = 1
    similarity = (centred.T @ centred) / np.outer(norms, norms)
    return matrix.notna().to_numpy(), centred, user_mean.to_numpy(), similarity


def predict(u, i, rated, centred, user_mean, similarity, global_mean):
    """u and i are row and column positions; columns are in restaurant_id order."""
    if np.isnan(user_mean[u]):
        return global_mean
    near = np.flatnonzero(rated[u] & (similarity[i] > 0))
    if near.size == 0:
        return user_mean[u]
    near = near[np.lexsort((near, -similarity[i, near]))][:10]   # ties: smaller restaurant_id
    weights = similarity[i, near]
    return user_mean[u] + (weights @ centred[u, near]) / np.abs(weights).sum()


user_pos = {u: n for n, u in enumerate(users)}
item_pos = {i: n for n, i in enumerate(items)}
train_r, test_r = train_test_split(ratings, test_size=0.2, random_state=SEED)
global_mean = train_r["rating"].mean()
parts = fit(train_r)
predicted = np.array([predict(user_pos[u], item_pos[i], *parts, global_mean)
                      for u, i in zip(test_r.user_id, test_r.restaurant_id)])
rmse_global = np.sqrt(np.mean((test_r.rating - global_mean) ** 2))
rmse_item = np.sqrt(np.mean((test_r.rating - predicted) ** 2))
assert rmse_item < rmse_global
print(f"sparsity {sparsity:.4f} | RMSE global {rmse_global:.4f} item-based {rmse_item:.4f}")
report += ["## 5. Item-based recommender", "",
           f"Matrix: {len(users)} users by {len(items)} restaurants, sparsity {sparsity:.4f}.", "",
           "Neighbour rule: restaurants the user rated in the training data with positive similarity to the "
           "target; keep at most 10 with the highest similarity, ties broken by smaller restaurant_id.", ""]
report += table(["predictor", "test RMSE"], [("global mean", f"{rmse_global:.4f}"), ("item-based", f"{rmse_item:.4f}")])
report += [f"The item-based predictor is lower. With {sparsity:.1%} of cells empty each user has few ratings, "
           "but using that user's own mean and similar restaurants still captures taste that one global "
           "average cannot.", "", "Top 5 per user (similarities refitted on all ratings, rated restaurants excluded):", ""]
full = fit(ratings)
overall = ratings["rating"].mean()
for user in [1, 2, 3]:
    u = user_pos[user]
    options = [(round(float(predict(u, n, *full, overall)), 6), int(items[n]))
               for n in range(len(items)) if not full[0][u, n]]
    top = sorted(options, key=lambda t: (-t[0], t[1]))[:5]
    print(f"user {user}: {[i for _, i in top]}")
    report += [f"### User {user}", ""] + table(["rank", "restaurant_id", "predicted rating"],
                                              [(r + 1, i, f"{p:.4f}") for r, (p, i) in enumerate(top)])
with open("reports/partC_customer_intelligence.md", "w") as f:
    f.write("\n".join(report))
print("report written: reports/partC_customer_intelligence.md")
