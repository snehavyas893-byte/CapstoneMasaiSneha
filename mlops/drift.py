"""Drift detection: two-sample KS test and Population Stability Index."""
import numpy as np
from scipy.stats import ks_2samp

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
NOT_MODEL_FEATURES = []       # nothing from the leakage register is excluded here: all six are model inputs
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]


def _psi_from_shares(expected, actual):
    expected, actual = np.where(expected == 0, 1e-4, expected), np.where(actual == 0, 1e-4, actual)
    return float(np.sum((actual - expected) * np.log(actual / expected)))


def psi_numeric(reference, current, bins=10):
    """Return (PSI, bins used). Bin edges are reference quantiles; duplicate edges are dropped."""
    ref, cur = np.asarray(reference, float), np.asarray(current, float)
    ref, cur = ref[~np.isnan(ref)], cur[~np.isnan(cur)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    used = len(edges) - 1
    if used <= 1:
        return 0.0, max(used, 1)                 # a single bin has PSI 0 by definition
    inner = edges[1:-1]                          # outer bins are open-ended so shifted values still count
    share = lambda x: np.bincount(np.searchsorted(inner, x, side="right"), minlength=used) / len(x)
    return _psi_from_shares(share(ref), share(cur)), used


def psi_weather(reference, current):
    label = lambda s: s.fillna("missing").to_numpy()
    share = lambda x: np.array([np.mean(x == c) for c in WEATHER_CATEGORIES])
    return _psi_from_shares(share(label(reference)), share(label(current)))


def flag(psi):
    return "no drift" if psi < 0.1 else "monitor" if psi <= 0.2 else "significant drift"


def drift_table(reference, current):
    rows = []
    for col in NUMERIC_INPUTS:
        ks = ks_2samp(reference[col].dropna(), current[col].dropna())
        psi, used = psi_numeric(reference[col], current[col])
        note = " (not a model feature)" if col in NOT_MODEL_FEATURES else ""
        rows.append((col + note, f"{ks.statistic:.4f}", f"{ks.pvalue:.3g}", used, f"{psi:.4f}", flag(psi)))
    psi = psi_weather(reference["weather"], current["weather"])
    rows.append(("weather (4 categories)", "n/a", "n/a", 4, f"{psi:.4f}", flag(psi)))
    return rows
