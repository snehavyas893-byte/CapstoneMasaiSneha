"""Feature engineering shared by training and serving."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RESTAURANTS_PATH = Path(__file__).resolve().parents[1] / "data" / "restaurants.csv"
NUMERIC = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used",
           "rating", "avg_prep_min", "price_tier", "hour", "is_peak", "hour_sin", "hour_cos",
           "restaurant_freq", "distance_x_rain"]
CATEGORICAL = ["city", "weather", "payment_mode", "cuisine", "distance_band"]


def build_features(df, freq_counts):
    """Turn raw order columns into model features. Anything not listed is dropped."""
    out = df.merge(pd.read_csv(RESTAURANTS_PATH), on="restaurant_id", how="left")
    hour = pd.to_datetime(out["order_ts"], format="ISO8601").dt.hour
    out["hour"] = hour
    out["is_peak"] = hour.between(19, 21).astype(int)
    out["hour_sin"] = np.sin(2 * np.pi * hour / 24)
    out["hour_cos"] = np.cos(2 * np.pi * hour / 24)
    out["restaurant_freq"] = out["restaurant_id"].map(freq_counts).fillna(0)
    rainy = out["weather"].isin(["rain", "heavy_rain"]).astype(int)
    out["distance_x_rain"] = out["distance_km"] * rainy          # interaction feature
    band = pd.cut(out["distance_km"], [0, 2.5, 5, np.inf], labels=["short", "medium", "long"])
    out["distance_band"] = band.astype(object).where(band.notna(), np.nan)  # binned feature
    out["weather"] = out["weather"].astype(object)
    return out[NUMERIC + CATEGORICAL]


def eta_validation_split(train):
    """The one ETA validation split, reused everywhere."""
    return train_test_split(train, test_size=0.2, random_state=42)


def make_pipeline(model, freq_counts, linear):
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(drop="first" if linear else None, handle_unknown="ignore",
                                 sparse_output=False)),
    ])
    prep = ColumnTransformer([("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)])
    features = FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})
    return Pipeline([("features", features), ("prep", prep), ("model", model)])
