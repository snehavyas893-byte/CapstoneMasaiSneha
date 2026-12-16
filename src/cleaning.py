"""Part A: cleaning, outlier flags and imputation."""
import pandas as pd

MISSING_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_IMPUTE = ["distance_km", "prep_time_min", "rider_load"]
CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]


def load_raw(path="data/orders.csv"):
    # keep "NA" as text until cleaning step 2; empty cells still load as missing
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def log_row(log, step, df):
    log.append((step, len(df), int(df[MISSING_COLS].isna().sum().sum())))


def clean_orders(df, log=None):
    """Apply the four cleaning steps in order; append (step, rows, missing) to log."""
    log = [] if log is None else log
    log_row(log, "raw", df)

    # 1. exact duplicates
    df = df.drop_duplicates(keep="first").copy()
    log_row(log, "1 remove duplicates", df)

    # 2. strings
    for col in ["city", "weather", "payment_mode"]:
        df[col] = df[col].str.strip()
    df["city"] = df["city"].str.title().replace({"Bangalore": "Bengaluru"})
    df["weather"] = df["weather"].mask(df["weather"] == "NA")
    log_row(log, "2 standardise strings", df)

    # 3. types: each date format gets its own explicit format string
    value = df["order_value_inr"].astype(str).str.replace(r"INR|,|\s", "", regex=True)
    df["order_value_inr"] = value.astype(float)
    text = df["order_ts"].str.strip()
    year_first = text.str.match(r"^\d{4}-")
    parsed = pd.Series(pd.NaT, index=df.index, dtype="datetime64[ns]")
    parsed[year_first] = pd.to_datetime(text[year_first], format="%Y-%m-%d %H:%M")
    parsed[~year_first] = pd.to_datetime(text[~year_first], format="%d/%m/%Y %H:%M")
    df["order_ts"] = parsed
    log_row(log, "3 correct types", df)

    # 4. impossible values (missing distance is kept)
    bad = (df["items"] == 0) | (df["distance_km"] < 0)
    df = df[~bad].reset_index(drop=True)
    log_row(log, "4 remove impossible values", df)
    return df


def assert_clean(df):
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"]) == set(CITIES), f"unexpected cities: {set(df['city'])}"
    assert (df["items"].dropna() >= 1).all(), "items below 1"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance"
    assert df["order_ts"].notna().all(), "unparsed timestamp"
    assert df["order_ts"].between("2026-01-01 00:00", "2026-04-30 23:59").all(), "timestamp outside window"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order value not numeric"


def flag_outliers(train, test):
    """IQR fences learned on train only; rows are flagged, never removed."""
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    low, high = q1 - 1.5 * (q3 - q1), q3 + 1.5 * (q3 - q1)
    out = []
    for frame in (train, test):
        frame = frame.copy()
        frame["is_value_outlier"] = (~frame["order_value_inr"].between(low, high)).astype(int)
        out.append(frame)
    return out[0], out[1], (low, high)


def impute_train_test(train, test):
    """Medians and weather mode learned on train only, applied to both sets."""
    fill = {col: train[col].median() for col in NUMERIC_IMPUTE}
    fill["weather"] = train["weather"].mode()[0]
    train_i, test_i = train.fillna(fill), test.fillna(fill)
    assert train_i.isna().sum().sum() == 0, "missing values left in train"
    assert test_i.isna().sum().sum() == 0, "missing values left in test"
    return train_i, test_i, fill
