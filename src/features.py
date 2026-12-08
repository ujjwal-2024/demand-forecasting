"""Step 3 - Cleaning and feature engineering.

All lag / rolling features use only past data (shift before rolling), so there is no leakage.
"""
import numpy as np
import pandas as pd

KEYS = ["store", "item"]
LAGS = [7, 14, 28]
CALENDAR = ["dayofweek", "month", "day", "dayofyear", "weekofyear", "is_weekend"]
LAG_FEATURES = [f"lag_{l}" for l in LAGS] + ["roll_mean_7", "roll_mean_28", "roll_std_7"]
FEATURES = KEYS + CALENDAR + LAG_FEATURES
MIN_HISTORY = 29  # days of history needed to compute every feature


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Parse dates, drop duplicates, null out negative sales, interpolate gaps per series."""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop_duplicates(subset=["date"] + KEYS).sort_values(KEYS + ["date"])
    df.loc[df["sales"] < 0, "sales"] = np.nan
    df["sales"] = df.groupby(KEYS)["sales"].transform(
        lambda s: s.interpolate(limit_direction="both")
    )
    return df.reset_index(drop=True)


def build_features(df: pd.DataFrame, dropna: bool = True) -> pd.DataFrame:
    """Add calendar, lag and rolling features. Input needs: date, store, item, sales."""
    df = df.sort_values(KEYS + ["date"]).reset_index(drop=True)
    d = df["date"].dt
    df["dayofweek"] = d.dayofweek
    df["month"] = d.month
    df["day"] = d.day
    df["dayofyear"] = d.dayofyear
    df["weekofyear"] = d.isocalendar().week.astype(int).to_numpy()
    df["is_weekend"] = (df["dayofweek"] >= 5).astype(int)

    g = df.groupby(KEYS)["sales"]
    for lag in LAGS:
        df[f"lag_{lag}"] = g.shift(lag)
    df["roll_mean_7"] = g.transform(lambda s: s.shift(1).rolling(7).mean())
    df["roll_mean_28"] = g.transform(lambda s: s.shift(1).rolling(28).mean())
    df["roll_std_7"] = g.transform(lambda s: s.shift(1).rolling(7).std())

    if dropna:
        df = df.dropna(subset=LAG_FEATURES + ["sales"]).reset_index(drop=True)
    return df
