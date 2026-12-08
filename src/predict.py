"""Step 6 - Load the model and produce recursive multi-day forecasts."""
import json
from functools import lru_cache
from pathlib import Path

import joblib
import pandas as pd

from src.features import FEATURES, KEYS, MIN_HISTORY, build_features
from src.inventory import assess

MODEL_DIR = Path("models")
HISTORY_PATH = Path("data/processed/sales_clean.csv")
STOCK_PATH = Path("data/raw/stock.csv")
Z_95 = 1.96  # forecast band


@lru_cache(maxsize=1)
def load_model():
    return joblib.load(MODEL_DIR / "model.joblib")


@lru_cache(maxsize=1)
def load_history() -> pd.DataFrame:
    return pd.read_csv(HISTORY_PATH, parse_dates=["date"])


@lru_cache(maxsize=1)
def load_sigma() -> pd.DataFrame:
    return pd.read_csv(MODEL_DIR / "error_std.csv")


def load_meta() -> dict:
    return json.loads((MODEL_DIR / "meta.json").read_text())


def get_sigma(store: int, item: int) -> float:
    s = load_sigma()
    row = s[(s["store"] == store) & (s["item"] == item)]
    return float(row["sigma"].iloc[0]) if len(row) else float(s["sigma"].mean())


def forecast(store: int, item: int, horizon: int = 14) -> pd.DataFrame:
    """Forecast daily demand. Each prediction is fed back in as history (recursive)."""
    hist = load_history()
    series = hist[(hist["store"] == store) & (hist["item"] == item)].sort_values("date")
    if len(series) < MIN_HISTORY:
        raise ValueError(f"No (or too little) history for store={store}, item={item}")

    model = load_model()
    sigma = get_sigma(store, item)
    tail = series.tail(MIN_HISTORY + 31)[["date", "store", "item", "sales"]].reset_index(drop=True)
    out = []
    for _ in range(horizon):
        next_date = tail["date"].iloc[-1] + pd.Timedelta(days=1)
        tail = pd.concat(
            [tail, pd.DataFrame({"date": [next_date], "store": [store], "item": [item], "sales": [float("nan")]})],
            ignore_index=True,
        )
        row = build_features(tail, dropna=False).iloc[[-1]][FEATURES]
        pred = max(float(model.predict(row)[0]), 0.0)
        tail.loc[tail.index[-1], "sales"] = pred
        out.append({"date": next_date, "forecast": pred})

    df = pd.DataFrame(out)
    df["lower"] = (df["forecast"] - Z_95 * sigma).clip(lower=0)
    df["upper"] = df["forecast"] + Z_95 * sigma
    return df


def shortage_risk(store: int, item: int, current_stock: float, lead_time: int,
                  service_level: float = 0.95, horizon: int = 30) -> dict:
    fc = forecast(store, item, max(horizon, lead_time))
    result = assess(current_stock, fc, get_sigma(store, item), lead_time, service_level)
    return {"store": store, "item": item, "current_stock": current_stock, "lead_time_days": lead_time, **result}


def all_shortage_risks(service_level: float = 0.95) -> pd.DataFrame:
    stock = pd.read_csv(STOCK_PATH)
    rows = [
        shortage_risk(int(r.store), int(r.item), float(r.current_stock), int(r.lead_time_days), service_level)
        for r in stock.itertuples()
    ]
    df = pd.DataFrame(rows)
    order = {"HIGH": 0, "MEDIUM": 1, "LOW": 2}
    return df.sort_values(by=["risk", "days_of_cover"], key=lambda c: c.map(order) if c.name == "risk" else c.fillna(999)).reset_index(drop=True)
