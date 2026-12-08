"""Step 2 - Synthetic retail data so the project runs without any download.

To use a real dataset (e.g. Kaggle "Store Item Demand Forecasting Challenge"),
save it as data/raw/sales.csv with columns: date, store, item, sales.
"""
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path("data/raw")


def generate_sales(n_stores=3, n_items=10, start="2021-01-01", end="2023-12-31", seed=42):
    rng = np.random.default_rng(seed)
    dates = pd.date_range(start, end, freq="D")
    t = np.arange(len(dates))
    dow = np.asarray(dates.dayofweek)
    doy = np.asarray(dates.dayofyear)
    frames = []
    for store in range(1, n_stores + 1):
        store_mult = rng.uniform(0.8, 1.3)
        for item in range(1, n_items + 1):
            base = rng.uniform(10, 60) * store_mult
            trend = rng.uniform(0.0, 0.15)          # growth per year
            weekend_lift = rng.uniform(0.1, 0.5)
            season_amp = rng.uniform(0.1, 0.4)
            phase = rng.uniform(0, 365)
            lam = (
                base
                * (1 + trend * t / 365)
                * (1 + weekend_lift * (dow >= 5))
                * (1 + season_amp * np.sin(2 * np.pi * (doy - phase) / 365.25))
            )
            sales = rng.poisson(lam).astype(float)
            frames.append(pd.DataFrame({"date": dates, "store": store, "item": item, "sales": sales}))
    df = pd.concat(frames, ignore_index=True)

    # Inject dirty data so the cleaning step has something to do.
    n_bad = int(len(df) * 0.002)
    df.loc[rng.choice(len(df), n_bad, replace=False), "sales"] = np.nan
    df.loc[rng.choice(len(df), n_bad, replace=False), "sales"] = -1
    return df


def generate_stock(sales, seed=7):
    """Current stock and supplier lead time for every store/item pair."""
    rng = np.random.default_rng(seed)
    avg = sales.groupby(["store", "item"])["sales"].mean().reset_index(name="avg_daily")
    avg["lead_time_days"] = rng.integers(3, 15, len(avg))
    # stock ranges from ~2 to ~30 days of cover, so some items are at risk
    avg["current_stock"] = (avg["avg_daily"] * rng.uniform(2, 30, len(avg))).round().astype(int)
    return avg[["store", "item", "current_stock", "lead_time_days"]]


if __name__ == "__main__":
    RAW_DIR.mkdir(parents=True, exist_ok=True)
    sales = generate_sales()
    sales.to_csv(RAW_DIR / "sales.csv", index=False)
    generate_stock(sales.assign(sales=sales["sales"].clip(lower=0))).to_csv(RAW_DIR / "stock.csv", index=False)
    print(f"Saved {len(sales):,} sales rows and stock.csv to {RAW_DIR}/")
