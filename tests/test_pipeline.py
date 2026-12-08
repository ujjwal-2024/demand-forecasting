"""Step 7 - Tests. Run: pytest -q  (after data_gen and train have been run)."""
import numpy as np
import pandas as pd

from src.features import FEATURES, build_features, clean
from src.inventory import assess, safety_stock


def _toy():
    dates = pd.date_range("2023-01-01", periods=60)
    return pd.DataFrame({"date": dates, "store": 1, "item": 1, "sales": np.arange(60, dtype=float)})


def test_clean_removes_negatives_and_nans():
    df = _toy()
    df.loc[5, "sales"] = -1
    df.loc[6, "sales"] = np.nan
    out = clean(df)
    assert out["sales"].min() >= 0 and out["sales"].notna().all()


def test_lag_features_do_not_leak():
    f = build_features(_toy())
    # sales == row index, so lag_7 must equal sales - 7 and rolling mean must exclude today
    assert (f["lag_7"] == f["sales"] - 7).all()
    assert (f["roll_mean_7"] < f["sales"]).all()


def test_safety_stock_grows_with_service_level():
    assert safety_stock(5, 7, 0.99) > safety_stock(5, 7, 0.90) > 0


def test_assess_flags_risk_levels():
    fc = pd.DataFrame({"date": pd.date_range("2024-01-01", periods=10), "forecast": [10.0] * 10})
    assert assess(30, fc, 2, 5)["risk"] == "HIGH"      # 50 needed during lead time
    assert assess(55, fc, 5, 5)["risk"] == "MEDIUM"    # above demand, below reorder point
    assert assess(500, fc, 2, 5)["risk"] == "LOW"


def test_forecast_shape():
    from src.predict import forecast

    fc = forecast(1, 1, horizon=10)
    assert len(fc) == 10 and (fc["forecast"] >= 0).all()
    assert (fc["lower"] <= fc["forecast"]).all() and (fc["upper"] >= fc["forecast"]).all()
