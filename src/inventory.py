"""Step 5 - Inventory shortage logic.

reorder point = expected demand during lead time + safety stock
safety stock  = z * sigma_forecast_error * sqrt(lead_time)
"""
from math import sqrt
from statistics import NormalDist

import numpy as np
import pandas as pd


def safety_stock(sigma: float, lead_time: int, service_level: float = 0.95) -> float:
    z = NormalDist().inv_cdf(service_level)
    return z * sigma * sqrt(lead_time)


def assess(current_stock: float, forecast: pd.DataFrame, sigma: float,
           lead_time: int, service_level: float = 0.95) -> dict:
    """forecast: DataFrame with 'date' and 'forecast' columns covering at least `lead_time` days."""
    if len(forecast) < lead_time:
        raise ValueError("Forecast horizon must be at least the lead time.")
    daily = forecast["forecast"].to_numpy()
    demand_lt = float(daily[:lead_time].sum())
    ss = safety_stock(sigma, lead_time, service_level)
    rop = demand_lt + ss

    cumulative = np.cumsum(daily)
    hit = np.nonzero(cumulative >= current_stock)[0]
    stockout_date = forecast["date"].iloc[hit[0]] if len(hit) else None
    days_of_cover = int(hit[0]) if len(hit) else None  # None = covers the whole horizon

    if current_stock < demand_lt:
        risk = "HIGH"      # will run out before a new order can arrive
    elif current_stock < rop:
        risk = "MEDIUM"    # below reorder point: order now
    else:
        risk = "LOW"

    return {
        "demand_during_lead_time": round(demand_lt, 1),
        "safety_stock": round(ss, 1),
        "reorder_point": round(rop, 1),
        "expected_stockout_date": None if stockout_date is None else str(pd.Timestamp(stockout_date).date()),
        "days_of_cover": days_of_cover,
        "risk": risk,
        "reorder_qty_suggestion": max(0, round(rop + demand_lt - current_stock)) if risk != "LOW" else 0,
    }
