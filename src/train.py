"""Step 4 - Train, compare and save models with time-based validation."""
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.features import FEATURES, KEYS, build_features, clean

RAW_PATH = Path("data/raw/sales.csv")
CLEAN_PATH = Path("data/processed/sales_clean.csv")
MODEL_DIR = Path("models")
HOLDOUT_DAYS = 90


def smape(y, p):
    y, p = np.asarray(y), np.asarray(p)
    return 100 * np.mean(2 * np.abs(p - y) / (np.abs(y) + np.abs(p) + 1e-9))


def score(y, p):
    return {
        "MAE": mean_absolute_error(y, p),
        "RMSE": float(np.sqrt(mean_squared_error(y, p))),
        "sMAPE": smape(y, p),
    }


def get_models():
    onehot = ColumnTransformer([("oh", OneHotEncoder(handle_unknown="ignore"), KEYS)], remainder="passthrough")
    models = {
        "Ridge": Pipeline([("pre", onehot), ("m", Ridge(alpha=1.0))]),
        "RandomForest": RandomForestRegressor(
            n_estimators=100, max_depth=12, min_samples_leaf=5, n_jobs=-1, random_state=42
        ),
    }
    try:
        from xgboost import XGBRegressor

        models["XGBoost"] = XGBRegressor(
            n_estimators=400, learning_rate=0.05, max_depth=6,
            subsample=0.8, colsample_bytree=0.8, n_jobs=-1, random_state=42,
        )
    except ImportError:
        print("WARNING: xgboost not installed - skipping it (pip install xgboost).")
    return models


def cv_mae(model, X, y, n_splits=3):
    errs = []
    for tr, va in TimeSeriesSplit(n_splits=n_splits).split(X):
        m = clone(model).fit(X.iloc[tr], y.iloc[tr])
        errs.append(mean_absolute_error(y.iloc[va], m.predict(X.iloc[va])))
    return float(np.mean(errs))


def main():
    MODEL_DIR.mkdir(exist_ok=True)
    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)

    raw = pd.read_csv(RAW_PATH)
    cleaned = clean(raw)
    cleaned.to_csv(CLEAN_PATH, index=False)
    data = build_features(cleaned).sort_values("date").reset_index(drop=True)

    cutoff = data["date"].max() - pd.Timedelta(days=HOLDOUT_DAYS)
    train, test = data[data["date"] <= cutoff], data[data["date"] > cutoff]
    X_tr, y_tr, X_te, y_te = train[FEATURES], train["sales"], test[FEATURES], test["sales"]
    print(f"Train: {len(train):,} rows (to {cutoff.date()})  |  Test: {len(test):,} rows")

    results = [{"model": "Naive (same day last week)", **score(y_te, X_te["lag_7"]), "CV_MAE": np.nan}]
    fitted, preds = {}, {}
    for name, model in get_models().items():
        print(f"Training {name} ...")
        cv = cv_mae(model, X_tr, y_tr)
        model.fit(X_tr, y_tr)
        preds[name] = model.predict(X_te)
        fitted[name] = model
        results.append({"model": name, **score(y_te, preds[name]), "CV_MAE": cv})

    metrics = pd.DataFrame(results).round(3)
    metrics.to_csv(MODEL_DIR / "metrics.csv", index=False)
    print("\n", metrics.to_string(index=False))

    best = metrics[metrics["model"].isin(fitted)].sort_values("MAE").iloc[0]["model"]
    naive_mae = metrics.iloc[0]["MAE"]
    print(f"\nBest model: {best}  (naive MAE {naive_mae:.2f} -> {metrics.set_index('model').loc[best, 'MAE']:.2f})")

    # Per-series forecast error (std of residuals) -> used for safety stock + confidence bands
    resid = test[KEYS].assign(err=y_te.to_numpy() - preds[best])
    sigma = resid.groupby(KEYS)["err"].std().reset_index(name="sigma")
    sigma.to_csv(MODEL_DIR / "error_std.csv", index=False)

    # Feature importance (tree models)
    final = clone(fitted[best]).fit(data[FEATURES], data["sales"])  # refit on all data
    if hasattr(final, "feature_importances_"):
        pd.DataFrame({"feature": FEATURES, "importance": final.feature_importances_}) \
            .sort_values("importance", ascending=False).to_csv(MODEL_DIR / "feature_importance.csv", index=False)

    joblib.dump(final, MODEL_DIR / "model.joblib", compress=3)
    (MODEL_DIR / "meta.json").write_text(json.dumps({"best_model": best, "trained_through": str(data["date"].max().date())}))
    print("Saved model + metrics to models/")


if __name__ == "__main__":
    main()
