# 📦 Smart Demand Forecasting & Inventory Prediction System

An end-to-end machine learning project that forecasts product demand, compares models with
time-aware validation, predicts stock shortages, and serves everything through a REST API and
an interactive dashboard. Built with free tools only.

🔗 **Live demo:** [Open the dashboard](https://demand-forecasting-cyfxlyrvvnkruzqocg2xks.streamlit.app/)

## Screenshots

### Sales trends
![Sales trends](screenshots/sales-trends.png)

### Model comparison
![Model comparison](screenshots/model-comparison.png)

### Forecast
![Forecast](screenshots/forecast.png)

### Shortage alerts
![Shortage alerts](screenshots/shortage-alerts.png)

## Features
- Data cleaning and leak-free feature engineering (calendar, lag and rolling features)
- Model comparison: naive baseline vs Ridge vs Random Forest vs XGBoost (MAE, RMSE, sMAPE)
- Time-based validation (`TimeSeriesSplit` + last-90-days holdout), no random splits
- Inventory logic: `reorder point = lead-time demand + z * sigma * sqrt(lead_time)`
- FastAPI endpoints: `/predict`, `/shortage-risk`, `/health`
- Streamlit dashboard: trends, model comparison, forecast with confidence band, shortage alerts

## Project structure
```
data/raw, data/processed   datasets
src/                       data_gen, features, train, inventory, predict
models/                    saved model, metrics, feature importance
api/main.py                FastAPI app
app/dashboard.py           Streamlit dashboard
tests/                     pytest tests
```

## Quick start
```bash
pip install -r requirements.txt
python -m src.data_gen        # synthetic data (or put a Kaggle CSV in data/raw/sales.csv)
python -m src.train           # trains + compares models, saves best to models/
pytest -q                     # run tests
uvicorn api.main:app --reload # API docs at http://127.0.0.1:8000/docs
streamlit run app/dashboard.py
```

## API example
```bash
curl -X POST http://127.0.0.1:8000/shortage-risk -H "Content-Type: application/json" \
  -d '{"store":1,"item":3,"current_stock":200,"lead_time_days":7,"service_level":0.95}'
```

## Using real data (Kaggle)
1. Get `train.csv` from the Kaggle *Store Item Demand Forecasting Challenge* (Data tab; free account needed).
2. Run:
```bash
python -m src.prepare_kaggle --csv path/to/train.csv --stores 3 --items 10
# or: pip install kaggle && python -m src.prepare_kaggle --download
python -m src.train
```
This filters the data (so training stays fast), writes `data/raw/sales.csv`, and builds a matching
`data/raw/stock.csv`. Kaggle has no stock levels, so current stock and lead times are simulated.

## Deployment (free)
- **Dashboard:** push to GitHub, then deploy `app/dashboard.py` on [Streamlit Community Cloud](https://streamlit.io/cloud).
- **API:** deploy on Render or Hugging Face Spaces (start command: `uvicorn api.main:app --host 0.0.0.0 --port $PORT`).

## Results
See `models/metrics.csv` after training. Models are judged against a naive "same day last week" baseline.

## Limitations / next steps
Recursive multi-step forecasts accumulate error; add promotions/holidays/price features,
hyperparameter tuning (Optuna), SHAP explanations, and lead-time uncertainty in safety stock.


> **Data:** Kaggle *Store Item Demand Forecasting Challenge* (3 stores x 10 items). The dataset has no inventory data, so current stock and supplier lead times are simulated.