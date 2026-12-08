"""Step 8 - REST API.  Run: uvicorn api.main:app --reload   then open http://127.0.0.1:8000/docs"""
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src import predict

app = FastAPI(title="Demand Forecasting API", version="1.0.0")


class PredictRequest(BaseModel):
    store: int = Field(..., examples=[1])
    item: int = Field(..., examples=[1])
    horizon: int = Field(14, ge=1, le=90, description="Days to forecast")


class ShortageRequest(BaseModel):
    store: int
    item: int
    current_stock: float = Field(..., ge=0)
    lead_time_days: int = Field(..., ge=1, le=60)
    service_level: float = Field(0.95, gt=0.5, lt=0.999)


@app.get("/health")
def health():
    meta = predict.load_meta()
    return {"status": "ok", **meta}


@app.post("/predict")
def predict_demand(req: PredictRequest):
    try:
        fc = predict.forecast(req.store, req.item, req.horizon)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
    fc["date"] = fc["date"].dt.strftime("%Y-%m-%d")
    return {"store": req.store, "item": req.item, "forecast": fc.round(2).to_dict(orient="records")}


@app.post("/shortage-risk")
def shortage_risk(req: ShortageRequest):
    try:
        return predict.shortage_risk(req.store, req.item, req.current_stock,
                                     req.lead_time_days, req.service_level)
    except ValueError as e:
        raise HTTPException(status_code=404, detail=str(e))
