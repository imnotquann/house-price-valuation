"""Module 6: price estimate service.  uvicorn api.main:app --reload"""
import os
import secrets
import uuid
from contextlib import asynccontextmanager
from typing import Optional

import pandas as pd
from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field

from valuation.evaluation import metrics
from valuation.listing import Listing
from valuation.model import PriceModel
from valuation.service import value_listing

from . import store

state = {}


@asynccontextmanager
async def lifespan(app):
    state["model"] = PriceModel.load()
    yield
    state.clear()


app = FastAPI(
    title="Ames house price estimator",
    version="1.0.0",
    description="Price estimate with an 80 % and 90 % range. Prices are 2006-2010 US dollars.",
    lifespan=lifespan,
)


class Driver(BaseModel):
    feature: str
    effect_pct: float


class Estimate(BaseModel):
    prediction_id: str
    estimate: int
    range_80: list[int]
    range_90: list[int]
    confidence: str
    half_width_pct: float
    price_per_m2: int
    neighborhood_median: Optional[int]
    drivers: list[Driver]
    notes: list[str]
    model_version: str


class Sale(BaseModel):
    prediction_id: str
    price: float = Field(gt=1000)


@app.get("/")
def home():
    return {"service": app.title, "docs": "/docs"}


@app.get("/health")
def health():
    return {"status": "ok", "model_version": state["model"].meta["version"]}


@app.get("/model")
def model_info():
    return {k: v for k, v in state["model"].meta.items() if k not in ("neighborhoods", "ranges")}


@app.get("/neighborhoods")
def neighborhoods():
    return state["model"].meta["neighborhoods"]


@app.post("/estimate", response_model=Estimate)
def estimate(listing: Listing):
    result = value_listing(state["model"], listing)
    pid = uuid.uuid4().hex
    store.save_prediction(pid, listing.model_dump(mode="json"), result)
    return {"prediction_id": pid, **result}


@app.post("/sales", status_code=201)
def report_sale(sale: Sale, x_feedback_key: Optional[str] = Header(None)):
    """Report what a home really sold for, so the error can be tracked."""
    key = os.environ.get("FEEDBACK_KEY")
    if key and not secrets.compare_digest(key, x_feedback_key or ""):
        raise HTTPException(401, "wrong or missing X-Feedback-Key")
    if not store.save_sale(sale.prediction_id, sale.price):
        raise HTTPException(404, "unknown prediction_id")
    return {"status": "recorded"}


@app.get("/monitoring")
def monitoring():
    """Volume and error of the estimates served so far."""
    rows = pd.DataFrame(store.load_all())
    if rows.empty:
        return {"estimates": 0, "sold": 0}
    sold = rows.dropna(subset=["sold_price"])
    out = {"estimates": len(rows), "sold": len(sold), "mean_estimate": round(rows["estimate"].mean())}
    if len(sold):
        m = metrics(sold["sold_price"], sold["estimate"])
        inside = (sold["sold_price"] >= sold["low_90"]) & (sold["sold_price"] <= sold["high_90"])
        out |= {"rmse": round(m["RMSE"]), "mae": round(m["MAE"]), "mape": round(m["MAPE"], 4),
                "bias_pct": round(m["bias_pct"], 4), "coverage_90": round(float(inside.mean()), 3)}
    return out
