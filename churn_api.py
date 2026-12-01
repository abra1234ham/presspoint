"""
churn_api.py

A small FastAPI service that loads the trained churn_model.pkl and exposes
it as a prediction endpoint. This is the piece that turns a saved model
file into something an application (like the PressPoint dashboard) can
actually call over the network.

Run it with:  uvicorn churn_api:app --reload --port 8000
Then open:    http://127.0.0.1:8000/docs
              (FastAPI auto-generates an interactive test page here --
               no need to write a separate client to try it out)

Requires churn_model.pkl in the same folder (produced by train_churn_model.py).
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
import joblib
import pandas as pd

# Same threshold chosen and justified in train_churn_model.py -- kept here
# so a prediction made by this API matches what was actually evaluated.
CHURN_THRESHOLD = 0.30

app = FastAPI(title="PressPoint Churn Prediction API")

# Allows the dashboard (served from a different origin, e.g. a local file
# or a different port) to call this API from the browser. Fine for a
# development/demo setup; a production deployment would restrict this to
# the dashboard's actual domain.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = joblib.load("churn_model.pkl")


class CustomerFeatures(BaseModel):
    """
    The exact same five columns the model was trained on in
    train_churn_model.py (customer_id, churn_score and churn_probability
    were excluded there, and are excluded here too for the same reason:
    an identifier carries no signal, and the other two were the leakage
    columns used only to generate the training labels).
    """
    days_since_last_order: int = Field(..., ge=0, example=45)
    orders_prior_3mo: int = Field(..., ge=0, example=4)
    orders_last_3mo: int = Field(..., ge=0, example=1)
    avg_order_value_prior_3mo: float = Field(..., ge=0, example=35000)
    avg_order_value_last_3mo: float = Field(..., ge=0, example=18000)


class ChurnPrediction(BaseModel):
    churn_probability: float
    at_risk: bool
    threshold_used: float


@app.get("/")
def health_check():
    return {"status": "ok", "model": "RandomForestClassifier (churn)"}


@app.post("/predict-churn", response_model=ChurnPrediction)
def predict_churn(customer: CustomerFeatures):
    # Build a single-row DataFrame with columns in the same order the
    # model was trained on -- scikit-learn matches by position, not name,
    # so this order must match X.columns in train_churn_model.py exactly.
    row = pd.DataFrame([{
        "days_since_last_order": customer.days_since_last_order,
        "orders_prior_3mo": customer.orders_prior_3mo,
        "orders_last_3mo": customer.orders_last_3mo,
        "avg_order_value_prior_3mo": customer.avg_order_value_prior_3mo,
        "avg_order_value_last_3mo": customer.avg_order_value_last_3mo,
    }])

    probability = float(model.predict_proba(row)[0][1])
    at_risk = probability >= CHURN_THRESHOLD

    return ChurnPrediction(
        churn_probability=round(probability, 3),
        at_risk=at_risk,
        threshold_used=CHURN_THRESHOLD,
    )