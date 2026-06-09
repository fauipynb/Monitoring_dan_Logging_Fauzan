from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import time
import os
import joblib

from prometheus_client import Counter, Histogram, make_asgi_app

# =====================================================
# FastAPI
# =====================================================

app = FastAPI(title="Mobile Price Prediction API")

# =====================================================
# Prometheus Metrics
# =====================================================

REQUEST_COUNT = Counter(
    "request_count_total",
    "Total number of requests received"
)

PREDICTION_COUNT = Counter(
    "prediction_count_total",
    "Total number of successful predictions"
)

PREDICTION_LATENCY = Histogram(
    "prediction_latency_seconds",
    "Prediction latency"
)

# =====================================================
# Load Model
# =====================================================

MODEL_PATH = "models/model.pkl"

model = None

try:
    if os.path.exists(MODEL_PATH):
        model = joblib.load(MODEL_PATH)
        print("Model loaded successfully")
    else:
        print("Model not found")
except Exception as e:
    print(f"Failed loading model: {e}")

# =====================================================
# Input Schema
# =====================================================

class MobileFeatures(BaseModel):
    battery_power: int
    blue: int
    clock_speed: float
    dual_sim: int
    fc: int
    four_g: int
    int_memory: int
    m_dep: float
    mobile_wt: int
    n_cores: int
    pc: int
    px_height: int
    px_width: int
    ram: int
    sc_h: int
    sc_w: int
    talk_time: int
    three_g: int
    touch_screen: int
    wifi: int

# =====================================================
# Root Endpoint
# =====================================================

@app.get("/")
def root():
    REQUEST_COUNT.inc()

    return {
        "status": "online",
        "model_loaded": model is not None
    }

# =====================================================
# Prediction Endpoint
# =====================================================

@app.post("/predict")
def predict(features: MobileFeatures):

    REQUEST_COUNT.inc()

    if model is None:
        return {"error": "Model not loaded"}

    start_time = time.time()

    input_df = pd.DataFrame([features.model_dump()])

    prediction = model.predict(input_df)

    duration = time.time() - start_time

    PREDICTION_LATENCY.observe(duration)
    PREDICTION_COUNT.inc()

    return {
        "prediction": int(prediction[0]),
        "latency_seconds": duration
    }

# =====================================================
# Metrics Endpoint
# =====================================================

metrics_app = make_asgi_app()
app.mount("/metrics", metrics_app)