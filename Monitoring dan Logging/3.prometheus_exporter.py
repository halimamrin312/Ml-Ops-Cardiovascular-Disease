import os
import time
import psutil
import joblib
import pandas as pd
import numpy as np
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from prometheus_client import Counter, Histogram, Gauge, generate_latest, CONTENT_TYPE_LATEST
from fastapi.responses import Response

app = FastAPI(title="Cardiovascular Disease Prediction API")

# --- 10 METRICS CONFIGURATION (Advanced Target) ---
# 1. Total request counter
REQUEST_COUNT = Counter(
    "api_requests_total",
    "Total number of API requests",
    ["method", "endpoint", "http_status"]
)

# 2. Latency histogram
REQUEST_LATENCY = Histogram(
    "api_request_latency_seconds",
    "Latency of API requests in seconds",
    ["endpoint"]
)

# 3. Prediction class counter
PREDICTION_CLASS = Counter(
    "model_predictions_total",
    "Total predictions classified by target class",
    ["predicted_class"]
)

# 4. Feature gauge - age (for monitoring data drift)
FEATURE_AGE = Gauge("feature_age_value", "Age value of the latest input (in years)")

# 5. Feature gauge - systolic blood pressure
FEATURE_AP_HI = Gauge("feature_ap_hi_value", "Systolic blood pressure of the latest input")

# 6. Feature gauge - BMI derived from weight/height
FEATURE_WEIGHT = Gauge("feature_weight_value", "Weight value of the latest input")

# 7. Probability gauge
PRED_PROBABILITY = Gauge("model_prediction_probability", "Confidence/Probability of the predicted class")

# 8. Model status flag
MODEL_LOADED = Gauge("model_loaded_status", "Model load status flag (1=loaded, 0=not loaded)")

# 9. System memory usage
SYSTEM_MEM = Gauge("system_memory_usage_bytes", "Memory usage of prediction service in bytes")

# 10. System CPU usage
SYSTEM_CPU = Gauge("system_cpu_usage_percent", "CPU usage of prediction service in percent")


# --- MODEL AND SCALER INITIALIZATION ---
model = None
scaler = None

try:
    model_path = os.path.join(os.path.dirname(__file__), "model.pkl")
    scaler_path = os.path.join(os.path.dirname(__file__), "scaler.joblib")

    if os.path.exists(model_path) and os.path.exists(scaler_path):
        model = joblib.load(model_path)
        scaler = joblib.load(scaler_path)
        MODEL_LOADED.set(1)
        print("Model and Scaler loaded successfully.")
    else:
        MODEL_LOADED.set(0)
        print("Model or Scaler file not found.")
except Exception as e:
    MODEL_LOADED.set(0)
    print(f"Error loading model/scaler: {e}")


# Input Schema - Cardiovascular Disease
class CardioFeatures(BaseModel):
    age: float          # usia dalam tahun
    gender: int         # 1=perempuan, 2=laki-laki
    height: int         # tinggi badan (cm)
    weight: float       # berat badan (kg)
    ap_hi: int          # tekanan darah sistolik
    ap_lo: int          # tekanan darah diastolik
    cholesterol: int    # 1=normal, 2=above normal, 3=well above normal
    gluc: int           # 1=normal, 2=above normal, 3=well above normal
    smoke: int          # 0=tidak merokok, 1=merokok
    alco: int           # 0=tidak minum alkohol, 1=minum alkohol
    active: int         # 0=tidak aktif, 1=aktif fisik


@app.get("/metrics")
def metrics():
    try:
        process = psutil.Process(os.getpid())
        SYSTEM_MEM.set(process.memory_info().rss)
        SYSTEM_CPU.set(process.cpu_percent(interval=None))
    except Exception as e:
        print(f"Error updating system metrics: {e}")

    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)


@app.post("/predict")
def predict(features: CardioFeatures):
    start_time = time.time()

    if model is None or scaler is None:
        REQUEST_COUNT.labels(method="POST", endpoint="/predict", http_status="500").inc()
        raise HTTPException(status_code=500, detail="Model not loaded on server.")

    try:
        # Prepare input data — urutan kolom harus sama dengan training
        input_data = pd.DataFrame([{
            'age': features.age,
            'gender': features.gender,
            'height': features.height,
            'weight': features.weight,
            'ap_hi': features.ap_hi,
            'ap_lo': features.ap_lo,
            'cholesterol': features.cholesterol,
            'gluc': features.gluc,
            'smoke': features.smoke,
            'alco': features.alco,
            'active': features.active
        }])

        # Scale kolom numerik kontinu (sama seperti saat training)
        scale_cols = ['age', 'height', 'weight', 'ap_hi', 'ap_lo']
        input_scaled = input_data.copy()
        input_scaled[scale_cols] = scaler.transform(input_data[scale_cols])

        # Predict class and probability
        prediction = int(model.predict(input_scaled)[0])
        probabilities = model.predict_proba(input_scaled)[0]
        prob = float(probabilities[prediction])

        # Update Gauges for Drift Monitoring
        FEATURE_AGE.set(features.age)
        FEATURE_AP_HI.set(features.ap_hi)
        FEATURE_WEIGHT.set(features.weight)
        PRED_PROBABILITY.set(prob)

        # Update Class Counter
        pred_label = "Disease" if prediction == 1 else "No Disease"
        PREDICTION_CLASS.labels(predicted_class=pred_label).inc()

        # Latency
        latency = time.time() - start_time
        REQUEST_LATENCY.labels(endpoint="/predict").observe(latency)

        # Request counter
        REQUEST_COUNT.labels(method="POST", endpoint="/predict", http_status="200").inc()

        return {
            "prediction": prediction,
            "class": pred_label,
            "probability": prob,
            "latency_ms": latency * 1000
        }

    except Exception as e:
        REQUEST_COUNT.labels(method="POST", endpoint="/predict", http_status="500").inc()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/")
def read_root():
    REQUEST_COUNT.labels(method="GET", endpoint="/", http_status="200").inc()
    return {"message": "Cardiovascular Disease Prediction Service is Running."}
