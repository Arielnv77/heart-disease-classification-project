import os
from fastapi import FastAPI
from api.utils.schema import Patient
import joblib
import pandas as pd

# Create FastAPI app
app = FastAPI(
    title="Heart Disease Prediction API",
    description="API for predicting heart disease risk using a trained ML model.",
    version="1.0.0",
)

# Load trained pipeline (preprocessing + model)
# Working directory assumed as: .../heart disease clasification project/api

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "models", "heart_model.pkl")

model = joblib.load(MODEL_PATH)


@app.get("/")
def root():
    return {
        "message": "Heart Disease Prediction API is running.",
        "docs": "/docs",
        "health": "/health"
    }


@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict")
def predict(patient: Patient):
    """
    Receives patient clinical data and returns:
    - binary prediction (0 = no disease, 1 = disease)
    - probability of heart disease
    """

    # Convert patient data to DataFrame
    data_dict = patient.dict()
    df = pd.DataFrame([data_dict])

    # The pipeline handles preprocessing internally
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    return {
        "input": data_dict,
        "prediction": int(prediction),
        "risk_probability": float(probability)
    }