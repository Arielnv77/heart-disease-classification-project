import joblib
import pandas as pd

def load_model():
    """Loads the trained model."""
    return joblib.load("models/heart_model.pkl")


def predict_single(input_dict):
    """
    Takes a patient's clinical data as dictionary
    and returns predicted risk of heart disease.
    """
    model = load_model()
    df = pd.DataFrame([input_dict])
    prediction = model.predict(df)[0]
    probability = model.predict_proba(df)[0][1]

    return {
        "prediction": int(prediction),
        "probability": float(probability)
    }