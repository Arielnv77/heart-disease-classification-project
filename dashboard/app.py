import streamlit as st
import pandas as pd
import requests
import joblib
import shap
import numpy as np
import matplotlib.pyplot as plt

st.set_page_config(page_title="Heart Disease Prediction Dashboard", page_icon="❤️", layout="centered")

st.title("❤️ Heart Disease Prediction Dashboard")
st.write("Enter patient information to predict the risk of heart disease.")

# FastAPI endpoint
API_URL = "http://127.0.0.1:8000/predict"

# Load trained model locally (to calculate SHAP)
MODEL_PATH = "/Users/ariel/github/heart_disease_classification_project/models/heart_model.pkl"
model = joblib.load(MODEL_PATH)

# Extract preprocessor and classifier
preprocessor = model.named_steps["preprocessor"]
classifier = model.named_steps["model"]

# Form
with st.form("patient_form"):
    Age = st.number_input("Age", min_value=1, max_value=120, value=50)
    Sex = st.selectbox("Sex", ["M", "F"])
    ChestPainType = st.selectbox("Chest Pain Type", ["ATA", "NAP", "ASY", "TA"])
    RestingBP = st.number_input("Resting Blood Pressure", min_value=50, max_value=250, value=120)
    Cholesterol = st.number_input("Cholesterol", min_value=50, max_value=700, value=200)
    FastingBS = st.selectbox("Fasting Blood Sugar > 120 mg/dl", [0, 1])
    RestingECG = st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
    MaxHR = st.number_input("Maximum Heart Rate", min_value=60, max_value=220, value=150)
    ExerciseAngina = st.selectbox("Exercise-Induced Angina", ["Yes", "No"])
    Oldpeak = st.number_input("Oldpeak", min_value=-3.0, max_value=10.0, value=1.0)
    ST_Slope = st.selectbox("ST Slope", ["Up", "Flat", "Down"])

    submit_button = st.form_submit_button("Predict")

if submit_button:
    patient_data = {
        "Age": Age,
        "Sex": Sex,
        "ChestPainType": ChestPainType,
        "RestingBP": RestingBP,
        "Cholesterol": Cholesterol,
        "FastingBS": FastingBS,
        "RestingECG": RestingECG,
        "MaxHR": MaxHR,
        "ExerciseAngina": ExerciseAngina,
        "Oldpeak": Oldpeak,
        "ST_Slope": ST_Slope
    }

    st.write("📤 Sending data to API...")

    try:
        response = requests.post(API_URL, json=patient_data)
        result = response.json()

        st.success("Prediction received!")

        prediction = result["prediction"]
        probability = result["risk_probability"]

        st.subheader("🩺 Result:")
        if prediction == 1:
            st.error(f"High Risk of Heart Disease ({probability:.2f} probability)")
        else:
            st.success(f"Low Risk of Heart Disease ({probability:.2f} probability)")

        st.write("📊 Patient Data:")
        st.json(patient_data)


    except Exception as e:
        st.error("❌ Error contacting the API")
        st.write(e)