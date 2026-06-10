import joblib
import pandas as pd

model = joblib.load(
    "models/readmission_model.pkl"
)

def risk_tier(score):

    if score < 0.33:
        return "LOW"

    elif score < 0.66:
        return "MEDIUM"

    return "HIGH"

def predict_patient(patient_df):

    probability = model.predict_proba(
        patient_df
    )[0][1]

    return {
        "risk_score": round(probability, 3),
        "risk_tier": risk_tier(probability)
    }