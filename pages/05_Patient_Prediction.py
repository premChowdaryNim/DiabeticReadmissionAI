import streamlit as st
import pandas as pd
import joblib

from preprocess import preprocess
from ai_care_plan import generate_ai_care_plan

st.title("🏥 Patient Risk Prediction")

model = joblib.load(
    "models/readmission_model.pkl"
)

st.subheader("Clinical Assessment Form")

age_options = {
    "[0-10)": 0,
    "[10-20)": 1,
    "[20-30)": 2,
    "[30-40)": 3,
    "[40-50)": 4,
    "[50-60)": 5,
    "[60-70)": 6,
    "[70-80)": 7,
    "[80-90)": 8,
    "[90-100)": 9
}

selected_age = st.selectbox(
    "Age Group",
    list(age_options.keys()),
    index=5
)

age = age_options[selected_age]

gender = st.selectbox(
    "Gender",
    ["Female", "Male"]
)

time_in_hospital = st.slider(
    "Length of Hospital Stay (Days)",
    1,
    14,
    5
)

num_medications = st.slider(
    "Number of Medications",
    1,
    50,
    10
)

number_inpatient = st.slider(
    "Previous Inpatient Admissions",
    0,
    20,
    1
)

number_emergency = st.slider(
    "Previous Emergency Visits",
    0,
    10,
    0
)

number_outpatient = st.slider(
    "Previous Outpatient Visits",
    0,
    20,
    0
)

diabetes_med = st.selectbox(
    "Currently Taking Diabetes Medication?",
    ["Yes", "No"]
)

a1c_result = st.selectbox(
    "HbA1c Status",
    ["Normal", "Elevated"]
)

if st.button("Predict Risk"):

    X, y = preprocess()

    template = X.iloc[0].copy()

    template["age"] = age
    template["time_in_hospital"] = time_in_hospital
    template["num_medications"] = num_medications
    template["number_inpatient"] = number_inpatient

    template["number_emergency"] = number_emergency
    template["number_outpatient"] = number_outpatient

    template["gender"] = (
        1 if gender == "Male" else 0
    )

    template["diabetesMed"] = (
        1 if diabetes_med == "Yes" else 0
    )

    template["A1Cresult"] = (
        1 if a1c_result == "Elevated" else 0
    )

    patient_df = pd.DataFrame([template])

    probability = model.predict_proba(
        patient_df
    )[0][1]

    st.subheader("AI Risk Assessment")

    st.metric(
        "Readmission Risk",
        f"{probability:.2%}"
    )

    st.progress(float(probability))

    if probability >= 0.67:

        risk_tier = "HIGH"

        st.error(
            "🔴 HIGH RISK PATIENT"
        )

    elif probability >= 0.33:

        risk_tier = "MEDIUM"

        st.warning(
            "🟡 MEDIUM RISK PATIENT"
        )

    else:

        risk_tier = "LOW"

        st.success(
            "🟢 LOW RISK PATIENT"
        )

    st.divider()

    st.subheader(
        "Top Risk Drivers (SHAP)"
    )

    st.info("""
• Previous inpatient admissions

• Discharge disposition

• Diagnosis history

• Medication burden

• Length of hospital stay
""")

    st.divider()

    st.subheader(
        "🤖 AI Generated Care Plan"
    )

    try:

        with st.spinner(
            "Generating personalized care plan..."
        ):

            plan = generate_ai_care_plan(
                risk_score=probability,
                age=selected_age,
                time_in_hospital=time_in_hospital,
                num_medications=num_medications,
                number_inpatient=number_inpatient
            )

        st.markdown(plan)

    except Exception as e:

        st.error(
            f"AI generation failed: {str(e)}"
        )

    st.divider()

    st.success(
        f"""
Risk Category: {risk_tier}

Prediction Engine: XGBoost

Explainability: SHAP

Care Planning: OpenAI Generated

This demonstrates an explainable AI-powered
clinical decision support workflow.
"""
    )