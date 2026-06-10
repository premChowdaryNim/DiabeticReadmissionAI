import streamlit as st

st.title("Explainable AI Analysis")

st.markdown("""
This page explains why the XGBoost model predicts a patient as
Low Risk, Medium Risk, or High Risk.
""")

st.subheader("SHAP Feature Importance")

st.image(
    "outputs/shap_summary.png",
    use_container_width=True
)

st.subheader("Top Risk Factors Identified")

st.markdown("""
| Rank | Feature | Clinical Meaning |
|------|----------|------------------|
| 1 | number_inpatient | Previous inpatient admissions |
| 2 | discharge_disposition_id | Discharge destination/outcome |
| 3 | diag_1 | Primary diagnosis |
| 4 | diag_3 | Additional diagnosis |
| 5 | diag_2 | Secondary diagnosis |
| 6 | num_medications | Medication burden |
| 7 | diabetesMed | Diabetes medication usage |
| 8 | time_in_hospital | Length of hospital stay |
| 9 | age | Patient age group |
| 10 | num_lab_procedures | Clinical complexity indicators |
""")

st.subheader("Clinical Insights")

st.success(
    "Patients with more prior inpatient admissions have substantially higher readmission risk."
)

st.warning(
    "Discharge planning and discharge disposition significantly affect future outcomes."
)

st.info(
    "Medication burden, diagnosis complexity, and longer hospital stays contribute to elevated readmission risk."
)

st.subheader("Why SHAP Matters")

st.markdown("""
Healthcare professionals require transparent AI systems.

SHAP provides explainability by showing which patient factors
most strongly influenced the model's prediction.

This improves trust, accountability, and clinical decision-making.
""")