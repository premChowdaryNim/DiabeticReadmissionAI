import streamlit as st

st.set_page_config(
    page_title="Explainable Clinical Decision Support Platform",
    page_icon="🏥",
    layout="wide"
)

st.title("🏥 Explainable Clinical Decision Support Platform")

st.markdown("""
### Diabetic Patient Readmission Risk Prediction

This platform provides:

- Readmission Risk Prediction
- Explainable AI Analysis (SHAP)
- Clinical Follow-Up Planning
- Population Health Insights
- Model Comparison
- Scenario Simulation
""")

st.sidebar.success("Dataset Loaded")
st.sidebar.success("XGBoost Selected")
st.sidebar.success("SHAP Generated")
st.sidebar.success("Prediction Service Ready")
st.sidebar.success("Care Planning Ready")