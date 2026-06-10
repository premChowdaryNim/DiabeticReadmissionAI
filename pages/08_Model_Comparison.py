import streamlit as st
import pandas as pd

st.set_page_config(
    page_title="Model Comparison",
    layout="wide"
)

st.title("📈 Model Comparison")

# --------------------------------
# Load Results
# --------------------------------

df = pd.read_csv(
    "outputs/model_comparison.csv"
)

# --------------------------------
# Summary Table
# --------------------------------

st.subheader(
    "Model Performance Summary"
)

st.dataframe(
    df,
    use_container_width=True
)

# --------------------------------
# Winner Section
# --------------------------------

st.divider()

clinical_winner = df.iloc[0]

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Clinical Winner",
        clinical_winner["model"]
    )

with col2:

    st.metric(
        "Recall",
        f"{clinical_winner['recall']:.3f}"
    )

with col3:

    st.metric(
        "ROC-AUC",
        f"{clinical_winner['roc_auc']:.3f}"
    )

with col4:

    st.metric(
        "Clinical Score",
        f"{clinical_winner['clinical_score']:.3f}"
    )

st.success(
    f"""
🏆 Clinical Deployment Candidate

Model: {clinical_winner['model']}

This model was selected because it achieved the
highest Clinical Score and demonstrated the
strongest ability to identify patients likely
to be readmitted.
"""
)

# --------------------------------
# ROC-AUC Comparison
# --------------------------------

st.divider()

st.subheader(
    "ROC-AUC Comparison"
)

roc_df = df[
    ["model", "roc_auc"]
].copy()

roc_df = roc_df.set_index(
    "model"
)

st.bar_chart(
    roc_df,
    height=400
)

# --------------------------------
# Recall Comparison
# --------------------------------

st.divider()

st.subheader(
    "Recall Comparison"
)

recall_df = df[
    ["model", "recall"]
].copy()

recall_df = recall_df.set_index(
    "model"
)

st.bar_chart(
    recall_df,
    height=400
)

# --------------------------------
# Clinical Score Comparison
# --------------------------------

st.divider()

st.subheader(
    "Clinical Score Comparison"
)

clinical_df = df[
    ["model", "clinical_score"]
].copy()

clinical_df = clinical_df.set_index(
    "model"
)

st.bar_chart(
    clinical_df,
    height=400
)

# --------------------------------
# F1 Score Comparison
# --------------------------------

st.divider()

st.subheader(
    "F1 Score Comparison"
)

f1_df = df[
    ["model", "f1"]
].copy()

f1_df = f1_df.set_index(
    "model"
)

st.bar_chart(
    f1_df,
    height=400
)

# --------------------------------
# Clinical Interpretation
# --------------------------------

st.divider()

st.subheader(
    "Clinical Interpretation"
)

st.info(
    """
Clinical environments prioritize identifying
high-risk patients before discharge.

LightGBM achieved the highest Clinical Score
because it combined strong discrimination
performance with extremely high recall.

Voting Ensemble achieved the highest ROC-AUC
and is retained as the research benchmark.

For readmission prevention programs,
missing a high-risk patient is often more
costly than performing additional follow-up.
"""
)

# --------------------------------
# Key Findings
# --------------------------------

st.divider()

st.subheader(
    "Key Findings"
)

st.success(
    """
✓ 8 machine learning models evaluated

✓ Logistic Regression benchmark implemented

✓ Decision Tree benchmark implemented

✓ Random Forest implemented

✓ Gradient Boosting implemented

✓ XGBoost implemented

✓ LightGBM implemented

✓ CatBoost implemented

✓ Voting Ensemble implemented

✓ LightGBM selected as Clinical Winner

✓ Voting Ensemble selected as Research Winner

✓ SHAP explainability integrated

✓ AI-generated care planning integrated
into the clinical workflow
"""
)