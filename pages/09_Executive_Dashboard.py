import streamlit as st
import pandas as pd
import json
from preprocess import preprocess

st.set_page_config(
    page_title="Executive Dashboard",
    layout="wide"
)

st.title("🏥 Executive Dashboard")

# -----------------------
# Load Dataset
# -----------------------

X, y = preprocess()

total_patients = len(X)

readmission_rate = (
    y.sum() / len(y)
) * 100

high_risk_estimate = int(
    total_patients * 0.12
)

# -----------------------
# Load Model Results
# -----------------------

try:

    with open(
        "outputs/best_model.json"
    ) as f:

        model_info = json.load(f)

    clinical_winner = model_info[
        "clinical_winner"
    ]

    research_winner = model_info[
        "research_winner"
    ]

    clinical_score = round(
        model_info["clinical_score"],
        3
    )

    best_auc = round(
        model_info["best_auc"],
        3
    )

except:

    clinical_winner = "Unknown"
    research_winner = "Unknown"
    clinical_score = 0
    best_auc = 0

# -----------------------
# Executive KPIs
# -----------------------

col1, col2, col3, col4 = st.columns(4)

with col1:

    st.metric(
        "Total Patients",
        f"{total_patients:,}"
    )

with col2:

    st.metric(
        "Readmission Rate",
        f"{readmission_rate:.1f}%"
    )

with col3:

    st.metric(
        "Clinical Winner",
        clinical_winner
    )

with col4:

    st.metric(
        "Research Winner",
        research_winner
    )

st.divider()

col1, col2 = st.columns(2)

with col1:

    st.metric(
        "Clinical Score",
        clinical_score
    )

with col2:

    st.metric(
        "Best ROC-AUC",
        best_auc
    )

# -----------------------
# High Risk Population
# -----------------------

st.divider()

st.subheader(
    "High Risk Population Overview"
)

st.metric(
    "Estimated High Risk Patients",
    f"{high_risk_estimate:,}"
)

st.progress(
    high_risk_estimate /
    total_patients
)

# -----------------------
# Readmission Breakdown
# -----------------------

st.divider()

st.subheader(
    "Readmission Distribution"
)

distribution = pd.DataFrame(
    {
        "Category": [
            "No Readmission",
            "Readmitted <30 Days"
        ],
        "Patients": [
            (y == 0).sum(),
            (y == 1).sum()
        ]
    }
)

st.bar_chart(
    distribution.set_index(
        "Category"
    )
)

# -----------------------
# Business Impact
# -----------------------

st.divider()

st.subheader(
    "Estimated Business Impact"
)

avg_cost_per_readmission = 15000

potential_prevented = int(
    high_risk_estimate * 0.10
)

estimated_savings = (
    potential_prevented *
    avg_cost_per_readmission
)

col1, col2, col3 = st.columns(3)

with col1:

    st.metric(
        "Potential Prevented Readmissions",
        potential_prevented
    )

with col2:

    st.metric(
        "Cost Per Readmission",
        f"${avg_cost_per_readmission:,}"
    )

with col3:

    st.metric(
        "Potential Savings",
        f"${estimated_savings:,}"
    )

st.info(
    """
These financial figures are illustrative scenario estimates
used to demonstrate the potential impact of an AI-powered
readmission prevention platform.
"""
)

# -----------------------
# Executive Summary
# -----------------------

st.divider()

st.subheader(
    "Executive Summary"
)

st.success(
    f"""
Clinical Deployment Candidate:
{clinical_winner}

Research Benchmark:
{research_winner}

Total Population:
{total_patients:,}

Readmission Rate:
{readmission_rate:.1f}%

This platform identifies high-risk diabetic
patients before discharge, supports
targeted interventions, and helps
care management teams prioritize
resources effectively.
"""
)