import streamlit as st
from preprocess import preprocess

st.set_page_config(
    page_title="Hospital Impact",
    layout="wide"
)

st.title("💰 Hospital Impact Dashboard")

X, y = preprocess()

total_patients = len(X)

readmissions = int(y.sum())

avg_cost = 15000

preventable_rate = 0.10

prevented = int(
    readmissions * preventable_rate
)

savings = prevented * avg_cost

# --------------------------------
# Key Metrics
# --------------------------------

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Expected Readmissions",
        f"{readmissions:,}"
    )

with col2:
    st.metric(
        "Preventable Readmissions",
        f"{prevented:,}"
    )

with col3:
    st.metric(
        "Potential Savings",
        f"${savings:,}"
    )

# --------------------------------
# Intervention Strategy
# --------------------------------

st.divider()

st.subheader(
    "Intervention Strategy"
)

st.info(
    """
### HIGH RISK

• Follow-up within 7 days

• Medication reconciliation

• Care coordinator assignment

• Endocrinology referral

### MEDIUM RISK

• Follow-up within 14 days

• Diabetes education

• Medication review

### LOW RISK

• Routine follow-up

• Preventive care
"""
)

# --------------------------------
# Executive Value
# --------------------------------

st.divider()

st.subheader(
    "Executive Value"
)

st.success(
    f"""
Patient Population: {total_patients:,}

Expected Readmissions: {readmissions:,}

Potential Prevented Readmissions: {prevented:,}

Estimated Financial Impact: ${savings:,}

This dashboard demonstrates how AI-assisted
intervention programs can help prioritize
resources, identify high-risk patients,
and reduce avoidable readmissions.
"""
)

# --------------------------------
# ROI Summary
# --------------------------------

st.divider()

st.subheader(
    "Return on Investment"
)

roi_df = {
    "Metric": [
        "Total Patients",
        "Expected Readmissions",
        "Preventable Readmissions",
        "Average Cost Per Readmission",
        "Estimated Savings"
    ],
    "Value": [
        f"{total_patients:,}",
        f"{readmissions:,}",
        f"{prevented:,}",
        f"${avg_cost:,}",
        f"${savings:,}"
    ]
}

st.table(roi_df)