import streamlit as st
import pandas as pd

st.title(
    "Dataset Exploration"
)

df = pd.read_csv(
    "data/diabetic_data.csv"
)

st.write(
    "Shape:",
    df.shape
)

st.subheader(
    "Readmission Distribution"
)

st.bar_chart(
    df["readmitted"].value_counts()
)