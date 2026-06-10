import streamlit as st
import pandas as pd

st.title(
    "Model Performance"
)

df = pd.read_csv(
    "outputs/model_comparison.csv"
)

st.dataframe(df)

st.bar_chart(
    df.set_index(
        "model"
    )["roc_auc"]
)

st.bar_chart(
    df.set_index(
        "model"
    )["recall"]
)