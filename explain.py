import shap
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from preprocess import preprocess

model = joblib.load(
    "models/readmission_model.pkl"
)

X, y = preprocess()

sample = X.sample(
    min(2000, len(X)),
    random_state=42
)

explainer = shap.TreeExplainer(model)

shap_values = explainer.shap_values(sample)

plt.figure()

shap.summary_plot(
    shap_values,
    sample,
    show=False
)

plt.tight_layout()

plt.savefig(
    "outputs/shap_summary.png"
)

print("SHAP summary generated")