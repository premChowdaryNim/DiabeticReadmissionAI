import pandas as pd
import numpy as np
import joblib
import os

from sklearn.preprocessing import LabelEncoder

DROP_COLUMNS = [
    "encounter_id",
    "patient_nbr",
    "weight",
    "payer_code",
    "medical_specialty"
]

def load_data(file_path="data/diabetic_data.csv"):
    return pd.read_csv(file_path)

def preprocess():

    df = load_data()

    # create target
    df["target"] = df["readmitted"].apply(
        lambda x: 1 if x == "<30" else 0
    )

    # replace ?
    df.replace("?", np.nan, inplace=True)

    # drop unused columns
    cols = [c for c in DROP_COLUMNS if c in df.columns]
    df.drop(columns=cols, inplace=True)

    encoders = {}

    for col in df.columns:

        if col in ["readmitted", "target"]:
            continue

        if df[col].dtype == "object":

            df[col] = df[col].fillna(
                df[col].mode()[0]
            )

            le = LabelEncoder()

            df[col] = le.fit_transform(
                df[col].astype(str)
            )

            encoders[col] = le

        else:
            df[col] = df[col].fillna(
                df[col].median()
            )

    os.makedirs("models", exist_ok=True)

    joblib.dump(
        encoders,
        "models/encoders.pkl"
    )

    X = df.drop(
        columns=["readmitted", "target"]
    )

    y = df["target"]

    return X, y


if __name__ == "__main__":

    X, y = preprocess()

    print(X.shape)
    print(y.value_counts())