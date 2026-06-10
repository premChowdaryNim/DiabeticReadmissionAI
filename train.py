import os
import json
import joblib
import pandas as pd
import matplotlib.pyplot as plt

from preprocess import preprocess

from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

from sklearn.ensemble import (
    RandomForestClassifier,
    GradientBoostingClassifier,
    VotingClassifier
)

from xgboost import XGBClassifier

try:
    from lightgbm import LGBMClassifier
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False

try:
    from catboost import CatBoostClassifier
    CATBOOST_AVAILABLE = True
except ImportError:
    CATBOOST_AVAILABLE = False

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

os.makedirs("outputs", exist_ok=True)
os.makedirs("models", exist_ok=True)


def evaluate_model(model, X_test, y_test):

    probs = model.predict_proba(X_test)[:, 1]

    preds = (probs > 0.30).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_test,
        preds
    ).ravel()

    specificity = tn / (tn + fp)

    return {
        "accuracy": accuracy_score(y_test, preds),
        "precision": precision_score(
            y_test,
            preds,
            zero_division=0
        ),
        "recall": recall_score(
            y_test,
            preds,
            zero_division=0
        ),
        "specificity": specificity,
        "f1": f1_score(
            y_test,
            preds,
            zero_division=0
        ),
        "roc_auc": roc_auc_score(
            y_test,
            probs
        )
    }


def train():

    X, y = preprocess()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=42,
        stratify=y
    )

    models = {

        "Logistic Regression":
            LogisticRegression(
                max_iter=1000
            ),

        "Decision Tree":
            DecisionTreeClassifier(
                random_state=42
            ),

        "Random Forest":
            RandomForestClassifier(
                n_estimators=300,
                class_weight="balanced",
                random_state=42,
                n_jobs=-1
            ),

        "Gradient Boosting":
            GradientBoostingClassifier(
                random_state=42
            ),

        "XGBoost":
            XGBClassifier(
                n_estimators=300,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=8,
                random_state=42,
                eval_metric="logloss"
            )
    }

    if LIGHTGBM_AVAILABLE:

        models["LightGBM"] = LGBMClassifier(
            n_estimators=300,
            learning_rate=0.05,
            class_weight="balanced",
            random_state=42
        )

    if CATBOOST_AVAILABLE:

        models["CatBoost"] = CatBoostClassifier(
            iterations=300,
            learning_rate=0.05,
            depth=6,
            verbose=0,
            random_state=42
        )

    voting_model = VotingClassifier(
        estimators=[
            (
                "rf",
                RandomForestClassifier(
                    n_estimators=300,
                    class_weight="balanced",
                    random_state=42,
                    n_jobs=-1
                )
            ),
            (
                "gb",
                GradientBoostingClassifier(
                    random_state=42
                )
            ),
            (
                "xgb",
                XGBClassifier(
                    n_estimators=300,
                    max_depth=6,
                    learning_rate=0.05,
                    subsample=0.8,
                    colsample_bytree=0.8,
                    scale_pos_weight=8,
                    random_state=42,
                    eval_metric="logloss"
                )
            )
        ],
        voting="soft"
    )

    models["Voting Ensemble"] = voting_model

    results = []

    best_model = None
    best_recall = 0
    best_auc = 0

    for name, model in models.items():

        print(f"\nTraining {name}")

        model.fit(
            X_train,
            y_train
        )

        metrics = evaluate_model(
            model,
            X_test,
            y_test
        )

        metrics["model"] = name

        results.append(metrics)

        print(metrics)

        if metrics["recall"] > best_recall:

            best_recall = metrics["recall"]

            best_auc = metrics["roc_auc"]

            best_model = model

    results_df = pd.DataFrame(results)

    # Clinical score
    results_df["clinical_score"] = (
        results_df["recall"] * 0.7 +
        results_df["roc_auc"] * 0.3
    )

    # Research ranking
    results_auc = results_df.sort_values(
        by="roc_auc",
        ascending=False
    )

    # Clinical ranking
    results_clinical = results_df.sort_values(
        by="clinical_score",
        ascending=False
    )

    # Save both reports
    results_auc.to_csv(
        "outputs/model_comparison_auc.csv",
        index=False
    )

    results_clinical.to_csv(
        "outputs/model_comparison_clinical.csv",
        index=False
    )

    # Main dashboard report
    results_clinical.to_csv(
        "outputs/model_comparison.csv",
        index=False
    )
    plt.figure(figsize=(12, 6))

    plt.bar(
        results_df["model"],
        results_df["roc_auc"]
    )

    plt.xticks(rotation=30)

    plt.title(
        "Model ROC-AUC Comparison"
    )

    plt.tight_layout()

    plt.savefig(
        "outputs/model_comparison.png"
    )

    clinical_winner_name = (
        results_clinical.iloc[0]["model"]
        )

    joblib.dump(
        models[clinical_winner_name],
        "models/readmission_model.pkl"
    )

    with open(
        "outputs/best_model.json",
        "w"
    ) as f:

        json.dump(
    {
        "clinical_winner":
            str(results_clinical.iloc[0]["model"]),

        "clinical_score":
            float(
                results_clinical.iloc[0]["clinical_score"]
            ),

        "research_winner":
            str(results_auc.iloc[0]["model"]),

        "best_auc":
            float(results_auc.iloc[0]["roc_auc"])
    },
    f,
    indent=4
    )

    print("\n========================")
    print("BEST MODEL")
    print("========================")
    print(results_df.iloc[0])

    print("\nSaved:")
    print("outputs/model_comparison.csv")
    print("outputs/model_comparison.png")
    print("outputs/best_model.json")
    print("models/readmission_model.pkl")


if __name__ == "__main__":
    train()