"""
Train and compare churn-prediction models.

Trains Logistic Regression, Random Forest, and Gradient Boosting inside a
single sklearn Pipeline (so preprocessing is bundled with the model and can
never leak test data). Picks the best model by ROC-AUC, saves it to disk, and
writes an evaluation report + plots to reports/.

Run:  python -m src.train
"""

import json
import os
import joblib
import numpy as np
import matplotlib
matplotlib.use("Agg")  # headless backend so it runs on a server
import matplotlib.pyplot as plt

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score, classification_report, confusion_matrix,
    roc_curve, accuracy_score, f1_score,
)

from .preprocess import get_train_test, build_preprocessor

DATA_PATH = "data.csv"
MODEL_DIR = "models"
REPORT_DIR = "reports"

CANDIDATES = {
    "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
    "random_forest": RandomForestClassifier(
        n_estimators=300, max_depth=12, class_weight="balanced", random_state=42, n_jobs=-1
    ),
    "gradient_boosting": GradientBoostingClassifier(random_state=42),
}


def main():
    os.makedirs(MODEL_DIR, exist_ok=True)
    os.makedirs(REPORT_DIR, exist_ok=True)

    X_train, X_test, y_train, y_test = get_train_test(DATA_PATH)
    preprocessor = build_preprocessor(X_train)

    results = {}
    fitted = {}

    for name, estimator in CANDIDATES.items():
        pipe = Pipeline([("prep", preprocessor), ("model", estimator)])
        pipe.fit(X_train, y_train)

        proba = pipe.predict_proba(X_test)[:, 1]
        preds = (proba >= 0.5).astype(int)

        results[name] = {
            "roc_auc": round(roc_auc_score(y_test, proba), 4),
            "accuracy": round(accuracy_score(y_test, preds), 4),
            "f1": round(f1_score(y_test, preds), 4),
        }
        fitted[name] = pipe
        print(f"{name:22s} ROC-AUC={results[name]['roc_auc']}  "
              f"acc={results[name]['accuracy']}  f1={results[name]['f1']}")

    # Pick the winner by ROC-AUC (robust to the class imbalance here)
    best_name = max(results, key=lambda k: results[k]["roc_auc"])
    best_model = fitted[best_name]
    print(f"\nBest model: {best_name}")

    # Persist the full pipeline (preprocessing + model together)
    joblib.dump(best_model, os.path.join(MODEL_DIR, "churn_model.joblib"))

    # ---- Evaluation artifacts for the report / README ----
    proba = best_model.predict_proba(X_test)[:, 1]
    preds = (proba >= 0.5).astype(int)

    with open(os.path.join(REPORT_DIR, "metrics.json"), "w") as f:
        json.dump({"comparison": results, "best_model": best_name}, f, indent=2)

    with open(os.path.join(REPORT_DIR, "classification_report.txt"), "w") as f:
        f.write(classification_report(y_test, preds, target_names=["Stayed", "Churned"]))

    # Confusion matrix plot
    cm = confusion_matrix(y_test, preds)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(["Stayed", "Churned"]); ax.set_yticklabels(["Stayed", "Churned"])
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix ({best_name})")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, cm[i, j], ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, "confusion_matrix.png"), dpi=120)

    # ROC curve plot
    fpr, tpr, _ = roc_curve(y_test, proba)
    fig, ax = plt.subplots(figsize=(4.5, 4))
    ax.plot(fpr, tpr, label=f"AUC = {results[best_name]['roc_auc']}")
    ax.plot([0, 1], [0, 1], "--", color="grey")
    ax.set_xlabel("False Positive Rate"); ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curve"); ax.legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(os.path.join(REPORT_DIR, "roc_curve.png"), dpi=120)

    print("Saved model to models/ and reports to reports/")


if __name__ == "__main__":
    main()
