"""
Data preprocessing for the Telco Customer Churn dataset.

Handles the messy real-world bits: the TotalCharges column ships as a string
with blank values for brand-new customers (tenure = 0), categorical columns
need encoding, and the target needs to be binarised.
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# Columns we never feed to the model
DROP_COLS = ["customerID"]
TARGET = "Churn"

# These are stored as 0/1 ints but are really categorical
NUMERIC_FEATURES = ["tenure", "MonthlyCharges", "TotalCharges", "SeniorCitizen"]


def load_and_clean(csv_path: str) -> pd.DataFrame:
    """Load the raw CSV and fix known data-quality issues."""
    df = pd.read_csv(csv_path)

    # TotalCharges comes in as text; blank strings are new customers with
    # tenure 0, so their total billed amount is genuinely 0.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"], errors="coerce")
    df["TotalCharges"] = df["TotalCharges"].fillna(0.0)

    # Binarise the target: Yes -> 1 (churned), No -> 0 (stayed)
    df[TARGET] = (df[TARGET] == "Yes").astype(int)

    df = df.drop(columns=DROP_COLS)
    return df


def split_features_target(df: pd.DataFrame):
    X = df.drop(columns=[TARGET])
    y = df[TARGET]
    return X, y


def build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """Scale numeric columns, one-hot encode the categorical ones."""
    numeric = [c for c in NUMERIC_FEATURES if c in X.columns]
    categorical = [c for c in X.columns if c not in numeric]

    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )


def get_train_test(csv_path: str, test_size: float = 0.2, seed: int = 42):
    df = load_and_clean(csv_path)
    X, y = split_features_target(df)
    # Stratify so the ~26% churn rate is preserved in both splits
    return train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
