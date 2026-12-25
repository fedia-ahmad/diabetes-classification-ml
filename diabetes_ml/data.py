"""Dataset validation, deterministic splitting and feature conventions."""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

FEATURES = [
    "Pregnancies", "Glucose", "BloodPressure", "SkinThickness",
    "Insulin", "BMI", "DiabetesPedigreeFunction", "Age",
]
TARGET = "Outcome"
ZERO_MISSING = ["Glucose", "BloodPressure", "SkinThickness", "Insulin", "BMI"]
SEED = 42
TEST_FRACTION = 0.20


def load_dataset(path: str | Path) -> tuple[pd.DataFrame, pd.Series]:
    """Fail early on missing/unexpected columns, labels, or invalid numbers."""
    frame = pd.read_csv(path)
    if set(frame.columns) != set(FEATURES + [TARGET]) or frame.columns.has_duplicates:
        raise ValueError(f"Expected exactly {FEATURES + [TARGET]}")
    frame = frame[FEATURES + [TARGET]].apply(pd.to_numeric, errors="raise")
    if frame[TARGET].isna().any() or set(frame[TARGET].unique()) != {0, 1}:
        raise ValueError("Outcome must contain both binary labels (0 and 1).")
    X = frame[FEATURES].astype(float)
    if np.isinf(X.to_numpy()).any() or (X < 0).any().any():
        raise ValueError("Features must be non-negative finite numbers or missing.")
    if X.isna().all().any():
        raise ValueError("A feature is entirely missing.")
    y = frame[TARGET].astype(int)
    # Do not silently discard records. Exact feature duplicates can leak.
    if X.duplicated().any():
        raise ValueError("Duplicate feature rows found; resolve/group them before splitting.")
    return X, y


def mark_missing_zero(X: pd.DataFrame) -> pd.DataFrame:
    """Treat zero as an unavailable measurement only in the five documented columns."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("Expected a DataFrame so feature names remain unambiguous.")
    out = X[FEATURES].copy().astype(float)
    out[ZERO_MISSING] = out[ZERO_MISSING].replace(0, np.nan)
    return out


def split_dataset(X, y, seed: int = SEED):
    """Stratify the untouched test split; preprocessing is fitted later."""
    return train_test_split(
        X, y, test_size=TEST_FRACTION, random_state=seed, stratify=y
    )
