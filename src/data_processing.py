"""Data loading, cleaning, and feature engineering for disability claims."""

import pandas as pd
import numpy as np
from src.config import (
    RAW_DATA_PATH,
    TARGET,
    DROP_COLS,
    NUMERIC_COLS,
    LOW_CARD_CAT_COLS,
    HIGH_CARD_CAT_COLS,
    RANDOM_SEED,
)


def load_raw(path=None):
    """Load the raw CSV and strip whitespace from column names."""
    path = path or RAW_DATA_PATH
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    return df


def clean_salary(series):
    """Convert '548 599' string salaries to numeric."""
    return pd.to_numeric(series.astype(str).str.replace(" ", ""), errors="coerce")


def cap_age(series, upper=65):
    """Replace unreasonable ages (>100) with the cap value."""
    return series.where(series <= 100, upper)


def impute_missing(df):
    """Median-impute numeric columns with missing values."""
    for col in ["Salary", "Service_Years", "Hospital_Admissions_Last3Y"]:
        if col in df.columns:
            df[col] = df[col].fillna(df[col].median())
    return df


def frequency_encode(df, col):
    """Replace a high-cardinality categorical with its frequency proportion."""
    freq = df[col].value_counts(normalize=True)
    df[col + "_freq"] = df[col].map(freq)
    df = df.drop(columns=[col])
    return df


def prepare_features(df=None, path=None):
    """
    Full cleaning and feature-engineering pipeline.

    Returns (X, y) where X is a DataFrame of model-ready features.
    """
    if df is None:
        df = load_raw(path)

    # Drop identifier and constant columns
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

    # Clean salary
    df["Salary"] = clean_salary(df["Salary"])

    # Cap age outliers
    df["Age"] = cap_age(df["Age"])

    # Impute missing values
    df = impute_missing(df)

    # Frequency-encode high-cardinality categoricals
    for col in HIGH_CARD_CAT_COLS:
        if col in df.columns:
            df = frequency_encode(df, col)

    # One-hot encode low-cardinality categoricals
    df = pd.get_dummies(df, columns=LOW_CARD_CAT_COLS, drop_first=True, dtype=int)

    # Separate target
    y = df[TARGET]
    X = df.drop(columns=[TARGET])

    return X, y


if __name__ == "__main__":
    X, y = prepare_features()
    print(f"Features shape: {X.shape}")
    print(f"Target distribution:\n{y.value_counts()}")
    print(f"\nFirst 5 rows:\n{X.head()}")
