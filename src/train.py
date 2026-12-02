"""Model training pipeline: Logistic Regression, XGBoost, and DNN."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

from src.data_processing import prepare_features
from src.config import RANDOM_SEED, TEST_SIZE, TARGET


# ── Helpers ────────────────────────────────────────────────────────────

def get_splits(X, y, test_size=TEST_SIZE, seed=RANDOM_SEED):
    """Stratified train/test split."""
    return train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )


def imbalance_ratio(y):
    """Return negative/positive ratio for scale_pos_weight."""
    counts = y.value_counts()
    return counts[0] / counts[1]


# ── Logistic Regression (baseline) ────────────────────────────────────

def train_logistic(X_train, y_train, seed=RANDOM_SEED):
    """Logistic Regression with standardised inputs and class-weight balancing."""
    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("lr", LogisticRegression(
            class_weight="balanced",
            max_iter=300,
            random_state=seed,
            solver="saga",
        )),
    ])
    pipe.fit(X_train, y_train)
    return pipe


# ── XGBoost ───────────────────────────────────────────────────────────

def train_xgboost(X_train, y_train, seed=RANDOM_SEED, tune=False):
    """
    XGBoost with scale_pos_weight for class imbalance.

    If tune=True, runs a coarse grid search over key hyperparameters using
    stratified 5-fold cross-validation (optimising PR-AUC).
    """
    spw = imbalance_ratio(y_train)

    if tune:
        best_score = -1
        best_params = {}
        param_grid = {
            "max_depth": [4, 6, 8],
            "learning_rate": [0.05, 0.1],
            "n_estimators": [200, 400],
            "subsample": [0.8],
            "colsample_bytree": [0.8],
        }
        from itertools import product
        keys = list(param_grid.keys())
        for vals in product(*param_grid.values()):
            params = dict(zip(keys, vals))
            model = XGBClassifier(
                scale_pos_weight=spw,
                random_state=seed,
                eval_metric="aucpr",
                **params,
            )
            cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
            scores = cross_val_score(
                model, X_train, y_train, cv=cv, scoring="average_precision"
            )
            mean_score = scores.mean()
            if mean_score > best_score:
                best_score = mean_score
                best_params = params
        print(f"Best CV PR-AUC: {best_score:.4f}")
        print(f"Best params: {best_params}")
        model = XGBClassifier(
            scale_pos_weight=spw,
            random_state=seed,
            eval_metric="aucpr",
            **best_params,
        )
    else:
        model = XGBClassifier(
            n_estimators=300,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=spw,
            random_state=seed,
            eval_metric="aucpr",
        )

    model.fit(X_train, y_train)
    return model


# ── Custom DNN (MLPClassifier) ────────────────────────────────────────

def train_dnn(X_train, y_train, seed=RANDOM_SEED, epochs=100, batch_size=512):
    """
    Deep neural network via sklearn MLPClassifier with SMOTE oversampling.

    Architecture: Input → 128 → 64 → 32 → sigmoid output
    Uses Adam optimiser, early stopping on validation loss,
    StandardScaler for input normalisation, and SMOTE to
    address class imbalance before training.

    Returns a fitted imblearn Pipeline (scaler + SMOTE + MLP).
    """
    pipe = ImbPipeline([
        ("scaler", StandardScaler()),
        ("smote", SMOTE(random_state=seed)),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=(128, 64, 32),
            activation="relu",
            solver="adam",
            alpha=1e-4,
            batch_size=batch_size,
            learning_rate_init=1e-3,
            max_iter=epochs,
            early_stopping=True,
            validation_fraction=0.15,
            n_iter_no_change=10,
            random_state=seed,
            verbose=True,
        )),
    ])
    pipe.fit(X_train, y_train)
    return pipe


# ── Main entry point ──────────────────────────────────────────────────

def main():
    """Train all three models and print summary metrics."""
    from src.evaluate import evaluate_model

    print("Loading and preparing data...")
    X, y = prepare_features()
    X_train, X_test, y_train, y_test = get_splits(X, y)
    print(f"Train: {X_train.shape[0]:,} rows | Test: {X_test.shape[0]:,} rows")
    print(f"Positive rate — train: {y_train.mean():.2%}, test: {y_test.mean():.2%}\n")

    # ── Logistic Regression ───────────────────────────────────────────
    print("=" * 60)
    print("LOGISTIC REGRESSION (baseline)")
    print("=" * 60)
    lr = train_logistic(X_train, y_train)
    evaluate_model(lr, X_test, y_test, name="Logistic Regression")

    # ── XGBoost ───────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("XGBOOST")
    print("=" * 60)
    xgb = train_xgboost(X_train, y_train)
    evaluate_model(xgb, X_test, y_test, name="XGBoost")

    # ── DNN ───────────────────────────────────────────────────────────
    print("\n" + "=" * 60)
    print("DEEP NEURAL NETWORK")
    print("=" * 60)
    dnn = train_dnn(X_train, y_train)
    evaluate_model(dnn, X_test, y_test, name="DNN")

    return lr, xgb, dnn


if __name__ == "__main__":
    main()
