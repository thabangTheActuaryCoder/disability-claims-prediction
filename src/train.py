"""Model training pipeline: Logistic Regression, XGBoost, and DNN."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
import tensorflow as tf
from tensorflow import keras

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
            max_iter=1000,
            random_state=seed,
            solver="lbfgs",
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
                use_label_encoder=False,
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
            use_label_encoder=False,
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
            use_label_encoder=False,
        )

    model.fit(X_train, y_train)
    return model


# ── Custom DNN (Keras) ────────────────────────────────────────────────

def build_dnn(input_dim, hidden_units=(128, 64, 32), dropout_rate=0.3):
    """
    Feed-forward neural network for binary classification.

    Architecture:
      Input → [Dense + BatchNorm + ReLU + Dropout] × 3 → Sigmoid output
    """
    model = keras.Sequential()
    model.add(keras.layers.Input(shape=(input_dim,)))

    for units in hidden_units:
        model.add(keras.layers.Dense(units))
        model.add(keras.layers.BatchNormalization())
        model.add(keras.layers.Activation("relu"))
        model.add(keras.layers.Dropout(dropout_rate))

    model.add(keras.layers.Dense(1, activation="sigmoid"))
    return model


def train_dnn(X_train, y_train, seed=RANDOM_SEED, epochs=30, batch_size=512):
    """
    Train the DNN with class-weight balancing and early stopping.

    Returns the fitted Keras model and a StandardScaler (needed for inference).
    """
    tf.random.set_seed(seed)
    np.random.seed(seed)

    # Scale inputs for the neural network
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)

    # Compute class weights to handle imbalance
    n_neg = int((y_train == 0).sum())
    n_pos = int((y_train == 1).sum())
    total = n_neg + n_pos
    class_weights = {0: total / (2 * n_neg), 1: total / (2 * n_pos)}

    model = build_dnn(X_scaled.shape[1])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=1e-3),
        loss="binary_crossentropy",
        metrics=[
            keras.metrics.AUC(name="pr_auc", curve="PR"),
            keras.metrics.AUC(name="roc_auc"),
        ],
    )

    callbacks = [
        keras.callbacks.EarlyStopping(
            monitor="val_pr_auc",
            patience=5,
            mode="max",
            restore_best_weights=True,
        ),
    ]

    model.fit(
        X_scaled, y_train,
        epochs=epochs,
        batch_size=batch_size,
        validation_split=0.15,
        class_weight=class_weights,
        callbacks=callbacks,
        verbose=1,
    )

    return model, scaler


# ── Main entry point ──────────────────────────────────────────────────

def main():
    """Train all three models and print summary metrics."""
    from src.evaluate import evaluate_model, evaluate_dnn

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
    dnn, dnn_scaler = train_dnn(X_train, y_train)
    evaluate_dnn(dnn, dnn_scaler, X_test, y_test, name="DNN")

    return lr, xgb, (dnn, dnn_scaler)


if __name__ == "__main__":
    main()
