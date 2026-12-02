"""Model training pipeline: Logistic Regression, XGBoost, and DNN."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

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


# ── Custom DNN (PyTorch) ──────────────────────────────────────────────

class ClaimsDNN(nn.Module):
    """
    Feed-forward neural network for binary classification.

    Architecture:
      Input → [Linear + BatchNorm + ReLU + Dropout] × 3 → Sigmoid output
    """

    def __init__(self, input_dim, hidden_units=(128, 64, 32), dropout_rate=0.3):
        super().__init__()
        layers = []
        prev = input_dim
        for units in hidden_units:
            layers.extend([
                nn.Linear(prev, units),
                nn.BatchNorm1d(units),
                nn.ReLU(),
                nn.Dropout(dropout_rate),
            ])
            prev = units
        layers.append(nn.Linear(prev, 1))
        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x)


def train_dnn(X_train, y_train, seed=RANDOM_SEED, epochs=30, batch_size=512):
    """
    Train the DNN with class-weight balancing and early stopping.

    Returns the fitted PyTorch model (in eval mode) and a StandardScaler.
    """
    torch.manual_seed(seed)
    np.random.seed(seed)

    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    # Scale inputs
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_train)
    y_np = np.array(y_train, dtype=np.float32)

    # Compute pos_weight for imbalance (BCEWithLogitsLoss uses it directly)
    n_neg = (y_np == 0).sum()
    n_pos = (y_np == 1).sum()
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)

    # Validation split (last 15%)
    n_val = int(len(X_scaled) * 0.15)
    X_val_t = torch.tensor(X_scaled[-n_val:], dtype=torch.float32).to(device)
    y_val_t = torch.tensor(y_np[-n_val:], dtype=torch.float32).unsqueeze(1).to(device)
    X_tr = torch.tensor(X_scaled[:-n_val], dtype=torch.float32)
    y_tr = torch.tensor(y_np[:-n_val], dtype=torch.float32).unsqueeze(1)

    train_ds = TensorDataset(X_tr, y_tr)
    train_dl = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model = ClaimsDNN(X_scaled.shape[1]).to(device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimiser = torch.optim.Adam(model.parameters(), lr=1e-3)

    best_val_loss = float("inf")
    patience_counter = 0
    best_state = None

    for epoch in range(epochs):
        model.train()
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimiser.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimiser.step()

        # Validation
        model.eval()
        with torch.no_grad():
            val_loss = criterion(model(X_val_t), y_val_t).item()
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            patience_counter = 0
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        else:
            patience_counter += 1
        if patience_counter >= 5:
            print(f"Early stopping at epoch {epoch + 1}")
            break
        if (epoch + 1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs}  val_loss={val_loss:.4f}")

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()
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
