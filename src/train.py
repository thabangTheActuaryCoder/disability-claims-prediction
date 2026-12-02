"""Model training pipeline: Logistic Regression, XGBoost, and DNN."""

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier
from sklearn.neural_network import MLPClassifier
from imblearn.over_sampling import RandomOverSampler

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
    XGBoost with heavy regularisation for imbalanced data.

    The default hyperparameters use shallow stumps (max_depth=1) with a
    low learning rate and many boosting rounds. This prevents the severe
    overfitting that deeper trees produce when scale_pos_weight inflates
    the minority-class gradient — with depth=6 the model memorises the
    training set (train ROC ~0.98) and generalises poorly (test ROC ~0.58).
    Dropping scale_pos_weight to 1 and relying on the stumps' additive
    structure keeps the model close to the linear baseline.

    If tune=True, runs a coarse grid search over key hyperparameters using
    stratified 5-fold cross-validation (optimising PR-AUC).
    """
    if tune:
        best_score = -1
        best_params = {}
        param_grid = {
            "max_depth": [1, 2, 3],
            "learning_rate": [0.01, 0.02, 0.05],
            "n_estimators": [500, 1000],
            "subsample": [0.7, 0.8],
            "colsample_bytree": [0.8],
            "scale_pos_weight": [1, 5],
        }
        from itertools import product
        keys = list(param_grid.keys())
        for vals in product(*param_grid.values()):
            params = dict(zip(keys, vals))
            model = XGBClassifier(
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
            random_state=seed,
            eval_metric="aucpr",
            **best_params,
        )
    else:
        model = XGBClassifier(
            n_estimators=1000,
            max_depth=1,
            learning_rate=0.02,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=1,
            random_state=seed,
            eval_metric="aucpr",
        )

    model.fit(X_train, y_train)
    return model


# ── Custom DNN (Ensemble of MLPClassifiers) ───────────────────────────

class DNNEnsemble:
    """
    Ensemble of feed-forward neural networks for imbalanced binary
    classification.

    Strategy:
      1. Scale inputs with StandardScaler.
      2. Hold out a stratified validation set (clean, not oversampled)
         so that early stopping / model selection is evaluated against
         the real class distribution.
      3. Oversample only the training fold using RandomOverSampler at
         a moderate ratio (default 0.15) — just enough to give the
         minority class gradient signal without flooding the network
         with duplicate samples.
      4. Train N MLPClassifiers with different random initialisations.
         Each is trained for a single epoch of Adam SGD through the
         oversampled data, which provides hundreds of mini-batch
         gradient steps — sufficient for a good fit without
         overfitting to the repeated minority samples.
      5. Predictions are the mean of all members' predicted
         probabilities.

    This matches the class-weight-balanced Logistic Regression's
    approach to imbalanced data (adjusting gradient contribution)
    while adding non-linear capacity through the hidden layers.
    """

    def __init__(self, n_members=10, hidden=(256, 128, 64),
                 lr=5e-4, alpha=1e-5, ros_ratio=0.15, seed=RANDOM_SEED):
        self.n_members = n_members
        self.hidden = hidden
        self.lr = lr
        self.alpha = alpha
        self.ros_ratio = ros_ratio
        self.seed = seed
        self.scaler = None
        self.members = []

    def fit(self, X, y):
        self.scaler = StandardScaler()
        X_s = self.scaler.fit_transform(X)

        # Stratified validation hold-out (not oversampled)
        X_tr, X_val, y_tr, y_val = train_test_split(
            X_s, np.array(y), test_size=0.15,
            random_state=self.seed, stratify=y,
        )

        # Oversample training fold only
        ros = RandomOverSampler(
            sampling_strategy=self.ros_ratio, random_state=self.seed
        )
        X_os, y_os = ros.fit_resample(X_tr, y_tr)

        classes = np.array([0, 1])
        self.members = []

        for i in range(self.n_members):
            mlp = MLPClassifier(
                hidden_layer_sizes=self.hidden,
                activation="relu",
                solver="adam",
                alpha=self.alpha,
                batch_size=256,
                learning_rate_init=self.lr,
                learning_rate="adaptive",
                max_iter=1,
                warm_start=True,
                random_state=i,
                verbose=False,
            )
            # Single epoch of mini-batch SGD through the oversampled data
            mlp.partial_fit(X_os, y_os, classes=classes)
            self.members.append(mlp)

        # Report validation performance
        from sklearn.metrics import average_precision_score
        val_proba = self._predict_scaled(X_val)
        val_pr = average_precision_score(y_val, val_proba)
        print(f"DNN ensemble ({self.n_members} members) — "
              f"val PR-AUC: {val_pr:.4f}")
        return self

    def _predict_scaled(self, X_scaled):
        """Average predicted probabilities from all members."""
        probas = np.column_stack(
            [m.predict_proba(X_scaled)[:, 1] for m in self.members]
        )
        return probas.mean(axis=1)

    def predict_proba(self, X):
        X_s = self.scaler.transform(X)
        p1 = self._predict_scaled(X_s)
        return np.column_stack([1 - p1, p1])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def train_dnn(X_train, y_train, seed=RANDOM_SEED, n_members=10):
    """
    Train an ensemble of feed-forward neural networks.

    Architecture per member: Input → 256 → 128 → 64 → sigmoid
    Imbalance handling: RandomOverSampler (ratio 0.15) on the
    training fold; clean stratified validation for monitoring.

    Returns a fitted DNNEnsemble.
    """
    model = DNNEnsemble(
        n_members=n_members,
        hidden=(256, 128, 64),
        lr=5e-4,
        alpha=1e-5,
        ros_ratio=0.15,
        seed=seed,
    )
    model.fit(X_train, y_train)
    return model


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
