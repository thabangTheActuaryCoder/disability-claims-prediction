"""Evaluation metrics and plots for disability claims models."""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    roc_auc_score,
    average_precision_score,
    roc_curve,
    precision_recall_curve,
)
from sklearn.calibration import calibration_curve


# ── Metric helpers ────────────────────────────────────────────────────

def print_metrics(y_true, y_proba, y_pred, name="Model"):
    """Print classification report, ROC-AUC, and PR-AUC."""
    print(f"\n--- {name} ---")
    print(classification_report(y_true, y_pred, digits=4))
    print(f"ROC-AUC:  {roc_auc_score(y_true, y_proba):.4f}")
    print(f"PR-AUC:   {average_precision_score(y_true, y_proba):.4f}")


def evaluate_model(model, X_test, y_test, name="Model"):
    """Evaluate a scikit-learn-compatible model (LR, XGBoost)."""
    y_proba = model.predict_proba(X_test)[:, 1]
    y_pred = model.predict(X_test)
    print_metrics(y_test, y_proba, y_pred, name)
    return y_proba


def evaluate_dnn(model, scaler, X_test, y_test, name="DNN"):
    """Evaluate a PyTorch DNN model."""
    import torch
    X_scaled = scaler.transform(X_test)
    X_t = torch.tensor(X_scaled, dtype=torch.float32)
    device = next(model.parameters()).device
    X_t = X_t.to(device)
    with torch.no_grad():
        logits = model(X_t).cpu().numpy().ravel()
    y_proba = 1.0 / (1.0 + np.exp(-logits))  # sigmoid
    y_pred = (y_proba >= 0.5).astype(int)
    print_metrics(y_test, y_proba, y_pred, name)
    return y_proba


# ── Plot functions ────────────────────────────────────────────────────

def plot_confusion_matrix(y_true, y_pred, name="Model", ax=None):
    """Heatmap of the confusion matrix."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(5, 4))
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt=",d", cmap="Blues", ax=ax,
                xticklabels=["No Claim", "Claim"],
                yticklabels=["No Claim", "Claim"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {name}")
    return ax


def plot_roc_curves(y_true, proba_dict, ax=None):
    """
    Overlay ROC curves for multiple models.

    proba_dict: {"Model Name": y_proba_array, ...}
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))
    for name, y_proba in proba_dict.items():
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
        ax.plot(fpr, tpr, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4)
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.set_title("ROC Curves")
    ax.legend()
    return ax


def plot_pr_curves(y_true, proba_dict, ax=None):
    """
    Overlay Precision-Recall curves for multiple models.

    More informative than ROC for imbalanced data.
    """
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))
    baseline = y_true.mean()
    for name, y_proba in proba_dict.items():
        prec, rec, _ = precision_recall_curve(y_true, y_proba)
        ap = average_precision_score(y_true, y_proba)
        ax.plot(rec, prec, label=f"{name} (AP={ap:.3f})")
    ax.axhline(baseline, color="k", linestyle="--", alpha=0.4,
               label=f"Baseline ({baseline:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision–Recall Curves")
    ax.legend()
    return ax


def plot_calibration(y_true, proba_dict, n_bins=10, ax=None):
    """Calibration (reliability) plot for multiple models."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))
    for name, y_proba in proba_dict.items():
        fraction_pos, mean_pred = calibration_curve(
            y_true, y_proba, n_bins=n_bins, strategy="uniform"
        )
        ax.plot(mean_pred, fraction_pos, "s-", label=name)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Perfectly calibrated")
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title("Calibration Curve")
    ax.legend()
    return ax


def plot_lift_chart(y_true, y_proba, name="Model", ax=None):
    """Cumulative lift/gains chart."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(7, 5))

    order = np.argsort(-y_proba)
    y_sorted = np.array(y_true)[order]
    cum_gains = np.cumsum(y_sorted) / y_sorted.sum()
    pct_population = np.arange(1, len(y_sorted) + 1) / len(y_sorted)

    ax.plot(pct_population, cum_gains, label=name)
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="Random")
    ax.set_xlabel("Proportion of population")
    ax.set_ylabel("Cumulative proportion of claims captured")
    ax.set_title("Cumulative Gains Chart")
    ax.legend()
    return ax


def plot_feature_importance(model, feature_names, top_n=15, ax=None):
    """Bar chart of XGBoost feature importances (gain)."""
    if ax is None:
        fig, ax = plt.subplots(figsize=(8, 6))
    imp = pd.Series(model.feature_importances_, index=feature_names)
    imp = imp.nlargest(top_n)
    imp.sort_values().plot.barh(ax=ax)
    ax.set_title(f"Top {top_n} Feature Importances (Gain)")
    ax.set_xlabel("Importance")
    return ax


def plot_shap_summary(model, X, max_display=15):
    """SHAP beeswarm plot for tree-based model."""
    import shap
    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X)
    shap.summary_plot(shap_values, X, max_display=max_display, show=False)
    plt.tight_layout()
