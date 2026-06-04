"""Evaluation metrics and plotting helpers shared by train.py and ds_app.py.

Keeping these here ensures the numbers and figures shown in the training logs,
the README, and the Streamlit app are produced by the same code path.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # safe for headless / Streamlit contexts
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def compute_metrics(y_true: np.ndarray, y_pred: np.ndarray, y_proba: np.ndarray) -> dict:
    """Return the standard binary-classification metric set."""
    y_true = np.asarray(y_true).astype(int)
    metrics = {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "n_samples": int(len(y_true)),
        "positive_rate": float(np.mean(y_true)),
    }
    # ROC-AUC is undefined if only one class is present.
    if len(np.unique(y_true)) > 1:
        metrics["roc_auc"] = float(roc_auc_score(y_true, y_proba))
    else:
        metrics["roc_auc"] = float("nan")
    return metrics


def plot_confusion_matrix(y_true, y_pred) -> "plt.Figure":
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks([0, 1], labels=["Died (0)", "Survived (1)"])
    ax.set_yticks([0, 1], labels=["Died (0)", "Survived (1)"])
    ax.set_xlabel("Predicted")
    ax.set_ylabel("Actual")
    ax.set_title("Confusion matrix")
    thresh = cm.max() / 2 if cm.max() else 0
    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > thresh else "black", fontsize=13,
            )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    return fig


def plot_roc_curve(y_true, y_proba) -> "plt.Figure":
    fig, ax = plt.subplots(figsize=(4.5, 4))
    if len(np.unique(y_true)) > 1:
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        ax.plot(fpr, tpr, label=f"AUC = {auc(fpr, tpr):.3f}", color="#1f77b4")
    ax.plot([0, 1], [0, 1], "--", color="grey", label="chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curve")
    ax.legend(loc="lower right")
    fig.tight_layout()
    return fig


def plot_proba_hist(y_proba, y_true=None) -> "plt.Figure":
    fig, ax = plt.subplots(figsize=(5, 4))
    y_proba = np.asarray(y_proba)
    if y_true is not None:
        y_true = np.asarray(y_true).astype(int)
        ax.hist(y_proba[y_true == 0], bins=20, alpha=0.6, label="Actual: died", color="#d62728")
        ax.hist(y_proba[y_true == 1], bins=20, alpha=0.6, label="Actual: survived", color="#2ca02c")
        ax.legend()
    else:
        ax.hist(y_proba, bins=20, color="#1f77b4", alpha=0.8)
    ax.axvline(0.5, ls="--", color="black", lw=1, label="threshold 0.5")
    ax.set_xlabel("Predicted survival probability")
    ax.set_ylabel("Count")
    ax.set_title("Predicted probability distribution")
    fig.tight_layout()
    return fig


def plot_training_history(history) -> "plt.Figure":
    """Plot train/val loss and validation accuracy across epochs."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    epochs = range(1, len(history.train_loss) + 1)
    ax1.plot(epochs, history.train_loss, label="train loss")
    ax1.plot(epochs, history.val_loss, label="val loss")
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("BCE loss")
    ax1.set_title("Loss")
    ax1.legend()
    ax2.plot(epochs, history.val_acc, color="#2ca02c")
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Validation accuracy")
    fig.tight_layout()
    return fig
