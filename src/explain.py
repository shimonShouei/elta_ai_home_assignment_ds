"""SHAP-based global explainability for the trained MLP.

Produces dataset-level feature-importance figures (a beeswarm summary and a
mean-absolute-SHAP bar chart) so the Streamlit app can answer "which features
drive the model's survival predictions, and in which direction?".

SHAP values are computed in the model's **transformed** feature space (the dense
array emitted by ``src.features``), so the feature names are the post-encoding
columns from the artifact metadata (e.g. ``num__Fare``, ``cat__Sex_male``).

Robustness: ``shap.DeepExplainer`` (fast, exact for an MLP) is tried first; if it
trips over the network internals (BatchNorm/torch-version quirks) we fall back to
the model-agnostic ``shap.KernelExplainer`` over the probability function. Both
paths are seeded and row-capped so the computation stays quick and deterministic.
"""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")  # safe for headless / Streamlit contexts
import matplotlib.pyplot as plt
import numpy as np
import shap
import torch

from .model import TitanicNet, predict_proba


def _as_2d_shap(values) -> np.ndarray:
    """Normalise the various SHAP return shapes to a single (n, features) array."""
    if isinstance(values, list):  # some explainers return one array per class
        values = values[-1]
    values = np.asarray(values)
    if values.ndim == 3:  # (n, features, classes) -> last class
        values = values[..., -1]
    return values


def compute_shap_summary(
    model: TitanicNet,
    X: np.ndarray,
    feature_names: list[str],
    seed: int = 42,
    max_rows: int = 150,
    background: int = 50,
) -> tuple["plt.Figure", "plt.Figure"]:
    """Return ``(beeswarm_fig, bar_fig)`` summarising global feature importance."""
    X = np.asarray(X, dtype=np.float32)
    rng = np.random.default_rng(seed)

    # Cap the explained rows (and pick a background subset) for speed.
    n = len(X)
    sample_idx = rng.choice(n, size=min(max_rows, n), replace=False)
    X_sample = X[sample_idx]
    bg_idx = rng.choice(n, size=min(background, n), replace=False)
    X_bg = X[bg_idx]

    model = model.eval()
    shap_values = _compute_shap_values(model, X_sample, X_bg)

    fig_bee = plt.figure()
    shap.summary_plot(
        shap_values, X_sample, feature_names=feature_names, show=False, plot_type="dot"
    )
    fig_bee = plt.gcf()

    plt.figure()
    shap.summary_plot(
        shap_values, X_sample, feature_names=feature_names, show=False, plot_type="bar"
    )
    fig_bar = plt.gcf()

    return fig_bee, fig_bar


def _compute_shap_values(model: TitanicNet, X_sample: np.ndarray, X_bg: np.ndarray) -> np.ndarray:
    """DeepExplainer first; fall back to the model-agnostic KernelExplainer."""
    try:
        explainer = shap.DeepExplainer(model, torch.from_numpy(X_bg))
        values = explainer.shap_values(torch.from_numpy(X_sample))
        return _as_2d_shap(values)
    except Exception:
        # Probability function over the transformed feature matrix.
        def f(data: np.ndarray) -> np.ndarray:
            return predict_proba(model, np.asarray(data, dtype=np.float32))

        bg_summary = shap.kmeans(X_bg, min(len(X_bg), 25))
        explainer = shap.KernelExplainer(f, bg_summary)
        values = explainer.shap_values(X_sample, silent=True)
        return _as_2d_shap(values)
