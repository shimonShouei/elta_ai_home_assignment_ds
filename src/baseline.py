"""Classical baseline model: a RandomForest ensemble.

The PyTorch MLP should be judged against a strong, well-understood classical
baseline rather than against chance. A RandomForest is a natural choice on this
dataset: it is an *ensemble* of decision trees (bagging), handles the mixed
numeric/categorical signal well, needs little tuning, and trains in a fraction
of a second.

Crucially the baseline consumes the **same transformed feature matrix** the MLP
trains on (the fitted ``src.features`` pipeline output), so the comparison is
apples-to-apples and there is no second preprocessing path to drift. Metrics are
produced by the shared ``src.evaluate.compute_metrics`` so the numbers line up
with the MLP's.
"""

from __future__ import annotations

import numpy as np
from sklearn.ensemble import RandomForestClassifier

# Baseline hyper-parameters, kept here so they can be recorded in metadata.
BASELINE_PARAMS = {
    "n_estimators": 300,
    "max_depth": 6,
    "class_weight": "balanced",
}


def train_baseline(X_train: np.ndarray, y_train: np.ndarray, seed: int = 42) -> RandomForestClassifier:
    """Fit a RandomForest on the transformed training features."""
    model = RandomForestClassifier(random_state=seed, n_jobs=-1, **BASELINE_PARAMS)
    model.fit(np.asarray(X_train), np.asarray(y_train))
    return model


def baseline_proba(model: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    """Return P(survived) for each row."""
    return model.predict_proba(np.asarray(X))[:, 1]
