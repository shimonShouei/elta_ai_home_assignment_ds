"""PyTorch classifier and train/evaluate/predict helpers.

The model is a small multilayer perceptron (MLP) for binary classification.
For a tabular dataset of this size a deep network is unnecessary; the goal is a
correct, well-regularised PyTorch implementation rather than raw leaderboard
score. We use:

* ``BCEWithLogitsLoss`` (numerically stable sigmoid + BCE) on a single logit;
* Adam with weight decay (L2) for optimisation;
* BatchNorm + Dropout between hidden layers for regularisation;
* early stopping on the validation loss to avoid overfitting.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_seed(seed: int = 42) -> None:
    """Seed Python, NumPy and PyTorch RNGs for reproducible runs."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    """Hyper-parameters for a training run (serialised into the artifact)."""

    input_dim: int = 0
    hidden_dims: tuple[int, ...] = (64, 32)
    dropout: float = 0.3
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    epochs: int = 200
    patience: int = 20
    val_size: float = 0.2
    seed: int = 42
    feature_set: str = "family"

    def to_dict(self) -> dict:
        d = self.__dict__.copy()
        d["hidden_dims"] = list(self.hidden_dims)
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "TrainConfig":
        d = dict(d)
        if "hidden_dims" in d and d["hidden_dims"] is not None:
            d["hidden_dims"] = tuple(d["hidden_dims"])
        known = {k: v for k, v in d.items() if k in cls.__dataclass_fields__}
        return cls(**known)


class TitanicNet(nn.Module):
    """Feed-forward MLP binary classifier that emits a single logit.

    Architecture (default hidden_dims=(64, 32), dropout=0.3):

        Input  [input_dim floats, already standardised by the preprocessor]
          |
          +-- Linear(input_dim -> 64)   weighted sum: learns which features matter
          +-- BatchNorm1d(64)            normalises activations across the batch,
          |                              stabilises training (acts like a per-layer
          |                              adaptive learning-rate rescaling)
          +-- ReLU                       non-linearity: passes positive values,
          |                              zeros out negative ones
          +-- Dropout(0.3)               randomly silences 30% of neurons each step
          |                              to prevent co-adaptation / overfitting
          |
          +-- Linear(64 -> 32)
          +-- BatchNorm1d(32)
          +-- ReLU
          +-- Dropout(0.3)
          |
          +-- Linear(32 -> 1)            single raw score ("logit")

    Training loss: BCEWithLogitsLoss = sigmoid(logit) + binary cross-entropy,
    computed in one numerically stable fused op (no explicit sigmoid during
    training).

    Prediction: p = sigmoid(logit); label = 1 if p >= 0.5 else 0.
    """

    def __init__(self, input_dim: int, hidden_dims=(64, 32), dropout: float = 0.3):
        super().__init__()
        layers: list[nn.Module] = []
        prev = input_dim
        for h in hidden_dims:
            layers += [
                nn.Linear(prev, h),
                nn.BatchNorm1d(h),
                nn.ReLU(),
                nn.Dropout(dropout),
            ]
            prev = h
        layers.append(nn.Linear(prev, 1))  # single logit
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)


def _loader(
    X: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool, drop_last: bool = False
) -> DataLoader:
    ds = TensorDataset(
        torch.from_numpy(np.asarray(X, dtype=np.float32)),
        torch.from_numpy(np.asarray(y, dtype=np.float32)),
    )
    return DataLoader(ds, batch_size=batch_size, shuffle=shuffle, drop_last=drop_last)


@dataclass
class TrainHistory:
    train_loss: list[float] = field(default_factory=list)
    val_loss: list[float] = field(default_factory=list)
    val_acc: list[float] = field(default_factory=list)


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    config: TrainConfig,
    device: str | None = None,
    verbose: bool = True,
) -> tuple[TitanicNet, TrainHistory]:
    """Train with early stopping; return the best model and its loss history."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(config.seed)

    model = TitanicNet(config.input_dim, config.hidden_dims, config.dropout).to(device)

    # Class weighting handles the modest survival imbalance (~38% positive).
    pos = float(y_train.sum())
    neg = float(len(y_train) - pos)
    pos_weight = torch.tensor([neg / max(pos, 1.0)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.Adam(
        model.parameters(), lr=config.lr, weight_decay=config.weight_decay
    )

    # Drop the final batch only when it would contain a single sample, which
    # would otherwise make BatchNorm1d raise in training mode.
    drop_last = (len(X_train) % config.batch_size) == 1
    train_dl = _loader(X_train, y_train, config.batch_size, shuffle=True, drop_last=drop_last)
    val_t = torch.from_numpy(np.asarray(X_val, dtype=np.float32)).to(device)
    yval_t = torch.from_numpy(np.asarray(y_val, dtype=np.float32)).to(device)

    history = TrainHistory()
    best_val = float("inf")
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, config.epochs + 1):
        model.train()
        running = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()
            running += loss.item() * xb.size(0)
        train_loss = running / len(train_dl.dataset)

        model.eval()
        with torch.no_grad():
            val_logits = model(val_t)
            val_loss = criterion(val_logits, yval_t).item()
            val_pred = (torch.sigmoid(val_logits) >= 0.5).float()
            val_acc = (val_pred == yval_t).float().mean().item()

        history.train_loss.append(train_loss)
        history.val_loss.append(val_loss)
        history.val_acc.append(val_acc)

        if val_loss < best_val - 1e-4:
            best_val = val_loss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            epochs_no_improve = 0
        else:
            epochs_no_improve += 1

        if verbose and (epoch % 10 == 0 or epoch == 1):
            print(
                f"epoch {epoch:3d} | train_loss {train_loss:.4f} | "
                f"val_loss {val_loss:.4f} | val_acc {val_acc:.4f}"
            )

        if epochs_no_improve >= config.patience:
            if verbose:
                print(f"Early stopping at epoch {epoch} (best val_loss {best_val:.4f}).")
            break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


@torch.no_grad()
def predict_proba(model: TitanicNet, X: np.ndarray, device: str | None = None) -> np.ndarray:
    """Return survival probabilities for each row."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device).eval()
    xb = torch.from_numpy(np.asarray(X, dtype=np.float32)).to(device)
    return torch.sigmoid(model(xb)).cpu().numpy()


def predict(
    model: TitanicNet, X: np.ndarray, threshold: float = 0.5, device: str | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(labels, probabilities)`` at the given decision threshold."""
    proba = predict_proba(model, X, device=device)
    return (proba >= threshold).astype(int), proba
