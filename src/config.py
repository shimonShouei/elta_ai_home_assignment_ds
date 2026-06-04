"""Declarative experiment configuration loaded from a YAML file.

Training is configured by a single ``config.yaml`` rather than command-line
flags, so every run is reproducible from a versioned file. The YAML is parsed
into :class:`ExperimentConfig`, a flat dataclass that also knows how to build
the :class:`~src.model.TrainConfig` that gets serialised into the artifact.

YAML schema (see ``config.yaml``)::

    seed: 42
    val_size: 0.2
    feature_set: family        # "family" or "raw"
    model:
      hidden_dims: [64, 32]
      dropout: 0.3
    training:
      lr: 0.001
      weight_decay: 0.0001
      batch_size: 32
      epochs: 200
      patience: 20
    output:
      out_dir: models
      save_history_plot: false
      train_baseline: true
    data:
      data_dir: null
      force_download: false
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml

from .model import TrainConfig

# Recognised top-level YAML keys; anything else is a typo we want to surface.
_TOP_LEVEL_KEYS = {
    "seed", "val_size", "feature_set", "model", "training", "output", "data",
}
_VALID_FEATURE_SETS = {"family", "raw"}


@dataclass
class ExperimentConfig:
    """All knobs for one training run, flattened from the YAML sections."""

    # split / reproducibility
    seed: int = 42
    val_size: float = 0.2
    feature_set: str = "family"

    # model architecture
    hidden_dims: tuple[int, ...] = (64, 32)
    dropout: float = 0.3

    # optimisation
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch_size: int = 32
    epochs: int = 200
    patience: int = 20

    # output / io
    out_dir: str = "models"
    save_history_plot: bool = False
    train_baseline: bool = True

    # data acquisition
    data_dir: str | None = None
    force_download: bool = False

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ExperimentConfig":
        """Parse a YAML config file into an :class:`ExperimentConfig`."""
        path = Path(path)
        if not path.exists():
            raise FileNotFoundError(
                f"Config file not found: {path}. Provide one with "
                "`python train.py --config <path>` (see the bundled config.yaml)."
            )
        raw = yaml.safe_load(path.read_text()) or {}
        if not isinstance(raw, dict):
            raise ValueError(f"Config {path} must be a YAML mapping, got {type(raw).__name__}.")

        unknown = set(raw) - _TOP_LEVEL_KEYS
        if unknown:
            raise ValueError(
                f"Unknown top-level keys in {path}: {sorted(unknown)}. "
                f"Expected any of {sorted(_TOP_LEVEL_KEYS)}."
            )

        model = raw.get("model") or {}
        training = raw.get("training") or {}
        output = raw.get("output") or {}
        data = raw.get("data") or {}

        feature_set = raw.get("feature_set", "family")
        if feature_set not in _VALID_FEATURE_SETS:
            raise ValueError(
                f"feature_set must be one of {sorted(_VALID_FEATURE_SETS)}, got {feature_set!r}."
            )

        defaults = cls()
        return cls(
            seed=raw.get("seed", defaults.seed),
            val_size=raw.get("val_size", defaults.val_size),
            feature_set=feature_set,
            hidden_dims=tuple(model.get("hidden_dims", defaults.hidden_dims)),
            dropout=model.get("dropout", defaults.dropout),
            lr=training.get("lr", defaults.lr),
            weight_decay=training.get("weight_decay", defaults.weight_decay),
            batch_size=training.get("batch_size", defaults.batch_size),
            epochs=training.get("epochs", defaults.epochs),
            patience=training.get("patience", defaults.patience),
            out_dir=output.get("out_dir", defaults.out_dir),
            save_history_plot=output.get("save_history_plot", defaults.save_history_plot),
            train_baseline=output.get("train_baseline", defaults.train_baseline),
            data_dir=data.get("data_dir", defaults.data_dir),
            force_download=data.get("force_download", defaults.force_download),
        )

    def train_config(self, input_dim: int = 0) -> TrainConfig:
        """Build the artifact-serialised :class:`TrainConfig`.

        ``input_dim`` is only known after the preprocessor is fit, so the caller
        passes it once preprocessing has run.
        """
        return TrainConfig(
            input_dim=input_dim,
            hidden_dims=tuple(self.hidden_dims),
            dropout=self.dropout,
            lr=self.lr,
            weight_decay=self.weight_decay,
            batch_size=self.batch_size,
            epochs=self.epochs,
            patience=self.patience,
            val_size=self.val_size,
            seed=self.seed,
            feature_set=self.feature_set,
        )
