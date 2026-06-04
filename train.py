#!/usr/bin/env python
"""Standalone training script for the Titanic survival classifier.

End-to-end pipeline:
    1. Fetch Kaggle ``train.csv`` (cached locally; mirror/sample fallback).
    2. Stratified train/validation split.
    3. Fit the preprocessing pipeline on the **training split only**
       (so validation metrics are an honest estimate of generalisation).
    4. Train the PyTorch MLP with early stopping.
    5. Evaluate on the held-out validation split.
    6. Save model + preprocessor + metadata to the artifact directory.

Usage
-----
    python train.py                          # reads config.yaml
    python train.py --config config_raw.yaml # a different experiment config

All hyper-parameters live in the YAML config (see ``config.yaml``); there are no
other command-line flags.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.artifacts import save_artifacts
from src.baseline import BASELINE_PARAMS, baseline_proba, train_baseline
from src.config import ExperimentConfig
from src.data import TARGET, get_data, split_data
from src.evaluate import compute_metrics, plot_training_history
from src.features import build_preprocessor, get_feature_names, to_float_array
from src.model import predict, set_seed, train_model


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Train the Titanic survival classifier (PyTorch). "
                    "All hyper-parameters come from a YAML config file.",
    )
    p.add_argument(
        "--config", default="config.yaml",
        help="Path to the YAML training config (default: config.yaml).",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    cfg = ExperimentConfig.from_yaml(args.config)
    set_seed(cfg.seed)

    print("=" * 60)
    print("Titanic survival classifier - training")
    print(f"Config: {args.config}")
    print("=" * 60)

    # 1) Data ---------------------------------------------------------------
    df = get_data(data_dir=cfg.data_dir, force_download=cfg.force_download)
    print(f"[1/6] Loaded {len(df)} rows. "
          f"Survival rate: {df[TARGET].mean():.3f}")

    # 2) Split --------------------------------------------------------------
    train_df, val_df = split_data(df, val_size=cfg.val_size, seed=cfg.seed)
    print(f"[2/6] Split -> train={len(train_df)}, val={len(val_df)} "
          f"(stratified, seed={cfg.seed})")

    y_train = train_df[TARGET].to_numpy()
    y_val = val_df[TARGET].to_numpy()

    # 3) Preprocess (fit on TRAIN only) ------------------------------------
    preprocessor = build_preprocessor(feature_set=cfg.feature_set)
    train_features = train_df.drop(columns=[TARGET])
    preprocessor.fit(train_features)  # learn imputation/scaling/encoding from train
    X_train = to_float_array(preprocessor, train_features)
    X_val = to_float_array(preprocessor, val_df.drop(columns=[TARGET]))
    feature_names = get_feature_names(preprocessor)
    print(f"[3/6] Preprocessed -> {X_train.shape[1]} features "
          f"(fit on training split only).")

    # 4) Train --------------------------------------------------------------
    config = cfg.train_config(input_dim=X_train.shape[1])
    print(f"[4/6] Training MLP {list(config.hidden_dims)} "
          f"(dropout={config.dropout}, lr={config.lr}) ...")
    model, history = train_model(X_train, y_train, X_val, y_val, config, verbose=True)

    # 5) Evaluate on validation (MLP + optional baseline) ------------------
    y_pred, y_proba = predict(model, X_val)
    metrics = compute_metrics(y_val, y_pred, y_proba)
    print("[5/6] Validation metrics (MLP):")
    for k, v in metrics.items():
        print(f"        {k:14s}: {v:.4f}" if isinstance(v, float) else f"        {k:14s}: {v}")

    baseline = baseline_metrics = None
    if cfg.train_baseline:
        baseline = train_baseline(X_train, y_train, seed=cfg.seed)
        b_proba = baseline_proba(baseline, X_val)
        baseline_metrics = compute_metrics(y_val, (b_proba >= 0.5).astype(int), b_proba)
        print("      Validation metrics (RandomForest baseline):")
        for k, v in baseline_metrics.items():
            print(f"        {k:14s}: {v:.4f}" if isinstance(v, float) else f"        {k:14s}: {v}")

    # 6) Save artifacts -----------------------------------------------------
    out_dir = save_artifacts(
        cfg.out_dir, model, preprocessor, config, metrics, feature_names,
        baseline=baseline, baseline_metrics=baseline_metrics,
        baseline_params=BASELINE_PARAMS if baseline is not None else None,
    )
    if cfg.save_history_plot:
        fig = plot_training_history(history)
        fig.savefig(Path(out_dir) / "training_history.png", dpi=120)
    print(f"[6/6] Saved artifacts to {out_dir.resolve()}")
    print("      ->", ", ".join(p.name for p in sorted(out_dir.iterdir())))
    print("\nDone. Launch the app with:  streamlit run ds_app.py")


if __name__ == "__main__":
    main()
