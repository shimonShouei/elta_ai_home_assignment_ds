"""Save and load the trained model bundle.

An "artifact directory" contains three files that together fully reproduce the
serving pipeline:

* ``preprocessor.joblib``: the fitted scikit-learn preprocessing ``Pipeline``.
* ``model.pt``:            the PyTorch model ``state_dict``.
* ``metadata.json``:       the :class:`TrainConfig`, validation metrics,
                            transformed feature names, and provenance info.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

import joblib
import torch
from sklearn.pipeline import Pipeline

from .model import TitanicNet, TrainConfig

PREPROCESSOR_FILE = "preprocessor.joblib"
MODEL_FILE = "model.pt"
METADATA_FILE = "metadata.json"
BASELINE_FILE = "baseline.joblib"


def save_artifacts(
    out_dir: str | Path,
    model: TitanicNet,
    preprocessor: Pipeline,
    config: TrainConfig,
    metrics: dict,
    feature_names: list[str],
    baseline=None,
    baseline_metrics: dict | None = None,
    baseline_params: dict | None = None,
) -> Path:
    """Persist model + preprocessor + metadata to ``out_dir``.

    A classical baseline (e.g. a RandomForest) is optional: when ``baseline`` is
    provided it is pickled to ``baseline.joblib`` and its validation metrics are
    recorded in the metadata for the Streamlit comparison views.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    joblib.dump(preprocessor, out_dir / PREPROCESSOR_FILE)
    torch.save(model.state_dict(), out_dir / MODEL_FILE)

    metadata = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "config": config.to_dict(),
        "validation_metrics": metrics,
        "feature_names": feature_names,
        "framework": {"torch": torch.__version__},
    }

    if baseline is not None:
        joblib.dump(baseline, out_dir / BASELINE_FILE)
        metadata["baseline"] = {
            "model": type(baseline).__name__,
            "params": baseline_params or {},
        }
        if baseline_metrics is not None:
            metadata["baseline_metrics"] = baseline_metrics

    (out_dir / METADATA_FILE).write_text(json.dumps(metadata, indent=2))
    return out_dir


def load_metadata(artifact_dir: str | Path) -> dict:
    """Load only the metadata JSON (no model weights or preprocessor)."""
    return json.loads((Path(artifact_dir) / METADATA_FILE).read_text())


def load_baseline(artifact_dir: str | Path):
    """Load the saved baseline model, or ``None`` if the artifact has none.

    Older artifacts (trained before the baseline was added) simply lack
    ``baseline.joblib``; callers treat ``None`` as "no baseline available".
    """
    path = Path(artifact_dir) / BASELINE_FILE
    return joblib.load(path) if path.exists() else None


def scan_artifact_dirs(root: str | Path) -> list[Path]:
    """Return every dir at or under *root* that holds a complete artifact set.

    The root itself is included (legacy single-model layout).  Results are
    sorted newest-first by modification time so callers can default to the
    most recent run.
    """
    root = Path(root)
    if not root.exists():
        return []

    def _complete(d: Path) -> bool:
        return all((d / f).exists() for f in (PREPROCESSOR_FILE, MODEL_FILE, METADATA_FILE))

    candidates = [root] + [d for d in root.iterdir() if d.is_dir()]
    found = [d for d in candidates if _complete(d)]
    return sorted(found, key=lambda d: d.stat().st_mtime, reverse=True)


def load_artifacts(artifact_dir: str | Path) -> tuple[TitanicNet, Pipeline, dict]:
    """Reconstruct ``(model, preprocessor, metadata)`` from an artifact dir."""
    artifact_dir = Path(artifact_dir)
    for required in (PREPROCESSOR_FILE, MODEL_FILE, METADATA_FILE):
        if not (artifact_dir / required).exists():
            raise FileNotFoundError(
                f"Missing '{required}' in {artifact_dir}. "
                "Run `python train.py` first to produce the model artifacts."
            )

    metadata = json.loads((artifact_dir / METADATA_FILE).read_text())
    config = TrainConfig.from_dict(metadata["config"])

    preprocessor: Pipeline = joblib.load(artifact_dir / PREPROCESSOR_FILE)

    model = TitanicNet(config.input_dim, config.hidden_dims, config.dropout)
    state = torch.load(artifact_dir / MODEL_FILE, map_location="cpu", weights_only=True)
    model.load_state_dict(state)
    model.eval()
    return model, preprocessor, metadata
