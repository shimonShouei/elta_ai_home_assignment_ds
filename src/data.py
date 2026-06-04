"""Dataset acquisition and splitting for the Titanic assignment.

Per the assignment we use **only** Kaggle's ``train.csv``. The raw file is
fetched and cached locally so subsequent runs are fast and offline-friendly.

Acquisition order:
1. Local cache at ``data/titanic_train.csv`` (skipped if ``force_download=True``).
2. Official Kaggle API (requires ``~/.kaggle/kaggle.json`` credentials and
   acceptance of the competition rules at kaggle.com/c/titanic).
3. Public mirror (datasciencedojo GitHub), validated before accepting.
4. Bundled ``data/titanic_sample.csv``: last resort when there is no network.

Expected schema (Kaggle ``train.csv``)::

    PassengerId, Survived, Pclass, Name, Sex, Age, SibSp, Parch,
    Ticket, Fare, Cabin, Embarked
"""

from __future__ import annotations

import os
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

TARGET = "Survived"

EXPECTED_COLUMNS = [
    "PassengerId", "Survived", "Pclass", "Name", "Sex", "Age",
    "SibSp", "Parch", "Ticket", "Fare", "Cabin", "Embarked",
]

_MIRROR_URL = (
    "https://raw.githubusercontent.com/datasciencedojo/datasets/master/titanic.csv"
)

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = _REPO_ROOT / "data"
_CACHE_NAME = "titanic_train.csv"
_SAMPLE_NAME = "titanic_sample.csv"


def _validate(df: pd.DataFrame) -> pd.DataFrame:
    """Ensure the dataframe looks like the Titanic training set."""
    missing = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(
            f"Loaded data is missing expected columns: {missing}. "
            f"Got columns: {list(df.columns)}"
        )
    return df[EXPECTED_COLUMNS].copy()


def _try_kaggle(dest: Path) -> bool:
    """Download train.csv via the official Kaggle API. Returns success flag.

    Requires ``~/.kaggle/kaggle.json`` (or ``KAGGLE_USERNAME`` / ``KAGGLE_KEY``
    environment variables) and acceptance of the Titanic competition rules at
    https://www.kaggle.com/c/titanic.
    """
    try:
        import kaggle  # optional; may not be installed or configured
        kaggle.api.authenticate()
        dl_dir = dest.parent
        kaggle.api.competition_download_file(
            "titanic", "train.csv", path=str(dl_dir), force=True, quiet=True
        )
        # Kaggle wraps individual competition files in a zip.
        zip_path = dl_dir / "train.csv.zip"
        raw_path = dl_dir / "train.csv"
        if zip_path.exists():
            with zipfile.ZipFile(zip_path) as zf:
                zf.extract("train.csv", dl_dir)
            zip_path.unlink(missing_ok=True)
        if raw_path.exists():
            raw_path.rename(dest)
        if dest.exists():
            _validate(pd.read_csv(dest))
            return True
        return False
    except Exception as exc:
        print(f"[data] Kaggle API unavailable ({exc}). Trying mirror.")
        for f in [dest, dest.parent / "train.csv", dest.parent / "train.csv.zip"]:
            if f.exists():
                try:
                    f.unlink()
                except Exception:
                    pass
        return False


def _try_mirror(dest: Path) -> bool:
    """Download the public mirror of train.csv. Returns success flag."""
    try:
        req = urllib.request.Request(_MIRROR_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            content = resp.read()
        dest.write_bytes(content)
        _validate(pd.read_csv(dest))
        return True
    except Exception as exc:
        print(f"[data] Mirror download failed ({exc}).")
        if dest.exists():
            dest.unlink(missing_ok=True)
        return False


def get_data(
    data_dir: str | os.PathLike | None = None,
    force_download: bool = False,
) -> pd.DataFrame:
    """Return the raw Titanic training dataframe, fetching/caching as needed.

    Parameters
    ----------
    data_dir:
        Directory for the local cache. Defaults to the repo ``data/`` folder.
    force_download:
        If ``True``, ignore any cached copy and re-fetch from the mirror.
    """
    data_dir = Path(data_dir) if data_dir else DEFAULT_DATA_DIR
    data_dir.mkdir(parents=True, exist_ok=True)
    cache = data_dir / _CACHE_NAME

    if cache.exists() and not force_download:
        return _validate(pd.read_csv(cache))

    if _try_kaggle(cache):
        print(f"[data] Saved Titanic train.csv via Kaggle API to {cache}")
        return _validate(pd.read_csv(cache))

    if _try_mirror(cache):
        print(f"[data] Saved Titanic train.csv via public mirror to {cache}")
        return _validate(pd.read_csv(cache))

    sample = data_dir / _SAMPLE_NAME
    if sample.exists():
        print(
            "[data] WARNING: could not fetch the full dataset; "
            f"using the small bundled sample at {sample}. "
            "Results will not be representative."
        )
        return _validate(pd.read_csv(sample))

    raise RuntimeError(
        "Could not obtain the Titanic dataset from the public mirror or the "
        f"bundled sample. Check your network or place a copy of train.csv at {cache}."
    )


def load_inference_csv(path: str | os.PathLike) -> pd.DataFrame:
    """Load an arbitrary CSV for inference and validate its feature columns.

    The target column (``Survived``) is optional: when present metrics can be
    reported; when absent only predictions are produced.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"CSV not found: {path}")
    df = pd.read_csv(path)
    feature_cols = [c for c in EXPECTED_COLUMNS if c != TARGET]
    missing = [c for c in feature_cols if c not in df.columns]
    if missing:
        raise ValueError(
            f"Inference CSV is missing required feature columns: {missing}."
        )
    return df


def split_data(
    df: pd.DataFrame,
    val_size: float = 0.2,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Stratified train/validation split on the target column.

    Stratifying preserves the ~38% survival rate in both splits, keeping
    validation metrics stable and comparable across runs.
    """
    train_df, val_df = train_test_split(
        df,
        test_size=val_size,
        random_state=seed,
        stratify=df[TARGET],
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)
