"""Preprocessing pipeline for the Titanic dataset.

The whole transform is expressed as a single scikit-learn :class:`Pipeline` so it
can be **fit once during training and pickled to disk**, then reloaded at
inference time to apply *identical* transformations. This avoids the classic
train/serve skew bug where preprocessing is reimplemented (and subtly differs)
in the serving path.

Pipeline stages
---------------
1. ``FeatureEngineer``: a custom transformer that derives informative features
   from the raw columns (``Title`` from the name, ``FamilySize``, ``IsAlone``,
   cabin ``Deck``, ``HasCabin``, ``NumCabins``, ``TicketGroup``,
   ``FarePerPerson``, ``IsChild``, ``IsMother``) and drops high-cardinality
   identifiers that would not generalise (``Name``, ``Ticket``, ``Cabin``,
   ``PassengerId``).
2. ``ColumnTransformer``:
     * numeric features: median imputation + standardisation;
     * categorical features: most-frequent imputation + one-hot encoding.

The class lives in this module (not a notebook) precisely so that
``joblib.load`` can reconstruct the pickled pipeline in ``train.py`` and
``ds_app.py`` alike.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

# Title buckets: rare honorifics are collapsed so one-hot columns stay stable
# and don't overfit to a handful of passengers.
_TITLE_MAP = {
    "Mr": "Mr",
    "Miss": "Miss",
    "Mrs": "Mrs",
    "Master": "Master",
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs",
    "Lady": "Rare",
    "Countess": "Rare",
    "Dona": "Rare",
    "Dr": "Rare",
    "Rev": "Rare",
    "Col": "Rare",
    "Major": "Rare",
    "Capt": "Rare",
    "Sir": "Rare",
    "Don": "Rare",
    "Jonkheer": "Rare",
}

# Features fed into the ColumnTransformer after engineering.
# "family": derived aggregate features (default, original behaviour).
# "raw":    keep SibSp and Parch individually instead.
# Features shared by both sets (added on top of the set-specific family columns).
_EXTRA_NUMERIC: list[str] = []  # FarePerPerson/IsChild/IsMother/NumCabins were explored but degraded val F1; kept in FeatureEngineer for reference
NUMERIC_FEATURES_FAMILY = ["Pclass", "Age", "Fare", "FamilySize", "IsAlone",
                           "HasCabin", "TicketGroup"] + _EXTRA_NUMERIC
NUMERIC_FEATURES_RAW    = ["Pclass", "Age", "Fare", "SibSp", "Parch",
                           "HasCabin", "TicketGroup"] + _EXTRA_NUMERIC
NUMERIC_FEATURES = NUMERIC_FEATURES_FAMILY  # backward-compat alias
CATEGORICAL_FEATURES = ["Sex", "Embarked", "Title", "Deck"]


class FeatureEngineer(BaseEstimator, TransformerMixin):
    """Derive engineered columns from the raw Titanic schema.

    Stateless w.r.t. fitting (the downstream imputers learn statistics), but
    implemented as a transformer so it composes inside an sklearn ``Pipeline``
    and is pickled along with the rest of the preprocessing.
    """

    def __init__(self, feature_set: str = "family"):
        self.feature_set = feature_set

    def fit(self, X: pd.DataFrame, y=None):  # noqa: N803 (sklearn convention)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:  # noqa: N803
        df = X.copy()

        # --- Title from the name, e.g. "Braund, Mr. Owen Harris" -> "Mr" ---
        title = df["Name"].str.extract(r",\s*([^\.]+)\.", expand=False).str.strip()
        df["Title"] = title.map(_TITLE_MAP).fillna("Rare")

        # --- Family structure (always computed; selection happens below) ---
        df["FamilySize"] = df["SibSp"].fillna(0) + df["Parch"].fillna(0) + 1
        df["IsAlone"] = (df["FamilySize"] == 1).astype(int)

        # --- Cabin -> deck letter + presence flag ---
        cabin = df["Cabin"].astype("object")
        df["HasCabin"] = cabin.notna().astype(int)
        df["Deck"] = cabin.str[0]
        df["Deck"] = df["Deck"].where(df["Deck"].notna(), "Unknown")

        # --- Shared tickets often indicate groups travelling together ---
        ticket_counts = df["Ticket"].map(df["Ticket"].value_counts())
        df["TicketGroup"] = ticket_counts.fillna(1).astype(float)

        # --- Fare per person: the recorded Fare is the *group* ticket total, so
        #     dividing by the number sharing the ticket recovers an honest
        #     per-passenger price (a family on one ticket isn't really "richer").
        #     Missing Fare stays NaN and is median-imputed downstream. ---
        df["FarePerPerson"] = df["Fare"].astype(float) / df["TicketGroup"].clip(lower=1)

        # --- Child flag: encodes the non-linear "children first" effect that a
        #     single scaled Age cannot. NaN Age compares False -> not a child. ---
        df["IsChild"] = (df["Age"] < 12).astype(int)

        # --- Mother flag: adult women travelling with at least one child
        #     (Title != "Miss" excludes most unmarried girls). ---
        df["IsMother"] = (
            (df["Sex"] == "female")
            & (df["Parch"].fillna(0) > 0)
            & (df["Age"].fillna(0) > 18)
            & (df["Title"] != "Miss")
        ).astype(int)

        # --- Cabin count: some tickets list several cabins (larger parties);
        #     missing cabin -> 0. ---
        df["NumCabins"] = df["Cabin"].fillna("").astype(str).str.split().apply(len).astype(float)

        numeric = NUMERIC_FEATURES_RAW if self.feature_set == "raw" else NUMERIC_FEATURES_FAMILY
        return df[numeric + CATEGORICAL_FEATURES]


def _make_onehot() -> OneHotEncoder:
    """OneHotEncoder compatible across scikit-learn versions."""
    try:  # sklearn >= 1.2
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:  # pragma: no cover - older sklearn
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def build_preprocessor(feature_set: str = "family") -> Pipeline:
    """Return an *unfitted* preprocessing pipeline (raw dataframe -> dense array).

    Args:
        feature_set: ``"family"`` uses the derived ``FamilySize`` / ``IsAlone``
            columns (default); ``"raw"`` keeps ``SibSp`` and ``Parch`` directly.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", _make_onehot()),
        ]
    )
    numeric_cols = NUMERIC_FEATURES_RAW if feature_set == "raw" else NUMERIC_FEATURES_FAMILY
    column_transformer = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, numeric_cols),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )
    return Pipeline(
        steps=[
            ("engineer", FeatureEngineer(feature_set=feature_set)),
            ("columns", column_transformer),
        ]
    )


def get_feature_names(preprocessor: Pipeline) -> list[str]:
    """Best-effort human-readable names for the transformed feature columns."""
    try:
        ct: ColumnTransformer = preprocessor.named_steps["columns"]
        return list(ct.get_feature_names_out())
    except Exception:
        n = preprocessor.transform  # type: ignore[attr-defined]
        return [f"f{i}" for i in range(getattr(n, "n_features_in_", 0))]


def to_float_array(preprocessor: Pipeline, df: pd.DataFrame) -> np.ndarray:
    """Transform a raw dataframe into a dense float32 array for PyTorch."""
    arr = preprocessor.transform(df)
    if hasattr(arr, "toarray"):  # guard against sparse output
        arr = arr.toarray()
    return np.asarray(arr, dtype=np.float32)
