#!/usr/bin/env python
"""Streamlit app for the Titanic survival classifier.

Tabs:

* **Validation evaluation**: reproduces the held-out validation split (same
  seed as training), runs the saved model on it, and shows metrics + plots,
  plus a head-to-head table against the RandomForest baseline.

* **Inference**: point the app at any CSV (path or upload), load the trained
  model from disk, run inference, and view/download predictions. If the CSV
  includes a ``Survived`` column, full evaluation metrics and plots are shown
  too; otherwise predictions are produced without ground-truth metrics.

* **Explainability**: global SHAP feature-importance (beeswarm + bar) for the
  loaded model over the validation split.

* **Compare models**: every discovered artifact run side by side, including
  baseline metrics.

Run with:  ``streamlit run ds_app.py``
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

from src.artifacts import (
    load_artifacts,
    load_baseline,
    load_metadata,
    scan_artifact_dirs,
)
from src.baseline import baseline_proba
from src.data import TARGET, get_data, load_inference_csv, split_data
from src.evaluate import (
    compute_metrics,
    plot_confusion_matrix,
    plot_proba_hist,
    plot_roc_curve,
)
from src.explain import compute_shap_summary
from src.features import to_float_array
from src.model import predict

st.set_page_config(page_title="Titanic Survival Classifier", page_icon="🚢", layout="wide")


# --------------------------------------------------------------------------- #
# Cached resource loaders                                                      #
# --------------------------------------------------------------------------- #
@st.cache_resource(show_spinner=False)
def _load_model(artifact_dir: str):
    return load_artifacts(artifact_dir)


@st.cache_data(show_spinner=False)
def _load_raw_data():
    return get_data()


@st.cache_resource(show_spinner=False)
def _load_baseline(artifact_dir: str):
    return load_baseline(artifact_dir)


@st.cache_resource(show_spinner="Computing SHAP values...")
def _shap_summary_figs(artifact_dir: str):
    """Reconstruct the validation split and compute global SHAP figures (once)."""
    model, preprocessor, metadata = load_artifacts(artifact_dir)
    cfg = metadata.get("config", {})
    df = _load_raw_data()
    _, val_df = split_data(df, val_size=cfg.get("val_size", 0.2), seed=cfg.get("seed", 42))
    X_val = to_float_array(preprocessor, val_df.drop(columns=[TARGET]))
    names = metadata.get("feature_names") or [f"f{i}" for i in range(X_val.shape[1])]
    return compute_shap_summary(model, X_val, names, seed=cfg.get("seed", 42))


def _metrics_row(metrics: dict) -> None:
    """Render the headline metrics as Streamlit metric cards."""
    cols = st.columns(5)
    order = [("accuracy", "Accuracy"), ("precision", "Precision"),
             ("recall", "Recall"), ("f1", "F1"), ("roc_auc", "ROC-AUC")]
    for col, (key, label) in zip(cols, order):
        val = metrics.get(key, float("nan"))
        col.metric(label, "-" if val != val else f"{val:.3f}")


def _show_evaluation(y_true, y_pred, y_proba) -> None:
    """Metrics cards + the three diagnostic plots."""
    metrics = compute_metrics(y_true, y_pred, y_proba)
    _metrics_row(metrics)
    c1, c2, c3 = st.columns(3)
    with c1:
        st.pyplot(plot_confusion_matrix(y_true, y_pred))
    with c2:
        st.pyplot(plot_roc_curve(y_true, y_proba))
    with c3:
        st.pyplot(plot_proba_hist(y_proba, y_true))


# --------------------------------------------------------------------------- #
# Sidebar: model selection                                                     #
# --------------------------------------------------------------------------- #
st.sidebar.title("🚢 Titanic Classifier")
st.sidebar.caption("PyTorch MLP · trainer + inference UI")

models_root = st.sidebar.text_input("Models root directory", value="models")
artifact_dirs = scan_artifact_dirs(models_root)

model = preprocessor = metadata = None
chosen_dir: Path | None = None

if artifact_dirs:
    dir_names = [d.name for d in artifact_dirs]
    if len(artifact_dirs) == 1:
        chosen_dir = artifact_dirs[0]
        st.sidebar.caption(f"Model: **{chosen_dir.name}**")
    else:
        chosen_name = st.sidebar.selectbox("Active model", dir_names, index=0)
        chosen_dir = artifact_dirs[dir_names.index(chosen_name)]

    try:
        model, preprocessor, metadata = _load_model(str(chosen_dir))
        st.sidebar.success("Model loaded.")
        cfg = metadata.get("config", {})
        st.sidebar.markdown(
            f"**Feature set:** {cfg.get('feature_set', 'family')}  \n"
            f"**Architecture:** MLP {cfg.get('hidden_dims')}  \n"
            f"**Input features:** {cfg.get('input_dim')}  \n"
            f"**Trained (UTC):** {metadata.get('created_utc', '')[:19]}"
        )
        with st.sidebar.expander("Saved validation metrics"):
            st.json(metadata.get("validation_metrics", {}))
    except FileNotFoundError as exc:
        st.sidebar.error(str(exc))
    except Exception as exc:  # pragma: no cover
        st.sidebar.error(f"Failed to load model: {exc}")
else:
    st.sidebar.warning("No trained models found.")

threshold = st.sidebar.slider("Decision threshold", 0.05, 0.95, 0.50, 0.05)


# --------------------------------------------------------------------------- #
# Main                                                                         #
# --------------------------------------------------------------------------- #
st.title("Titanic Survival Classification")

if model is None:
    st.warning(
        "No trained model found. Train one first:\n\n"
        "```bash\npython train.py\n```\n\n"
        "then point the sidebar at the models root (default: `models`)."
    )
    st.stop()

tab_eval, tab_infer, tab_explain, tab_compare = st.tabs(
    ["📊 Validation evaluation", "🔮 Inference", "🔎 Explainability", "📋 Compare models"]
)

# ---- Tab 1: validation evaluation ---------------------------------------- #
with tab_eval:
    st.subheader("Held-out validation performance")
    st.markdown(
        "The validation split is reconstructed with the **same seed** used in "
        "training, then scored with the loaded model, so these numbers match "
        "the training run and stay honest (the model never trained on these rows)."
    )
    cfg = metadata.get("config", {})
    try:
        df = _load_raw_data()
        _, val_df = split_data(df, val_size=cfg.get("val_size", 0.2),
                               seed=cfg.get("seed", 42))
        X_val = to_float_array(preprocessor, val_df.drop(columns=[TARGET]))
        y_val = val_df[TARGET].to_numpy()
        y_pred, y_proba = predict(model, X_val, threshold=threshold)
        st.caption(f"Validation rows: {len(val_df)} · threshold: {threshold:.2f}")
        _show_evaluation(y_val, y_pred, y_proba)

        # ---- MLP vs RandomForest baseline ------------------------------- #
        st.markdown("#### MLP vs RandomForest baseline")
        baseline = _load_baseline(str(chosen_dir))
        if baseline is None:
            st.info(
                "This artifact has no saved baseline. Re-train with "
                "`train_baseline: true` in the config to enable the comparison."
            )
        else:
            b_proba = baseline_proba(baseline, X_val)
            b_pred = (b_proba >= threshold).astype(int)
            mlp_m = compute_metrics(y_val, y_pred, y_proba)
            base_m = compute_metrics(y_val, b_pred, b_proba)
            cmp_df = pd.DataFrame(
                [
                    {"Model": "PyTorch MLP", **{k: round(mlp_m.get(k, float("nan")), 4)
                     for k in ("accuracy", "precision", "recall", "f1", "roc_auc")}},
                    {"Model": "RandomForest", **{k: round(base_m.get(k, float("nan")), 4)
                     for k in ("accuracy", "precision", "recall", "f1", "roc_auc")}},
                ]
            )
            st.dataframe(cmp_df, width="stretch", hide_index=True)
            st.caption(f"Both scored on the same validation split at threshold {threshold:.2f}.")

        hist_png = chosen_dir / "training_history.png"
        if hist_png.exists():
            with st.expander("Training history"):
                st.image(str(hist_png))
    except Exception as exc:
        st.error(f"Could not reproduce validation evaluation: {exc}")

# ---- Tab 2: inference ----------------------------------------------------- #
with tab_infer:
    st.subheader("Run inference on a CSV")
    st.markdown(
        "Provide a CSV with the Titanic feature columns "
        "(`Pclass, Name, Sex, Age, SibSp, Parch, Ticket, Fare, Cabin, Embarked`). "
        "A `Survived` column is **optional**; include it to also see evaluation "
        "metrics and plots."
    )

    col_a, col_b = st.columns([2, 1])
    with col_a:
        csv_path = st.text_input("Path to CSV", value="data/titanic_sample.csv")
    with col_b:
        uploaded = st.file_uploader("…or upload a CSV", type=["csv"])

    run = st.button("Run inference", type="primary")

    if run:
        try:
            if uploaded is not None:
                raw = pd.read_csv(uploaded)
                # Validate columns via the shared loader logic.
                missing = [c for c in ["Pclass", "Name", "Sex", "Age", "SibSp",
                                       "Parch", "Ticket", "Fare", "Cabin", "Embarked"]
                           if c not in raw.columns]
                if missing:
                    raise ValueError(f"Uploaded CSV is missing columns: {missing}")
                source = "uploaded file"
            else:
                raw = load_inference_csv(csv_path)
                source = csv_path

            X = to_float_array(preprocessor, raw.drop(columns=[TARGET], errors="ignore"))
            y_pred, y_proba = predict(model, X, threshold=threshold)

            out = raw.copy()
            out["pred_survived"] = y_pred
            out["pred_proba"] = y_proba.round(4)

            st.success(f"Scored {len(out)} rows from {source} "
                       f"(threshold {threshold:.2f}).")

            if TARGET in raw.columns and raw[TARGET].notna().all():
                st.markdown("#### Evaluation (ground-truth `Survived` present)")
                _show_evaluation(raw[TARGET].to_numpy(), y_pred, y_proba)
            else:
                st.info("No `Survived` column, showing predictions only.")
                st.pyplot(plot_proba_hist(y_proba))

            st.markdown("#### Predictions")
            st.dataframe(out, width="stretch", height=350)
            st.download_button(
                "⬇️ Download predictions CSV",
                data=out.to_csv(index=False).encode("utf-8"),
                file_name="titanic_predictions.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(f"Inference failed: {exc}")

# ---- Tab 3: explainability ------------------------------------------------ #
with tab_explain:
    st.subheader("Global feature importance (SHAP)")
    st.markdown(
        "SHAP attributes each prediction to the model's input features. The "
        "**beeswarm** shows how every feature pushes survival probability up or "
        "down across the validation set; the **bar** ranks features by mean "
        "absolute impact. Values are in the model's *transformed* feature space "
        "(post one-hot / scaling), so names like `cat__Sex_male` are encoded "
        "columns."
    )
    if st.button("Compute SHAP summary", type="primary"):
        try:
            with st.spinner("Explaining the model on the validation split..."):
                fig_bee, fig_bar = _shap_summary_figs(str(chosen_dir))
            c1, c2 = st.columns(2)
            with c1:
                st.markdown("**Beeswarm** (per-row contributions)")
                st.pyplot(fig_bee)
            with c2:
                st.markdown("**Mean |SHAP|** (overall importance)")
                st.pyplot(fig_bar)
        except Exception as exc:
            st.error(f"Could not compute SHAP values: {exc}")
    else:
        st.caption("Click the button to compute SHAP values (cached after the first run).")

# ---- Tab 4: model comparison ---------------------------------------------- #
with tab_compare:
    st.subheader("All trained models")
    st.markdown(
        "Every artifact directory found under the models root is listed here. "
        "Train additional runs with a different `--out-dir` or `--feature-set` "
        "to populate this table."
    )

    rows = []
    for d in artifact_dirs:
        try:
            meta = load_metadata(d)
        except Exception:
            continue
        cfg = meta.get("config", {})
        m = meta.get("validation_metrics", {})
        bm = meta.get("baseline_metrics", {})

        def _fmt(v):
            return round(v, 4) if isinstance(v, float) else v

        rows.append({
            "Run": d.name,
            "Feature set": cfg.get("feature_set", "family"),
            "Architecture": str(cfg.get("hidden_dims", [])),
            "Input dim": cfg.get("input_dim", "?"),
            "Accuracy": _fmt(m.get("accuracy", float("nan"))),
            "Precision": _fmt(m.get("precision", float("nan"))),
            "Recall": _fmt(m.get("recall", float("nan"))),
            "F1": _fmt(m.get("f1", float("nan"))),
            "ROC-AUC": _fmt(m.get("roc_auc", float("nan"))),
            "Baseline F1": _fmt(bm.get("f1", float("nan"))),
            "Baseline ROC-AUC": _fmt(bm.get("roc_auc", float("nan"))),
            "Trained (UTC)": meta.get("created_utc", "")[:19],
        })

    if not rows:
        st.info("No model metadata available.")
    else:
        df_cmp = pd.DataFrame(rows)
        st.dataframe(df_cmp, width="stretch", hide_index=True)

        if len(rows) > 1:
            fig, axes = plt.subplots(1, 2, figsize=(10, 4))
            for ax, col in zip(axes, ["F1", "ROC-AUC"]):
                vals = df_cmp[col].tolist()
                names = df_cmp["Run"].tolist()
                bars = ax.bar(names, vals, color="#1f77b4")
                ax.set_ylim(0, 1)
                ax.set_title(col)
                ax.set_ylabel("Score")
                ax.tick_params(axis="x", rotation=20)
                for bar, v in zip(bars, vals):
                    ax.text(bar.get_x() + bar.get_width() / 2, v + 0.01,
                            f"{v:.3f}", ha="center", fontsize=9)
            plt.tight_layout()
            st.pyplot(fig)
