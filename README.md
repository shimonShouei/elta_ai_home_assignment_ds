# 🚢 Titanic Survival Classification: End-to-End PyTorch Pipeline

An end-to-end binary-classification pipeline that predicts Titanic passenger
survival from Kaggle's `train.csv`. It covers the full data-science lifecycle:

- **EDA** in a Jupyter notebook,
- a reusable **preprocessing + feature-engineering** pipeline (scikit-learn),
- a **PyTorch** classifier trained by a standalone, **YAML-config-driven** script,
- a **RandomForest baseline** trained alongside it for an honest comparison,
- **SHAP** global explainability,
- and a **Streamlit** app tying together validation evaluation, interactive
  inference, explainability, and model comparison.

> **Data policy (per the assignment):** only Kaggle's `train.csv` is used.
> `test.csv` / `gender_submission.csv` are never touched. The train/validation
> split is created in code from `train.csv`.

## Results (held-out validation, seed 42)

| Metric | PyTorch MLP | RandomForest baseline |
|---|---|---|
| Accuracy | **0.804** | 0.810 |
| Precision | 0.730 | 0.754 |
| Recall | 0.783 | 0.754 |
| F1 | 0.755 | 0.754 |
| ROC-AUC | **0.866** | 0.838 |

The MLP edges out the baseline on ROC-AUC (better-ranked probabilities) while the
two are neck-and-neck on threshold metrics — exactly the kind of sanity check a
baseline is there to provide.

<p>
  <img src="assets/confusion_matrix.png" width="32%" />
  <img src="assets/roc_curve.png" width="32%" />
  <img src="assets/proba_hist.png" width="32%" />
</p>

---

## Project structure

```
.
├── train.py                 # Standalone training script (fetch → preprocess → train → save)
├── ds_app.py                # Streamlit app: eval + inference + explainability + compare
├── eda.ipynb                # Exploratory data analysis (with embedded outputs)
├── config.yaml              # Default training config (all hyper-parameters live here)
├── config_raw.yaml          # Variant config: "raw" feature set → models/raw
├── requirements.txt
├── src/
│   ├── data.py             # Dataset fetching (mirror → sample) + stratified split
│   ├── features.py         # Picklable sklearn preprocessing Pipeline + feature engineering
│   ├── config.py           # ExperimentConfig: parse config.yaml → TrainConfig
│   ├── model.py            # PyTorch MLP + train/evaluate/predict helpers
│   ├── baseline.py         # RandomForest baseline (trained on the same features)
│   ├── explain.py          # SHAP global feature-importance figures
│   ├── evaluate.py         # Metrics + plotting (shared by train.py and the app)
│   └── artifacts.py        # Save/load the {model, preprocessor, baseline, metadata} bundle
├── data/
│   ├── titanic_sample.csv  # Small 50-row sample for quick inference demos
│   └── README.md           # How the full dataset is fetched
├── models/                 # Trained artifacts land here (git-ignored; regenerate)
└── assets/                 # Figures used in this README
```

---

## Setup & installation

```bash
git clone https://github.com/shimonShouei/elta_ai_home_assignment_ds.git
cd elta_ai_home_assignment_ds

python -m venv .venv
# Windows:  .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate

pip install -r requirements.txt
```

**Python 3.9+** is supported. The dataset is downloaded automatically on first
run (see [`data/README.md`](data/README.md) for the full fetch strategy).

**Dataset acquisition order** (first success wins):

1. **Kaggle API** — byte-identical to the competition file. Requires
   `~/.kaggle/kaggle.json` (or `KAGGLE_USERNAME`/`KAGGLE_KEY` env vars) and
   acceptance of the [Titanic competition rules](https://www.kaggle.com/c/titanic).
2. **Public mirror** — a GitHub-hosted copy of the identical file; used when
   Kaggle credentials are absent or unconfigured.
3. **Bundled sample** (`data/titanic_sample.csv`) — 50-row fallback for
   fully offline environments.

---

## Run

### 1) Explore the data (optional)

```bash
jupyter notebook eda.ipynb
```
The notebook already contains executed outputs; re-run all cells to reproduce.

### 2) Train the model

```bash
python train.py                          # uses config.yaml
python train.py --config config_raw.yaml # a different experiment
```
This fetches `train.csv`, makes a stratified train/val split, fits the
preprocessing pipeline **on the training split only**, trains the PyTorch MLP
with early stopping, fits the RandomForest baseline on the same features,
evaluates both on validation, and writes artifacts to the configured `out_dir`:

```
models/
├── model.pt            # PyTorch state_dict
├── preprocessor.joblib # fitted sklearn preprocessing pipeline
├── baseline.joblib     # fitted RandomForest baseline (optional; omit via config)
└── metadata.json       # config, MLP + baseline metrics, feature names, provenance
```

**Configuration.** All hyper-parameters live in a YAML file — there are no CLI
hyper-parameter flags; `--config` (default `config.yaml`) is the only argument.
To run a new experiment, copy `config.yaml` and edit it:

```yaml
seed: 42
val_size: 0.2
feature_set: family      # "family" or "raw"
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
  train_baseline: true    # set false to skip the RandomForest baseline
data:
  data_dir: null
  force_download: false    # true -> ignore the cached CSV and re-fetch
```

**Feature sets** (`feature_set`):

| Value | Numeric family features | Notes |
|---|---|---|
| `family` (default) | `FamilySize`, `IsAlone` | derived aggregates |
| `raw` | `SibSp`, `Parch` | original counts; cleaner monotonic signal in SibSp |

Point each config's `out_dir` at its own subdirectory so multiple experiments
coexist and show up together in the app's **Compare models** tab:

```
models/
├── model.pt          # default run (config.yaml, out_dir: models)
├── preprocessor.joblib
├── baseline.joblib
├── metadata.json
└── raw/              # python train.py --config config_raw.yaml (out_dir: models/raw)
    ├── model.pt
    ├── preprocessor.joblib
    ├── baseline.joblib
    └── metadata.json
```

### 3) Launch the app

```bash
streamlit run ds_app.py
```

The sidebar **"Models root directory"** (default `models`) is scanned
automatically — every subdirectory containing a complete artifact set appears
in the **Active model** dropdown, defaulting to the most recently trained run.

- **📊 Validation evaluation** tab: reconstructs the held-out validation split
  (same seed as training), scores it with the active model, and shows metrics +
  confusion matrix + ROC + probability histogram, plus a **MLP-vs-RandomForest
  baseline** table at the current decision threshold.
- **🔮 Inference** tab: provide a **CSV path** or **upload** a file, run
  inference with the active model, and view/download predictions. If the CSV
  includes a `Survived` column, full evaluation metrics and plots are shown;
  otherwise predictions are produced without ground truth.
  Try it instantly with the bundled `data/titanic_sample.csv`.
- **🔎 Explainability** tab: computes **global SHAP** feature importance over the
  validation split (beeswarm of per-row contributions + mean-|SHAP| ranking),
  cached after the first run.
- **📋 Compare models** tab: metrics table across all discovered runs — including
  baseline F1 / ROC-AUC columns — plus a side-by-side F1 / ROC-AUC bar chart when
  more than one model exists.

## App screenshots

**Validation evaluation** — held-out metrics, confusion matrix, ROC curve, and MLP-vs-baseline comparison:

<p><img src="assets/app_validation.png" width="100%" /></p>

**Explainability** — global SHAP feature importance (beeswarm + mean |SHAP| bar):

<p><img src="assets/app_explainability.png" width="100%" /></p>

---

## Architecture & design choices

**Shared library, no train/serve skew.** All three entry points (notebook,
`train.py`, `ds_app.py`) import the same `src/` modules. Preprocessing is a
single scikit-learn `Pipeline` that is **fit once during training and pickled**
(`preprocessor.joblib`), then reloaded verbatim at inference, so the transforms
applied at serving time are guaranteed identical to training. The custom
`FeatureEngineer` transformer lives in `src/features.py` (not a notebook) so
`joblib.load` can always reconstruct it.

**Configuration-driven training.** Every run is fully described by a YAML file
(`src/config.py` parses it into an `ExperimentConfig`, which builds the
`TrainConfig` that gets serialised into the artifact). There are no command-line
hyper-parameters, so a run is reproducible from a single versioned file and
experiments are diffable.

**Feature engineering (motivated by the EDA).**
- `Title` extracted from `Name` (rare honorifics collapsed to `Rare`).
- Family features — two selectable strategies via the config `feature_set`:
  - `family` (default): `FamilySize = SibSp + Parch + 1` and an `IsAlone` flag.
  - `raw`: keep `SibSp` and `Parch` individually (SibSp has a cleaner monotonic
    signal; Parch mixes parents and children whose survival pressures oppose).
- `Deck` (first letter of `Cabin`, `Unknown` if missing) and a `HasCabin` flag.
- `TicketGroup` = number of passengers sharing a ticket (proxy for travelling groups).
- Numeric features median-imputed + standardised; categoricals most-frequent-imputed + one-hot.
- High-cardinality identifiers (`PassengerId`, raw `Name`, `Ticket`, `Cabin`) are dropped.

> **Explored but excluded:** `FarePerPerson` (Fare / TicketGroup), `IsChild`
> (Age < 12), `IsMother` (adult female with Parch > 0), and `NumCabins` were
> all engineered and evaluated. Including any of them consistently degraded
> validation F1 and ROC-AUC — likely because the MLP already extracts the
> relevant signal from the underlying raw features (`Fare`, `Age`, `Sex`,
> `Parch`) and the derived columns add noise at this dataset size. They remain
> in `src/features.py`'s `FeatureEngineer` for reference; re-enable them by
> populating `_EXTRA_NUMERIC` if you want to experiment.

**Model.** A compact PyTorch MLP (`Linear → BatchNorm → ReLU → Dropout` blocks,
default hidden dims `[64, 32]`) emitting a single logit. Trained with
`BCEWithLogitsLoss` (numerically stable), Adam + weight decay (L2), a
**class-weighted** loss to handle the ~38% survival imbalance, and **early
stopping** on validation loss. Everything is **seeded** for reproducibility.

<p><img src="assets/training_history.png" width="70%" /></p>

**Baseline (RandomForest).** A classical ensemble is trained on the **same
transformed feature matrix** the MLP sees (`src/baseline.py`), so the comparison
is apples-to-apples with no second preprocessing path to drift. Its metrics are
computed by the same `src/evaluate.py` code and saved into `metadata.json`, then
surfaced in the app (eval-tab table + Compare-tab columns). A neural net should
beat — or at least match — a well-tuned RandomForest; shipping both keeps that
claim honest.

**Explainability (SHAP).** `src/explain.py` produces global feature-importance
figures (a beeswarm of per-row contributions and a mean-|SHAP| ranking) in the
model's transformed feature space. It tries the fast `shap.DeepExplainer` and
falls back to the model-agnostic `shap.KernelExplainer`; computation is seeded
and row-capped, and the app caches the result.

**Evaluation strategy.** A single stratified train/validation split (default
80/20) keeps the survival rate consistent across splits. Reported metrics are
accuracy, precision, recall, F1, and ROC-AUC, plus a confusion matrix, ROC
curve, and predicted-probability histogram. A decision-threshold slider in the
app lets you trade precision against recall live.

**Robustness.** The dataset loader degrades gracefully (Kaggle → public mirror →
bundled sample) and validates the schema; inference validates required columns;
the app surfaces clear errors (e.g. missing artifacts, malformed CSVs) instead
of crashing.

---

## Future work

- **Family/group survival rate.** Engineer a feature capturing whether other
  members of a passenger's family or travelling group survived (grouped by
  surname and/or shared `Ticket`). This is one of the strongest known signals on
  this dataset (survival was highly correlated within groups). It must be
  computed **fold-safe** (derive group statistics from the training split only,
  leaving each passenger out of their own group aggregate) to avoid target
  leakage into the validation metrics.

---

## Reproducibility notes

- All randomness (Python / NumPy / PyTorch, plus the RandomForest baseline) is
  seeded via the config `seed` (default 42).
- The validation split is derived deterministically from the seed, so the app's
  "Validation evaluation" tab exactly reproduces the metrics printed by `train.py`.
- The full dataset is cached at `data/titanic_train.csv` after first download.
- Notebook execution on very old matplotlib (`3.6.x`) may require
  `pip install "matplotlib-inline==0.1.6"`; newer matplotlib needs no pin.
