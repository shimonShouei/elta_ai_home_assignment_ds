# Data

This project uses **only** Kaggle's Titanic `train.csv`
(<https://www.kaggle.com/competitions/titanic/data>). Per the assignment,
`test.csv` and `gender_submission.csv` are **not** used; a train/validation
split is created from `train.csv` in code.

## Files

| File | Tracked in git? | Description |
|---|---|---|
| `titanic_sample.csv` | yes | A small 50-row sample (balanced 25/25) for quickly trying the inference UI without a download. |
| `titanic_train.csv`  | no (gitignored) | The full 891-row `train.csv`, fetched and cached automatically on first run. |

## How the full dataset is obtained

`src/data.py::get_data()` tries sources in order, stopping at the first success:

1. **Local cache** at `data/titanic_train.csv`: used on all runs after the first
   (skip with `force_download: true` in the config).
2. **Kaggle API**: downloads directly from the competition. Requires
   `~/.kaggle/kaggle.json` credentials and prior acceptance of the
   [Titanic competition rules](https://www.kaggle.com/c/titanic).
   Quick setup: `pip install kaggle` → go to kaggle.com → Account → API →
   "Create New Token" → save to `~/.kaggle/kaggle.json`.
3. **Public mirror**: the `datasciencedojo` GitHub copy, byte-for-byte identical
   to Kaggle's `train.csv` (same 891 rows, same columns). Used automatically
   when Kaggle credentials are absent or unconfigured — no account needed.
4. **Bundled sample**: `titanic_sample.csv`, used only if there is no network
   access at all (results will not be representative).

The resolved file is cached at `data/titanic_train.csv` so subsequent runs are
offline and reproducible. Force a refresh by setting `data.force_download: true`
in the config.
