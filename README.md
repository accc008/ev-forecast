# EV Price Forecasting — Baseline & Diagnostics

## Dataset & Cleaning
- **Source:** `data/EV_dataset.csv` (250,000 rows, 22 columns, 0 exact duplicates, uniform `release_year` counts from 2012 to 2025).
- **Checkpoint:** `data/EV_clean.csv` after dropping 1 non-positive `price_usd` row (`<= 0`).
- **Leakage findings:**
  - `target_high_efficiency` is a deterministic threshold on `efficiency_score` (`>= 5.0`), so classification on it without dropping `efficiency_score` would leak the label.
  - `price_usd` is overwhelmingly driven by `battery_kwh` (Pearson `r = 0.8301`).

## Split & Evaluation
- **Time-based split:** Train on `release_year <= 2023` (213,996 rows); test on `release_year >= 2024` (36,003 rows).

| Model / Feature Set | MAE (USD) | RMSE (USD) | R² |
| --- | ---: | ---: | ---: |
| Median baseline | 5,815.79 | 7,248.03 | -0.0000 |
| Full `HistGBR` (all specs) | 3,481.14 | 4,030.95 | 0.6907 |
| `battery_kwh` only `HistGBR` | 3,481.06 | 4,030.44 | 0.6908 |

## Repository Scripts
- `train_baseline.py` — Time-based train/test split and `HistGradientBoostingRegressor` benchmark.
- `diagnose_ev.py` — Permutation importance and error breakdown by `release_year` and `manufacturer`.

