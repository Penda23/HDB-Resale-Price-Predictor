# HDB Resale Price Prediction

A machine learning pipeline that predicts the resale price of Singapore HDB flats from transaction records. It trains linear regression models (Linear Regression, Ridge and Lasso), tunes their hyperparameters, and evaluates the best one on a held-out test set.

## Table of Contents

- [Project Structure](#project-structure)
- [Dataset](#dataset)
- [Setup](#setup)
- [Usage](#usage)
- [Pipeline Overview](#pipeline-overview)
- [Configuration](#configuration)
- [Results](#results)

## Project Structure

```
regression/
├── data/
│   └── resale_transactions.csv   # Raw HDB resale transactions
├── src/
│   ├── config.yaml               # Pipeline configuration
│   ├── data_preparation.py       # Data cleaning and preprocessing
│   └── model_training.py         # Model training, tuning and evaluation
├── eda.ipynb                     # Exploratory data analysis
├── main.py                       # Pipeline entry point
├── requirements.txt              # Python dependencies
└── README.md
```

## Dataset

`data/resale_transactions.csv` has **88,688 resale transactions** from **January 2015 to June 2019**. After duplicates are removed, 84,465 rows remain.

| Column                    | Description                                        |
| ------------------------- | -------------------------------------------------- |
| `month`                   | Month of the transaction (`YYYY-MM`)               |
| `town_id` / `town_name`   | Town where the flat is located                     |
| `flat_type`               | Flat type, e.g. `3 ROOM`, `EXECUTIVE`              |
| `flatm_id` / `flatm_name` | Flat model, e.g. `Improved`, `Model A`             |
| `block`, `street_name`    | Address                                            |
| `storey_range`            | Storey range, e.g. `07 TO 09`                      |
| `floor_area_sqm`          | Floor area in square metres                        |
| `lease_commence_date`     | Year the lease started                             |
| `remaining_lease`         | Remaining lease, e.g. `70 years 03 months` or `81` |
| `resale_price`            | **Target**: resale price in SGD                    |

## Setup

The project runs in the `hdbenv` conda environment (Python 3.11):

```bash
conda activate hdbenv
pip install pyyaml        # only if it is missing
```

> [!WARNING]
> Don't run `pip install -r requirements.txt` inside `hdbenv`. The pinned versions in that file would downgrade the environment's numpy and pandas.

To use a fresh environment instead (Python 3.10–3.12):

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Usage

From the project root:

```bash
python main.py
```

The pipeline logs validation metrics for each model, the name of the best model, and that model's final scores on the test set.

> [!NOTE]
> `ConvergenceWarning` messages during Lasso tuning are expected. Some hyperparameter combinations don't converge, but the run still finishes.

## Pipeline Overview

### 1. Data cleaning (`src/data_preparation.py`)

- Removes duplicate rows
- Changes `FOUR ROOM` to `4 ROOM` so all flat types use the same format
- Fixes negative `lease_commence_date` values
- Converts `storey_range` to its midpoint, so `07 TO 09` becomes `8.0`
- Fills in missing `town_name` and `flatm_name` values from their matching IDs
- Splits `month` into separate `year` and `month` features
- Converts `remaining_lease` to a number of months (`remaining_lease_months`)
- Drops the ID and address columns

### 2. Preprocessing

| Feature type | Features                                                                  | Transformer                           |
| ------------ | ------------------------------------------------------------------------- | ------------------------------------- |
| Numerical    | `floor_area_sqm`, `remaining_lease_months`, `lease_commence_date`, `year` | `StandardScaler`                      |
| Nominal      | `month`, `town_name`, `flatm_name`                                        | `OneHotEncoder`                       |
| Ordinal      | `flat_type`                                                               | `OrdinalEncoder` (1 ROOM → EXECUTIVE) |
| Passthrough  | `storey_range`                                                            | None (used as-is)                     |

### 3. Model training (`src/model_training.py`)

1. **Split** the data 80/10/10 into train, validation and test sets (`random_state=42`)
2. **Baseline models**: Linear Regression, Ridge and Lasso with default settings
3. **Tuned models**: Ridge and Lasso tuned with `GridSearchCV` (5-fold, scored by R²)
4. **Selection**: the model with the highest validation R² is chosen
5. **Final evaluation**: the chosen model is scored on the test set (MAE, MSE, RMSE, R²)

## Configuration

All settings are in `src/config.yaml`:

| Key             | Default                                                            | Description                                      |
| --------------- | ------------------------------------------------------------------ | ------------------------------------------------ |
| `file_path`     | `./data/resale_transactions.csv`                                   | Input data                                       |
| `target_column` | `resale_price`                                                     | Column to predict                                |
| `val_test_size` | `0.2`                                                              | Share of the data held out for validation + test |
| `val_size`      | `0.5`                                                              | Share of that held-out data used for test        |
| `param_grid`    | `alpha: [0.1, 1, 10, 100, 1000]`<br>`fit_intercept: [True, False]` | Values tried during tuning                       |
| `cv`            | `5`                                                                | Number of cross-validation folds                 |
| `scoring`       | `r2`                                                               | Tuning metric                                    |

Feature lists and the order of `flat_type` categories are also set in this file.

## Results

Scores from a sample run in `hdbenv`:

**Validation set**

| Model             |  MAE (SGD) | RMSE (SGD) |         R² |
| ----------------- | ---------: | ---------: | ---------: |
| Linear Regression |     42,377 |     55,030 |     0.8585 |
| Ridge             |     42,376 |     55,022 |     0.8585 |
| Lasso             |     42,376 |     55,028 |     0.8585 |
| **Ridge (tuned)** | **42,374** | **55,020** | **0.8585** |
| Lasso (tuned)     |     42,377 |     55,030 |     0.8585 |

**Test set (best model: Ridge, tuned)**

| MAE (SGD) | RMSE (SGD) |     R² |
| --------: | ---------: | -----: |
|    41,267 |     53,818 | 0.8657 |

All five models score almost the same, with an R² of about 0.86. Regularization adds very little here, which suggests the linear model can't capture much more of the data. Non-linear models, such as tree-based ensembles, could likely do better. Because the models are so close, the one chosen as best can change between runs or package versions.
