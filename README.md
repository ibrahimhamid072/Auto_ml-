# End-to-End AutoML


https://github.com/user-attachments/assets/d4d4edf2-b5c0-4166-94fc-ea0b5e5df60f


A modular, end-to-end AutoML engine and Streamlit web app for tabular **Classification** and **Regression**—covering data ingestion, automated preprocessing, feature selection, model benchmarking, hyperparameter tuning, holdout evaluation, and deployable model export.

![Python](https://img.shields.io/badge/Python-3.11%2B-blue)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9%2B-orange)
![Streamlit](https://img.shields.io/badge/Streamlit-UI-red)
![Tests](https://img.shields.io/badge/tests-149%20passing-brightgreen)
![Lint](https://img.shields.io/badge/lint-ruff-purple)

---

## What It Does

* **Automated Data Ingestion:** Reads `.csv` (auto-detecting `,`, `;`, `\t`, `|` delimiters, UTF-8 BOM, and `latin-1` fallback) and `.xlsx` files, inspects schema quality, flags suspicious target correlations, and infers classification vs. regression (with manual override).
* **End-to-End Data Preparation:** Runs structural cleaning before splitting, partitions data into **64% Train / 16% Validation / 20% Holdout Test** (with stratified fallback), and fits imputation (`median`, `mean`, `knn`, `most_frequent`, `constant`), IQR outlier clipping, encoding (One-Hot + Frequency), scaling, and variance/correlation pruning strictly inside training pipelines.
* **Overfit-Aware Model Selection:** Trains 3 diverse model families per task (`LogisticRegression` / `Ridge`, `RandomForest`, `HistGradientBoosting`) and ranks them by an **Adjusted Validation Score**:
  $$\text{Adjusted Score} = \text{Val Score} - \lambda \cdot \max(0, \text{Train Score} - \text{Val Score})$$
* **Safe Hyperparameter Tuning:** Tunes the top-$K$ models using `RandomizedSearchCV` on training data only, enforcing a **"Do No Harm"** rule—tuned models replace baselines only if they strictly improve the adjusted validation score.
* **Single-Pass Holdout Evaluation:** Evaluates the winning pipeline once on `X_test`, flags generalization drops, computes raw-feature Permutation Importance, and generates Confusion Matrices (classification) or Residual Diagnostics (regression).
* **Deployable Artifacts & Web UI:** Exports versioned `.joblib` bundles for batch inference on new data via either Python or the 4-tab Streamlit app.

---

## System Architecture

The project separates **core ML logic (`engine/`)**, **configuration (`settings/`)**, **headless charting (`visualization/`)**, and the **web UI (`app.py`)**. Immutable dataclasses in `engine/contracts.py` define the boundaries between every stage.

```mermaid
flowchart TB
    UI["Streamlit App (app.py)"] --> ORCH["Orchestrator<br/>engine/orchestrator.py"]
    UI --> VIZ["Visualization<br/>visualization/"]

    subgraph ENGINE["Core Engine (engine/)"]
        direction TB
        ING["1. Ingestion<br/>reader · schema_guard · problem_inferrer"]
        CLEAN["2. Structural Cleaning<br/>cleaner"]
        SPLIT["3. Partitioning (64 / 16 / 20)<br/>partitioner"]
        PREP["4. Train-Only Pipeline<br/>feature_transformer · outlier_clipper · feature_selector"]
        MODEL["5. Modeling & Tuning<br/>model_catalog · runners · optimizer"]
        EVAL["6. Final Holdout Evaluation<br/>evaluator (X_test touched once)"]
        ART["7. Artifacts & Inference<br/>artifacts (.joblib)"]

        ING --> CLEAN --> SPLIT
        SPLIT -->|Train 64%| PREP --> MODEL
        SPLIT -->|Val 16%| MODEL
        MODEL -->|Winning Pipeline| EVAL
        SPLIT -->|Test 20%| EVAL
        EVAL --> ART
    end

    ORCH --> ING
    ART --> UI
```

### Layer Responsibilities

| Layer | Responsibility |
|---|---|
| `settings/` | Frozen `AutoMLConfig` with validated split ratios, imputation strategies, thresholds, and random seeds. |
| `engine/ingestion/` | File parsing, schema checks, quality warnings, and rule-based task inference. |
| `engine/preparation/` | Structural cleaning, 64/16/20 splitting, and `scikit-learn`-compatible train-only transformers. |
| `engine/modeling/` | Model catalog, isolated candidate training, overfit-penalized ranking, and CV hyperparameter tuning. |
| `engine/evaluation/` | One-time holdout scoring, generalization-gap warnings, and raw-feature permutation importance. |
| `engine/orchestrator.py` | Single entry point (`run_automl_from_file`, `run_automl_from_table`) with progress callbacks. |
| `engine/artifacts.py` | Atomic `.joblib` serialization/deserialization and schema-checked batch prediction. |
| `visualization/` | Headless `matplotlib.figure.Figure` charts for pre-training EDA and post-training diagnostics. |
| `app.py` | 4-tab Streamlit interface: **Data & EDA**, **Train & Leaderboard**, **Evaluation & Diagnostics**, **Export & Predict**. |

---

## Project Structure

```text
Auto_ml/
├── app.py                        # Streamlit web application
├── pyproject.toml                # Project dependencies and pytest/ruff config
├── settings/
│   └── defaults.py               # Immutable AutoMLConfig
├── engine/
│   ├── contracts.py              # Frozen dataclasses shared across layers
│   ├── errors.py                 # Custom EngineError exception hierarchy
│   ├── orchestrator.py           # End-to-end pipeline coordinator
│   ├── artifacts.py              # .joblib bundling and batch prediction
│   ├── ingestion/
│   │   ├── reader.py
│   │   ├── schema_guard.py
│   │   └── problem_inferrer.py
│   ├── preparation/
│   │   ├── cleaner.py
│   │   ├── partitioner.py
│   │   ├── outlier_clipper.py
│   │   ├── feature_transformer.py
│   │   └── feature_selector.py
│   ├── modeling/
│   │   ├── model_catalog.py
│   │   ├── base_runner.py
│   │   ├── classifier_runner.py
│   │   ├── regressor_runner.py
│   │   └── optimizer.py
│   └── evaluation/
│       └── evaluator.py
├── visualization/
│   ├── eda_charts.py             # Missingness, distributions, correlation matrix
│   └── eval_charts.py            # Leaderboard, importance, confusion matrix, residuals
└── tests/                        # 149 unit, pipeline, smoke, and integration tests
```

---

## Quick Start

### Prerequisites
* Python **3.11+**
* [`uv`](https://docs.astral.sh/uv/) package manager

### Installation

```bash
git clone https://github.com/ibrahimhamid072/Auto_ml.git
cd Auto_ml
uv sync
```

### Run the Streamlit App

```bash
uv run streamlit run app.py
```

Upload any `.csv` or `.xlsx` file from the sidebar to preview the first 5 rows and distributions, run AutoML, inspect diagnostics, download the `.joblib` bundle, and score new data.

### Run via Python API

```python
from pathlib import Path
from engine.artifacts import build_artifact, save_artifact
from engine.orchestrator import run_automl_from_file
from settings.defaults import AutoMLConfig

config = AutoMLConfig(random_seed=42, cv_folds=5, tuning_top_k=2)

with Path("data.csv").open("rb") as f:
    result = run_automl_from_file(f, "data.csv", target_col="target", config=config)

print("Winner:", result.best_model.display_name)
print("Val score:", result.best_model.val_score)
print("Holdout test score:", result.evaluation_report.test_score)

artifact = build_artifact(result)
save_artifact(artifact, "models/best_model.joblib")
```

---

## Testing & Code Quality

The test suite covers ingestion edge cases, strict train-only pipeline isolation, model failure recovery, tuning safeguards, artifact roundtrips, chart rendering, and Streamlit boot verification.

```bash
# Lint and format check
uv run ruff check .

# Run full test suite (149 tests)
uv run pytest -v
```

---

## Key Engineering Decisions

* **Train-Only Pipeline Isolation:** All stateful transformers (`Imputer`, `OutlierClipper`, `Encoder`, `Scaler`, `FeatureSelector`) live inside each model's `Pipeline`, so cross-validation folds fit them cleanly from scratch without touching validation or test data.
* **Fault Isolation:** If one candidate model fails during training or tuning, the failure is recorded in the report while remaining candidates continue cleanly.
* **Explicit Error Hierarchy:** Expected failures raise a subclass of `EngineError` with clear user-facing messages rather than silent failures.
* **Atomic Artifact Writes:** `.joblib` bundles are written to a temporary file and atomically renamed, storing format version, feature schema, and environment metadata alongside the fitted pipeline.
