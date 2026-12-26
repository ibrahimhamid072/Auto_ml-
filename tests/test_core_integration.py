import io

import numpy as np
import pandas as pd

from engine.contracts import ProblemType
from engine.ingestion.problem_inferrer import infer_problem
from engine.ingestion.reader import read_table
from engine.ingestion.schema_guard import inspect_table, validate_target
from engine.modeling.classifier_runner import ClassifierRunner
from engine.modeling.regressor_runner import RegressorRunner
from engine.preparation.cleaner import clean_table
from engine.preparation.feature_transformer import build_preprocessor
from engine.preparation.partitioner import split_table
from settings.defaults import AutoMLConfig


def _run_core_pipeline(
    csv_bytes: bytes,
    filename: str,
    target_col: str,
    config: AutoMLConfig,
    *,
    override: ProblemType | None = None,
) -> dict[str, object]:
    """Execute the full Phase-1 core stack from raw file bytes to test-set predictions."""
    raw_df = read_table(io.BytesIO(csv_bytes), filename, config)
    data_report = inspect_table(raw_df, config)
    target_summary = validate_target(raw_df, target_col, config)
    problem_info = infer_problem(raw_df, target_col, config, override=override)

    cleaned_df, cleaning_report = clean_table(raw_df, target_col, config)
    split = split_table(cleaned_df, target_col, problem_info.problem_type, config)
    preprocessor, feature_schema = build_preprocessor(split.X_train, config)

    runner = (
        ClassifierRunner()
        if problem_info.problem_type == ProblemType.CLASSIFICATION
        else RegressorRunner()
    )
    leaderboard = runner.run(split, preprocessor, config)
    test_predictions = leaderboard.best_model.pipeline.predict(split.X_test)

    return {
        "data_report": data_report,
        "target_summary": target_summary,
        "problem_info": problem_info,
        "cleaning_report": cleaning_report,
        "split": split,
        "feature_schema": feature_schema,
        "leaderboard": leaderboard,
        "test_predictions": test_predictions,
    }


def test_csv1_semicolon_bom_binary_classification_with_dirty_columns_and_duplicates():
    rng = np.random.default_rng(42)
    n = 160
    income = rng.normal(50.0, 12.0, size=n)
    tenure = rng.uniform(1.0, 10.0, size=n)
    plan = rng.choice([" basic ", "pro", "enterprise "], size=n)
    logits = (
        0.12 * (income - 50.0)
        + 0.45 * (tenure - 5.0)
        + np.where(plan == "enterprise ", 1.0, 0.0)
    )
    churn = np.where(logits + rng.normal(0.0, 0.4, size=n) > 0.0, "yes", "no")

    df = pd.DataFrame(
        {
            "customer_id": list(range(1000, 1000 + n)),
            "income": income,
            "tenure": tenure,
            "plan": plan,
            "all_empty": [None] * n,
            "constant_flag": ["active"] * n,
            "churn": churn,
        }
    )
    df.loc[[4, 21, 55], "income"] = np.nan
    df.loc[[7, 19], "plan"] = "   "
    df.loc[[10, 30], "churn"] = None
    # Add 5 exact duplicate rows to verify deduplication happens before splitting.
    df = pd.concat([df, df.iloc[:5]], ignore_index=True)

    csv_bytes = df.to_csv(sep=";", index=False).encode("utf-8-sig")
    config = AutoMLConfig(min_rows=50, random_seed=42)

    out = _run_core_pipeline(csv_bytes, "customers.csv", "churn", config)
    cleaning = out["cleaning_report"]
    problem = out["problem_info"]
    split = out["split"]
    leaderboard = out["leaderboard"]
    preds = out["test_predictions"]

    assert problem.problem_type == ProblemType.CLASSIFICATION
    assert cleaning.dropped_missing_target_rows == 2
    assert cleaning.dropped_duplicate_rows == 5
    assert cleaning.dropped_columns["customer_id"] == "id_like"
    assert cleaning.dropped_columns["all_empty"] == "empty"
    assert cleaning.dropped_columns["constant_flag"] == "constant"
    assert split.is_stratified is True
    assert len(leaderboard.results) == 3
    assert leaderboard.failures == ()
    assert leaderboard.best_model.val_score > 0.75
    assert len(preds) == len(split.X_test)


def test_csv2_multiclass_with_outliers_high_cardinality_and_knn_constant_imputers():
    rng = np.random.default_rng(7)
    n_per_class = 60
    n = n_per_class * 3
    signal = np.concatenate(
        [
            rng.normal(-3.0, 0.7, size=n_per_class),
            rng.normal(0.0, 0.7, size=n_per_class),
            rng.normal(3.0, 0.7, size=n_per_class),
        ]
    )
    aux = signal * 0.5 + rng.normal(0.0, 0.5, size=n)
    # 15 distinct merchant codes across 180 rows -> high-cardinality (> 10), not ID-like.
    merchants = rng.choice([f"M_{i:02d}" for i in range(15)], size=n)
    tier = ["bronze"] * n_per_class + ["silver"] * n_per_class + ["gold"] * n_per_class

    df = pd.DataFrame(
        {
            "signal": signal,
            "aux": aux,
            "merchant_code": merchants,
            "tier": tier,
        }
    )
    df.loc[[1, 61, 121], "signal"] = 500.0
    df.loc[[5, 65, 125], "aux"] = np.nan
    df.loc[[12, 72, 132], "merchant_code"] = None

    csv_bytes = df.to_csv(sep=",", index=False).encode("utf-8")
    config = AutoMLConfig(
        min_rows=50,
        random_seed=7,
        high_cardinality_threshold=10,
        numeric_impute_strategy="knn",
        categorical_impute_strategy="constant",
        knn_imputer_neighbors=3,
    )

    out = _run_core_pipeline(csv_bytes, "tiers.csv", "tier", config)
    schema = out["feature_schema"]
    leaderboard = out["leaderboard"]
    split = out["split"]
    preds = out["test_predictions"]

    assert out["problem_info"].problem_type == ProblemType.CLASSIFICATION
    assert schema.high_cardinality_columns == ("merchant_code",)
    assert len(leaderboard.results) == 3
    assert leaderboard.failures == ()
    assert leaderboard.best_model.val_score > 0.80
    assert len(preds) == len(split.X_test)


def test_csv3_tab_delimited_latin1_regression_with_mean_imputer():
    rng = np.random.default_rng(19)
    n = 160
    area = rng.uniform(45.0, 220.0, size=n)
    rooms = rng.integers(1, 6, size=n).astype(float)
    city = rng.choice(["München", "São Paulo", "Café_Town"], size=n)
    price = (
        1500.0 * area
        + 12_000.0 * rooms
        + np.where(city == "München", 50_000.0, 0.0)
        + rng.normal(0.0, 6_000.0, size=n)
    )

    df = pd.DataFrame({"area": area, "rooms": rooms, "city": city, "price": price})
    df.loc[[3, 18, 44], "area"] = np.nan
    df.loc[[9, 27], "city"] = None

    csv_bytes = df.to_csv(sep="\t", index=False).encode("latin-1")
    config = AutoMLConfig(
        min_rows=50,
        random_seed=19,
        numeric_impute_strategy="mean",
    )

    out = _run_core_pipeline(csv_bytes, "housing_eu.csv", "price", config)
    leaderboard = out["leaderboard"]
    split = out["split"]
    preds = np.asarray(out["test_predictions"], dtype=float)

    assert out["problem_info"].problem_type == ProblemType.REGRESSION
    assert len(leaderboard.results) == 3
    assert leaderboard.failures == ()
    assert leaderboard.best_model.val_score > 0.85
    assert "rmse" in leaderboard.best_model.val_metrics
    assert len(preds) == len(split.X_test)
    assert np.all(np.isfinite(preds))


def test_csv4_pipe_delimited_imbalanced_binary_classification_with_nullable_int_target():
    rng = np.random.default_rng(101)
    n_neg = 136
    n_pos = 24
    score_neg = rng.normal(-1.5, 0.9, size=n_neg)
    score_pos = rng.normal(2.2, 0.9, size=n_pos)
    risk_score = np.concatenate([score_neg, score_pos])
    tx_count = np.concatenate(
        [rng.integers(1, 10, size=n_neg), rng.integers(8, 25, size=n_pos)]
    ).astype(float)
    fraud: list[object] = [0] * n_neg + [1] * n_pos

    df = pd.DataFrame({"risk_score": risk_score, "tx_count": tx_count, "fraud": fraud})
    # Append 4 rows with missing target so pandas reads `fraud` as float64 with NaNs.
    missing_rows = pd.DataFrame(
        {
            "risk_score": [0.1, -0.2, 0.5, -0.4],
            "tx_count": [3.0, 4.0, 5.0, 2.0],
            "fraud": [None] * 4,
        }
    )
    df = pd.concat([df, missing_rows], ignore_index=True)

    csv_bytes = df.to_csv(sep="|", index=False).encode("utf-8")
    config = AutoMLConfig(min_rows=50, random_seed=101)

    out = _run_core_pipeline(csv_bytes, "fraud.csv", "fraud", config)
    leaderboard = out["leaderboard"]
    split = out["split"]
    preds = out["test_predictions"]

    assert out["problem_info"].problem_type == ProblemType.CLASSIFICATION
    assert out["cleaning_report"].dropped_missing_target_rows == 4
    assert split.is_stratified is True
    assert len(leaderboard.results) == 3
    assert leaderboard.failures == ()
    assert leaderboard.best_model.val_score > 0.80
    assert "roc_auc" in leaderboard.best_model.val_metrics
    assert len(preds) == len(split.X_test)


def test_csv5_manual_override_turns_discrete_star_ratings_into_regression():
    rng = np.random.default_rng(55)
    n = 160
    quality = rng.uniform(1.0, 5.0, size=n)
    service = rng.uniform(1.0, 5.0, size=n)
    raw_score = 0.65 * quality + 0.35 * service + rng.normal(0.0, 0.25, size=n)
    stars = np.clip(np.rint(raw_score), 1, 5).astype(int)

    df = pd.DataFrame({"quality": quality, "service": service, "stars": stars})
    csv_bytes = df.to_csv(sep=",", index=False).encode("utf-8")
    config = AutoMLConfig(min_rows=50, random_seed=55)

    # Confirm auto-inference chooses classification first.
    raw_df = read_table(io.BytesIO(csv_bytes), "reviews.csv", config)
    auto_info = infer_problem(raw_df, "stars", config)
    assert auto_info.problem_type == ProblemType.CLASSIFICATION

    # Override to regression and verify the full regression pipeline runs cleanly.
    out = _run_core_pipeline(
        csv_bytes,
        "reviews.csv",
        "stars",
        config,
        override=ProblemType.REGRESSION,
    )
    leaderboard = out["leaderboard"]
    split = out["split"]
    preds = np.asarray(out["test_predictions"], dtype=float)

    assert out["problem_info"].problem_type == ProblemType.REGRESSION
    assert out["problem_info"].is_override is True
    assert len(leaderboard.results) == 3
    assert leaderboard.failures == ()
    assert leaderboard.best_model.val_score > 0.70
    assert len(preds) == len(split.X_test)
    assert np.all(np.isfinite(preds))
