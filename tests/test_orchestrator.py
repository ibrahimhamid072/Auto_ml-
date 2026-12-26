import io

import numpy as np
import pandas as pd
import pytest

from engine.contracts import ProblemType
from engine.errors import InvalidTargetError
from engine.orchestrator import run_automl_from_file, run_automl_from_table
from settings.defaults import AutoMLConfig


def _make_dirty_classification_df(seed: int = 42, n: int = 160) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    income = rng.normal(50.0, 12.0, size=n)
    tenure = rng.uniform(1.0, 10.0, size=n)
    plan = rng.choice(["basic", "pro", "enterprise"], size=n)
    logits = (
        0.14 * (income - 50.0)
        + 0.45 * (tenure - 5.0)
        + np.where(plan == "enterprise", 1.0, 0.0)
    )
    churn = np.where(logits + rng.normal(0.0, 0.4, size=n) > 0.0, "yes", "no")

    df = pd.DataFrame(
        {
            "customer_id": list(range(1000, 1000 + n)),
            "income": income,
            "tenure": tenure,
            "plan": plan,
            "all_empty": [None] * n,
            "constant_col": ["fixed"] * n,
            "churn": churn,
        }
    )
    df.loc[[3, 18], "income"] = np.nan
    df.loc[[7, 25], "churn"] = None
    return pd.concat([df, df.iloc[:4]], ignore_index=True)


def _make_regression_df(seed: int = 42, n: int = 150) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    area = rng.uniform(50.0, 200.0, size=n)
    rooms = rng.integers(1, 6, size=n).astype(float)
    noise = rng.normal(0.0, 1.0, size=n)
    price = 1400.0 * area + 10_000.0 * rooms + rng.normal(0.0, 4_000.0, size=n)
    return pd.DataFrame({"area": area, "rooms": rooms, "noise": noise, "price": price})


def test_run_automl_from_file_classification_end_to_end_with_tuning():
    df = _make_dirty_classification_df()
    csv_bytes = df.to_csv(sep=";", index=False).encode("utf-8-sig")
    config = AutoMLConfig(
        min_rows=50,
        cv_folds=3,
        tuning_top_k=2,
        tuning_n_iter=3,
        random_seed=42,
    )

    result = run_automl_from_file(
        io.BytesIO(csv_bytes), "customers.csv", "churn", config
    )

    assert result.problem_info.problem_type == ProblemType.CLASSIFICATION
    assert result.cleaning_report.dropped_missing_target_rows == 2
    assert result.cleaning_report.dropped_duplicate_rows == 4
    assert result.cleaning_report.dropped_columns["customer_id"] == "id_like"
    assert len(result.baseline_leaderboard.results) == 3
    assert result.tuning_report is not None
    assert len(result.tuning_report.records) == 2
    assert result.best_model is result.final_leaderboard.best_model
    assert result.best_pipeline is result.best_model.pipeline
    assert result.feature_selection_report.n_features_out >= 1
    assert result.evaluation_report.test_score > 0.75
    assert result.evaluation_report.confusion_matrix is not None
    assert result.evaluation_report.residual_summary is None
    assert result.total_runtime_seconds > 0.0

    preds = result.best_pipeline.predict(result.split.X_test)
    assert len(preds) == len(result.split.X_test)


def test_run_automl_from_table_regression_without_tuning():
    df = _make_regression_df()
    config = AutoMLConfig(min_rows=30, random_seed=42)

    result = run_automl_from_table(df, "price", config, enable_tuning=False)

    assert result.problem_info.problem_type == ProblemType.REGRESSION
    assert result.tuning_report is None
    assert result.final_leaderboard is result.baseline_leaderboard
    assert result.evaluation_report.test_score > 0.85
    assert result.evaluation_report.residual_summary is not None
    assert result.evaluation_report.confusion_matrix is None
    assert result.evaluation_report.feature_importances[0].feature_name == "area"


def test_run_automl_supports_override_selected_models_and_extra_drops():
    rng = np.random.default_rng(17)
    n = 150
    quality = rng.uniform(1.0, 5.0, size=n)
    service = rng.uniform(1.0, 5.0, size=n)
    stars = np.clip(
        np.rint(0.6 * quality + 0.4 * service + rng.normal(0.0, 0.25, size=n)), 1, 5
    )
    df = pd.DataFrame(
        {
            "quality": quality,
            "service": service,
            "internal_note": [f"n{i % 5}" for i in range(n)],
            "stars": stars.astype(int),
        }
    )
    config = AutoMLConfig(min_rows=30, random_seed=17)

    result = run_automl_from_table(
        df,
        "stars",
        config,
        problem_override=ProblemType.REGRESSION,
        extra_drop_columns=("internal_note",),
        selected_model_keys=("ridge",),
        enable_tuning=False,
    )

    assert result.problem_info.problem_type == ProblemType.REGRESSION
    assert result.problem_info.is_override is True
    assert result.cleaning_report.dropped_columns["internal_note"] == "user_dropped"
    assert [r.model_key for r in result.final_leaderboard.results] == ["ridge"]
    assert result.evaluation_report.test_score > 0.70


def test_run_automl_reports_monotonically_increasing_progress_events():
    df = _make_regression_df(seed=9, n=100)
    csv_bytes = df.to_csv(index=False).encode("utf-8")
    config = AutoMLConfig(
        min_rows=30,
        cv_folds=3,
        tuning_top_k=1,
        tuning_n_iter=2,
        random_seed=9,
    )

    events_with_tuning: list[tuple[str, float]] = []
    run_automl_from_file(
        io.BytesIO(csv_bytes),
        "data.csv",
        "price",
        config,
        selected_model_keys=("ridge",),
        enable_tuning=True,
        progress_callback=lambda stage, pct: events_with_tuning.append((stage, pct)),
    )

    stages = [stage for stage, _ in events_with_tuning]
    pcts = [pct for _, pct in events_with_tuning]
    assert stages == [
        "reading",
        "inspecting",
        "cleaning",
        "splitting",
        "preprocessing",
        "training",
        "tuning",
        "evaluating",
        "completed",
    ]
    assert pcts == sorted(pcts)
    assert pcts[-1] == 1.0

    events_no_tuning: list[tuple[str, float]] = []
    run_automl_from_table(
        df,
        "price",
        config,
        selected_model_keys=("ridge",),
        enable_tuning=False,
        progress_callback=lambda stage, pct: events_no_tuning.append((stage, pct)),
    )
    assert "tuning" not in [stage for stage, _ in events_no_tuning]
    assert events_no_tuning[-1] == ("completed", 1.0)


def test_run_automl_is_reproducible_and_does_not_mutate_input_table():
    df = _make_regression_df(seed=5, n=100)
    original = df.copy(deep=True)
    config = AutoMLConfig(min_rows=30, random_seed=5)

    res_a = run_automl_from_table(
        df, "price", config, selected_model_keys=("ridge",), enable_tuning=False
    )
    res_b = run_automl_from_table(
        df, "price", config, selected_model_keys=("ridge",), enable_tuning=False
    )

    assert res_a.evaluation_report.test_score == pytest.approx(
        res_b.evaluation_report.test_score
    )
    assert (
        res_a.evaluation_report.feature_importances
        == res_b.evaluation_report.feature_importances
    )
    pd.testing.assert_frame_equal(df, original)


def test_run_automl_aggregates_warnings_and_propagates_engine_errors():
    rng = np.random.default_rng(3)
    n = 80
    x = rng.normal(0.0, 1.0, size=n)
    labels = ["a"] * 40 + ["b"] * 39 + ["rare"]
    df = pd.DataFrame({"x": x, "label": labels})
    config = AutoMLConfig(min_rows=20, random_seed=3)

    result = run_automl_from_table(
        df,
        "label",
        config,
        selected_model_keys=("logistic_regression",),
        enable_tuning=False,
    )
    assert any("Stratified" in w for w in result.warnings)

    with pytest.raises(InvalidTargetError, match="not found"):
        run_automl_from_table(df, "missing_target", config)
