import numpy as np
import pandas as pd
import pytest

from engine.contracts import DataSplit, ProblemType
from engine.errors import InsufficientDataError
from engine.evaluation.evaluator import evaluate_final_model
from engine.modeling.classifier_runner import ClassifierRunner
from engine.modeling.optimizer import tune_top_models
from engine.modeling.regressor_runner import RegressorRunner
from engine.preparation.feature_transformer import build_preprocessor
from engine.preparation.partitioner import split_table
from settings.defaults import AutoMLConfig


def _make_classification_dataset(seed: int = 42, n: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    signal = rng.normal(0.0, 1.0, size=n)
    noise = rng.normal(0.0, 1.0, size=n)
    y = np.where(signal + rng.normal(0.0, 0.25, size=n) > 0.0, "yes", "no")
    return pd.DataFrame({"signal": signal, "noise": noise, "target": y})


def _make_regression_dataset(seed: int = 42, n: int = 180) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    area = rng.uniform(50.0, 200.0, size=n)
    noise = rng.normal(0.0, 10.0, size=n)
    price = 1500.0 * area + rng.normal(0.0, 5_000.0, size=n)
    return pd.DataFrame({"area": area, "noise": noise, "price": price})


def test_evaluate_final_model_classification_returns_confusion_matrix_and_importances():
    df = _make_classification_dataset()
    config = AutoMLConfig(min_rows=20, random_seed=42)
    split = split_table(df, "target", ProblemType.CLASSIFICATION, config)
    preprocessor, _ = build_preprocessor(split.X_train, config)

    leaderboard = ClassifierRunner().run(split, preprocessor, config)
    report = evaluate_final_model(leaderboard.best_model, split, config)

    assert report.problem_type == ProblemType.CLASSIFICATION
    assert report.primary_metric_name == "f1_weighted"
    assert report.test_score > 0.75
    assert report.residual_summary is None
    assert report.confusion_matrix is not None
    assert set(report.confusion_matrix.labels) == {"no", "yes"}

    total_cells = sum(sum(row) for row in report.confusion_matrix.matrix)
    assert total_cells == len(split.X_test)

    assert len(report.feature_importances) == 2
    assert report.feature_importances[0].feature_name == "signal"
    assert (
        report.feature_importances[0].importance_mean
        > report.feature_importances[1].importance_mean
    )

    with pytest.raises(TypeError):
        report.test_metrics["f1_weighted"] = 0.0  # type: ignore[index]


def test_evaluate_final_model_regression_returns_residuals_and_importances():
    df = _make_regression_dataset()
    config = AutoMLConfig(min_rows=20, random_seed=42)
    split = split_table(df, "price", ProblemType.REGRESSION, config)
    preprocessor, _ = build_preprocessor(split.X_train, config)

    leaderboard = RegressorRunner().run(split, preprocessor, config)
    report = evaluate_final_model(leaderboard.best_model, split, config)

    assert report.problem_type == ProblemType.REGRESSION
    assert report.primary_metric_name == "r2"
    assert report.test_score > 0.85
    assert report.confusion_matrix is None
    assert report.residual_summary is not None
    assert (
        report.residual_summary.max_abs_residual
        >= report.residual_summary.median_abs_residual
    )
    assert report.residual_summary.q75_residual >= report.residual_summary.q25_residual

    for key in ("r2", "rmse", "mae", "medae"):
        assert key in report.test_metrics

    assert report.feature_importances[0].feature_name == "area"
    assert report.feature_importances[0].importance_mean > 0.5


def test_evaluate_final_model_warns_when_test_score_drops_below_validation():
    df = _make_classification_dataset(seed=11, n=140)
    config = AutoMLConfig(min_rows=20, random_seed=11)
    split = split_table(df, "target", ProblemType.CLASSIFICATION, config)
    preprocessor, _ = build_preprocessor(split.X_train, config)

    leaderboard = ClassifierRunner().run(
        split, preprocessor, config, selected_keys=("logistic_regression",)
    )

    # Flip test labels to simulate severe distribution shift on the holdout set.
    flipped_y_test = split.y_test.map({"yes": "no", "no": "yes"})
    shifted_split = DataSplit(
        X_train=split.X_train,
        y_train=split.y_train,
        X_val=split.X_val,
        y_val=split.y_val,
        X_test=split.X_test,
        y_test=flipped_y_test,
        target_col=split.target_col,
        problem_type=split.problem_type,
    )

    report = evaluate_final_model(leaderboard.best_model, shifted_split, config)

    assert report.generalization_gap > 0.05
    assert any("dropped by" in warning for warning in report.warnings)


def test_evaluate_final_model_is_reproducible_and_does_not_mutate_test_split():
    df = _make_regression_dataset(seed=7, n=120)
    config = AutoMLConfig(min_rows=20, random_seed=7)
    split = split_table(df, "price", ProblemType.REGRESSION, config)
    preprocessor, _ = build_preprocessor(split.X_train, config)
    leaderboard = RegressorRunner().run(
        split, preprocessor, config, selected_keys=("ridge",)
    )

    x_test_before = split.X_test.copy(deep=True)
    y_test_before = split.y_test.copy(deep=True)

    report_a = evaluate_final_model(leaderboard.best_model, split, config)
    report_b = evaluate_final_model(leaderboard.best_model, split, config)

    assert report_a.test_score == pytest.approx(report_b.test_score)
    assert report_a.feature_importances == report_b.feature_importances
    pd.testing.assert_frame_equal(split.X_test, x_test_before)
    pd.testing.assert_series_equal(split.y_test, y_test_before)


def test_evaluate_final_model_integrates_cleanly_after_tuning():
    df = _make_regression_dataset(seed=21, n=120)
    config = AutoMLConfig(
        min_rows=20, cv_folds=3, tuning_top_k=2, tuning_n_iter=3, random_seed=21
    )
    split = split_table(df, "price", ProblemType.REGRESSION, config)
    preprocessor, _ = build_preprocessor(split.X_train, config)

    baseline_lb = RegressorRunner().run(split, preprocessor, config)
    tuning_report = tune_top_models(baseline_lb, split, preprocessor, config)
    eval_report = evaluate_final_model(
        tuning_report.leaderboard.best_model, split, config
    )

    assert eval_report.model_key == tuning_report.leaderboard.best_model.model_key
    assert eval_report.test_score > 0.85


def test_evaluate_final_model_rejects_invalid_inputs():
    df = _make_regression_dataset(seed=3, n=100)
    config = AutoMLConfig(min_rows=20, random_seed=3)
    split = split_table(df, "price", ProblemType.REGRESSION, config)
    preprocessor, _ = build_preprocessor(split.X_train, config)
    best = (
        RegressorRunner()
        .run(split, preprocessor, config, selected_keys=("ridge",))
        .best_model
    )

    wrong_task_split = DataSplit(
        X_train=split.X_train,
        y_train=split.y_train,
        X_val=split.X_val,
        y_val=split.y_val,
        X_test=split.X_test,
        y_test=split.y_test,
        target_col=split.target_col,
        problem_type=ProblemType.CLASSIFICATION,
    )
    with pytest.raises(ValueError, match="does not match"):
        evaluate_final_model(best, wrong_task_split, config)

    with pytest.raises(ValueError, match="n_importance_repeats"):
        evaluate_final_model(best, split, config, n_importance_repeats=0)

    empty_test_split = DataSplit(
        X_train=split.X_train,
        y_train=split.y_train,
        X_val=split.X_val,
        y_val=split.y_val,
        X_test=split.X_test.iloc[:0],
        y_test=split.y_test.iloc[:0],
        target_col=split.target_col,
        problem_type=ProblemType.REGRESSION,
    )
    with pytest.raises(InsufficientDataError, match="empty"):
        evaluate_final_model(best, empty_test_split, config)

    one_row_test_split = DataSplit(
        X_train=split.X_train,
        y_train=split.y_train,
        X_val=split.X_val,
        y_val=split.y_val,
        X_test=split.X_test.iloc[:1],
        y_test=split.y_test.iloc[:1],
        target_col=split.target_col,
        problem_type=ProblemType.REGRESSION,
    )
    with pytest.raises(InsufficientDataError, match="At least 2 test rows"):
        evaluate_final_model(best, one_row_test_split, config)
