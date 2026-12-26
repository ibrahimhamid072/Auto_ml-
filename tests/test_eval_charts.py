import io
from dataclasses import replace
from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from engine.contracts import DataSplit, Leaderboard, ModelResult, ProblemType
from engine.errors import InsufficientDataError
from engine.orchestrator import run_automl_from_table
from settings.defaults import AutoMLConfig
from visualization.eval_charts import (
    build_leaderboard_table,
    plot_confusion_matrix,
    plot_feature_importances,
    plot_leaderboard,
    plot_regression_diagnostics,
)


def _assert_renders_png(fig: Figure) -> None:
    assert isinstance(fig, Figure)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    assert len(buffer.getvalue()) > 0


def _make_classification_df(seed: int = 42, n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    signal = rng.normal(0.0, 1.0, size=n)
    noise = rng.normal(0.0, 1.0, size=n)
    y = np.where(signal + rng.normal(0.0, 0.3, size=n) > 0.0, "yes", "no")
    return pd.DataFrame({"signal": signal, "noise": noise, "target": y})


def _make_regression_df(seed: int = 42, n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    area = rng.uniform(50.0, 200.0, size=n)
    noise = rng.normal(0.0, 5.0, size=n)
    price = 1200.0 * area + rng.normal(0.0, 4000.0, size=n)
    return pd.DataFrame({"area": area, "noise": noise, "price": price})


def test_build_leaderboard_table_formats_ranked_models():
    df = _make_classification_df()
    config = AutoMLConfig(min_rows=20, random_seed=42)
    run_result = run_automl_from_table(df, "target", config, enable_tuning=False)

    table = build_leaderboard_table(run_result.final_leaderboard)

    assert len(table) == 3
    assert list(table["rank"]) == [1, 2, 3]
    assert table.loc[0, "model_key"] == run_result.best_model.model_key
    for col in (
        "train_f1_weighted",
        "val_f1_weighted",
        "overfit_gap",
        "adjusted_score",
        "fit_time_s",
    ):
        assert col in table.columns
    assert "val_accuracy" in table.columns


def test_plot_leaderboard_renders_for_classification_and_negative_r2_regression():
    df = _make_classification_df()
    config = AutoMLConfig(min_rows=20, random_seed=42)
    run_result = run_automl_from_table(df, "target", config, enable_tuning=False)

    fig_clf = plot_leaderboard(run_result.final_leaderboard)
    _assert_renders_png(fig_clf)
    # Top tick label must be the #1 ranked model.
    tick_labels = [t.get_text() for t in fig_clf.axes[0].get_yticklabels()]
    assert tick_labels[-1] == run_result.best_model.display_name

    # Verify negative regression scores render cleanly without clipping or errors.
    dummy_pipe = Pipeline([("model", Ridge())])
    neg_leaderboard = Leaderboard(
        problem_type=ProblemType.REGRESSION,
        primary_metric_name="r2",
        results=(
            ModelResult(
                model_key="ridge",
                display_name="Ridge Regression",
                family="linear",
                problem_type=ProblemType.REGRESSION,
                primary_metric_name="r2",
                train_score=0.40,
                val_score=0.20,
                overfit_gap=0.20,
                adjusted_score=0.10,
                train_metrics=MappingProxyType({"r2": 0.40}),
                val_metrics=MappingProxyType({"r2": 0.20}),
                fit_time_seconds=0.05,
                pipeline=dummy_pipe,
            ),
            ModelResult(
                model_key="bad_tree",
                display_name="Bad Tree",
                family="tree",
                problem_type=ProblemType.REGRESSION,
                primary_metric_name="r2",
                train_score=0.80,
                val_score=-0.35,
                overfit_gap=1.15,
                adjusted_score=-0.925,
                train_metrics=MappingProxyType({"r2": 0.80}),
                val_metrics=MappingProxyType({"r2": -0.35}),
                fit_time_seconds=0.12,
                pipeline=dummy_pipe,
            ),
        ),
    )
    fig_neg = plot_leaderboard(neg_leaderboard)
    _assert_renders_png(fig_neg)
    assert fig_neg.axes[0].get_xlim()[0] < -0.925


def test_plot_feature_importances_renders_top_n_and_handles_empty():
    df = _make_regression_df()
    config = AutoMLConfig(min_rows=20, random_seed=42)
    run_result = run_automl_from_table(
        df, "price", config, selected_model_keys=("ridge",), enable_tuning=False
    )

    fig_top1 = plot_feature_importances(run_result.evaluation_report, top_n=1)
    _assert_renders_png(fig_top1)
    labels = [t.get_text() for t in fig_top1.axes[0].get_yticklabels()]
    assert labels == ["area"]

    empty_eval = replace(run_result.evaluation_report, feature_importances=())
    fig_empty = plot_feature_importances(empty_eval)
    _assert_renders_png(fig_empty)
    assert any(
        "No feature importance" in txt.get_text() for txt in fig_empty.axes[0].texts
    )

    with pytest.raises(ValueError, match="top_n"):
        plot_feature_importances(run_result.evaluation_report, top_n=0)


def test_plot_confusion_matrix_renders_raw_and_normalized_and_rejects_regression():
    clf_df = _make_classification_df()
    config = AutoMLConfig(min_rows=20, random_seed=42)
    clf_run = run_automl_from_table(
        clf_df,
        "target",
        config,
        selected_model_keys=("logistic_regression",),
        enable_tuning=False,
    )

    fig_raw = plot_confusion_matrix(clf_run.evaluation_report, normalize=False)
    _assert_renders_png(fig_raw)
    assert "Counts" in fig_raw.axes[0].get_title()

    fig_norm = plot_confusion_matrix(clf_run.evaluation_report, normalize=True)
    _assert_renders_png(fig_norm)
    assert "Normalized" in fig_norm.axes[0].get_title()

    reg_df = _make_regression_df()
    reg_run = run_automl_from_table(
        reg_df, "price", config, selected_model_keys=("ridge",), enable_tuning=False
    )
    with pytest.raises(ValueError, match="confusion matrix"):
        plot_confusion_matrix(reg_run.evaluation_report)


def test_plot_regression_diagnostics_renders_two_panels_without_mutating_split():
    reg_df = _make_regression_df()
    config = AutoMLConfig(min_rows=20, random_seed=42)
    reg_run = run_automl_from_table(
        reg_df, "price", config, selected_model_keys=("ridge",), enable_tuning=False
    )

    x_before = reg_run.split.X_test.copy(deep=True)
    y_before = reg_run.split.y_test.copy(deep=True)

    fig = plot_regression_diagnostics(reg_run.best_model, reg_run.split)

    _assert_renders_png(fig)
    assert len(fig.axes) == 2
    assert "Actual vs. Predicted" in fig.axes[0].get_title()
    assert "Residuals vs. Predicted" in fig.axes[1].get_title()
    pd.testing.assert_frame_equal(reg_run.split.X_test, x_before)
    pd.testing.assert_series_equal(reg_run.split.y_test, y_before)


def test_plot_regression_diagnostics_rejects_classification_and_empty_test():
    config = AutoMLConfig(min_rows=20, random_seed=42)
    clf_run = run_automl_from_table(
        _make_classification_df(),
        "target",
        config,
        selected_model_keys=("logistic_regression",),
        enable_tuning=False,
    )
    with pytest.raises(ValueError, match="regression ModelResult"):
        plot_regression_diagnostics(clf_run.best_model, clf_run.split)

    reg_run = run_automl_from_table(
        _make_regression_df(),
        "price",
        config,
        selected_model_keys=("ridge",),
        enable_tuning=False,
    )
    empty_test_split = DataSplit(
        X_train=reg_run.split.X_train,
        y_train=reg_run.split.y_train,
        X_val=reg_run.split.X_val,
        y_val=reg_run.split.y_val,
        X_test=reg_run.split.X_test.iloc[:0],
        y_test=reg_run.split.y_test.iloc[:0],
        target_col=reg_run.split.target_col,
        problem_type=reg_run.split.problem_type,
    )
    with pytest.raises(InsufficientDataError, match="Test split is empty"):
        plot_regression_diagnostics(reg_run.best_model, empty_test_split)
