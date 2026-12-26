import io

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from engine.contracts import ProblemType
from engine.errors import SchemaError
from engine.ingestion.schema_guard import inspect_table
from settings.defaults import AutoMLConfig
from visualization.eda_charts import (
    build_column_summary,
    plot_column_distribution,
    plot_missing_values,
    plot_numeric_correlation,
)


def _assert_renders_png(fig: Figure) -> None:
    assert isinstance(fig, Figure)
    buffer = io.BytesIO()
    fig.savefig(buffer, format="png")
    assert len(buffer.getvalue()) > 0


def test_build_column_summary_reports_dtypes_missing_and_uniques_without_mutation():
    df = pd.DataFrame(
        {
            "age": [20.0, 30.0, np.nan, 40.0],
            "city": ["Cairo", "Alex", "Cairo", None],
            "flag": [True, False, True, True],
        }
    )
    original = df.copy(deep=True)

    summary = build_column_summary(df)

    assert list(summary["column"]) == ["age", "city", "flag"]
    assert list(summary["missing_count"]) == [1, 1, 0]
    assert list(summary["missing_pct"]) == [25.0, 25.0, 0.0]
    assert list(summary["unique_count"]) == [3, 2, 2]
    pd.testing.assert_frame_equal(df, original)


def test_plot_missing_values_renders_sorted_bars_and_handles_zero_missing():
    config = AutoMLConfig(min_rows=4)
    dirty_df = pd.DataFrame(
        {
            "a": [1.0, None, None, 4.0],
            "b": [1.0, 2.0, None, 4.0],
            "c": [1.0, 2.0, 3.0, 4.0],
        }
    )
    dirty_report = inspect_table(dirty_df, config)
    fig_dirty = plot_missing_values(dirty_report, top_n=10)
    _assert_renders_png(fig_dirty)

    # Top bar (last tick) must be column 'a' (50% missing).
    tick_labels = [t.get_text() for t in fig_dirty.axes[0].get_yticklabels()]
    assert tick_labels == ["b", "a"]

    clean_df = pd.DataFrame({"x": [1, 2, 3, 4], "y": [0, 1, 0, 1]})
    clean_report = inspect_table(clean_df, config)
    fig_clean = plot_missing_values(clean_report)
    _assert_renders_png(fig_clean)
    assert any("No missing values" in txt.get_text() for txt in fig_clean.axes[0].texts)


def test_plot_column_distribution_numeric_renders_histogram_and_boxplot():
    rng = np.random.default_rng(42)
    df = pd.DataFrame({"price": rng.normal(100.0, 15.0, size=80)})
    original = df.copy(deep=True)

    fig = plot_column_distribution(df, "price", problem_type=ProblemType.REGRESSION)

    _assert_renders_png(fig)
    assert len(fig.axes) == 2
    assert "Numeric Distribution: price" in fig.axes[0].get_title()
    pd.testing.assert_frame_equal(df, original)


def test_plot_column_distribution_categorical_and_other_bucket():
    categories = [f"cat_{i}" for i in range(10)]
    df = pd.DataFrame({"merchant": categories * 3})

    fig = plot_column_distribution(df, "merchant", max_categories=4)

    _assert_renders_png(fig)
    labels = [t.get_text() for t in fig.axes[0].get_yticklabels()]
    assert len(labels) == 5
    assert labels[0] == "Other (6 more)"


def test_plot_column_distribution_uses_bar_chart_for_integer_classification_target():
    df = pd.DataFrame({"stars": [1, 2, 3, 4, 5] * 10})

    fig = plot_column_distribution(df, "stars", problem_type=ProblemType.CLASSIFICATION)

    _assert_renders_png(fig)
    assert len(fig.axes) == 1
    assert "Category Distribution: stars" in fig.axes[0].get_title()


def test_plot_column_distribution_handles_all_missing_and_constant_columns():
    df = pd.DataFrame(
        {
            "empty_col": [None, None, None, None],
            "const_num": [5.0, 5.0, 5.0, 5.0],
        }
    )

    fig_empty = plot_column_distribution(df, "empty_col")
    _assert_renders_png(fig_empty)
    assert any(
        "only missing values" in txt.get_text() for txt in fig_empty.axes[0].texts
    )

    fig_const = plot_column_distribution(df, "const_num")
    _assert_renders_png(fig_const)
    assert len(fig_const.axes) == 2


def test_plot_column_distribution_rejects_unknown_column_and_invalid_params():
    df = pd.DataFrame({"x": [1, 2, 3, 4]})

    with pytest.raises(SchemaError, match="not found"):
        plot_column_distribution(df, "missing_col")

    with pytest.raises(ValueError, match="max_categories"):
        plot_column_distribution(df, "x", max_categories=0)

    report = inspect_table(
        pd.DataFrame({"a": [1, 2, 3, 4], "b": [5, 6, 7, 8]}), AutoMLConfig(min_rows=4)
    )
    with pytest.raises(ValueError, match="top_n"):
        plot_missing_values(report, top_n=0)


def test_plot_numeric_correlation_renders_heatmap_and_handles_insufficient_numeric_cols():
    rng = np.random.default_rng(7)
    df = pd.DataFrame(
        {
            "a": rng.normal(0.0, 1.0, size=30),
            "b": rng.normal(0.0, 1.0, size=30),
            "const": [1.0] * 30,
            "label": ["x", "y"] * 15,
        }
    )
    fig = plot_numeric_correlation(df)
    _assert_renders_png(fig)
    assert [t.get_text() for t in fig.axes[0].get_xticklabels()] == ["a", "b"]

    one_num_df = pd.DataFrame({"a": [1.0, 2.0, 3.0], "cat": ["x", "y", "z"]})
    fig_small = plot_numeric_correlation(one_num_df)
    _assert_renders_png(fig_small)
    assert any(
        "At least 2 non-constant" in txt.get_text() for txt in fig_small.axes[0].texts
    )

    with pytest.raises(ValueError, match="max_columns"):
        plot_numeric_correlation(df, max_columns=1)
