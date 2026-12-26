import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline

from engine.contracts import ProblemType
from engine.modeling.regressor_runner import RegressorRunner
from engine.preparation.feature_selector import (
    FeatureSelector,
    summarize_feature_selection,
)
from engine.preparation.feature_transformer import build_preprocessor
from engine.preparation.partitioner import split_table
from settings.defaults import AutoMLConfig


def test_feature_selector_drops_zero_variance_and_all_nan_columns():
    x_train = pd.DataFrame(
        {
            "const": [5.0, 5.0, 5.0, 5.0, 5.0],
            "all_nan": [np.nan] * 5,
            "signal": [1.0, 2.0, 3.0, 4.0, 5.0],
        }
    )

    selector = FeatureSelector(corr_threshold=0.95).fit(x_train)
    transformed = selector.transform(x_train)
    report = selector.build_report()

    assert list(transformed.columns) == ["signal"]
    assert list(selector.get_feature_names_out()) == ["signal"]
    assert report.kept_features == ("signal",)
    assert report.dropped_features == {
        "const": "zero_variance",
        "all_nan": "zero_variance",
    }
    assert report.fallback_kept_first is False


def test_feature_selector_drops_highly_correlated_columns():
    x_train = pd.DataFrame(
        {
            "a": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "a_scaled": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "a_neg": [-2.0, -4.0, -6.0, -8.0, -10.0, -12.0],
            "independent": [5.0, 1.0, 8.0, 2.0, 9.0, 4.0],
        }
    )

    selector = FeatureSelector(corr_threshold=0.95).fit(x_train)
    transformed = selector.transform(x_train)
    report = selector.build_report()

    assert list(transformed.columns) == ["a", "independent"]
    assert report.dropped_features == {
        "a_scaled": "high_correlation:a",
        "a_neg": "high_correlation:a",
    }


def test_feature_selector_preserves_chain_end_when_middle_column_is_dropped():
    # Orthogonal zero-mean vectors: corr(A, B) = 0.96, corr(B, C) = 0.96, corr(A, C) = 0.8432
    u = np.array([1.0, 1.0, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0])
    v = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0])
    x_train = pd.DataFrame(
        {
            "A": 0.96 * u + 0.28 * v,
            "B": u,
            "C": 0.96 * u - 0.28 * v,
        }
    )

    selector = FeatureSelector(corr_threshold=0.95).fit(x_train)
    report = selector.build_report()

    assert report.kept_features == ("A", "C")
    assert report.dropped_features == {"B": "high_correlation:A"}


def test_feature_selector_learns_mask_from_train_only_preventing_leakage():
    x_train = pd.DataFrame(
        {
            "f1": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0],
            "f2": [6.0, 1.0, 5.0, 2.0, 4.0, 3.0],
        }
    )
    # In test data, f2 is an exact copy of f1, but the selector must keep both.
    x_test = pd.DataFrame({"f1": [10.0, 20.0, 30.0], "f2": [10.0, 20.0, 30.0]})
    original_test = x_test.copy(deep=True)

    selector = FeatureSelector(corr_threshold=0.95).fit(x_train)
    out_test = selector.transform(x_test)

    assert list(out_test.columns) == ["f1", "f2"]
    pd.testing.assert_frame_equal(x_test, original_test)


def test_feature_selector_keeps_first_column_fallback_when_all_constant():
    x_train = pd.DataFrame({"c1": [1.0, 1.0, 1.0], "c2": [2.0, 2.0, 2.0]})

    selector = FeatureSelector(corr_threshold=0.95).fit(x_train)
    out = selector.transform(x_train)
    report = selector.build_report()

    assert list(out.columns) == ["c1"]
    assert report.n_features_out == 1
    assert report.fallback_kept_first is True
    assert report.dropped_features == {"c2": "zero_variance"}


def test_feature_selector_supports_clone_validation_and_not_fitted_errors():
    selector = FeatureSelector(corr_threshold=0.90, variance_threshold=0.01)
    with pytest.raises(NotFittedError):
        selector.transform(np.array([[1.0, 2.0]]))

    cloned = clone(selector)
    assert cloned.get_params() == {"corr_threshold": 0.90, "variance_threshold": 0.01}

    with pytest.raises(ValueError, match="corr_threshold"):
        FeatureSelector(corr_threshold=1.5).fit(np.array([[1.0, 2.0], [3.0, 4.0]]))

    with pytest.raises(ValueError, match="variance_threshold"):
        FeatureSelector(variance_threshold=-0.1).fit(np.array([[1.0, 2.0], [3.0, 4.0]]))

    fitted = FeatureSelector().fit(np.array([[1.0, 2.0], [2.0, 5.0], [3.0, 1.0]]))
    with pytest.raises(ValueError, match="Expected 2 features"):
        fitted.transform(np.array([[1.0, 2.0, 3.0]]))


def test_summarize_feature_selection_maps_real_preprocessor_feature_names():
    x_train = pd.DataFrame(
        {
            "area": [50.0, 80.0, 110.0, 140.0, 170.0, 200.0],
            "area_sqft": [538.2, 861.1, 1184.0, 1506.9, 1829.8, 2152.7],
            "rooms": [1.0, 3.0, 2.0, 4.0, 2.0, 5.0],
        }
    )
    y_train = pd.Series([100.0, 170.0, 220.0, 290.0, 340.0, 410.0])

    config = AutoMLConfig(min_rows=4, corr_filter_threshold=0.95)
    preprocessor, _ = build_preprocessor(x_train, config)
    pipeline = Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("selector", FeatureSelector(corr_threshold=config.corr_filter_threshold)),
            ("model", Ridge()),
        ]
    )
    pipeline.fit(x_train, y_train)

    report = summarize_feature_selection(pipeline)

    assert report.n_features_in == 3
    assert report.n_features_out == 2
    assert report.kept_features == ("num__area", "num__rooms")
    assert report.dropped_features == {"num__area_sqft": "high_correlation:num__area"}

    with pytest.raises(TypeError):
        report.dropped_features["x"] = "manual"  # type: ignore[index]


def test_base_runner_automatically_prunes_redundant_features_in_pipeline():
    rng = np.random.default_rng(42)
    n = 120
    x1 = rng.uniform(10.0, 100.0, size=n)
    x1_dup = x1 * 3.5 + 1.0
    x2 = rng.uniform(1.0, 20.0, size=n)
    y = 2.5 * x1 - 4.0 * x2 + rng.normal(0.0, 2.0, size=n)

    df = pd.DataFrame({"x1": x1, "x1_dup": x1_dup, "x2": x2, "y": y})
    config = AutoMLConfig(min_rows=20, random_seed=42, corr_filter_threshold=0.95)

    split = split_table(df, "y", ProblemType.REGRESSION, config)
    preprocessor, _ = build_preprocessor(split.X_train, config)
    leaderboard = RegressorRunner().run(
        split, preprocessor, config, selected_keys=("ridge",)
    )

    report = summarize_feature_selection(leaderboard.best_model.pipeline)
    assert "selector" in leaderboard.best_model.pipeline.named_steps
    assert report.kept_features == ("num__x1", "num__x2")
    assert report.dropped_features == {"num__x1_dup": "high_correlation:num__x1"}
