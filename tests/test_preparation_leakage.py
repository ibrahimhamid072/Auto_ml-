import numpy as np
import pandas as pd
import pytest
from sklearn.base import clone
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from engine.errors import SchemaError
from engine.preparation.feature_transformer import FrequencyEncoder, build_preprocessor
from engine.preparation.outlier_clipper import OutlierClipper
from settings.defaults import AutoMLConfig


def test_outlier_clipper_learns_bounds_from_train_only():
    x_train = pd.DataFrame({"price": [10.0, 12.0, 14.0, 16.0, 18.0]})
    x_test = pd.DataFrame({"price": [-100.0, 15.0, 999.0]})

    clipper = OutlierClipper(iqr_factor=1.5).fit(x_train)
    # Q1=12, Q3=16, IQR=4 -> lower=6.0, upper=22.0
    np.testing.assert_allclose(clipper.lower_bounds_, [6.0])
    np.testing.assert_allclose(clipper.upper_bounds_, [22.0])

    clipped_test = clipper.transform(x_test)

    assert isinstance(clipped_test, pd.DataFrame)
    np.testing.assert_allclose(clipped_test["price"].to_numpy(), [6.0, 15.0, 22.0])
    # Transforming extreme test values must never alter the fitted bounds.
    np.testing.assert_allclose(clipper.lower_bounds_, [6.0])
    np.testing.assert_allclose(clipper.upper_bounds_, [22.0])


def test_outlier_clipper_preserves_zero_iqr_sparse_columns():
    x_train = pd.DataFrame({"is_vip": [0.0, 0.0, 0.0, 0.0, 1.0]})
    x_test = pd.DataFrame({"is_vip": [0.0, 1.0, 5.0]})

    clipper = OutlierClipper(iqr_factor=1.5).fit(x_train)
    clipped_test = clipper.transform(x_test)

    assert np.isneginf(clipper.lower_bounds_[0])
    assert np.isposinf(clipper.upper_bounds_[0])
    np.testing.assert_allclose(clipped_test["is_vip"].to_numpy(), [0.0, 1.0, 5.0])


def test_outlier_clipper_handles_nans_and_does_not_mutate_input():
    x_train = pd.DataFrame(
        {
            "metric": [10.0, 12.0, np.nan, 14.0, 16.0, 18.0],
            "all_nan": [np.nan] * 6,
        }
    )
    x_test = pd.DataFrame({"metric": [np.nan, 50.0], "all_nan": [np.nan, 99.0]})
    original_test = x_test.copy(deep=True)

    clipper = OutlierClipper(iqr_factor=1.5).fit(x_train)
    clipped = clipper.transform(x_test)

    assert np.isnan(clipped.loc[0, "metric"])
    assert clipped.loc[1, "metric"] == pytest.approx(22.0)
    assert clipped.loc[1, "all_nan"] == pytest.approx(99.0)
    pd.testing.assert_frame_equal(x_test, original_test)


def test_outlier_clipper_works_with_sklearn_clone_pipeline_and_feature_names():
    clipper = OutlierClipper(iqr_factor=2.0)
    with pytest.raises(NotFittedError):
        clipper.transform(np.array([[1.0, 2.0]]))

    cloned = clone(clipper)
    assert cloned.get_params() == {"iqr_factor": 2.0}

    df = pd.DataFrame(
        {"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [10.0, 20.0, 30.0, 40.0, 50.0]}
    )
    clipper.fit(df)
    assert list(clipper.get_feature_names_out()) == ["a", "b"]

    pipe = Pipeline([("clip", OutlierClipper()), ("scale", StandardScaler())])
    transformed = pipe.fit_transform(df)
    assert transformed.shape == (5, 2)


def test_outlier_clipper_rejects_invalid_factor_and_shape_mismatch():
    x_train = np.array([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    with pytest.raises(ValueError, match="non-negative"):
        OutlierClipper(iqr_factor=-0.5).fit(x_train)

    clipper = OutlierClipper().fit(x_train)
    with pytest.raises(ValueError, match="Expected 2 features"):
        clipper.transform(np.array([[1.0, 2.0, 3.0]]))


# --- Feature transformer & leakage prevention ----------------------------


def test_frequency_encoder_learns_from_train_only_and_handles_unseen():
    x_train = pd.DataFrame({"zip_code": ["A", "A", "A", "B"]})
    x_test = pd.DataFrame({"zip_code": ["A", "B", "NEW"]})

    encoder = FrequencyEncoder().fit(x_train)
    transformed = encoder.transform(x_test)

    assert isinstance(transformed, pd.DataFrame)
    np.testing.assert_allclose(transformed["zip_code"].to_numpy(), [0.75, 0.25, 0.0])
    assert encoder.frequency_maps_ == [{"A": 0.75, "B": 0.25}]


def test_build_preprocessor_routes_numeric_low_and_high_cardinality_columns():
    x_train = pd.DataFrame(
        {
            "age": [20.0, 30.0, 40.0, 50.0, 60.0],
            "city": ["Cairo", "Alex", "Cairo", "Giza", "Alex"],
            "zip_code": ["z1", "z2", "z3", "z4", "z1"],
        }
    )
    config = AutoMLConfig(min_rows=4, high_cardinality_threshold=3)

    preprocessor, schema = build_preprocessor(x_train, config)

    assert schema.numeric_columns == ("age",)
    assert schema.low_cardinality_columns == ("city",)
    assert schema.high_cardinality_columns == ("zip_code",)

    transformed = preprocessor.fit_transform(x_train)
    feature_names = preprocessor.get_feature_names_out()

    assert transformed.shape == (5, len(feature_names))
    assert not np.isnan(transformed).any()
    assert "num__age" in feature_names
    assert "freq__zip_code" in feature_names


def test_preprocessor_supports_median_mean_and_knn_numeric_imputers():
    x_train = pd.DataFrame(
        {
            "val": [1.0, 2.0, 3.0, 4.0, 100.0, np.nan],
            "aux": [1.0, 2.0, 3.0, 4.0, 5.0, 2.0],
        }
    )
    x_test = pd.DataFrame({"val": [np.nan], "aux": [2.0]})

    prep_median, _ = build_preprocessor(
        x_train, AutoMLConfig(min_rows=4, numeric_impute_strategy="median")
    )
    prep_mean, _ = build_preprocessor(
        x_train, AutoMLConfig(min_rows=4, numeric_impute_strategy="mean")
    )
    prep_knn, _ = build_preprocessor(
        x_train,
        AutoMLConfig(
            min_rows=4, numeric_impute_strategy="knn", knn_imputer_neighbors=3
        ),
    )

    prep_median.fit(x_train)
    prep_mean.fit(x_train)
    prep_knn.fit(x_train)

    median_stat = (
        prep_median.named_transformers_["num"].named_steps["imputer"].statistics_[0]
    )
    mean_stat = (
        prep_mean.named_transformers_["num"].named_steps["imputer"].statistics_[0]
    )
    assert median_stat == pytest.approx(3.0)
    assert mean_stat == pytest.approx(22.0)

    out_median = prep_median.transform(x_test)
    out_mean = prep_mean.transform(x_test)
    out_knn = prep_knn.transform(x_test)

    assert not np.isnan(out_median).any()
    assert not np.isnan(out_mean).any()
    assert not np.isnan(out_knn).any()
    assert not np.allclose(out_median, out_mean)


def test_preprocessor_categorical_imputation_and_unseen_categories():
    x_train = pd.DataFrame(
        {
            "plan": ["basic", "basic", "pro", "team", None, "basic"],
            "active": [True, False, True, False, True, False],
        }
    )
    x_test = pd.DataFrame(
        {
            "plan": [None, "enterprise"],
            "active": [True, None],
        }
    )

    prep_freq, _ = build_preprocessor(
        x_train, AutoMLConfig(min_rows=4, categorical_impute_strategy="most_frequent")
    )
    out_freq = prep_freq.fit(x_train).transform(x_test)
    names_freq = list(prep_freq.get_feature_names_out())

    assert not np.isnan(out_freq).any()
    assert out_freq[0, names_freq.index("ohe__plan_basic")] == pytest.approx(1.0)
    assert out_freq[1, names_freq.index("ohe__plan_basic")] == pytest.approx(0.0)
    assert out_freq[1, names_freq.index("ohe__plan_pro")] == pytest.approx(0.0)
    assert out_freq[1, names_freq.index("ohe__plan_team")] == pytest.approx(0.0)

    prep_const, _ = build_preprocessor(
        x_train, AutoMLConfig(min_rows=4, categorical_impute_strategy="constant")
    )
    out_const = prep_const.fit(x_train).transform(x_test)
    names_const = list(prep_const.get_feature_names_out())

    assert "ohe__plan___missing__" in names_const
    assert out_const[0, names_const.index("ohe__plan___missing__")] == pytest.approx(
        1.0
    )


def test_preprocessor_prevents_test_set_leakage():
    x_train = pd.DataFrame(
        {
            "x": [10.0, 20.0, 30.0, 40.0, 50.0],
            "cat": ["a", "a", "b", "c", "a"],
        }
    )
    x_test_clean = pd.DataFrame({"x": [25.0, np.nan], "cat": ["a", "b"]})
    x_test_poisoned = pd.DataFrame(
        {"x": [25.0, np.nan, 1_000_000.0], "cat": ["a", "b", "never_seen"]}
    )

    preprocessor, _ = build_preprocessor(x_train, AutoMLConfig(min_rows=4))
    preprocessor.fit(x_train)

    out_clean = preprocessor.transform(x_test_clean)
    out_poisoned = preprocessor.transform(x_test_poisoned)

    np.testing.assert_allclose(out_clean, out_poisoned[:2])


def test_preprocessor_handles_nullable_pandas_dtypes_and_cloning():
    x_train = pd.DataFrame(
        {
            "name": pd.Series(["a", "b", pd.NA, "a"], dtype="string"),
            "flag": pd.Series([True, False, pd.NA, True], dtype="boolean"),
            "score": pd.Series([1, 2, pd.NA, 4], dtype="Int64"),
        }
    )

    preprocessor, _ = build_preprocessor(x_train, AutoMLConfig(min_rows=4))
    cloned = clone(preprocessor)

    transformed = cloned.fit_transform(x_train)
    assert transformed.shape[0] == 4
    assert not np.isnan(transformed).any()


def test_build_preprocessor_rejects_empty_feature_table():
    with pytest.raises(SchemaError, match="empty feature set"):
        build_preprocessor(pd.DataFrame(), AutoMLConfig(min_rows=4))
