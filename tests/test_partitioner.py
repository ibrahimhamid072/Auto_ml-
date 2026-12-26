import pandas as pd
import pytest

from engine.contracts import ProblemType
from engine.errors import InsufficientDataError, InvalidTargetError, SchemaError
from engine.preparation.partitioner import split_table
from settings.defaults import AutoMLConfig

CONFIG = AutoMLConfig(min_rows=10, max_rows=500)


def test_split_table_respects_64_16_20_ratios_and_zero_overlap():
    df = pd.DataFrame(
        {
            "x1": list(range(100)),
            "x2": [float(i) * 1.5 for i in range(100)],
            "target": [0] * 70 + [1] * 30,
        }
    )

    split = split_table(df, "target", ProblemType.CLASSIFICATION, CONFIG)

    assert len(split.X_train) == 64
    assert len(split.X_val) == 16
    assert len(split.X_test) == 20

    train_idx = set(split.X_train.index)
    val_idx = set(split.X_val.index)
    test_idx = set(split.X_test.index)

    assert train_idx.isdisjoint(val_idx)
    assert train_idx.isdisjoint(test_idx)
    assert val_idx.isdisjoint(test_idx)
    assert train_idx | val_idx | test_idx == set(df.index)

    assert "target" not in split.X_train.columns
    assert "target" not in split.X_val.columns
    assert "target" not in split.X_test.columns
    assert split.X_train.index.equals(split.y_train.index)
    assert split.X_val.index.equals(split.y_val.index)
    assert split.X_test.index.equals(split.y_test.index)


def test_split_table_stratifies_classification_preserving_class_balance():
    df = pd.DataFrame(
        {
            "x": list(range(100)),
            "target": [0] * 80 + [1] * 20,
        }
    )

    split = split_table(df, "target", ProblemType.CLASSIFICATION, CONFIG)

    assert split.is_stratified is True
    assert split.warnings == ()
    assert int((split.y_test == 1).sum()) == 4
    assert int((split.y_val == 1).sum()) == 3
    assert int((split.y_train == 1).sum()) == 13


def test_split_table_falls_back_gracefully_when_class_is_too_rare():
    df = pd.DataFrame(
        {
            "x": list(range(20)),
            "target": [0] * 10 + [1] * 9 + [2],
        }
    )

    split = split_table(df, "target", ProblemType.CLASSIFICATION, CONFIG)

    assert split.is_stratified is False
    assert len(split.warnings) >= 1
    assert len(split.X_train) + len(split.X_val) + len(split.X_test) == 20


def test_split_table_for_regression_is_unstratified_without_warnings():
    df = pd.DataFrame(
        {
            "x": list(range(50)),
            "price": [float(i) * 10.5 for i in range(50)],
        }
    )

    split = split_table(df, "price", ProblemType.REGRESSION, CONFIG)

    assert split.is_stratified is False
    assert split.warnings == ()
    assert len(split.X_train) == 32
    assert len(split.X_val) == 8
    assert len(split.X_test) == 10


def test_split_table_is_reproducible_with_same_seed_and_changes_with_new_seed():
    df = pd.DataFrame({"x": list(range(50)), "y": [0, 1] * 25})

    split_a = split_table(
        df, "y", ProblemType.CLASSIFICATION, AutoMLConfig(min_rows=10, random_seed=42)
    )
    split_b = split_table(
        df, "y", ProblemType.CLASSIFICATION, AutoMLConfig(min_rows=10, random_seed=42)
    )
    split_c = split_table(
        df, "y", ProblemType.CLASSIFICATION, AutoMLConfig(min_rows=10, random_seed=99)
    )

    pd.testing.assert_frame_equal(split_a.X_train, split_b.X_train)
    pd.testing.assert_series_equal(split_a.y_test, split_b.y_test)
    assert list(split_a.X_train.index) != list(split_c.X_train.index)


def test_split_table_rejects_missing_target_unknown_target_or_constant_target():
    df_missing = pd.DataFrame({"x": list(range(12)), "y": [0, 1] * 5 + [None, 1]})
    df_const = pd.DataFrame({"x": list(range(12)), "y": [1] * 12})

    with pytest.raises(InvalidTargetError, match="missing values"):
        split_table(df_missing, "y", ProblemType.CLASSIFICATION, CONFIG)

    with pytest.raises(InvalidTargetError, match="not found"):
        split_table(df_const, "ghost", ProblemType.CLASSIFICATION, CONFIG)

    with pytest.raises(InvalidTargetError, match="fewer than 2"):
        split_table(df_const, "y", ProblemType.CLASSIFICATION, CONFIG)


def test_split_table_rejects_too_few_rows_or_single_column():
    small_df = pd.DataFrame({"x": [1, 2, 3, 4], "y": [0, 1, 0, 1]})
    single_col_df = pd.DataFrame({"y": list(range(12))})

    with pytest.raises(InsufficientDataError, match="at least 10"):
        split_table(small_df, "y", ProblemType.CLASSIFICATION, CONFIG)

    with pytest.raises(SchemaError, match="at least 2 columns"):
        split_table(single_col_df, "y", ProblemType.REGRESSION, CONFIG)


def test_split_table_returns_isolated_copies_without_mutating_input():
    df = pd.DataFrame({"x": [float(i) for i in range(20)], "y": [0, 1] * 10})
    original = df.copy(deep=True)

    split = split_table(df, "y", ProblemType.CLASSIFICATION, CONFIG)
    split.X_train.iloc[0, 0] = -999.0

    pd.testing.assert_frame_equal(df, original)
