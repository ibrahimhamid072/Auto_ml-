import pandas as pd
import pytest

from engine.errors import InsufficientDataError, InvalidTargetError, SchemaError
from engine.preparation.cleaner import clean_table
from settings.defaults import AutoMLConfig

CONFIG = AutoMLConfig(min_rows=3, max_rows=50)


def test_clean_table_drops_missing_target_and_duplicate_rows():
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 5.0, 6.0],
            "target": [0, 1, 0, 1, 0, 0, None],
        }
    )

    cleaned, report = clean_table(df, "target", CONFIG)

    assert len(cleaned) == 5
    assert report.rows_before == 7
    assert report.rows_after == 5
    assert report.dropped_missing_target_rows == 1
    assert report.dropped_duplicate_rows == 1
    assert list(cleaned.index) == [0, 1, 2, 3, 4]


def test_clean_table_normalizes_blank_strings_to_missing():
    df = pd.DataFrame(
        {
            "city": [" Cairo ", "   ", "Alex", "Giza"],
            "target": ["yes", "no", "yes", "   "],
        }
    )

    cleaned, report = clean_table(df, "target", CONFIG)

    assert report.dropped_missing_target_rows == 1
    assert cleaned.loc[0, "city"] == "Cairo"
    assert pd.isna(cleaned.loc[1, "city"])


def test_clean_table_drops_empty_constant_high_missing_and_id_columns():
    df = pd.DataFrame(
        {
            "user_id": [101, 102, 103, 104, 105, 106],
            "all_empty": [None, None, None, None, None, None],
            "constant_col": ["ok"] * 6,
            "mostly_missing": [1.0, 2.0, None, None, None, None],
            "feature_ok": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "target": [0, 1, 0, 1, 0, 1],
        }
    )

    cleaned, report = clean_table(df, "target", CONFIG)

    assert report.dropped_columns == {
        "user_id": "id_like",
        "all_empty": "empty",
        "constant_col": "constant",
        "mostly_missing": "high_missing",
    }
    assert report.remaining_features == ("feature_ok",)
    assert list(cleaned.columns) == ["feature_ok", "target"]


def test_clean_table_can_keep_id_columns_and_duplicates_when_disabled():
    df = pd.DataFrame(
        {
            "user_id": [101, 102, 103, 104, 105, 105],
            "x": [1.0, 2.0, 3.0, 4.0, 5.0, 5.0],
            "target": [0, 1, 0, 1, 0, 0],
        }
    )

    cleaned, report = clean_table(
        df,
        "target",
        CONFIG,
        drop_duplicates=False,
        drop_id_columns=False,
    )

    assert len(cleaned) == 6
    assert report.dropped_duplicate_rows == 0
    assert "user_id" in cleaned.columns


def test_clean_table_respects_extra_drop_columns_and_protects_target():
    df = pd.DataFrame(
        {
            "x": [1.0, 2.0, 3.0, 4.0],
            "notes": ["a", "b", "c", "d"],
            "target": [0, 1, 0, 1],
        }
    )

    cleaned, report = clean_table(df, "target", CONFIG, extra_drop_columns=("notes",))
    assert "notes" not in cleaned.columns
    assert report.dropped_columns["notes"] == "user_dropped"

    with pytest.raises(InvalidTargetError, match="cannot be dropped"):
        clean_table(df, "target", CONFIG, extra_drop_columns=("target",))

    with pytest.raises(SchemaError, match="unknown column"):
        clean_table(df, "target", CONFIG, extra_drop_columns=("ghost",))


def test_clean_table_raises_when_no_features_remain():
    df = pd.DataFrame({"only_const": [1, 1, 1, 1], "target": [0, 1, 2, 3]})

    with pytest.raises(SchemaError, match="No usable feature columns"):
        clean_table(df, "target", CONFIG)


def test_clean_table_raises_when_too_few_rows_remain():
    df = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0], "target": [0, 1, None, None]})

    with pytest.raises(InsufficientDataError, match="at least 3"):
        clean_table(df, "target", CONFIG)


def test_clean_table_does_not_mutate_input_dataframe():
    df = pd.DataFrame(
        {
            "city": [" Cairo ", "Alex", "Giza", "Luxor"],
            "const": [1, 1, 1, 1],
            "target": [0, 1, 0, 1],
        }
    )
    original = df.copy(deep=True)

    clean_table(df, "target", CONFIG)

    pd.testing.assert_frame_equal(df, original)
