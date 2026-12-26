import io

import pandas as pd
import pytest

from engine.contracts import ProblemType
from engine.errors import (
    DataReadError,
    DataTooLargeError,
    InsufficientDataError,
    InvalidTargetError,
    SchemaError,
)
from engine.ingestion.problem_inferrer import infer_problem
from engine.ingestion.reader import read_table
from engine.ingestion.schema_guard import inspect_table, validate_target
from settings.defaults import AutoMLConfig

CONFIG = AutoMLConfig(min_rows=3, max_rows=10)

THREE_ROWS = [(1, "Ali"), (2, "Sara"), (3, "Omar")]


def _csv_text(rows=THREE_ROWS, sep=",", header=("id", "name")) -> str:
    lines = [sep.join(header)] + [sep.join(str(v) for v in row) for row in rows]
    return "\n".join(lines) + "\n"


def _read(content: bytes, filename: str, config: AutoMLConfig = CONFIG) -> pd.DataFrame:
    return read_table(io.BytesIO(content), filename, config)


def _xlsx_bytes(rows=THREE_ROWS) -> bytes:
    buffer = io.BytesIO()
    pd.DataFrame(rows, columns=["id", "name"]).to_excel(buffer, index=False)
    return buffer.getvalue()


# --- CSV parsing ---------------------------------------------------------


def test_reads_comma_separated_csv():
    table = _read(_csv_text().encode(), "data.csv")

    assert list(table.columns) == ["id", "name"]
    assert len(table) == 3


@pytest.mark.parametrize("separator", [";", "\t", "|"])
def test_detects_non_comma_delimiters(separator):
    table = _read(_csv_text(sep=separator).encode(), "data.csv")

    assert list(table.columns) == ["id", "name"]


def test_strips_utf8_bom_from_first_column_name():
    content = _csv_text().encode("utf-8-sig")

    table = _read(content, "data.csv")

    assert list(table.columns) == ["id", "name"]


def test_falls_back_to_latin1_for_non_utf8_files():
    rows = [(1, "München"), (2, "Köln"), (3, "Zürich")]
    content = _csv_text(rows).encode("latin-1")

    table = _read(content, "data.csv")

    assert table["name"].tolist() == ["München", "Köln", "Zürich"]


def test_file_extension_is_case_insensitive():
    table = _read(_csv_text().encode(), "DATA.CSV")

    assert len(table) == 3


def test_does_not_split_on_semicolons_inside_a_comma_file():
    rows = [(1, "a;b"), (2, "c;d"), (3, "e;f")]

    table = _read(_csv_text(rows).encode(), "data.csv")

    assert list(table.columns) == ["id", "name"]


# --- Excel ---------------------------------------------------------------


def test_reads_first_sheet_of_xlsx():
    table = _read(_xlsx_bytes(), "data.xlsx")

    assert list(table.columns) == ["id", "name"]
    assert table["name"].tolist() == ["Ali", "Sara", "Omar"]


@pytest.mark.parametrize("payload", [b"not an excel file", b"PK\x03\x04garbage"])
def test_corrupt_xlsx_raises_read_error(payload):
    with pytest.raises(DataReadError, match="Excel"):
        _read(payload, "data.xlsx")


# --- Rejected inputs -----------------------------------------------------


@pytest.mark.parametrize("filename", ["data.xls", "data.json", "data"])
def test_unsupported_extension_raises_read_error(filename):
    with pytest.raises(DataReadError, match="Unsupported"):
        _read(b"anything", filename)


def test_empty_file_raises_read_error():
    with pytest.raises(DataReadError, match="empty"):
        _read(b"", "data.csv")


def test_header_only_csv_is_insufficient_data():
    with pytest.raises(InsufficientDataError):
        _read(b"id,name\n", "data.csv")


# --- Row limits ----------------------------------------------------------


def test_too_few_rows_raises_insufficient_data():
    content = _csv_text(THREE_ROWS[:2]).encode()

    with pytest.raises(InsufficientDataError, match="at least 3"):
        _read(content, "data.csv")


def test_exactly_max_rows_is_accepted():
    rows = [(i, f"n{i}") for i in range(CONFIG.max_rows)]

    table = _read(_csv_text(rows).encode(), "data.csv")

    assert len(table) == CONFIG.max_rows


def test_more_than_max_rows_raises_too_large():
    rows = [(i, f"n{i}") for i in range(CONFIG.max_rows + 5)]

    with pytest.raises(DataTooLargeError):
        _read(_csv_text(rows).encode(), "data.csv")


def test_reads_file_even_if_cursor_is_not_at_start():
    buffer = io.BytesIO(_csv_text().encode())
    buffer.read()

    table = read_table(buffer, "data.csv", CONFIG)

    assert len(table) == 3


# --- Schema guard: table inspection --------------------------------------


def test_inspect_table_detects_empty_constant_ids_and_duplicates():
    df = pd.DataFrame(
        {
            "user_id": [101, 102, 103, 104, 105, 105],
            "price": [10.5, 20.1, 30.2, 40.8, 50.9, 50.9],
            "all_empty": [None, None, None, None, None, None],
            "constant_col": [
                "active",
                "active",
                "active",
                "active",
                "active",
                "active",
            ],
            "mostly_missing": [1.0, 2.0, None, None, None, None],
            "target": [0, 1, 0, 1, 0, 0],
        }
    )
    # Remove duplicate row for ID uniqueness check in a separate test; here check all detections.
    report = inspect_table(df, CONFIG)

    assert report.n_rows == 6
    assert report.n_cols == 6
    assert report.duplicate_rows == 1
    assert report.empty_columns == ("all_empty",)
    assert report.constant_columns == ("constant_col",)
    assert "price" not in report.id_like_columns
    assert report.missing_ratio_by_column["all_empty"] == 1.0
    assert any("mostly_missing" in msg for msg in report.warnings)


def test_inspect_table_flags_integer_and_string_ids_without_flagging_floats():
    df = pd.DataFrame(
        {
            "customer_id": [501, 912, 304, 881, 119],
            "seq_num": [1, 2, 3, 4, 5],
            "age": [21, 25, 30, 34, 40],
            "salary": [3200.5, 4100.2, 5500.7, 6100.1, 7300.9],
            "humidity": [45, 50, 55, 60, 65],
            "target": [0, 1, 0, 1, 0],
        }
    )

    report = inspect_table(df, CONFIG)

    assert set(report.id_like_columns) == {"customer_id", "seq_num"}
    assert "age" not in report.id_like_columns
    assert "salary" not in report.id_like_columns
    assert "humidity" not in report.id_like_columns


def test_inspect_table_flags_high_uniqueness_string_column_on_larger_table():
    n = 12
    df = pd.DataFrame(
        {
            "email": [f"user{i}@example.com" for i in range(n)],
            "city": ["Cairo", "Alex"] * (n // 2),
            "target": [0, 1] * (n // 2),
        }
    )

    report = inspect_table(df, AutoMLConfig(min_rows=3, max_rows=50))

    assert report.id_like_columns == ("email",)


def test_inspect_table_rejects_single_column_table():
    df = pd.DataFrame({"only_col": [1, 2, 3, 4]})

    with pytest.raises(SchemaError, match="at least 2 columns"):
        inspect_table(df, CONFIG)


def test_inspect_table_rejects_duplicate_column_names():
    df = pd.DataFrame([[1, 2, 3], [4, 5, 6], [7, 8, 9]], columns=["x", "x", "target"])

    with pytest.raises(SchemaError, match="Duplicate column names"):
        inspect_table(df, CONFIG)


def test_inspect_table_report_missing_ratios_are_immutable():
    df = pd.DataFrame({"x": [1, 2, 3], "y": [0, 1, 0]})

    report = inspect_table(df, CONFIG)

    with pytest.raises(TypeError):
        report.missing_ratio_by_column["x"] = 0.5  # type: ignore[index]


# --- Schema guard: target validation & leakage ---------------------------


def test_validate_target_rejects_missing_empty_or_constant_target():
    df = pd.DataFrame(
        {
            "x": [1, 2, 3, 4],
            "empty_t": [None, None, None, None],
            "const_t": ["yes", "yes", "yes", "yes"],
        }
    )

    with pytest.raises(InvalidTargetError, match="not found"):
        validate_target(df, "does_not_exist", CONFIG)

    with pytest.raises(InvalidTargetError, match="empty"):
        validate_target(df, "empty_t", CONFIG)

    with pytest.raises(InvalidTargetError, match="one unique value"):
        validate_target(df, "const_t", CONFIG)


def test_validate_target_rejects_when_valid_rows_fall_below_min_rows():
    df = pd.DataFrame({"x": [1, 2, 3, 4], "y": [0, 1, None, None]})

    with pytest.raises(InsufficientDataError, match="at least 3"):
        validate_target(df, "y", CONFIG)


def test_validate_target_detects_numeric_correlation_leakage():
    df = pd.DataFrame(
        {
            "x_normal": [1.0, 2.0, 1.5, 3.0, 2.5, 4.0],
            "x_leaky": [10.0, 20.0, 30.0, 40.0, 50.0, 60.0],
            "price": [100.0, 200.0, 300.0, 400.0, 500.0, 600.0],
        }
    )

    summary = validate_target(df, "price", CONFIG)

    assert summary.n_valid == 6
    assert summary.n_missing == 0
    assert any("x_leaky" in msg for msg in summary.leakage_warnings)
    assert not any("x_normal" in msg for msg in summary.leakage_warnings)


def test_validate_target_detects_categorical_and_missingness_leakage():
    df = pd.DataFrame(
        {
            "status_code": ["OK", "OK", "R1", "R2"] * 4,
            "rejection_note": [None, None, "Low score", "Fraud"] * 4,
            "region": ["North", "South", "North", "South"] * 4,
            "approved": ["Yes", "Yes", "No", "No"] * 4,
        }
    )

    summary = validate_target(df, "approved", AutoMLConfig(min_rows=3, max_rows=50))

    assert any("status_code" in msg for msg in summary.leakage_warnings)
    assert any("rejection_note" in msg for msg in summary.leakage_warnings)
    assert not any("region" in msg for msg in summary.leakage_warnings)


# --- Problem inferrer: 6-rule voting -------------------------------------


def test_infers_classification_for_string_target():
    df = pd.DataFrame({"x": list(range(20)), "label": ["cat", "dog"] * 10})

    info = infer_problem(df, "label", AutoMLConfig(min_rows=3, max_rows=50))

    assert info.problem_type == ProblemType.CLASSIFICATION
    assert info.confidence == 1.0
    assert info.is_override is False
    assert len(info.rule_votes) == 6


def test_infers_classification_for_boolean_target():
    df = pd.DataFrame({"x": list(range(10)), "churn": [True, False] * 5})

    info = infer_problem(df, "churn", CONFIG)

    assert info.problem_type == ProblemType.CLASSIFICATION
    assert info.confidence == 1.0


def test_infers_classification_for_binary_int_with_missing_values():
    df = pd.DataFrame(
        {
            "x": list(range(20)),
            "survived": [0, 1, 0, 1, None] * 4,
        }
    )

    info = infer_problem(df, "survived", AutoMLConfig(min_rows=3, max_rows=50))

    assert info.problem_type == ProblemType.CLASSIFICATION
    assert info.confidence >= 0.8


def test_infers_classification_for_star_ratings():
    df = pd.DataFrame({"x": list(range(125)), "stars": [1, 2, 3, 4, 5] * 25})

    info = infer_problem(df, "stars", AutoMLConfig(min_rows=3, max_rows=200))

    assert info.problem_type == ProblemType.CLASSIFICATION
    assert info.confidence >= 0.8


def test_infers_regression_for_continuous_floats():
    df = pd.DataFrame(
        {
            "x": list(range(10)),
            "temp": [12.4, 15.8, 19.1, 21.3, 24.7, 26.2, 29.5, 31.8, 34.1, 36.6],
        }
    )

    info = infer_problem(df, "temp", CONFIG)

    assert info.problem_type == ProblemType.REGRESSION
    assert info.confidence >= 0.8


def test_infers_regression_for_wide_integer_prices():
    df = pd.DataFrame(
        {
            "area": list(range(15)),
            "price": [100_000, 200_000, 300_000, 400_000, 500_000] * 3,
        }
    )

    info = infer_problem(df, "price", AutoMLConfig(min_rows=3, max_rows=50))

    assert info.problem_type == ProblemType.REGRESSION
    assert info.confidence > 0.5


def test_override_changes_problem_type_and_marks_override():
    df = pd.DataFrame({"x": list(range(125)), "stars": [1, 2, 3, 4, 5] * 25})

    info = infer_problem(
        df,
        "stars",
        AutoMLConfig(min_rows=3, max_rows=200),
        override=ProblemType.REGRESSION,
    )

    assert info.problem_type == ProblemType.REGRESSION
    assert info.is_override is True
    assert info.confidence == 1.0


def test_override_to_regression_rejects_non_numeric_target():
    df = pd.DataFrame({"x": list(range(10)), "label": ["yes", "no"] * 5})

    with pytest.raises(InvalidTargetError, match="non-numeric"):
        infer_problem(df, "label", CONFIG, override=ProblemType.REGRESSION)


def test_problem_info_rule_votes_are_immutable():
    df = pd.DataFrame({"x": list(range(10)), "y": [0, 1] * 5})

    info = infer_problem(df, "y", CONFIG)

    with pytest.raises(TypeError):
        info.rule_votes["dtype_kind"] = ProblemType.REGRESSION  # type: ignore[index]
