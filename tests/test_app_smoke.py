import io
from pathlib import Path
from types import MappingProxyType

import pandas as pd
import pytest
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from streamlit.testing.v1 import AppTest

from app import format_tuning_records_table, read_prediction_table
from engine.contracts import (
    Leaderboard,
    ModelResult,
    ProblemType,
    TuningRecord,
    TuningReport,
)
from engine.errors import DataReadError


def test_streamlit_app_boots_cleanly_without_uploaded_file():
    app_path = Path(__file__).resolve().parent.parent / "app.py"
    app_test = AppTest.from_file(app_path, default_timeout=15)
    app_test.run()

    assert not app_test.exception
    assert any("AutoML" in title.value for title in app_test.title)


def test_read_prediction_table_supports_single_row_csv_with_semicolon_and_latin1():
    csv_bytes = "area;city\n120.5;München\n".encode("latin-1")

    df = read_prediction_table(csv_bytes, "single_row.csv")

    assert len(df) == 1
    assert list(df.columns) == ["area", "city"]
    assert df.loc[0, "city"] == "München"


def test_read_prediction_table_supports_xlsx_and_rejects_invalid_files():
    buf = io.BytesIO()
    pd.DataFrame({"area": [95.0], "rooms": [3]}).to_excel(
        buf, index=False, engine="openpyxl"
    )

    df = read_prediction_table(buf.getvalue(), "predict.xlsx")
    assert len(df) == 1
    assert list(df.columns) == ["area", "rooms"]

    with pytest.raises(DataReadError, match="empty"):
        read_prediction_table(b"", "empty.csv")

    with pytest.raises(DataReadError, match="Unsupported file format"):
        read_prediction_table(b'{"a": 1}', "data.json")


def test_format_tuning_records_table_outputs_expected_columns():
    dummy_pipe = Pipeline([("model", Ridge())])
    result = ModelResult(
        model_key="ridge",
        display_name="Ridge Regression",
        family="linear",
        problem_type=ProblemType.REGRESSION,
        primary_metric_name="r2",
        train_score=0.92,
        val_score=0.90,
        overfit_gap=0.02,
        adjusted_score=0.89,
        train_metrics=MappingProxyType({"r2": 0.92}),
        val_metrics=MappingProxyType({"r2": 0.90}),
        fit_time_seconds=0.04,
        pipeline=dummy_pipe,
    )
    report = TuningReport(
        leaderboard=Leaderboard(
            problem_type=ProblemType.REGRESSION,
            primary_metric_name="r2",
            results=(result,),
        ),
        records=(
            TuningRecord(
                model_key="ridge",
                display_name="Ridge Regression",
                baseline_val_score=0.88,
                baseline_adjusted_score=0.87,
                tuned_val_score=0.90,
                tuned_adjusted_score=0.89,
                best_cv_score=0.895,
                best_params=MappingProxyType({"alpha": 0.1}),
                n_iter_run=5,
                cv_folds_used=3,
                tuning_time_seconds=0.3,
                accepted=True,
                note="Accepted tuned model.",
            ),
        ),
    )

    table = format_tuning_records_table(report)
    assert len(table) == 1
    assert table.loc[0, "model"] == "Ridge Regression"
    assert bool(table.loc[0, "accepted"]) is True
