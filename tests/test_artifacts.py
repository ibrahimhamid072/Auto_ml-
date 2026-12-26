from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

from engine.artifacts import (
    ARTIFACT_FORMAT_VERSION,
    build_artifact,
    export_artifact_bytes,
    load_artifact,
    load_artifact_bytes,
    predict_with_artifact,
    save_artifact,
)
from engine.contracts import ProblemType
from engine.errors import ArtifactError, InsufficientDataError, SchemaError
from engine.orchestrator import run_automl_from_table
from settings.defaults import AutoMLConfig


def _make_classification_df(seed: int = 42, n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=n)
    plan = rng.choice(["basic", "pro"], size=n)
    logits = 2.2 * x1 + np.where(plan == "pro", 0.8, -0.8)
    y = np.where(logits + rng.normal(0.0, 0.3, size=n) > 0.0, "yes", "no")
    return pd.DataFrame({"x1": x1, "plan": plan, "churn": y})


def _make_regression_df(seed: int = 42, n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    area = rng.uniform(50.0, 200.0, size=n)
    rooms = rng.integers(1, 6, size=n).astype(float)
    price = 1300.0 * area + 8000.0 * rooms + rng.normal(0.0, 3000.0, size=n)
    return pd.DataFrame({"area": area, "rooms": rooms, "price": price})


def test_save_and_load_classification_artifact_roundtrip(tmp_path: Path):
    df = _make_classification_df()
    config = AutoMLConfig(min_rows=20, random_seed=42)
    run_result = run_automl_from_table(
        df,
        "churn",
        config,
        selected_model_keys=("logistic_regression",),
        enable_tuning=False,
    )

    artifact = build_artifact(run_result)
    saved_path = save_artifact(artifact, tmp_path / "models" / "churn_model.joblib")
    loaded = load_artifact(saved_path)

    assert saved_path.exists()
    assert loaded.format_version == ARTIFACT_FORMAT_VERSION
    assert loaded.model_key == artifact.model_key
    assert loaded.problem_type == ProblemType.CLASSIFICATION
    assert loaded.target_col == "churn"
    assert loaded.expected_features == ("x1", "plan")
    assert loaded.test_score == pytest.approx(artifact.test_score)

    with pytest.raises(TypeError):
        loaded.test_metrics["f1_weighted"] = 0.0  # type: ignore[index]

    sample = run_result.split.X_test.copy()
    sample.index = [f"row_{i}" for i in range(len(sample))]

    pred_orig = predict_with_artifact(artifact, sample)
    pred_loaded = predict_with_artifact(loaded, sample)

    pd.testing.assert_series_equal(pred_orig.predictions, pred_loaded.predictions)
    assert pred_loaded.predictions.name == "predicted_churn"
    assert pred_loaded.probabilities is not None
    assert set(pred_loaded.probabilities.columns) == {"prob_no", "prob_yes"}
    pd.testing.assert_frame_equal(pred_orig.probabilities, pred_loaded.probabilities)

    combined = pred_loaded.to_dataframe()
    assert list(combined.index) == list(sample.index)
    assert "predicted_churn" in combined.columns
    assert "prob_yes" in combined.columns


def test_save_and_load_regression_artifact_roundtrip(tmp_path: Path):
    df = _make_regression_df()
    config = AutoMLConfig(min_rows=20, random_seed=42)
    run_result = run_automl_from_table(
        df,
        "price",
        config,
        selected_model_keys=("ridge",),
        enable_tuning=False,
    )

    artifact = build_artifact(run_result)
    saved_path = save_artifact(artifact, tmp_path / "price_model.joblib")
    loaded = load_artifact(saved_path)

    pred_orig = predict_with_artifact(artifact, run_result.split.X_test)
    pred_loaded = predict_with_artifact(loaded, run_result.split.X_test)

    assert loaded.problem_type == ProblemType.REGRESSION
    assert pred_loaded.probabilities is None
    np.testing.assert_allclose(
        pred_orig.predictions.to_numpy(), pred_loaded.predictions.to_numpy()
    )
    assert list(pred_loaded.to_dataframe().columns) == ["predicted_price"]


def test_artifact_bytes_roundtrip_matches_original_predictions():
    df = _make_regression_df(seed=7)
    config = AutoMLConfig(min_rows=20, random_seed=7)
    run_result = run_automl_from_table(
        df,
        "price",
        config,
        selected_model_keys=("ridge",),
        enable_tuning=False,
    )

    artifact = build_artifact(run_result)
    raw_bytes = export_artifact_bytes(artifact)
    restored = load_artifact_bytes(raw_bytes)

    assert len(raw_bytes) > 0
    assert restored.model_key == artifact.model_key
    assert restored.expected_features == artifact.expected_features

    pred_a = predict_with_artifact(artifact, run_result.split.X_test)
    pred_b = predict_with_artifact(restored, run_result.split.X_test)
    pd.testing.assert_series_equal(pred_a.predictions, pred_b.predictions)


def test_predict_with_artifact_handles_reordered_extra_target_and_blank_strings():
    df = _make_classification_df(seed=11)
    config = AutoMLConfig(min_rows=20, random_seed=11)
    run_result = run_automl_from_table(
        df,
        "churn",
        config,
        selected_model_keys=("logistic_regression",),
        enable_tuning=False,
    )
    artifact = build_artifact(run_result)

    # Columns are reordered, include extra metadata + target col, and have whitespace/blank strings.
    incoming = pd.DataFrame(
        {
            "customer_id": [501, 502, 503],
            "plan": [" pro ", "   ", "basic"],
            "churn": ["yes", "no", "yes"],
            "x1": [1.5, -1.2, 0.3],
        },
        index=[10, 20, 30],
    )
    original = incoming.copy(deep=True)

    result = predict_with_artifact(artifact, incoming)

    assert len(result.predictions) == 3
    assert list(result.predictions.index) == [10, 20, 30]
    assert result.ignored_columns == ("customer_id", "churn")
    assert any("churn" in w for w in result.warnings)
    pd.testing.assert_frame_equal(incoming, original)


def test_predict_with_artifact_rejects_missing_columns_duplicates_and_empty_input():
    df = _make_regression_df(seed=3)
    config = AutoMLConfig(min_rows=20, random_seed=3)
    run_result = run_automl_from_table(
        df,
        "price",
        config,
        selected_model_keys=("ridge",),
        enable_tuning=False,
    )
    artifact = build_artifact(run_result)

    with pytest.raises(SchemaError, match="missing required feature"):
        predict_with_artifact(artifact, pd.DataFrame({"area": [100.0, 120.0]}))

    dup_df = pd.DataFrame([[100.0, 2.0, 3.0]], columns=["area", "rooms", "area"])
    with pytest.raises(SchemaError, match="Duplicate column names"):
        predict_with_artifact(artifact, dup_df)

    with pytest.raises(InsufficientDataError, match="empty dataset"):
        predict_with_artifact(artifact, pd.DataFrame({"area": [], "rooms": []}))


def test_load_artifact_rejects_missing_corrupt_and_invalid_bundles(tmp_path: Path):
    with pytest.raises(ArtifactError, match="not found"):
        load_artifact(tmp_path / "does_not_exist.joblib")

    corrupt_path = tmp_path / "corrupt.joblib"
    corrupt_path.write_bytes(b"not a valid joblib archive")
    with pytest.raises(ArtifactError, match="corrupted"):
        load_artifact(corrupt_path)

    with pytest.raises(ArtifactError, match="empty bytes"):
        load_artifact_bytes(b"")

    with pytest.raises(ArtifactError, match="corrupted"):
        load_artifact_bytes(b"garbage bytes")

    wrong_version_path = tmp_path / "wrong_version.joblib"
    joblib.dump(
        {
            "format_version": 999,
            "created_at_utc": "2026-01-01T00:00:00+00:00",
            "model_key": "ridge",
            "display_name": "Ridge",
            "family": "linear",
            "problem_type": "regression",
            "target_col": "price",
            "expected_features": ["area"],
            "primary_metric_name": "r2",
            "val_score": 0.9,
            "test_score": 0.89,
            "test_metrics": {"r2": 0.89},
            "sklearn_version": "1.6.0",
            "python_version": "3.11.0",
            "pipeline": "not-a-pipeline",
        },
        wrong_version_path,
    )
    with pytest.raises(ArtifactError, match="Unsupported artifact format version"):
        load_artifact(wrong_version_path)

    bad_pipeline_path = tmp_path / "bad_pipeline.joblib"
    joblib.dump(
        {
            "format_version": ARTIFACT_FORMAT_VERSION,
            "created_at_utc": "2026-01-01T00:00:00+00:00",
            "model_key": "ridge",
            "display_name": "Ridge",
            "family": "linear",
            "problem_type": "regression",
            "target_col": "price",
            "expected_features": ["area"],
            "primary_metric_name": "r2",
            "val_score": 0.9,
            "test_score": 0.89,
            "test_metrics": {"r2": 0.89},
            "sklearn_version": "1.6.0",
            "python_version": "3.11.0",
            "pipeline": "not-a-pipeline",
        },
        bad_pipeline_path,
    )
    with pytest.raises(ArtifactError, match="not a scikit-learn Pipeline"):
        load_artifact(bad_pipeline_path)


def test_save_artifact_rejects_directory_path(tmp_path: Path):
    df = _make_regression_df(seed=5)
    config = AutoMLConfig(min_rows=20, random_seed=5)
    run_result = run_automl_from_table(
        df,
        "price",
        config,
        selected_model_keys=("ridge",),
        enable_tuning=False,
    )
    artifact = build_artifact(run_result)

    with pytest.raises(ArtifactError, match="directory"):
        save_artifact(artifact, tmp_path)
