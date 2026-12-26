"""Model artifact serialization, validation, and safe batch inference."""

import io
import pickle
import platform
import zlib
from datetime import UTC, datetime
from pathlib import Path
from types import MappingProxyType

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.pipeline import Pipeline

from engine.contracts import (
    AutoMLRunResult,
    ModelArtifact,
    PredictionResult,
    ProblemType,
)
from engine.errors import ArtifactError, InsufficientDataError, SchemaError

ARTIFACT_FORMAT_VERSION = 1

_REQUIRED_PAYLOAD_KEYS = frozenset(
    {
        "format_version",
        "created_at_utc",
        "model_key",
        "display_name",
        "family",
        "problem_type",
        "target_col",
        "expected_features",
        "primary_metric_name",
        "val_score",
        "test_score",
        "test_metrics",
        "sklearn_version",
        "python_version",
        "pipeline",
    }
)

_LOAD_EXCEPTIONS = (
    OSError,
    EOFError,
    ValueError,
    TypeError,
    KeyError,
    IndexError,
    pickle.UnpicklingError,
    zlib.error,
)


def build_artifact(run_result: AutoMLRunResult) -> ModelArtifact:
    """Package the winning pipeline and verified metadata from an AutoMLRunResult."""
    best = run_result.best_model
    eval_report = run_result.evaluation_report
    expected_features = tuple(str(col) for col in run_result.split.X_train.columns)
    if not expected_features:
        raise ArtifactError("Cannot build an artifact with zero input features.")

    return ModelArtifact(
        format_version=ARTIFACT_FORMAT_VERSION,
        created_at_utc=datetime.now(UTC).isoformat(),
        model_key=best.model_key,
        display_name=best.display_name,
        family=best.family,
        problem_type=best.problem_type,
        target_col=run_result.target_col,
        expected_features=expected_features,
        primary_metric_name=best.primary_metric_name,
        val_score=float(best.val_score),
        test_score=float(eval_report.test_score),
        test_metrics=MappingProxyType(dict(eval_report.test_metrics)),
        sklearn_version=sklearn.__version__,
        python_version=platform.python_version(),
        pipeline=best.pipeline,
    )


def save_artifact(artifact: ModelArtifact, path: Path | str) -> Path:
    """Serialize a ModelArtifact to disk atomically as a compressed joblib bundle."""
    target_path = Path(path)
    if target_path.exists() and target_path.is_dir():
        raise ArtifactError(f"Cannot save model artifact to directory '{target_path}'.")

    payload = _to_payload(artifact)
    tmp_path: Path | None = None
    try:
        target_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = target_path.with_name(f".{target_path.name}.tmp")
        joblib.dump(payload, tmp_path, compress=3)
        tmp_path.replace(target_path)
    except (OSError, TypeError, ValueError, pickle.PicklingError) as exc:
        if tmp_path is not None and tmp_path.exists():
            tmp_path.unlink(missing_ok=True)
        raise ArtifactError(
            f"Failed to save model artifact to '{target_path}': {exc}"
        ) from exc

    return target_path


def load_artifact(path: Path | str) -> ModelArtifact:
    """Load and validate a saved ModelArtifact bundle from disk."""
    source_path = Path(path)
    if not source_path.exists() or not source_path.is_file():
        raise ArtifactError(f"Model artifact file was not found at '{source_path}'.")

    try:
        payload = joblib.load(source_path)
    except _LOAD_EXCEPTIONS as exc:
        raise ArtifactError(
            f"Could not read model artifact from '{source_path}'. The file may be corrupted."
        ) from exc

    return _from_payload(payload)


def export_artifact_bytes(artifact: ModelArtifact) -> bytes:
    """Serialize a ModelArtifact to compressed bytes for in-memory transfer or UI downloads."""
    payload = _to_payload(artifact)
    buffer = io.BytesIO()
    try:
        joblib.dump(payload, buffer, compress=3)
    except (OSError, TypeError, ValueError, pickle.PicklingError) as exc:
        raise ArtifactError(
            f"Failed to serialize model artifact to bytes: {exc}"
        ) from exc
    return buffer.getvalue()


def load_artifact_bytes(data: bytes) -> ModelArtifact:
    """Deserialize and validate a ModelArtifact from raw compressed bytes."""
    if not data:
        raise ArtifactError("Cannot load a model artifact from empty bytes.")

    try:
        payload = joblib.load(io.BytesIO(data))
    except _LOAD_EXCEPTIONS as exc:
        raise ArtifactError(
            "Could not read model artifact bytes. The data may be corrupted."
        ) from exc

    return _from_payload(payload)


def predict_with_artifact(
    artifact: ModelArtifact, new_data: pd.DataFrame
) -> PredictionResult:
    """Validate new tabular data, run inference safely, and return aligned predictions."""
    if new_data.columns.duplicated().any():
        duplicated = list(
            dict.fromkeys(
                str(c) for c in new_data.columns[new_data.columns.duplicated()]
            )
        )
        raise SchemaError(
            f"Duplicate column names found in prediction data: {', '.join(duplicated)}."
        )

    if len(new_data) == 0:
        raise InsufficientDataError("Cannot generate predictions for an empty dataset.")

    available = {str(col) for col in new_data.columns}
    missing = [col for col in artifact.expected_features if col not in available]
    if missing:
        raise SchemaError(
            f"Prediction data is missing required feature column(s): {', '.join(missing)}."
        )

    expected_set = set(artifact.expected_features)
    ignored_columns = tuple(
        str(col) for col in new_data.columns if str(col) not in expected_set
    )

    warnings: list[str] = []
    if artifact.target_col in ignored_columns:
        warnings.append(
            f"Target column '{artifact.target_col}' was present in prediction input and ignored."
        )

    prepared = _normalize_blank_strings(
        new_data.loc[:, list(artifact.expected_features)].copy()
    )
    raw_preds = artifact.pipeline.predict(prepared)
    predictions = pd.Series(
        raw_preds,
        index=new_data.index,
        name=f"predicted_{artifact.target_col}",
    )

    probabilities: pd.DataFrame | None = None
    if artifact.problem_type == ProblemType.CLASSIFICATION and hasattr(
        artifact.pipeline, "predict_proba"
    ):
        classes = getattr(artifact.pipeline, "classes_", None)
        if classes is not None and len(classes) > 0:
            proba = np.asarray(artifact.pipeline.predict_proba(prepared), dtype=float)
            prob_columns = [f"prob_{cls}" for cls in classes]
            probabilities = pd.DataFrame(
                proba, index=new_data.index, columns=prob_columns
            )

    return PredictionResult(
        predictions=predictions,
        probabilities=probabilities,
        ignored_columns=ignored_columns,
        warnings=tuple(warnings),
    )


def _to_payload(artifact: ModelArtifact) -> dict[str, object]:
    return {
        "format_version": artifact.format_version,
        "created_at_utc": artifact.created_at_utc,
        "model_key": artifact.model_key,
        "display_name": artifact.display_name,
        "family": artifact.family,
        "problem_type": artifact.problem_type.value,
        "target_col": artifact.target_col,
        "expected_features": list(artifact.expected_features),
        "primary_metric_name": artifact.primary_metric_name,
        "val_score": float(artifact.val_score),
        "test_score": float(artifact.test_score),
        "test_metrics": {str(k): float(v) for k, v in artifact.test_metrics.items()},
        "sklearn_version": artifact.sklearn_version,
        "python_version": artifact.python_version,
        "pipeline": artifact.pipeline,
    }


def _from_payload(payload: object) -> ModelArtifact:
    if not isinstance(payload, dict):
        raise ArtifactError("Invalid artifact payload: expected a dictionary bundle.")

    missing_keys = sorted(_REQUIRED_PAYLOAD_KEYS - set(payload))
    if missing_keys:
        raise ArtifactError(
            f"Invalid artifact bundle: missing required key(s): {', '.join(missing_keys)}."
        )

    version = payload["format_version"]
    if isinstance(version, bool) or version != ARTIFACT_FORMAT_VERSION:
        raise ArtifactError(
            f"Unsupported artifact format version '{version}'. "
            f"Expected version {ARTIFACT_FORMAT_VERSION}."
        )

    pipeline = payload["pipeline"]
    if not isinstance(pipeline, Pipeline):
        raise ArtifactError(
            "Invalid artifact bundle: 'pipeline' is not a scikit-learn Pipeline."
        )

    try:
        problem_type = ProblemType(str(payload["problem_type"]))
    except ValueError as exc:
        raise ArtifactError(
            f"Invalid artifact bundle: unknown problem type '{payload['problem_type']}'."
        ) from exc

    raw_features = payload["expected_features"]
    if not isinstance(raw_features, (list, tuple)) or len(raw_features) == 0:
        raise ArtifactError(
            "Invalid artifact bundle: 'expected_features' must be a non-empty list."
        )
    expected_features = tuple(str(col) for col in raw_features)

    raw_metrics = payload["test_metrics"]
    if not isinstance(raw_metrics, dict):
        raise ArtifactError(
            "Invalid artifact bundle: 'test_metrics' must be a mapping."
        )
    test_metrics = MappingProxyType({str(k): float(v) for k, v in raw_metrics.items()})

    return ModelArtifact(
        format_version=ARTIFACT_FORMAT_VERSION,
        created_at_utc=str(payload["created_at_utc"]),
        model_key=str(payload["model_key"]),
        display_name=str(payload["display_name"]),
        family=str(payload["family"]),
        problem_type=problem_type,
        target_col=str(payload["target_col"]),
        expected_features=expected_features,
        primary_metric_name=str(payload["primary_metric_name"]),
        val_score=float(payload["val_score"]),
        test_score=float(payload["test_score"]),
        test_metrics=test_metrics,
        sklearn_version=str(payload["sklearn_version"]),
        python_version=str(payload["python_version"]),
        pipeline=pipeline,
    )


def _normalize_blank_strings(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_string_dtype(series):
            stripped = series.str.strip()
            df[col] = stripped.mask(stripped == "")
        elif pd.api.types.is_object_dtype(series):
            non_null = series.dropna()
            if len(non_null) > 0 and all(isinstance(v, str) for v in non_null):
                stripped = series.str.strip()
                df[col] = stripped.mask(stripped == "")
    return df
