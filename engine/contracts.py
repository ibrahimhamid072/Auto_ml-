from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum

import pandas as pd
from sklearn.pipeline import Pipeline

from settings.defaults import AutoMLConfig

"""Immutable data contracts exchanged between engine layers."""


class ProblemType(StrEnum):
    """The two supervised-learning tasks the engine supports."""

    CLASSIFICATION = "classification"
    REGRESSION = "regression"


@dataclass(frozen=True, slots=True)
class DataReport:
    """Read-only data-quality summary produced by the schema guard."""

    n_rows: int
    n_cols: int
    duplicate_rows: int
    missing_ratio_by_column: Mapping[str, float]
    empty_columns: tuple[str, ...] = ()
    constant_columns: tuple[str, ...] = ()
    id_like_columns: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class TargetSummary:
    """ "Read-only summary of the selected target column and potential leakage."""

    column_name: str
    dtype: str
    n_valid: int
    n_missing: int
    n_unique: int
    leakage_warnings: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class ProblemInfo:
    """Inferred (or manually overridden) ML task with rule-by-rule votes."""

    problem_type: ProblemType
    confidence: float
    rule_votes: Mapping[str, ProblemType]
    is_override: bool = False
    reasons: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class CleaningReport:
    """Read-only summary of structural cleaning applied before splitting."""

    rows_before: int
    rows_after: int
    dropped_missing_target_rows: int
    dropped_duplicate_rows: int
    dropped_columns: Mapping[str, str]
    remaining_features: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class DataSplit:
    """Immutable container holding leak-free train, validation, and test splits."""

    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    target_col: str
    problem_type: ProblemType
    is_stratified: bool = False
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class FeatureSchema:
    """Read-only column routing determined strictly from training features."""

    numeric_columns: tuple[str, ...] = ()
    low_cardinality_columns: tuple[str, ...] = ()
    high_cardinality_columns: tuple[str, ...] = ()

    @property
    def all_columns(self) -> tuple[str, ...]:
        """Return all routed feature columns in deterministic transformer order."""
        return (
            *self.numeric_columns,
            *self.low_cardinality_columns,
            *self.high_cardinality_columns,
        )


@dataclass(frozen=True, slots=True)
class ModelResult:
    """Immutable training and validation result for a single fitted model pipeline."""

    model_key: str
    display_name: str
    family: str
    problem_type: ProblemType
    primary_metric_name: str
    train_score: float
    val_score: float
    overfit_gap: float
    adjusted_score: float
    train_metrics: Mapping[str, float]
    val_metrics: Mapping[str, float]
    fit_time_seconds: float
    pipeline: Pipeline


@dataclass(frozen=True, slots=True)
class FailedModelRun:
    """Record of a model that raised an error during training or validation."""

    model_key: str
    display_name: str
    error_message: str


@dataclass(frozen=True, slots=True)
class Leaderboard:
    """Ranked collection of trained models evaluated strictly on train and validation sets."""

    problem_type: ProblemType
    primary_metric_name: str
    results: tuple[ModelResult, ...]
    failures: tuple[FailedModelRun, ...] = ()

    def __post_init__(self) -> None:
        if not self.results:
            raise ValueError(
                "Leaderboard requires at least one successful ModelResult."
            )

    @property
    def best_model(self) -> ModelResult:
        """Return the top-ranked model by adjusted validation score."""
        return self.results[0]


@dataclass(frozen=True, slots=True)
class FeatureSelectionReport:
    """Read-only summary of transformed features kept or pruned during training."""

    n_features_in: int
    n_features_out: int
    kept_features: tuple[str, ...]
    dropped_features: Mapping[str, str]
    fallback_kept_first: bool = False


@dataclass(frozen=True, slots=True)
class TuningRecord:
    """Read-only summary of hyperparameter tuning for a single candidate model."""

    model_key: str
    display_name: str
    baseline_val_score: float
    baseline_adjusted_score: float
    tuned_val_score: float | None
    tuned_adjusted_score: float | None
    best_cv_score: float | None
    best_params: Mapping[str, object]
    n_iter_run: int
    cv_folds_used: int
    tuning_time_seconds: float
    accepted: bool
    note: str = ""


@dataclass(frozen=True, slots=True)
class TuningReport:
    """Immutable result of hyperparameter tuning together with the updated leaderboard."""

    leaderboard: Leaderboard
    records: tuple[TuningRecord, ...]
    warnings: tuple[str, ...] = ()

    @property
    def any_improved(self) -> bool:
        """Return True if at least one tuned candidate beat its untuned baseline."""
        return any(record.accepted for record in self.records)


@dataclass(frozen=True, slots=True)
class FeatureImportance:
    """Importance score of a single raw input feature measured on the holdout set."""

    feature_name: str
    importance_mean: float
    importance_std: float
    method: str = "permutation"


@dataclass(frozen=True, slots=True)
class ConfusionMatrixData:
    """Immutable confusion matrix with ordered class labels for classification."""

    labels: tuple[str, ...]
    matrix: tuple[tuple[int, ...], ...]


@dataclass(frozen=True, slots=True)
class ResidualSummary:
    """Immutable distribution summary of holdout prediction residuals (y_true - y_pred)."""

    mean_residual: float
    std_residual: float
    median_abs_residual: float
    max_abs_residual: float
    q25_residual: float
    q75_residual: float


@dataclass(frozen=True, slots=True)
class EvaluationReport:
    """Final holdout evaluation report for the single selected best model."""

    model_key: str
    display_name: str
    problem_type: ProblemType
    primary_metric_name: str
    val_score: float
    test_score: float
    generalization_gap: float
    test_metrics: Mapping[str, float]
    feature_importances: tuple[FeatureImportance, ...]
    confusion_matrix: ConfusionMatrixData | None = None
    residual_summary: ResidualSummary | None = None
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True, slots=True)
class AutoMLRunResult:
    """Complete immutable output of a full end-to-end AutoML engine run."""

    config: AutoMLConfig
    target_col: str
    data_report: DataReport
    target_summary: TargetSummary
    problem_info: ProblemInfo
    cleaning_report: CleaningReport
    split: DataSplit
    feature_schema: FeatureSchema
    baseline_leaderboard: Leaderboard
    tuning_report: TuningReport | None
    final_leaderboard: Leaderboard
    feature_selection_report: FeatureSelectionReport
    evaluation_report: EvaluationReport
    warnings: tuple[str, ...]
    total_runtime_seconds: float

    @property
    def best_model(self) -> ModelResult:
        """Return the winning model after all enabled training and tuning stages."""
        return self.final_leaderboard.best_model

    @property
    def best_pipeline(self) -> Pipeline:
        """Return the fitted end-to-end scikit-learn pipeline of the winning model."""
        return self.final_leaderboard.best_model.pipeline


@dataclass(frozen=True, slots=True)
class ModelArtifact:
    """Immutable deployable bundle containing a fitted pipeline and its metadata."""

    format_version: int
    created_at_utc: str
    model_key: str
    display_name: str
    family: str
    problem_type: ProblemType
    target_col: str
    expected_features: tuple[str, ...]
    primary_metric_name: str
    val_score: float
    test_score: float
    test_metrics: Mapping[str, float]
    sklearn_version: str
    python_version: str
    pipeline: Pipeline


@dataclass(frozen=True, slots=True)
class PredictionResult:
    """Immutable output of batch inference using a saved or in-memory ModelArtifact."""

    predictions: pd.Series
    probabilities: pd.DataFrame | None = None
    ignored_columns: tuple[str, ...] = ()
    warnings: tuple[str, ...] = ()

    def to_dataframe(self) -> pd.DataFrame:
        """Combine predictions and optional class probabilities into a single DataFrame."""
        frame = self.predictions.to_frame()
        if self.probabilities is not None:
            return pd.concat([frame, self.probabilities], axis=1)
        return frame
