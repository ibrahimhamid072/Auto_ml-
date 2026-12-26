"""Final holdout evaluation on X_test with diagnostics and permutation feature importance."""

from types import MappingProxyType

import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import confusion_matrix, f1_score
from sklearn.pipeline import Pipeline

from engine.contracts import (
    ConfusionMatrixData,
    DataSplit,
    EvaluationReport,
    FeatureImportance,
    ModelResult,
    ProblemType,
    ResidualSummary,
)
from engine.errors import InsufficientDataError
from engine.modeling.base_runner import BaseModelRunner
from engine.modeling.classifier_runner import ClassifierRunner
from engine.modeling.regressor_runner import RegressorRunner
from settings.defaults import AutoMLConfig

_GENERALIZATION_DROP_WARNING_THRESHOLD = 0.05


def evaluate_final_model(
    best_model: ModelResult,
    split: DataSplit,
    config: AutoMLConfig,
    *,
    n_importance_repeats: int = 5,
) -> EvaluationReport:
    """Evaluate the single winning pipeline once on X_test/y_test without refitting."""
    _validate_evaluation_inputs(best_model, split, n_importance_repeats)

    runner = _select_runner(split.problem_type)
    test_metrics = runner.evaluate(best_model.pipeline, split.X_test, split.y_test)
    test_score = float(test_metrics[best_model.primary_metric_name])
    generalization_gap = float(best_model.val_score) - test_score

    warnings: list[str] = []
    if generalization_gap > _GENERALIZATION_DROP_WARNING_THRESHOLD:
        warnings.append(
            f"Test {best_model.primary_metric_name} dropped by {generalization_gap:.4f} "
            f"below validation ({best_model.val_score:.4f} -> {test_score:.4f}), "
            "which may indicate overfitting or distribution shift."
        )

    cm_data: ConfusionMatrixData | None = None
    residuals: ResidualSummary | None = None

    if split.problem_type == ProblemType.CLASSIFICATION:
        train_classes = set(split.y_train.unique())
        test_classes = set(split.y_test.unique())
        missing_in_test = train_classes - test_classes
        if missing_in_test:
            warnings.append(
                f"{len(missing_in_test)} training class(es) did not appear in the test split."
            )
        cm_data = _build_confusion_matrix(best_model, split.X_test, split.y_test)
    else:
        residuals = _build_residual_summary(best_model, split.X_test, split.y_test)

    importances = _compute_permutation_importances(
        best_model=best_model,
        split=split,
        config=config,
        n_repeats=n_importance_repeats,
    )

    return EvaluationReport(
        model_key=best_model.model_key,
        display_name=best_model.display_name,
        problem_type=split.problem_type,
        primary_metric_name=best_model.primary_metric_name,
        val_score=float(best_model.val_score),
        test_score=test_score,
        generalization_gap=generalization_gap,
        test_metrics=MappingProxyType(dict(test_metrics)),
        feature_importances=importances,
        confusion_matrix=cm_data,
        residual_summary=residuals,
        warnings=tuple(warnings),
    )


def _validate_evaluation_inputs(
    best_model: ModelResult, split: DataSplit, n_importance_repeats: int
) -> None:
    if best_model.problem_type != split.problem_type:
        raise ValueError(
            f"Model task ({best_model.problem_type.value}) does not match "
            f"DataSplit task ({split.problem_type.value})."
        )
    if n_importance_repeats < 1:
        raise ValueError(
            f"n_importance_repeats must be at least 1, got {n_importance_repeats}."
        )
    if len(split.X_test) == 0:
        raise InsufficientDataError("Test split is empty; cannot run final evaluation.")
    if len(split.X_test) != len(split.y_test):
        raise ValueError("X_test and y_test must have the same number of rows.")
    if split.problem_type == ProblemType.REGRESSION and len(split.X_test) < 2:
        raise InsufficientDataError(
            "At least 2 test rows are required to compute regression metrics."
        )


def _select_runner(problem_type: ProblemType) -> BaseModelRunner:
    if problem_type == ProblemType.CLASSIFICATION:
        return ClassifierRunner()
    return RegressorRunner()


def _build_confusion_matrix(
    best_model: ModelResult, X_test: pd.DataFrame, y_test: pd.Series
) -> ConfusionMatrixData:
    y_pred = best_model.pipeline.predict(X_test)
    model_classes = list(getattr(best_model.pipeline, "classes_", []))

    ordered_labels: list[object] = list(model_classes)
    seen = set(ordered_labels)
    for val in list(y_test.unique()) + list(pd.unique(y_pred)):
        if val not in seen:
            ordered_labels.append(val)
            seen.add(val)

    raw_cm = confusion_matrix(y_test, y_pred, labels=ordered_labels)
    matrix = tuple(tuple(int(cell) for cell in row) for row in raw_cm)
    labels = tuple(str(label) for label in ordered_labels)
    return ConfusionMatrixData(labels=labels, matrix=matrix)


def _build_residual_summary(
    best_model: ModelResult, X_test: pd.DataFrame, y_test: pd.Series
) -> ResidualSummary:
    y_true = pd.to_numeric(y_test, errors="raise").to_numpy(dtype=float)
    y_pred = np.asarray(best_model.pipeline.predict(X_test), dtype=float)
    residuals = y_true - y_pred
    abs_residuals = np.abs(residuals)
    q25, q75 = np.percentile(residuals, [25.0, 75.0])

    return ResidualSummary(
        mean_residual=float(np.mean(residuals)),
        std_residual=float(np.std(residuals)),
        median_abs_residual=float(np.median(abs_residuals)),
        max_abs_residual=float(np.max(abs_residuals)),
        q25_residual=float(q25),
        q75_residual=float(q75),
    )


def _score_f1_weighted(estimator: Pipeline, X: pd.DataFrame, y: pd.Series) -> float:
    y_pred = estimator.predict(X)
    return float(f1_score(y, y_pred, average="weighted", zero_division=0))


def _compute_permutation_importances(
    *,
    best_model: ModelResult,
    split: DataSplit,
    config: AutoMLConfig,
    n_repeats: int,
) -> tuple[FeatureImportance, ...]:
    scoring: object = (
        _score_f1_weighted if split.problem_type == ProblemType.CLASSIFICATION else "r2"
    )

    result = permutation_importance(
        best_model.pipeline,
        split.X_test.copy(),
        split.y_test.copy(),
        scoring=scoring,
        n_repeats=n_repeats,
        random_state=config.random_seed,
        n_jobs=1,
    )

    items = [
        FeatureImportance(
            feature_name=str(col),
            importance_mean=float(mean),
            importance_std=float(std),
            method="permutation",
        )
        for col, mean, std in zip(
            split.X_test.columns,
            result.importances_mean,
            result.importances_std,
            strict=True,
        )
    ]
    items.sort(key=lambda item: (-item.importance_mean, item.feature_name))
    return tuple(items)
