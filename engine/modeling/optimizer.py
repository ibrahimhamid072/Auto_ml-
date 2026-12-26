"""Leak-free hyperparameter tuning for the top-K leaderboard models."""

import math
import time
from collections.abc import Mapping
from types import MappingProxyType

import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import KFold, RandomizedSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline

from engine.contracts import (
    DataSplit,
    Leaderboard,
    ModelResult,
    ProblemType,
    TuningRecord,
    TuningReport,
)
from engine.modeling.base_runner import BaseModelRunner, compute_adjusted_score
from engine.modeling.classifier_runner import ClassifierRunner
from engine.modeling.model_catalog import ModelSpec, get_model_spec
from engine.modeling.regressor_runner import RegressorRunner
from engine.preparation.feature_selector import FeatureSelector
from settings.defaults import AutoMLConfig

_IMPROVEMENT_EPS = 1e-12


def tune_top_models(
    leaderboard: Leaderboard,
    split: DataSplit,
    preprocessor: ColumnTransformer,
    config: AutoMLConfig,
    *,
    model_specs_by_key: Mapping[str, ModelSpec] | None = None,
) -> TuningReport:
    """Tune the top-K models via CV on X_train and keep tuned models only if they improve val."""
    if leaderboard.problem_type != split.problem_type:
        raise ValueError(
            f"Leaderboard task ({leaderboard.problem_type.value}) does not match "
            f"DataSplit task ({split.problem_type.value})."
        )
    if config.tuning_top_k < 1:
        raise ValueError(f"tuning_top_k must be at least 1, got {config.tuning_top_k}.")
    if config.tuning_n_iter < 1:
        raise ValueError(
            f"tuning_n_iter must be at least 1, got {config.tuning_n_iter}."
        )

    runner = _select_runner(split.problem_type)
    warnings: list[str] = []
    cv_splitter, cv_folds_used = _build_cv_splitter(
        split.y_train, split.problem_type, config, warnings
    )

    candidates = leaderboard.results[: config.tuning_top_k]
    updated_by_key: dict[str, ModelResult] = {
        r.model_key: r for r in leaderboard.results
    }
    records: list[TuningRecord] = []

    for baseline in candidates:
        spec = _resolve_model_spec(baseline.model_key, model_specs_by_key)
        record, tuned_result = _tune_single_candidate(
            baseline=baseline,
            spec=spec,
            split=split,
            preprocessor=preprocessor,
            runner=runner,
            cv_splitter=cv_splitter,
            cv_folds_used=cv_folds_used,
            config=config,
        )
        records.append(record)
        if record.accepted and tuned_result is not None:
            updated_by_key[baseline.model_key] = tuned_result

    ranked = tuple(
        sorted(
            updated_by_key.values(),
            key=lambda r: (
                -r.adjusted_score,
                -r.val_score,
                r.fit_time_seconds,
                r.model_key,
            ),
        )
    )

    updated_leaderboard = Leaderboard(
        problem_type=leaderboard.problem_type,
        primary_metric_name=leaderboard.primary_metric_name,
        results=ranked,
        failures=leaderboard.failures,
    )
    return TuningReport(
        leaderboard=updated_leaderboard,
        records=tuple(records),
        warnings=tuple(warnings),
    )


def _select_runner(problem_type: ProblemType) -> BaseModelRunner:
    if problem_type == ProblemType.CLASSIFICATION:
        return ClassifierRunner()
    return RegressorRunner()


def _resolve_model_spec(
    model_key: str,
    model_specs_by_key: Mapping[str, ModelSpec] | None,
) -> ModelSpec:
    if model_specs_by_key is not None and model_key in model_specs_by_key:
        return model_specs_by_key[model_key]
    return get_model_spec(model_key)


def _build_cv_splitter(
    y_train: pd.Series,
    problem_type: ProblemType,
    config: AutoMLConfig,
    warnings: list[str],
) -> tuple[KFold | StratifiedKFold, int]:
    n_samples = len(y_train)
    if n_samples < 2:
        raise ValueError("At least 2 training rows are required for cross-validation.")

    if problem_type == ProblemType.CLASSIFICATION:
        min_class_count = int(y_train.value_counts().min())
        if min_class_count >= 2:
            n_splits = min(config.cv_folds, min_class_count)
            if n_splits < config.cv_folds:
                warnings.append(
                    f"Reduced CV folds from {config.cv_folds} to {n_splits} because the "
                    f"smallest training class has only {min_class_count} rows."
                )
            return (
                StratifiedKFold(
                    n_splits=n_splits,
                    shuffle=True,
                    random_state=config.random_seed,
                ),
                n_splits,
            )

        n_splits = min(config.cv_folds, n_samples)
        warnings.append(
            "Fell back to unstratified KFold during tuning because at least one training "
            "class has fewer than 2 rows."
        )
        return KFold(
            n_splits=n_splits, shuffle=True, random_state=config.random_seed
        ), n_splits

    n_splits = min(config.cv_folds, n_samples)
    if n_splits < config.cv_folds:
        warnings.append(
            f"Reduced CV folds from {config.cv_folds} to {n_splits} to fit {n_samples} "
            "training rows."
        )
    return KFold(
        n_splits=n_splits, shuffle=True, random_state=config.random_seed
    ), n_splits


def _tune_single_candidate(
    *,
    baseline: ModelResult,
    spec: ModelSpec,
    split: DataSplit,
    preprocessor: ColumnTransformer,
    runner: BaseModelRunner,
    cv_splitter: KFold | StratifiedKFold,
    cv_folds_used: int,
    config: AutoMLConfig,
) -> tuple[TuningRecord, ModelResult | None]:
    if not spec.param_space:
        return (
            TuningRecord(
                model_key=baseline.model_key,
                display_name=baseline.display_name,
                baseline_val_score=baseline.val_score,
                baseline_adjusted_score=baseline.adjusted_score,
                tuned_val_score=None,
                tuned_adjusted_score=None,
                best_cv_score=None,
                best_params=MappingProxyType({}),
                n_iter_run=0,
                cv_folds_used=cv_folds_used,
                tuning_time_seconds=0.0,
                accepted=False,
                note="Skipped tuning because param_space is empty.",
            ),
            None,
        )

    param_distributions = {
        f"model__{param}": list(values) for param, values in spec.param_space.items()
    }
    space_size = math.prod(len(values) for values in spec.param_space.values())
    n_iter = min(config.tuning_n_iter, space_size)

    base_pipeline = Pipeline(
        steps=[
            ("preprocessor", clone(preprocessor)),
            ("selector", FeatureSelector(corr_threshold=config.corr_filter_threshold)),
            ("model", spec.build(config.random_seed)),
        ]
    )

    search = RandomizedSearchCV(
        estimator=base_pipeline,
        param_distributions=param_distributions,
        n_iter=n_iter,
        scoring=runner.primary_metric_name,
        cv=cv_splitter,
        random_state=config.random_seed,
        n_jobs=1,
        refit=True,
        error_score="raise",
    )

    start = time.perf_counter()
    try:
        search.fit(split.X_train, split.y_train)
        tuning_time = time.perf_counter() - start

        best_cv_score = float(search.best_score_)
        if not math.isfinite(best_cv_score):
            raise ValueError(f"Non-finite CV score returned ({best_cv_score}).")

        best_pipeline = search.best_estimator_
        train_metrics = runner.evaluate(best_pipeline, split.X_train, split.y_train)
        val_metrics = runner.evaluate(best_pipeline, split.X_val, split.y_val)

        train_score = float(train_metrics[runner.primary_metric_name])
        val_score = float(val_metrics[runner.primary_metric_name])
        if not (math.isfinite(train_score) and math.isfinite(val_score)):
            raise ValueError(
                f"Non-finite tuned score detected (train={train_score}, val={val_score})."
            )

        overfit_gap, adjusted_score = compute_adjusted_score(
            train_score=train_score,
            val_score=val_score,
            overfit_lambda=config.overfit_lambda,
        )
    except Exception as exc:  # noqa: BLE001
        # Isolate any tuning failure and preserve the already-validated baseline model.
        tuning_time = time.perf_counter() - start
        return (
            TuningRecord(
                model_key=baseline.model_key,
                display_name=baseline.display_name,
                baseline_val_score=baseline.val_score,
                baseline_adjusted_score=baseline.adjusted_score,
                tuned_val_score=None,
                tuned_adjusted_score=None,
                best_cv_score=None,
                best_params=MappingProxyType({}),
                n_iter_run=0,
                cv_folds_used=cv_folds_used,
                tuning_time_seconds=tuning_time,
                accepted=False,
                note=f"Tuning failed; kept baseline ({exc or exc.__class__.__name__}).",
            ),
            None,
        )

    clean_params = {
        key.removeprefix("model__"): value for key, value in search.best_params_.items()
    }
    accepted = adjusted_score > baseline.adjusted_score + _IMPROVEMENT_EPS
    note = (
        "Accepted tuned model (improved adjusted validation score)."
        if accepted
        else "Kept baseline model (tuning did not improve adjusted validation score)."
    )

    refit_time = float(getattr(search, "refit_time_", tuning_time))
    tuned_result = ModelResult(
        model_key=baseline.model_key,
        display_name=baseline.display_name,
        family=baseline.family,
        problem_type=baseline.problem_type,
        primary_metric_name=baseline.primary_metric_name,
        train_score=train_score,
        val_score=val_score,
        overfit_gap=overfit_gap,
        adjusted_score=adjusted_score,
        train_metrics=MappingProxyType(dict(train_metrics)),
        val_metrics=MappingProxyType(dict(val_metrics)),
        fit_time_seconds=refit_time,
        pipeline=best_pipeline,
    )

    record = TuningRecord(
        model_key=baseline.model_key,
        display_name=baseline.display_name,
        baseline_val_score=baseline.val_score,
        baseline_adjusted_score=baseline.adjusted_score,
        tuned_val_score=val_score,
        tuned_adjusted_score=adjusted_score,
        best_cv_score=best_cv_score,
        best_params=MappingProxyType(clean_params),
        n_iter_run=len(search.cv_results_["params"]),
        cv_folds_used=cv_folds_used,
        tuning_time_seconds=tuning_time,
        accepted=accepted,
        note=note,
    )
    return record, tuned_result
