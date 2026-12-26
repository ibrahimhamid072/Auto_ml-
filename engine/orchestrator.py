"""End-to-end AutoML pipeline orchestrator connecting all engine layers."""

import time
from collections.abc import Callable
from dataclasses import replace
from typing import BinaryIO

import pandas as pd

from engine.contracts import AutoMLRunResult, ProblemType
from engine.evaluation.evaluator import evaluate_final_model
from engine.ingestion.problem_inferrer import infer_problem
from engine.ingestion.reader import read_table
from engine.ingestion.schema_guard import inspect_table, validate_target
from engine.modeling.classifier_runner import ClassifierRunner
from engine.modeling.optimizer import tune_top_models
from engine.modeling.regressor_runner import RegressorRunner
from engine.preparation.cleaner import clean_table
from engine.preparation.feature_selector import summarize_feature_selection
from engine.preparation.feature_transformer import build_preprocessor
from engine.preparation.partitioner import split_table
from settings.defaults import AutoMLConfig

ProgressCallback = Callable[[str, float], None]


def run_automl_from_file(
    file_obj: BinaryIO,
    filename: str,
    target_col: str,
    config: AutoMLConfig | None = None,
    *,
    problem_override: ProblemType | None = None,
    drop_duplicates: bool = True,
    drop_id_columns: bool = True,
    extra_drop_columns: tuple[str, ...] = (),
    selected_model_keys: tuple[str, ...] | None = None,
    enable_tuning: bool = True,
    n_importance_repeats: int = 5,
    progress_callback: ProgressCallback | None = None,
) -> AutoMLRunResult:
    """Read a tabular CSV/XLSX file and execute the full leak-free AutoML pipeline."""
    active_config = config or AutoMLConfig()
    start = time.perf_counter()

    _notify(progress_callback, "reading", 0.05)
    raw_table = read_table(file_obj, filename, active_config)

    result = run_automl_from_table(
        raw_table,
        target_col,
        active_config,
        problem_override=problem_override,
        drop_duplicates=drop_duplicates,
        drop_id_columns=drop_id_columns,
        extra_drop_columns=extra_drop_columns,
        selected_model_keys=selected_model_keys,
        enable_tuning=enable_tuning,
        n_importance_repeats=n_importance_repeats,
        progress_callback=progress_callback,
    )
    return replace(result, total_runtime_seconds=time.perf_counter() - start)


def run_automl_from_table(
    table: pd.DataFrame,
    target_col: str,
    config: AutoMLConfig | None = None,
    *,
    problem_override: ProblemType | None = None,
    drop_duplicates: bool = True,
    drop_id_columns: bool = True,
    extra_drop_columns: tuple[str, ...] = (),
    selected_model_keys: tuple[str, ...] | None = None,
    enable_tuning: bool = True,
    n_importance_repeats: int = 5,
    progress_callback: ProgressCallback | None = None,
) -> AutoMLRunResult:
    """Execute ingestion validation, cleaning, splitting, training, tuning, and evaluation."""
    active_config = config or AutoMLConfig()
    start = time.perf_counter()

    _notify(progress_callback, "inspecting", 0.10)
    data_report = inspect_table(table, active_config)
    target_summary = validate_target(table, target_col, active_config)
    problem_info = infer_problem(
        table, target_col, active_config, override=problem_override
    )

    _notify(progress_callback, "cleaning", 0.25)
    cleaned_table, cleaning_report = clean_table(
        table,
        target_col,
        active_config,
        drop_duplicates=drop_duplicates,
        drop_id_columns=drop_id_columns,
        extra_drop_columns=extra_drop_columns,
    )

    _notify(progress_callback, "splitting", 0.35)
    split = split_table(
        cleaned_table, target_col, problem_info.problem_type, active_config
    )

    _notify(progress_callback, "preprocessing", 0.45)
    preprocessor, feature_schema = build_preprocessor(split.X_train, active_config)

    _notify(progress_callback, "training", 0.60)
    runner = (
        ClassifierRunner()
        if problem_info.problem_type == ProblemType.CLASSIFICATION
        else RegressorRunner()
    )
    baseline_leaderboard = runner.run(
        split,
        preprocessor,
        active_config,
        selected_keys=selected_model_keys,
    )

    tuning_report = None
    final_leaderboard = baseline_leaderboard
    if enable_tuning:
        _notify(progress_callback, "tuning", 0.80)
        tuning_report = tune_top_models(
            baseline_leaderboard,
            split,
            preprocessor,
            active_config,
        )
        final_leaderboard = tuning_report.leaderboard

    _notify(progress_callback, "evaluating", 0.90)
    feature_selection_report = summarize_feature_selection(
        final_leaderboard.best_model.pipeline
    )
    evaluation_report = evaluate_final_model(
        final_leaderboard.best_model,
        split,
        active_config,
        n_importance_repeats=n_importance_repeats,
    )

    warnings = _collect_warnings(
        split.warnings,
        tuning_report.warnings if tuning_report is not None else (),
        evaluation_report.warnings,
    )

    _notify(progress_callback, "completed", 1.0)
    return AutoMLRunResult(
        config=active_config,
        target_col=target_col,
        data_report=data_report,
        target_summary=target_summary,
        problem_info=problem_info,
        cleaning_report=cleaning_report,
        split=split,
        feature_schema=feature_schema,
        baseline_leaderboard=baseline_leaderboard,
        tuning_report=tuning_report,
        final_leaderboard=final_leaderboard,
        feature_selection_report=feature_selection_report,
        evaluation_report=evaluation_report,
        warnings=warnings,
        total_runtime_seconds=time.perf_counter() - start,
    )


def _notify(callback: ProgressCallback | None, stage: str, progress: float) -> None:
    if callback is not None:
        callback(stage, progress)


def _collect_warnings(*warning_groups: tuple[str, ...]) -> tuple[str, ...]:
    collected: list[str] = []
    for group in warning_groups:
        collected.extend(group)
    return tuple(dict.fromkeys(collected))
