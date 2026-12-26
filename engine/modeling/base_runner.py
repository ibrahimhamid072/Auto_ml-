"""Abstract base runner for leak-free model training, scoring, and leaderboard ranking."""

import math
import time
from abc import ABC, abstractmethod
from collections.abc import Sequence
from types import MappingProxyType

import pandas as pd
from sklearn.base import clone
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from engine.contracts import (
    DataSplit,
    FailedModelRun,
    Leaderboard,
    ModelResult,
    ProblemType,
)
from engine.errors import ModelTrainingError
from engine.modeling.model_catalog import ModelSpec, get_models_for_task
from engine.preparation.feature_selector import FeatureSelector
from settings.defaults import AutoMLConfig


def compute_adjusted_score(
    train_score: float, val_score: float, overfit_lambda: float
) -> tuple[float, float]:
    """Return (overfit_gap, adjusted_score) where higher primary metric means better."""
    if overfit_lambda < 0.0:
        raise ValueError(f"overfit_lambda must be non-negative, got {overfit_lambda}.")

    overfit_gap = max(0.0, float(train_score) - float(val_score))
    adjusted_score = float(val_score) - overfit_lambda * overfit_gap
    return overfit_gap, adjusted_score


class BaseModelRunner(ABC):
    """Template runner that trains candidate models strictly on train and scores on val."""

    @property
    @abstractmethod
    def problem_type(self) -> ProblemType:
        """Task type supported by this runner."""

    @property
    @abstractmethod
    def primary_metric_name(self) -> str:
        """Higher-is-better metric key used for ranking and overfit adjustment."""

    @abstractmethod
    def _compute_metrics(
        self, pipeline: Pipeline, features: pd.DataFrame, target: pd.Series
    ) -> dict[str, float]:
        """Evaluate a fitted pipeline and return a metric dict containing primary_metric_name."""

    def evaluate(
        self, pipeline: Pipeline, features: pd.DataFrame, target: pd.Series
    ) -> dict[str, float]:
        """Evaluate an already-fitted pipeline and return all task metrics."""
        return self._compute_metrics(pipeline, features, target)

    def run(
        self,
        split: DataSplit,
        preprocessor: ColumnTransformer,
        config: AutoMLConfig,
        *,
        selected_keys: tuple[str, ...] | None = None,
        model_specs: Sequence[ModelSpec] | None = None,
    ) -> Leaderboard:
        """Train and rank all candidate models without ever touching X_test or y_test."""
        if split.problem_type != self.problem_type:
            raise ValueError(
                f"{self.__class__.__name__} expects {self.problem_type.value}, "
                f"got {split.problem_type.value}."
            )

        specs = self._resolve_specs(
            selected_keys=selected_keys, model_specs=model_specs
        )
        results: list[ModelResult] = []
        failures: list[FailedModelRun] = []

        for spec in specs:
            try:
                result = self._fit_and_score_single(spec, split, preprocessor, config)
                results.append(result)
            except Exception as exc:  # noqa: BLE001
                failures.append(
                    FailedModelRun(
                        model_key=spec.key,
                        display_name=spec.display_name,
                        error_message=str(exc) or exc.__class__.__name__,
                    )
                )

        if not results:
            summary = "; ".join(
                f"{f.display_name}: {f.error_message}" for f in failures
            )
            raise ModelTrainingError(
                f"All candidate models failed during training. Details: {summary}"
            )

        ranked = tuple(
            sorted(
                results,
                key=lambda r: (
                    -r.adjusted_score,
                    -r.val_score,
                    r.fit_time_seconds,
                    r.model_key,
                ),
            )
        )

        return Leaderboard(
            problem_type=self.problem_type,
            primary_metric_name=self.primary_metric_name,
            results=ranked,
            failures=tuple(failures),
        )

    def _resolve_specs(
        self,
        *,
        selected_keys: tuple[str, ...] | None,
        model_specs: Sequence[ModelSpec] | None,
    ) -> tuple[ModelSpec, ...]:
        if model_specs is None:
            return get_models_for_task(self.problem_type, selected_keys=selected_keys)

        resolved = tuple(model_specs)
        if not resolved:
            raise ValueError("model_specs must contain at least one ModelSpec.")

        wrong_task = [
            spec.key for spec in resolved if spec.problem_type != self.problem_type
        ]
        if wrong_task:
            raise ValueError(
                f"Incompatible model spec(s) for {self.problem_type.value}: "
                f"{', '.join(wrong_task)}."
            )
        return resolved

    def _fit_and_score_single(
        self,
        spec: ModelSpec,
        split: DataSplit,
        preprocessor: ColumnTransformer,
        config: AutoMLConfig,
    ) -> ModelResult:
        pipeline = Pipeline(
            steps=[
                ("preprocessor", clone(preprocessor)),
                (
                    "selector",
                    FeatureSelector(corr_threshold=config.corr_filter_threshold),
                ),
                ("model", spec.build(config.random_seed)),
            ]
        )

        start = time.perf_counter()
        pipeline.fit(split.X_train, split.y_train)
        fit_time = time.perf_counter() - start

        train_metrics = self._compute_metrics(pipeline, split.X_train, split.y_train)
        val_metrics = self._compute_metrics(pipeline, split.X_val, split.y_val)

        if (
            self.primary_metric_name not in train_metrics
            or self.primary_metric_name not in val_metrics
        ):
            raise KeyError(
                f"Primary metric '{self.primary_metric_name}' was not returned by _compute_metrics."
            )

        train_score = float(train_metrics[self.primary_metric_name])
        val_score = float(val_metrics[self.primary_metric_name])
        if not (math.isfinite(train_score) and math.isfinite(val_score)):
            raise ValueError(
                f"Non-finite primary score detected (train={train_score}, val={val_score})."
            )

        overfit_gap, adjusted_score = compute_adjusted_score(
            train_score=train_score,
            val_score=val_score,
            overfit_lambda=config.overfit_lambda,
        )

        return ModelResult(
            model_key=spec.key,
            display_name=spec.display_name,
            family=spec.family,
            problem_type=self.problem_type,
            primary_metric_name=self.primary_metric_name,
            train_score=train_score,
            val_score=val_score,
            overfit_gap=overfit_gap,
            adjusted_score=adjusted_score,
            train_metrics=MappingProxyType(dict(train_metrics)),
            val_metrics=MappingProxyType(dict(val_metrics)),
            fit_time_seconds=fit_time,
            pipeline=pipeline,
        )
