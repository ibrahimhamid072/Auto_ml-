"""Regression model runner computing R2, RMSE, MAE, and Median Absolute Error."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    median_absolute_error,
    r2_score,
)
from sklearn.pipeline import Pipeline

from engine.contracts import ProblemType
from engine.modeling.base_runner import BaseModelRunner


class RegressorRunner(BaseModelRunner):
    """Train and rank regression pipelines using R2 as the primary metric."""

    @property
    def problem_type(self) -> ProblemType:
        return ProblemType.REGRESSION

    @property
    def primary_metric_name(self) -> str:
        return "r2"

    def _compute_metrics(
        self, pipeline: Pipeline, features: pd.DataFrame, target: pd.Series
    ) -> dict[str, float]:
        y_true = pd.to_numeric(target, errors="raise").to_numpy(dtype=float)
        y_pred = np.asarray(pipeline.predict(features), dtype=float)

        return {
            "r2": float(r2_score(y_true, y_pred)),
            "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "mae": float(mean_absolute_error(y_true, y_pred)),
            "medae": float(median_absolute_error(y_true, y_pred)),
        }
