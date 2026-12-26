"""Classification model runner computing weighted F1, accuracy, and safe ROC-AUC."""

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.pipeline import Pipeline

from engine.contracts import ProblemType
from engine.modeling.base_runner import BaseModelRunner


class ClassifierRunner(BaseModelRunner):
    """Train and rank classification pipelines using F1-weighted as the primary metric."""

    @property
    def problem_type(self) -> ProblemType:
        return ProblemType.CLASSIFICATION

    @property
    def primary_metric_name(self) -> str:
        return "f1_weighted"

    def _compute_metrics(
        self, pipeline: Pipeline, features: pd.DataFrame, target: pd.Series
    ) -> dict[str, float]:
        y_pred = pipeline.predict(features)

        metrics: dict[str, float] = {
            "f1_weighted": float(
                f1_score(target, y_pred, average="weighted", zero_division=0)
            ),
            "f1_macro": float(
                f1_score(target, y_pred, average="macro", zero_division=0)
            ),
            "accuracy": float(accuracy_score(target, y_pred)),
            "precision_weighted": float(
                precision_score(target, y_pred, average="weighted", zero_division=0)
            ),
            "recall_weighted": float(
                recall_score(target, y_pred, average="weighted", zero_division=0)
            ),
        }

        roc_auc = _safe_roc_auc(pipeline, features, target)
        if roc_auc is not None:
            metrics["roc_auc"] = roc_auc

        return metrics


def _safe_roc_auc(
    pipeline: Pipeline, features: pd.DataFrame, target: pd.Series
) -> float | None:
    """Compute ROC-AUC when predict_proba is supported and classes are present in target."""
    if not hasattr(pipeline, "predict_proba"):
        return None

    classes = getattr(pipeline, "classes_", None)
    if classes is None or len(classes) < 2:
        return None

    observed_classes = set(target.unique())
    if len(observed_classes) < 2:
        return None

    try:
        proba = np.asarray(pipeline.predict_proba(features), dtype=float)
        if len(classes) == 2:
            if set(classes) != observed_classes:
                return None
            y_binary = (target.to_numpy() == classes[1]).astype(int)
            return float(roc_auc_score(y_binary, proba[:, 1]))

        if not set(classes).issubset(observed_classes):
            return None
        return float(
            roc_auc_score(
                target,
                proba,
                multi_class="ovr",
                average="weighted",
                labels=classes,
            )
        )
    except (ValueError, TypeError):
        return None
