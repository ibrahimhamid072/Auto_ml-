"""Central registry of supported ML models and their tuning search spaces."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from sklearn.base import BaseEstimator
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.linear_model import LogisticRegression, Ridge

from engine.contracts import ProblemType


@dataclass(frozen=True, slots=True)
class ModelSpec:
    """Immutable blueprint for building an unfitted estimator and tuning it."""

    key: str
    display_name: str
    problem_type: ProblemType
    family: str
    factory: Callable[[int], BaseEstimator]
    param_space: Mapping[str, tuple[object, ...]]

    def build(self, random_seed: int) -> BaseEstimator:
        """Instantiate a fresh, unfitted estimator configured with random_seed."""
        return self.factory(random_seed)


def _build_logistic_regression(seed: int) -> BaseEstimator:
    return LogisticRegression(max_iter=1000, random_state=seed)


def _build_rf_classifier(seed: int) -> BaseEstimator:
    return RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)


def _build_hgb_classifier(seed: int) -> BaseEstimator:
    return HistGradientBoostingClassifier(random_state=seed)


def _build_ridge(seed: int) -> BaseEstimator:
    return Ridge(alpha=1.0, random_state=seed)


def _build_rf_regressor(seed: int) -> BaseEstimator:
    return RandomForestRegressor(n_estimators=200, random_state=seed, n_jobs=-1)


def _build_hgb_regressor(seed: int) -> BaseEstimator:
    return HistGradientBoostingRegressor(random_state=seed)


_CATALOG: tuple[ModelSpec, ...] = (
    # --- Classification ---
    ModelSpec(
        key="logistic_regression",
        display_name="Logistic Regression",
        problem_type=ProblemType.CLASSIFICATION,
        family="linear",
        factory=_build_logistic_regression,
        param_space=MappingProxyType(
            {
                "C": (0.01, 0.1, 1.0, 10.0, 100.0),
                "class_weight": (None, "balanced"),
            }
        ),
    ),
    ModelSpec(
        key="random_forest_clf",
        display_name="Random Forest Classifier",
        problem_type=ProblemType.CLASSIFICATION,
        family="tree_bagging",
        factory=_build_rf_classifier,
        param_space=MappingProxyType(
            {
                "n_estimators": (100, 200, 300),
                "max_depth": (None, 6, 12, 20),
                "min_samples_split": (2, 5, 10),
                "min_samples_leaf": (1, 2, 4),
            }
        ),
    ),
    ModelSpec(
        key="hist_gradient_boosting_clf",
        display_name="HistGradientBoosting Classifier",
        problem_type=ProblemType.CLASSIFICATION,
        family="tree_boosting",
        factory=_build_hgb_classifier,
        param_space=MappingProxyType(
            {
                "learning_rate": (0.03, 0.05, 0.1, 0.2),
                "max_iter": (100, 200, 300),
                "max_leaf_nodes": (15, 31, 63),
                "min_samples_leaf": (10, 20, 40),
                "l2_regularization": (0.0, 0.1, 1.0),
            }
        ),
    ),
    # --- Regression ---
    ModelSpec(
        key="ridge",
        display_name="Ridge Regression",
        problem_type=ProblemType.REGRESSION,
        family="linear",
        factory=_build_ridge,
        param_space=MappingProxyType(
            {
                "alpha": (0.01, 0.1, 1.0, 10.0, 100.0),
            }
        ),
    ),
    ModelSpec(
        key="random_forest_reg",
        display_name="Random Forest Regressor",
        problem_type=ProblemType.REGRESSION,
        family="tree_bagging",
        factory=_build_rf_regressor,
        param_space=MappingProxyType(
            {
                "n_estimators": (100, 200, 300),
                "max_depth": (None, 6, 12, 20),
                "min_samples_split": (2, 5, 10),
                "min_samples_leaf": (1, 2, 4),
            }
        ),
    ),
    ModelSpec(
        key="hist_gradient_boosting_reg",
        display_name="HistGradientBoosting Regressor",
        problem_type=ProblemType.REGRESSION,
        family="tree_boosting",
        factory=_build_hgb_regressor,
        param_space=MappingProxyType(
            {
                "learning_rate": (0.03, 0.05, 0.1, 0.2),
                "max_iter": (100, 200, 300),
                "max_leaf_nodes": (15, 31, 63),
                "min_samples_leaf": (10, 20, 40),
                "l2_regularization": (0.0, 0.1, 1.0),
            }
        ),
    ),
)

_BY_KEY: Mapping[str, ModelSpec] = MappingProxyType(
    {spec.key: spec for spec in _CATALOG}
)


def get_models_for_task(
    problem_type: ProblemType,
    selected_keys: tuple[str, ...] | None = None,
) -> tuple[ModelSpec, ...]:
    """Return all registered models for a task, optionally filtered by user-selected keys."""
    task_models = tuple(spec for spec in _CATALOG if spec.problem_type == problem_type)
    if selected_keys is None:
        return task_models

    if len(selected_keys) == 0:
        raise ValueError("selected_keys must contain at least one model key.")

    by_task_key = {spec.key: spec for spec in task_models}
    unknown = [key for key in selected_keys if key not in by_task_key]
    if unknown:
        raise ValueError(
            f"Unknown or incompatible model key(s) for {problem_type.value}: {', '.join(unknown)}."
        )

    deduped_keys = dict.fromkeys(selected_keys)
    return tuple(by_task_key[key] for key in deduped_keys)


def get_model_spec(key: str) -> ModelSpec:
    """Look up a single model specification by its unique key."""
    if key not in _BY_KEY:
        raise ValueError(f"Unknown model key '{key}'.")
    return _BY_KEY[key]
