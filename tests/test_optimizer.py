from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.linear_model import Ridge

from engine.contracts import DataSplit, ProblemType
from engine.modeling.classifier_runner import ClassifierRunner
from engine.modeling.model_catalog import ModelSpec
from engine.modeling.optimizer import tune_top_models
from engine.modeling.regressor_runner import RegressorRunner
from engine.preparation.feature_transformer import build_preprocessor
from engine.preparation.partitioner import split_table
from settings.defaults import AutoMLConfig


def _make_regression_data(seed: int = 42, n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.uniform(10.0, 100.0, size=n)
    x2 = rng.uniform(1.0, 20.0, size=n)
    cat = rng.choice(["a", "b", "c"], size=n)
    y = (
        3.5 * x1
        - 4.0 * x2
        + np.where(cat == "c", 25.0, 0.0)
        + rng.normal(0.0, 3.0, size=n)
    )
    return pd.DataFrame({"x1": x1, "x2": x2, "cat": cat, "y": y})


def _make_classification_data(seed: int = 42, n: int = 120) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    logits = 2.0 * x1 - 1.5 * x2 + rng.normal(0.0, 0.4, size=n)
    y = np.where(logits > 0.0, "yes", "no")
    return pd.DataFrame({"x1": x1, "x2": x2, "y": y})


def test_tune_top_models_tunes_only_top_k_for_regression_and_never_touches_test():
    df = _make_regression_data()
    config = AutoMLConfig(
        min_rows=20, cv_folds=3, tuning_top_k=2, tuning_n_iter=4, random_seed=42
    )
    split = split_table(df, "y", ProblemType.REGRESSION, config)
    preprocessor, _ = build_preprocessor(split.X_train, config)

    baseline_lb = RegressorRunner().run(split, preprocessor, config)
    poisoned_split = DataSplit(
        X_train=split.X_train,
        y_train=split.y_train,
        X_val=split.X_val,
        y_val=split.y_val,
        X_test=pd.DataFrame({"bad_col": ["corrupt"] * len(split.X_test)}),
        y_test=pd.Series(["bad"] * len(split.y_test)),
        target_col=split.target_col,
        problem_type=split.problem_type,
    )

    report = tune_top_models(baseline_lb, poisoned_split, preprocessor, config)

    assert len(report.records) == 2
    assert [r.model_key for r in report.records] == [
        baseline_lb.results[0].model_key,
        baseline_lb.results[1].model_key,
    ]
    assert len(report.leaderboard.results) == 3
    assert (
        report.leaderboard.best_model.adjusted_score
        >= baseline_lb.best_model.adjusted_score
    )
    assert report.warnings == ()

    for rec in report.records:
        assert rec.cv_folds_used == 3
        assert all(not k.startswith("model__") for k in rec.best_params)
        with pytest.raises(TypeError):
            rec.best_params["x"] = 1  # type: ignore[index]


def test_tune_top_models_works_for_classification_and_preserves_predictability():
    df = _make_classification_data()
    config = AutoMLConfig(
        min_rows=20, cv_folds=3, tuning_top_k=2, tuning_n_iter=4, random_seed=42
    )
    split = split_table(df, "y", ProblemType.CLASSIFICATION, config)
    preprocessor, _ = build_preprocessor(split.X_train, config)

    baseline_lb = ClassifierRunner().run(split, preprocessor, config)
    report = tune_top_models(baseline_lb, split, preprocessor, config)

    assert len(report.records) == 2
    assert (
        report.leaderboard.best_model.adjusted_score
        >= baseline_lb.best_model.adjusted_score
    )
    preds = report.leaderboard.best_model.pipeline.predict(split.X_test)
    assert len(preds) == len(split.X_test)


def test_tune_top_models_accepts_only_when_adjusted_score_strictly_improves():
    df = _make_regression_data(seed=7, n=120)
    config = AutoMLConfig(
        min_rows=20, cv_folds=3, tuning_top_k=1, tuning_n_iter=3, random_seed=7
    )
    split = split_table(df, "y", ProblemType.REGRESSION, config)
    preprocessor, _ = build_preprocessor(split.X_train, config)

    # Case 1: Bad baseline (huge alpha=10000) vs good search space -> MUST accept.
    improvable_spec = ModelSpec(
        key="ridge_improvable",
        display_name="Improvable Ridge",
        problem_type=ProblemType.REGRESSION,
        family="linear",
        factory=lambda seed: Ridge(alpha=10_000.0, random_state=seed),
        param_space=MappingProxyType({"alpha": (0.01, 0.1, 1.0)}),
    )
    lb_bad = RegressorRunner().run(
        split, preprocessor, config, model_specs=(improvable_spec,)
    )
    report_improved = tune_top_models(
        lb_bad,
        split,
        preprocessor,
        config,
        model_specs_by_key={improvable_spec.key: improvable_spec},
    )

    assert report_improved.any_improved is True
    assert report_improved.records[0].accepted is True
    assert (
        report_improved.leaderboard.best_model.adjusted_score
        > lb_bad.best_model.adjusted_score
    )

    # Case 2: Strong baseline (alpha=0.1) vs terrible search space -> MUST keep baseline.
    degradable_spec = ModelSpec(
        key="ridge_degradable",
        display_name="Degradable Ridge",
        problem_type=ProblemType.REGRESSION,
        family="linear",
        factory=lambda seed: Ridge(alpha=0.1, random_state=seed),
        param_space=MappingProxyType({"alpha": (10_000.0, 50_000.0)}),
    )
    lb_good = RegressorRunner().run(
        split, preprocessor, config, model_specs=(degradable_spec,)
    )
    report_kept = tune_top_models(
        lb_good,
        split,
        preprocessor,
        config,
        model_specs_by_key={degradable_spec.key: degradable_spec},
    )

    assert report_kept.any_improved is False
    assert report_kept.records[0].accepted is False
    assert report_kept.leaderboard.best_model is lb_good.best_model


def test_tune_top_models_caps_n_iter_to_param_space_size_without_warnings():
    df = _make_regression_data(seed=13, n=100)
    # Ridge param_space has 5 values; requesting 50 iterations must silently cap to 5.
    config = AutoMLConfig(
        min_rows=20, cv_folds=3, tuning_top_k=1, tuning_n_iter=50, random_seed=13
    )
    split = split_table(df, "y", ProblemType.REGRESSION, config)
    preprocessor, _ = build_preprocessor(split.X_train, config)

    baseline_lb = RegressorRunner().run(
        split, preprocessor, config, selected_keys=("ridge",)
    )
    report = tune_top_models(baseline_lb, split, preprocessor, config)

    assert len(report.records) == 1
    assert report.records[0].n_iter_run == 5


class _ExplodingOnTuneRegressor(RegressorMixin, BaseEstimator):
    def __init__(self, explode: bool = False) -> None:
        self.explode = explode

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_ExplodingOnTuneRegressor":
        if self.explode:
            raise RuntimeError("tuning exploded")
        self.mean_ = float(np.mean(y))
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.full(len(X), self.mean_, dtype=float)


def test_tune_top_models_isolates_tuning_failure_and_keeps_baseline():
    df = _make_regression_data(seed=5, n=80)
    config = AutoMLConfig(
        min_rows=20, cv_folds=3, tuning_top_k=1, tuning_n_iter=2, random_seed=5
    )
    split = split_table(df, "y", ProblemType.REGRESSION, config)
    preprocessor, _ = build_preprocessor(split.X_train, config)

    flaky_spec = ModelSpec(
        key="flaky_reg",
        display_name="Flaky Regressor",
        problem_type=ProblemType.REGRESSION,
        family="custom",
        factory=lambda _seed: _ExplodingOnTuneRegressor(explode=False),
        param_space=MappingProxyType({"explode": (True, True)}),
    )
    baseline_lb = RegressorRunner().run(
        split, preprocessor, config, model_specs=(flaky_spec,)
    )
    report = tune_top_models(
        baseline_lb,
        split,
        preprocessor,
        config,
        model_specs_by_key={flaky_spec.key: flaky_spec},
    )

    assert report.any_improved is False
    assert report.records[0].accepted is False
    assert "tuning exploded" in report.records[0].note
    assert report.leaderboard.best_model is baseline_lb.best_model


def test_tune_top_models_caps_cv_folds_safely_when_minority_class_is_small():
    # Minority class has only 2 rows in y_train while cv_folds=5.
    x_train = pd.DataFrame({"x": [float(i) for i in range(12)]})
    y_train = pd.Series([0] * 10 + [1, 1])
    split = DataSplit(
        X_train=x_train,
        y_train=y_train,
        X_val=pd.DataFrame({"x": [1.0, 2.0, 11.0, 12.0]}),
        y_val=pd.Series([0, 0, 1, 1]),
        X_test=pd.DataFrame({"x": [3.0, 10.0]}),
        y_test=pd.Series([0, 1]),
        target_col="y",
        problem_type=ProblemType.CLASSIFICATION,
    )
    config = AutoMLConfig(
        min_rows=10, cv_folds=5, tuning_top_k=1, tuning_n_iter=3, random_seed=42
    )
    preprocessor, _ = build_preprocessor(split.X_train, config)

    baseline_lb = ClassifierRunner().run(
        split, preprocessor, config, selected_keys=("logistic_regression",)
    )
    report = tune_top_models(baseline_lb, split, preprocessor, config)

    assert report.records[0].cv_folds_used == 2
    assert len(report.warnings) == 1
    assert "Reduced CV folds from 5 to 2" in report.warnings[0]


def test_tune_top_models_rejects_mismatched_task_and_invalid_tuning_config():
    df = _make_regression_data(seed=1, n=60)
    config = AutoMLConfig(min_rows=20, cv_folds=3, random_seed=1)
    split = split_table(df, "y", ProblemType.REGRESSION, config)
    preprocessor, _ = build_preprocessor(split.X_train, config)
    lb = RegressorRunner().run(split, preprocessor, config, selected_keys=("ridge",))

    wrong_split = DataSplit(
        X_train=split.X_train,
        y_train=split.y_train,
        X_val=split.X_val,
        y_val=split.y_val,
        X_test=split.X_test,
        y_test=split.y_test,
        target_col="y",
        problem_type=ProblemType.CLASSIFICATION,
    )
    with pytest.raises(ValueError, match="does not match"):
        tune_top_models(lb, wrong_split, preprocessor, config)

    with pytest.raises(ValueError, match="tuning_top_k"):
        tune_top_models(
            lb, split, preprocessor, AutoMLConfig(min_rows=20, tuning_top_k=0)
        )

    with pytest.raises(ValueError, match="tuning_n_iter"):
        tune_top_models(
            lb, split, preprocessor, AutoMLConfig(min_rows=20, tuning_n_iter=0)
        )
