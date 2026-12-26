from types import MappingProxyType

import numpy as np
import pandas as pd
import pytest
from engine.modeling.classifier_runner import ClassifierRunner
from engine.modeling.regressor_runner import RegressorRunner
from sklearn.base import BaseEstimator, RegressorMixin, is_classifier, is_regressor
from sklearn.pipeline import Pipeline

from engine.contracts import DataSplit, ProblemType
from engine.errors import ModelTrainingError
from engine.modeling.base_runner import BaseModelRunner, compute_adjusted_score
from engine.modeling.model_catalog import ModelSpec, get_model_spec, get_models_for_task
from engine.preparation.feature_transformer import build_preprocessor
from engine.preparation.partitioner import split_table
from settings.defaults import AutoMLConfig


def test_catalog_returns_three_classification_and_three_regression_models():
    clf_models = get_models_for_task(ProblemType.CLASSIFICATION)
    reg_models = get_models_for_task(ProblemType.REGRESSION)

    assert len(clf_models) == 3
    assert len(reg_models) == 3

    for spec in clf_models:
        est = spec.build(random_seed=42)
        assert is_classifier(est)

    for spec in reg_models:
        est = spec.build(random_seed=42)
        assert is_regressor(est)


def test_catalog_builds_fresh_estimator_instances_with_given_seed():
    spec = get_model_spec("random_forest_clf")

    est_a = spec.build(random_seed=42)
    est_b = spec.build(random_seed=42)
    est_c = spec.build(random_seed=99)

    assert est_a is not est_b
    assert est_a.get_params()["random_state"] == 42
    assert est_c.get_params()["random_state"] == 99


def test_catalog_param_spaces_match_real_estimator_parameters_and_are_immutable():
    all_specs = (
        *get_models_for_task(ProblemType.CLASSIFICATION),
        *get_models_for_task(ProblemType.REGRESSION),
    )

    for spec in all_specs:
        valid_params = spec.build(random_seed=42).get_params()
        assert len(spec.param_space) >= 1
        for param_name, values in spec.param_space.items():
            assert param_name in valid_params, f"{param_name} invalid for {spec.key}"
            assert len(values) >= 2

        with pytest.raises(TypeError):
            spec.param_space["new_param"] = (1, 2)  # type: ignore[index]


def test_catalog_supports_filtering_by_selected_keys_without_duplicates():
    selected = get_models_for_task(
        ProblemType.REGRESSION,
        selected_keys=("ridge", "random_forest_reg", "ridge"),
    )

    assert [spec.key for spec in selected] == ["ridge", "random_forest_reg"]


def test_catalog_rejects_empty_unknown_or_cross_task_keys():
    with pytest.raises(ValueError, match="at least one"):
        get_models_for_task(ProblemType.CLASSIFICATION, selected_keys=())

    with pytest.raises(ValueError, match="Unknown or incompatible"):
        get_models_for_task(ProblemType.CLASSIFICATION, selected_keys=("ridge",))

    with pytest.raises(ValueError, match="Unknown model key"):
        get_model_spec("non_existent_model")


# --- Base runner: overfit penalty, ranking, isolation --------------------


class _FixedScoreEstimator(RegressorMixin, BaseEstimator):
    """Minimal estimator whose predictions are controlled by a label parameter."""

    def __init__(self, mode: str = "steady") -> None:
        self.mode = mode

    def fit(self, X: np.ndarray, y: np.ndarray) -> "_FixedScoreEstimator":
        if self.mode == "crash":
            raise RuntimeError("boom during fit")
        self.train_n_ = len(X)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.zeros(len(X), dtype=float)


class _StubRegressionRunner(BaseModelRunner):
    def __init__(self, scores_by_mode: dict[str, tuple[float, float]]) -> None:
        self._scores = scores_by_mode

    @property
    def problem_type(self) -> ProblemType:
        return ProblemType.REGRESSION

    @property
    def primary_metric_name(self) -> str:
        return "r2"

    def _compute_metrics(
        self, pipeline: Pipeline, features: pd.DataFrame, target: pd.Series
    ) -> dict[str, float]:
        est = pipeline.named_steps["model"]
        train_r2, val_r2 = self._scores[est.mode]
        score = train_r2 if len(features) == est.train_n_ else val_r2
        return {"r2": score}


def _make_regression_split() -> DataSplit:
    return DataSplit(
        X_train=pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}),
        y_train=pd.Series([2.0, 4.0, 6.0, 8.0, 10.0, 12.0]),
        X_val=pd.DataFrame({"x": [7.0, 8.0, 9.0]}),
        y_val=pd.Series([14.0, 16.0, 18.0]),
        X_test=pd.DataFrame({"x": [100.0, 200.0]}),
        y_test=pd.Series([999.0, 1999.0]),
        target_col="y",
        problem_type=ProblemType.REGRESSION,
    )


def test_compute_adjusted_score_penalizes_overfitting_only_when_train_exceeds_val():
    gap_overfit, adj_overfit = compute_adjusted_score(0.95, 0.75, overfit_lambda=0.5)
    assert gap_overfit == pytest.approx(0.20)
    assert adj_overfit == pytest.approx(0.65)

    gap_underfit, adj_underfit = compute_adjusted_score(0.70, 0.80, overfit_lambda=0.5)
    assert gap_underfit == pytest.approx(0.0)
    assert adj_underfit == pytest.approx(0.80)

    with pytest.raises(ValueError, match="non-negative"):
        compute_adjusted_score(0.9, 0.8, overfit_lambda=-0.1)


def test_base_runner_ranks_by_adjusted_score_penalizing_overfitted_model():
    split = _make_regression_split()
    config = AutoMLConfig(min_rows=4, overfit_lambda=0.5)
    preprocessor, _ = build_preprocessor(split.X_train, config)

    # overfit: val=0.82, train=1.00 -> gap=0.18 -> adjusted=0.73
    # steady:  val=0.80, train=0.82 -> gap=0.02 -> adjusted=0.79  (wins!)
    runner = _StubRegressionRunner({"overfit": (1.00, 0.82), "steady": (0.82, 0.80)})
    specs = (
        ModelSpec(
            key="overfit_model",
            display_name="Overfit Model",
            problem_type=ProblemType.REGRESSION,
            family="tree",
            factory=lambda _seed: _FixedScoreEstimator(mode="overfit"),
            param_space=MappingProxyType({}),
        ),
        ModelSpec(
            key="steady_model",
            display_name="Steady Model",
            problem_type=ProblemType.REGRESSION,
            family="linear",
            factory=lambda _seed: _FixedScoreEstimator(mode="steady"),
            param_space=MappingProxyType({}),
        ),
    )

    leaderboard = runner.run(split, preprocessor, config, model_specs=specs)

    assert leaderboard.best_model.model_key == "steady_model"
    assert [r.model_key for r in leaderboard.results] == [
        "steady_model",
        "overfit_model",
    ]
    assert leaderboard.best_model.adjusted_score == pytest.approx(0.79)
    assert leaderboard.results[1].adjusted_score == pytest.approx(0.73)
    assert leaderboard.failures == ()

    with pytest.raises(TypeError):
        leaderboard.best_model.val_metrics["r2"] = 0.0  # type: ignore[index]


def test_base_runner_isolates_single_model_failure_and_keeps_survivors():
    split = _make_regression_split()
    config = AutoMLConfig(min_rows=4)
    preprocessor, _ = build_preprocessor(split.X_train, config)

    runner = _StubRegressionRunner({"steady": (0.85, 0.80), "crash": (0.0, 0.0)})
    specs = (
        ModelSpec(
            key="bad_model",
            display_name="Broken Model",
            problem_type=ProblemType.REGRESSION,
            family="tree",
            factory=lambda _seed: _FixedScoreEstimator(mode="crash"),
            param_space=MappingProxyType({}),
        ),
        ModelSpec(
            key="good_model",
            display_name="Good Model",
            problem_type=ProblemType.REGRESSION,
            family="linear",
            factory=lambda _seed: _FixedScoreEstimator(mode="steady"),
            param_space=MappingProxyType({}),
        ),
    )

    leaderboard = runner.run(split, preprocessor, config, model_specs=specs)

    assert len(leaderboard.results) == 1
    assert leaderboard.best_model.model_key == "good_model"
    assert len(leaderboard.failures) == 1
    assert leaderboard.failures[0].model_key == "bad_model"
    assert "boom during fit" in leaderboard.failures[0].error_message


def test_base_runner_raises_model_training_error_when_all_models_fail():
    split = _make_regression_split()
    config = AutoMLConfig(min_rows=4)
    preprocessor, _ = build_preprocessor(split.X_train, config)

    runner = _StubRegressionRunner({"crash": (0.0, 0.0)})
    specs = (
        ModelSpec(
            key="bad_model",
            display_name="Broken Model",
            problem_type=ProblemType.REGRESSION,
            family="tree",
            factory=lambda _seed: _FixedScoreEstimator(mode="crash"),
            param_space=MappingProxyType({}),
        ),
    )

    with pytest.raises(ModelTrainingError, match="All candidate models failed"):
        runner.run(split, preprocessor, config, model_specs=specs)


def test_base_runner_clones_preprocessor_independently_and_never_uses_test_split():
    split = _make_regression_split()
    split_with_poison_test = DataSplit(
        X_train=split.X_train,
        y_train=split.y_train,
        X_val=split.X_val,
        y_val=split.y_val,
        X_test=pd.DataFrame({"wrong_col": ["corrupt", "data"]}),
        y_test=pd.Series(["bad", "target"]),
        target_col="y",
        problem_type=ProblemType.REGRESSION,
    )
    config = AutoMLConfig(min_rows=4)
    preprocessor, _ = build_preprocessor(split.X_train, config)

    runner = _StubRegressionRunner({"steady": (0.85, 0.80)})
    specs = (
        ModelSpec(
            key="m1",
            display_name="Model 1",
            problem_type=ProblemType.REGRESSION,
            family="linear",
            factory=lambda _seed: _FixedScoreEstimator(mode="steady"),
            param_space=MappingProxyType({}),
        ),
        ModelSpec(
            key="m2",
            display_name="Model 2",
            problem_type=ProblemType.REGRESSION,
            family="linear",
            factory=lambda _seed: _FixedScoreEstimator(mode="steady"),
            param_space=MappingProxyType({}),
        ),
    )

    leaderboard = runner.run(
        split_with_poison_test, preprocessor, config, model_specs=specs
    )

    prep_1 = leaderboard.results[0].pipeline.named_steps["preprocessor"]
    prep_2 = leaderboard.results[1].pipeline.named_steps["preprocessor"]
    assert prep_1 is not prep_2
    assert prep_1 is not preprocessor


def test_base_runner_rejects_mismatched_problem_type():
    split = DataSplit(
        X_train=pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0]}),
        y_train=pd.Series([0, 1, 0, 1]),
        X_val=pd.DataFrame({"x": [5.0, 6.0]}),
        y_val=pd.Series([0, 1]),
        X_test=pd.DataFrame({"x": [7.0, 8.0]}),
        y_test=pd.Series([0, 1]),
        target_col="y",
        problem_type=ProblemType.CLASSIFICATION,
    )
    config = AutoMLConfig(min_rows=4)
    preprocessor, _ = build_preprocessor(split.X_train, config)
    runner = _StubRegressionRunner({"steady": (0.8, 0.8)})

    with pytest.raises(ValueError, match="expects regression"):
        runner.run(split, preprocessor, config)


# --- Concrete runners: real end-to-end training --------------------------


def test_classifier_runner_trains_all_three_models_on_binary_string_target():
    rng = np.random.default_rng(42)
    n = 150
    x1 = rng.normal(0.0, 1.0, size=n)
    x2 = rng.normal(0.0, 1.0, size=n)
    segment = rng.choice(["basic", "pro", "enterprise"], size=n)
    logits = 2.0 * x1 - 1.5 * x2 + np.where(segment == "enterprise", 1.2, -0.4)
    target = np.where(logits + rng.normal(0.0, 0.4, size=n) > 0.0, "yes", "no")

    df = pd.DataFrame({"x1": x1, "x2": x2, "segment": segment, "churn": target})
    df.loc[[3, 17, 41], "x1"] = np.nan
    df.loc[[8, 25], "segment"] = None

    config = AutoMLConfig(min_rows=20, random_seed=42)
    split = split_table(df, "churn", ProblemType.CLASSIFICATION, config)
    preprocessor, _ = build_preprocessor(split.X_train, config)

    leaderboard = ClassifierRunner().run(split, preprocessor, config)

    assert len(leaderboard.results) == 3
    assert leaderboard.failures == ()
    assert leaderboard.primary_metric_name == "f1_weighted"
    assert leaderboard.best_model.val_score > 0.75
    assert "accuracy" in leaderboard.best_model.val_metrics
    assert "roc_auc" in leaderboard.best_model.val_metrics

    test_preds = leaderboard.best_model.pipeline.predict(split.X_test)
    assert len(test_preds) == len(split.X_test)


def test_classifier_runner_handles_multiclass_target():
    rng = np.random.default_rng(7)
    n_per_class = 50
    x1 = np.concatenate(
        [
            rng.normal(-3.0, 0.7, n_per_class),
            rng.normal(0.0, 0.7, n_per_class),
            rng.normal(3.0, 0.7, n_per_class),
        ]
    )
    x2 = rng.normal(0.0, 1.0, size=n_per_class * 3)
    labels = ["low"] * n_per_class + ["mid"] * n_per_class + ["high"] * n_per_class

    df = pd.DataFrame({"x1": x1, "x2": x2, "tier": labels})
    config = AutoMLConfig(min_rows=20, random_seed=7)
    split = split_table(df, "tier", ProblemType.CLASSIFICATION, config)
    preprocessor, _ = build_preprocessor(split.X_train, config)

    leaderboard = ClassifierRunner().run(split, preprocessor, config)

    assert len(leaderboard.results) == 3
    assert leaderboard.failures == ()
    assert leaderboard.best_model.val_score > 0.85
    assert "roc_auc" in leaderboard.best_model.val_metrics


def test_regressor_runner_trains_all_three_models_and_scores_regression_metrics():
    rng = np.random.default_rng(42)
    n = 150
    area = rng.uniform(50.0, 200.0, size=n)
    rooms = rng.integers(1, 6, size=n).astype(float)
    district = rng.choice(["north", "south", "center"], size=n)
    price = (
        1200.0 * area
        + 15_000.0 * rooms
        + np.where(district == "center", 40_000.0, 0.0)
        + rng.normal(0.0, 5_000.0, size=n)
    )

    df = pd.DataFrame(
        {"area": area, "rooms": rooms, "district": district, "price": price}
    )
    df.loc[[2, 19], "area"] = np.nan
    df.loc[[5, 33], "district"] = None

    config = AutoMLConfig(min_rows=20, random_seed=42)
    split = split_table(df, "price", ProblemType.REGRESSION, config)
    preprocessor, _ = build_preprocessor(split.X_train, config)

    leaderboard = RegressorRunner().run(split, preprocessor, config)

    assert len(leaderboard.results) == 3
    assert leaderboard.failures == ()
    assert leaderboard.primary_metric_name == "r2"
    assert leaderboard.best_model.val_score > 0.85
    for metric_key in ("r2", "rmse", "mae", "medae"):
        assert metric_key in leaderboard.best_model.train_metrics
        assert metric_key in leaderboard.best_model.val_metrics

    test_preds = leaderboard.best_model.pipeline.predict(split.X_test)
    assert len(test_preds) == len(split.X_test)


def test_runners_support_selected_keys_subset():
    rng = np.random.default_rng(11)
    n = 80
    x = rng.normal(0.0, 1.0, size=n)

    clf_df = pd.DataFrame({"x": x, "y": np.where(x > 0, 1, 0)})
    reg_df = pd.DataFrame({"x": x, "y": 4.0 * x + 2.0})
    config = AutoMLConfig(min_rows=20, random_seed=11)

    clf_split = split_table(clf_df, "y", ProblemType.CLASSIFICATION, config)
    clf_prep, _ = build_preprocessor(clf_split.X_train, config)
    clf_lb = ClassifierRunner().run(
        clf_split, clf_prep, config, selected_keys=("logistic_regression",)
    )
    assert [r.model_key for r in clf_lb.results] == ["logistic_regression"]

    reg_split = split_table(reg_df, "y", ProblemType.REGRESSION, config)
    reg_prep, _ = build_preprocessor(reg_split.X_train, config)
    reg_lb = RegressorRunner().run(
        reg_split, reg_prep, config, selected_keys=("ridge",)
    )
    assert [r.model_key for r in reg_lb.results] == ["ridge"]
