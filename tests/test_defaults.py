from dataclasses import FrozenInstanceError

import pytest

from settings.defaults import AutoMLConfig


def test_default_split_is_64_16_20():
    config = AutoMLConfig()

    assert config.train_ratio == pytest.approx(0.64)
    assert config.val_ratio == pytest.approx(0.16)
    assert config.test_ratio == pytest.approx(0.20)


def test_val_share_after_removing_test_is_twenty_percent():
    assert AutoMLConfig().val_ratio_of_train_val == pytest.approx(0.20)


def test_ratios_leaving_no_training_data_are_rejected():
    with pytest.raises(ValueError, match="training"):
        AutoMLConfig(test_ratio=0.6, val_ratio=0.4)


@pytest.mark.parametrize("ratio", [0.0, 1.0, -0.1])
def test_out_of_range_ratio_is_rejected(ratio):
    with pytest.raises(ValueError):
        AutoMLConfig(test_ratio=ratio)


def test_cv_folds_below_two_is_rejected():
    with pytest.raises(ValueError, match="cv_folds"):
        AutoMLConfig(cv_folds=1)


def test_config_is_immutable():
    config = AutoMLConfig()

    with pytest.raises(FrozenInstanceError):
        config.random_seed = 7


def test_invalid_impute_strategy_is_rejected():
    with pytest.raises(ValueError, match="numeric_impute_strategy"):
        AutoMLConfig(numeric_impute_strategy="mode")  # type: ignore[arg-type]

    with pytest.raises(ValueError, match="categorical_impute_strategy"):
        AutoMLConfig(categorical_impute_strategy="median")  # type: ignore[arg-type]


def test_knn_neighbors_below_one_is_rejected():
    with pytest.raises(ValueError, match="knn_imputer_neighbors"):
        AutoMLConfig(knn_imputer_neighbors=0)
