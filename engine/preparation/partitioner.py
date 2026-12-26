"""Leak-free train/validation/test partitioning with safe stratification."""

import math

import pandas as pd
from sklearn.model_selection import train_test_split

from engine.contracts import DataSplit, ProblemType
from engine.errors import InsufficientDataError, InvalidTargetError, SchemaError
from settings.defaults import AutoMLConfig


def split_table(
    table: pd.DataFrame,
    target_col: str,
    problem_type: ProblemType,
    config: AutoMLConfig,
) -> DataSplit:
    """Split a cleaned table into isolated train, validation, and test partitions."""
    _validate_for_split(table, target_col, config)

    features = table.drop(columns=[target_col])
    target = table[target_col]
    warnings: list[str] = []

    stratify_test = _resolve_stratify(
        target,
        test_size=config.test_ratio,
        problem_type=problem_type,
        stage_label="test",
        warnings=warnings,
    )

    try:
        x_train_val, x_test, y_train_val, y_test = train_test_split(
            features,
            target,
            test_size=config.test_ratio,
            random_state=config.random_seed,
            stratify=stratify_test,
        )
    except ValueError as exc:
        raise InsufficientDataError(
            "Not enough rows to create a separate test split with the current ratios."
        ) from exc

    stratify_val = _resolve_stratify(
        y_train_val,
        test_size=config.val_ratio_of_train_val,
        problem_type=problem_type,
        stage_label="validation",
        warnings=warnings,
    )

    try:
        x_train, x_val, y_train, y_val = train_test_split(
            x_train_val,
            y_train_val,
            test_size=config.val_ratio_of_train_val,
            random_state=config.random_seed,
            stratify=stratify_val,
        )
    except ValueError as exc:
        raise InsufficientDataError(
            "Not enough rows to create separate train and validation splits."
        ) from exc

    if len(x_train) == 0 or len(x_val) == 0 or len(x_test) == 0:
        raise InsufficientDataError("One of the train/validation/test splits is empty.")

    if problem_type == ProblemType.CLASSIFICATION and int(y_train.nunique()) < 2:
        raise InsufficientDataError(
            "The training split ended up with fewer than 2 target classes. "
            "Provide more rows per class before training."
        )

    is_stratified = (
        problem_type == ProblemType.CLASSIFICATION
        and stratify_test is not None
        and stratify_val is not None
    )

    return DataSplit(
        X_train=x_train.copy(),
        y_train=y_train.copy(),
        X_val=x_val.copy(),
        y_val=y_val.copy(),
        X_test=x_test.copy(),
        y_test=y_test.copy(),
        target_col=target_col,
        problem_type=problem_type,
        is_stratified=is_stratified,
        warnings=tuple(warnings),
    )


def _validate_for_split(
    table: pd.DataFrame, target_col: str, config: AutoMLConfig
) -> None:
    if table.shape[1] < 2:
        raise SchemaError(
            "The dataset must contain at least 2 columns (one feature and one target)."
        )

    if target_col not in table.columns:
        raise InvalidTargetError(
            f"Target column '{target_col}' was not found in the dataset."
        )

    min_required = max(config.min_rows, 3)
    if len(table) < min_required:
        raise InsufficientDataError(
            f"The dataset has only {len(table)} rows; at least {min_required} are needed to split."
        )

    target = table[target_col]
    if bool(target.isna().any()):
        raise InvalidTargetError(
            f"Target column '{target_col}' still contains missing values. "
            "Clean the table before splitting."
        )

    if int(target.nunique()) < 2:
        raise InvalidTargetError(
            f"Target column '{target_col}' has fewer than 2 unique values and cannot be split."
        )


def _can_stratify(target: pd.Series, test_size: float) -> bool:
    counts = target.value_counts()
    n_classes = len(counts)
    if n_classes < 2 or int(counts.min()) < 2:
        return False

    n_samples = len(target)
    n_test = math.ceil(n_samples * test_size)
    n_train = n_samples - n_test
    return n_test >= n_classes and n_train >= n_classes


def _resolve_stratify(
    target: pd.Series,
    *,
    test_size: float,
    problem_type: ProblemType,
    stage_label: str,
    warnings: list[str],
) -> pd.Series | None:
    if problem_type != ProblemType.CLASSIFICATION:
        return None

    if _can_stratify(target, test_size):
        return target

    warnings.append(
        f"Stratified splitting was skipped for the {stage_label} split because at least one "
        "class has too few rows."
    )
    return None
