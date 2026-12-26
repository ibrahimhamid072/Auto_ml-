"""Inspect table structure, data quality, and target suitability without mutating data."""

from types import MappingProxyType

import pandas as pd

from engine.contracts import DataReport, TargetSummary
from engine.errors import InsufficientDataError, InvalidTargetError, SchemaError
from settings.defaults import AutoMLConfig

_ID_UNIQUENESS_RATIO = 0.95
_MIN_ROWS_FOR_STRING_ID = 10
_MIN_ROWS_FOR_SEQUENCE_ID = 5
_LEAKAGE_CORR_THRESHOLD = 0.98
_LEAKAGE_PURITY_THRESHOLD = 0.98
_ID_NAME_TOKENS = frozenset({"id", "uuid", "guid", "code", "key", "index", "ssn"})


def inspect_table(table: pd.DataFrame, config: AutoMLConfig) -> DataReport:
    """Validate basic schema and return a read-only data quality report."""
    _validate_structure(table, config)

    missing_ratios = {
        str(col): float(table[col].isna().mean()) for col in table.columns
    }
    empty_cols = tuple(
        str(col) for col in table.columns if bool(table[col].isna().all())
    )
    empty_set = set(empty_cols)

    constant_cols = tuple(
        str(col)
        for col in table.columns
        if str(col) not in empty_set and int(table[col].nunique(dropna=True)) <= 1
    )
    skip_for_id = empty_set | set(constant_cols)

    id_like_cols = tuple(
        str(col)
        for col in table.columns
        if str(col) not in skip_for_id and _is_id_like(table[col], str(col))
    )
    duplicate_rows = int(table.duplicated().sum())

    warnings = _build_quality_warnings(
        missing_ratios=missing_ratios,
        empty_cols=empty_cols,
        constant_cols=constant_cols,
        id_like_cols=id_like_cols,
        duplicate_rows=duplicate_rows,
        config=config,
    )

    return DataReport(
        n_rows=int(table.shape[0]),
        n_cols=int(table.shape[1]),
        duplicate_rows=duplicate_rows,
        missing_ratio_by_column=MappingProxyType(missing_ratios),
        empty_columns=empty_cols,
        constant_columns=constant_cols,
        id_like_columns=id_like_cols,
        warnings=warnings,
    )


def validate_target(
    table: pd.DataFrame, target_col: str, config: AutoMLConfig
) -> TargetSummary:
    """Validate the chosen target column and check for potential target leakage."""
    if target_col not in table.columns:
        raise InvalidTargetError(
            f"Target column '{target_col}' was not found in the dataset."
        )

    target = table[target_col]
    n_missing = int(target.isna().sum())
    valid_target = target.dropna()
    n_valid = len(valid_target)
    n_unique = int(valid_target.nunique())

    if n_valid == 0:
        raise InvalidTargetError(f"Target column '{target_col}' is completely empty.")

    if n_unique < 2:
        raise InvalidTargetError(
            f"Target column '{target_col}' has only one unique value and cannot be predicted."
        )

    if n_valid < config.min_rows:
        raise InsufficientDataError(
            f"Target column '{target_col}' has only {n_valid} non-missing rows; "
            f"at least {config.min_rows} are needed."
        )

    leakage_warnings = _detect_target_leakage(table, target_col, config)
    return TargetSummary(
        column_name=target_col,
        dtype=str(target.dtype),
        n_valid=n_valid,
        n_missing=n_missing,
        n_unique=n_unique,
        leakage_warnings=leakage_warnings,
    )


def _validate_structure(table: pd.DataFrame, config: AutoMLConfig) -> None:
    if table.shape[1] < 2:
        raise SchemaError(
            "The dataset must contain at least 2 columns (one feature and one target)."
        )

    if table.columns.duplicated().any():
        duplicated = list(
            dict.fromkeys(str(c) for c in table.columns[table.columns.duplicated()])
        )
        raise SchemaError(
            f"Duplicate column names found: {', '.join(duplicated)}. "
            "Please rename them before uploading."
        )

    if len(table) < config.min_rows:
        raise InsufficientDataError(
            f"The dataset has only {len(table)} rows; at least {config.min_rows} are needed."
        )


def _has_id_name(col_name: str) -> bool:
    normalized = col_name.strip().lower()
    if normalized.startswith("unnamed:"):
        return True
    tokens = normalized.replace("-", "_").replace(" ", "_").split("_")
    return any(token in _ID_NAME_TOKENS for token in tokens if token)


def _is_id_like(series: pd.Series, col_name: str) -> bool:
    non_null = series.dropna()
    n_valid = len(non_null)
    if n_valid == 0:
        return False

    # Continuous floats and booleans should never be misclassified as identifiers.
    if pd.api.types.is_bool_dtype(non_null) or pd.api.types.is_float_dtype(non_null):
        return False

    uniqueness = non_null.nunique() / n_valid
    if uniqueness < _ID_UNIQUENESS_RATIO:
        return False

    if pd.api.types.is_integer_dtype(non_null):
        if _has_id_name(col_name):
            return True
        return (
            n_valid >= _MIN_ROWS_FOR_SEQUENCE_ID
            and non_null.is_unique
            and bool((non_null.diff().dropna() == 1).all())
        )

    if pd.api.types.is_string_dtype(non_null) or pd.api.types.is_object_dtype(non_null):
        return _has_id_name(col_name) or n_valid >= _MIN_ROWS_FOR_STRING_ID

    return False


def _build_quality_warnings(
    *,
    missing_ratios: dict[str, float],
    empty_cols: tuple[str, ...],
    constant_cols: tuple[str, ...],
    id_like_cols: tuple[str, ...],
    duplicate_rows: int,
    config: AutoMLConfig,
) -> tuple[str, ...]:
    warnings: list[str] = []
    empty_set = set(empty_cols)

    for col, ratio in missing_ratios.items():
        if col in empty_set:
            warnings.append(f"Column '{col}' is completely empty.")
        elif ratio > config.max_missing_ratio:
            warnings.append(
                f"Column '{col}' has {ratio:.0%} missing values "
                f"(above the {config.max_missing_ratio:.0%} limit)."
            )

    for col in constant_cols:
        warnings.append(
            f"Column '{col}' has only one unique value and carries no signal."
        )

    for col in id_like_cols:
        warnings.append(
            f"Column '{col}' looks like an identifier (near-unique values)."
        )

    if duplicate_rows > 0:
        warnings.append(f"Found {duplicate_rows} duplicate rows.")

    return tuple(warnings)


def _is_numeric_not_bool(series: pd.Series) -> bool:
    return bool(
        pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    )


def _check_categorical_purity(feature: pd.Series, target: pd.Series) -> bool:
    paired = pd.DataFrame({"feature": feature, "target": target}).dropna()
    n_groups = int(paired["feature"].nunique())
    if n_groups < 2 or len(paired) < n_groups * 2:
        return False

    counts = paired.groupby(["feature", "target"], observed=True).size()
    top_per_group = counts.groupby(level=0, observed=True).max()
    purity = float(top_per_group.sum() / len(paired))
    if purity < _LEAKAGE_PURITY_THRESHOLD:
        return False

    # Require separating at least two target classes so imbalanced datasets do not false-alarm.
    top_classes = (
        counts.groupby(level=0, observed=True).idxmax().map(lambda pair: pair[1])
    )
    return int(top_classes.nunique()) >= 2


def _detect_target_leakage(
    table: pd.DataFrame, target_col: str, config: AutoMLConfig
) -> tuple[str, ...]:
    valid_df = table.dropna(subset=[target_col])
    valid_target = valid_df[target_col]
    target_is_num = _is_numeric_not_bool(valid_target)
    target_nunique = int(valid_target.nunique())
    warnings: list[str] = []

    for col in valid_df.columns:
        if col == target_col:
            continue

        feature = valid_df[col]
        if bool(feature.isna().all()) or int(feature.nunique(dropna=True)) <= 1:
            continue

        if target_is_num and _is_numeric_not_bool(feature):
            corr = feature.corr(valid_target)
            if pd.notna(corr) and abs(float(corr)) >= _LEAKAGE_CORR_THRESHOLD:
                warnings.append(
                    f"Possible target leakage: '{col}' has a very high correlation "
                    f"({float(corr):.3f}) with '{target_col}'."
                )
                continue

        if target_nunique <= config.high_cardinality_threshold:
            if bool(feature.isna().any()) and _check_categorical_purity(
                feature.isna(), valid_target
            ):
                warnings.append(
                    f"Possible target leakage: missing values in '{col}' closely align "
                    f"with '{target_col}'."
                )
                continue

            feature_nunique = int(feature.nunique(dropna=True))
            if (
                2 <= feature_nunique <= config.high_cardinality_threshold
                and feature_nunique <= len(valid_df) * 0.5
                and _check_categorical_purity(feature, valid_target)
            ):
                warnings.append(
                    f"Possible target leakage: '{col}' nearly determines '{target_col}'."
                )

    return tuple(warnings)
