"""Structural data cleaning executed safely before train/validation/test splitting."""

from types import MappingProxyType

import pandas as pd

from engine.contracts import CleaningReport
from engine.errors import InsufficientDataError, InvalidTargetError, SchemaError
from engine.ingestion.schema_guard import inspect_table
from settings.defaults import AutoMLConfig


def clean_table(
    table: pd.DataFrame,
    target_col: str,
    config: AutoMLConfig,
    *,
    drop_duplicates: bool = True,
    drop_id_columns: bool = True,
    extra_drop_columns: tuple[str, ...] = (),
) -> tuple[pd.DataFrame, CleaningReport]:
    """Apply deterministic, leak-free cleaning without mutating the input table."""
    _validate_inputs(table, target_col, extra_drop_columns)

    rows_before = len(table)
    cleaned = _normalize_blank_strings(table.copy())

    before_target_drop = len(cleaned)
    cleaned = cleaned.dropna(subset=[target_col])
    dropped_missing_target_rows = before_target_drop - len(cleaned)

    dropped_duplicate_rows = 0
    if drop_duplicates:
        before_dup_drop = len(cleaned)
        cleaned = cleaned.drop_duplicates()
        dropped_duplicate_rows = before_dup_drop - len(cleaned)

    _validate_remaining_rows(cleaned, target_col, config)

    report = inspect_table(cleaned, config)
    dropped_columns = _select_columns_to_drop(
        cleaned=cleaned,
        target_col=target_col,
        report=report,
        config=config,
        drop_id_columns=drop_id_columns,
        extra_drop_columns=extra_drop_columns,
    )

    if dropped_columns:
        cleaned = cleaned.drop(columns=list(dropped_columns))

    cleaned = cleaned.reset_index(drop=True)
    remaining_features = tuple(str(col) for col in cleaned.columns if col != target_col)
    if not remaining_features:
        raise SchemaError("No usable feature columns remain after cleaning.")

    cleaning_report = CleaningReport(
        rows_before=rows_before,
        rows_after=len(cleaned),
        dropped_missing_target_rows=dropped_missing_target_rows,
        dropped_duplicate_rows=dropped_duplicate_rows,
        dropped_columns=MappingProxyType(dropped_columns),
        remaining_features=remaining_features,
    )
    return cleaned, cleaning_report


def _validate_inputs(
    table: pd.DataFrame, target_col: str, extra_drop_columns: tuple[str, ...]
) -> None:
    if table.columns.duplicated().any():
        duplicated = list(
            dict.fromkeys(str(c) for c in table.columns[table.columns.duplicated()])
        )
        raise SchemaError(f"Duplicate column names found: {', '.join(duplicated)}.")

    if target_col not in table.columns:
        raise InvalidTargetError(
            f"Target column '{target_col}' was not found in the dataset."
        )

    if target_col in extra_drop_columns:
        raise InvalidTargetError(f"Target column '{target_col}' cannot be dropped.")

    unknown = [col for col in extra_drop_columns if col not in table.columns]
    if unknown:
        raise SchemaError(f"Cannot drop unknown column(s): {', '.join(unknown)}.")


def _normalize_blank_strings(df: pd.DataFrame) -> pd.DataFrame:
    for col in df.columns:
        series = df[col]
        if pd.api.types.is_string_dtype(series):
            stripped = series.str.strip()
            df[col] = stripped.mask(stripped == "")
        elif pd.api.types.is_object_dtype(series):
            non_null = series.dropna()
            if len(non_null) > 0 and all(isinstance(v, str) for v in non_null):
                stripped = series.str.strip()
                df[col] = stripped.mask(stripped == "")
    return df


def _validate_remaining_rows(
    cleaned: pd.DataFrame, target_col: str, config: AutoMLConfig
) -> None:
    if len(cleaned) < config.min_rows:
        raise InsufficientDataError(
            f"Only {len(cleaned)} rows remain after cleaning; at least {config.min_rows} "
            "are needed."
        )

    if int(cleaned[target_col].nunique()) < 2:
        raise InvalidTargetError(
            f"Target column '{target_col}' has fewer than 2 unique values after cleaning."
        )


def _select_columns_to_drop(
    *,
    cleaned: pd.DataFrame,
    target_col: str,
    report,
    config: AutoMLConfig,
    drop_id_columns: bool,
    extra_drop_columns: tuple[str, ...],
) -> dict[str, str]:
    dropped: dict[str, str] = {}

    for col in extra_drop_columns:
        if col != target_col and col in cleaned.columns:
            dropped[col] = "user_dropped"

    for col in report.empty_columns:
        if col != target_col and col not in dropped:
            dropped[col] = "empty"

    for col in report.constant_columns:
        if col != target_col and col not in dropped:
            dropped[col] = "constant"

    for col, ratio in report.missing_ratio_by_column.items():
        if (
            col != target_col
            and col not in dropped
            and ratio > config.max_missing_ratio
        ):
            dropped[col] = "high_missing"

    if drop_id_columns:
        for col in report.id_like_columns:
            if col != target_col and col not in dropped:
                dropped[col] = "id_like"

    return dropped
