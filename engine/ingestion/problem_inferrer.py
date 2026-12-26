"""Infer whether a target column represents classification or regression via 6-rule voting."""

from types import MappingProxyType

import numpy as np
import pandas as pd

from engine.contracts import ProblemInfo, ProblemType
from engine.errors import InvalidTargetError
from settings.defaults import AutoMLConfig

_UNIQUE_RATIO_THRESHOLD = 0.05
_MIN_AVG_SAMPLES_PER_CLASS = 5.0
_INTEGER_TOLERANCE = 1e-9


def infer_problem(
    table: pd.DataFrame,
    target_col: str,
    config: AutoMLConfig,
    override: ProblemType | None = None,
) -> ProblemInfo:
    """Classify the target task using 6 heuristic rules, with optional manual override."""
    if target_col not in table.columns:
        raise InvalidTargetError(
            f"Target column '{target_col}' was not found in the dataset."
        )

    valid = table[target_col].dropna()
    if len(valid) == 0:
        raise InvalidTargetError(f"Target column '{target_col}' is completely empty.")

    if int(valid.nunique()) < 2:
        raise InvalidTargetError(
            f"Target column '{target_col}' has only one unique value and cannot be predicted."
        )

    is_numeric = _is_numeric_not_bool(valid)
    votes, reasons = _evaluate_six_rules(valid, is_numeric=is_numeric, config=config)

    if override is not None:
        if override == ProblemType.REGRESSION and not is_numeric:
            raise InvalidTargetError(
                f"Cannot use regression for non-numeric target '{target_col}'."
            )
        override_reasons = (*reasons, f"Manually overridden to {override.value}.")
        return ProblemInfo(
            problem_type=override,
            confidence=1.0,
            rule_votes=MappingProxyType(votes),
            is_override=True,
            reasons=override_reasons,
        )

    problem_type, confidence, extra_reason = _aggregate_votes(
        valid, votes=votes, is_numeric=is_numeric
    )
    all_reasons = (*reasons, extra_reason) if extra_reason else tuple(reasons)
    return ProblemInfo(
        problem_type=problem_type,
        confidence=round(confidence, 4),
        rule_votes=MappingProxyType(votes),
        is_override=False,
        reasons=all_reasons,
    )


def _is_numeric_not_bool(series: pd.Series) -> bool:
    return bool(
        pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(series)
    )


def _finite_float_array(series: pd.Series) -> np.ndarray:
    arr = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
    return arr[np.isfinite(arr)]


def _is_integer_valued(series: pd.Series) -> bool:
    finite = _finite_float_array(series)
    if len(finite) == 0:
        return False
    return bool(
        np.all(np.isclose(finite, np.round(finite), rtol=0.0, atol=_INTEGER_TOLERANCE))
    )


def _evaluate_six_rules(
    valid: pd.Series, *, is_numeric: bool, config: AutoMLConfig
) -> tuple[dict[str, ProblemType], list[str]]:
    n_valid = len(valid)
    n_unique = int(valid.nunique())
    unique_ratio = n_unique / n_valid
    avg_samples = n_valid / n_unique
    max_classes = config.high_cardinality_threshold
    whole_numbers = True if not is_numeric else _is_integer_valued(valid)

    votes: dict[str, ProblemType] = {}
    reasons: list[str] = []

    # Rule 1: Data type
    votes["dtype_kind"] = (
        ProblemType.REGRESSION if is_numeric else ProblemType.CLASSIFICATION
    )
    reasons.append(
        f"dtype_kind: {'numeric' if is_numeric else 'non-numeric'} ({valid.dtype})."
    )

    # Rule 2: Whole numbers vs fractional decimals
    votes["integer_values"] = (
        ProblemType.CLASSIFICATION if whole_numbers else ProblemType.REGRESSION
    )
    reasons.append(
        "integer_values: all values are whole numbers."
        if whole_numbers
        else "integer_values: contains fractional decimal values."
    )

    # Rule 3: Absolute count of unique values
    votes["unique_count"] = (
        ProblemType.CLASSIFICATION
        if n_unique <= max_classes
        else ProblemType.REGRESSION
    )
    reasons.append(f"unique_count: {n_unique} unique values (threshold {max_classes}).")

    # Rule 4: Ratio of unique values to total rows (binary always counts as low)
    low_ratio = n_unique == 2 or unique_ratio <= _UNIQUE_RATIO_THRESHOLD
    votes["unique_ratio"] = (
        ProblemType.CLASSIFICATION if low_ratio else ProblemType.REGRESSION
    )
    reasons.append(f"unique_ratio: {unique_ratio:.2%} unique rows.")

    # Rule 5: Average number of samples per distinct value
    votes["samples_per_class"] = (
        ProblemType.CLASSIFICATION
        if avg_samples >= _MIN_AVG_SAMPLES_PER_CLASS
        else ProblemType.REGRESSION
    )
    reasons.append(
        f"samples_per_class: average {avg_samples:.1f} rows per unique value."
    )

    # Rule 6: Numeric span check (narrow discrete codes vs wide continuous range)
    votes["numeric_spread"] = _vote_numeric_spread(
        valid,
        is_numeric=is_numeric,
        whole_numbers=whole_numbers,
        max_classes=max_classes,
    )
    reasons.append(f"numeric_spread: voted {votes['numeric_spread'].value}.")

    return votes, reasons


def _vote_numeric_spread(
    valid: pd.Series, *, is_numeric: bool, whole_numbers: bool, max_classes: int
) -> ProblemType:
    if not is_numeric:
        return ProblemType.CLASSIFICATION
    if not whole_numbers:
        return ProblemType.REGRESSION

    finite = _finite_float_array(valid)
    if len(finite) == 0:
        return ProblemType.REGRESSION

    span = float(finite.max() - finite.min())
    return (
        ProblemType.CLASSIFICATION
        if span <= max_classes * 2
        else ProblemType.REGRESSION
    )


def _aggregate_votes(
    valid: pd.Series, *, votes: dict[str, ProblemType], is_numeric: bool
) -> tuple[ProblemType, float, str | None]:
    if not is_numeric:
        return (
            ProblemType.CLASSIFICATION,
            1.0,
            "Non-numeric target is always treated as classification.",
        )

    total = len(votes)
    clf_votes = sum(1 for vote in votes.values() if vote == ProblemType.CLASSIFICATION)
    reg_votes = total - clf_votes

    if clf_votes > reg_votes:
        return ProblemType.CLASSIFICATION, clf_votes / total, None
    if reg_votes > clf_votes:
        return ProblemType.REGRESSION, reg_votes / total, None

    tie_winner = (
        ProblemType.CLASSIFICATION
        if _is_integer_valued(valid)
        else ProblemType.REGRESSION
    )
    return tie_winner, 0.5, "Equal rule votes; tie broken by integer-value check."
