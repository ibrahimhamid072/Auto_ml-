"""Central configuration for the Auto-Tabular engine.

Every tunable number lives here, so no other module hard-codes one.
"""

from dataclasses import dataclass
from typing import Literal

NumericImputeStrategy = Literal["median", "mean", "knn"]
CategoricalImputeStrategy = Literal["most_frequent", "constant"]

_VALID_NUMERIC_IMPUTERS = frozenset({"median", "mean", "knn"})
_VALID_CATEGORICAL_IMPUTERS = frozenset({"most_frequent", "constant"})


@dataclass(frozen=True, slots=True)
class AutoMLConfig:
    """Immutable settings injected into every engine component."""

    numeric_impute_strategy: NumericImputeStrategy = "median"
    categorical_impute_strategy: CategoricalImputeStrategy = "most_frequent"
    knn_imputer_neighbors: int = 5

    # --- Reproducibility ---
    random_seed: int = 42

    # --- Splitting (fractions of the whole dataset) ---
    test_ratio: float = 0.20
    val_ratio: float = 0.16

    # --- Data quality ---
    min_rows: int = 50
    max_rows: int = 200_000
    max_missing_ratio: float = 0.50

    # --- Preprocessing ---
    high_cardinality_threshold: int = 20
    corr_filter_threshold: float = 0.95
    outlier_iqr_factor: float = 1.5

    # --- Model selection ---
    overfit_lambda: float = 0.5
    cv_folds: int = 5

    # --- Tuning ---
    tuning_top_k: int = 2
    tuning_n_iter: int = 20

    # --- Tracking ---
    log_column_names: bool = True

    def __post_init__(self) -> None:
        self._validate_ratios()
        self._validate_positive_values()
        if self.numeric_impute_strategy not in _VALID_NUMERIC_IMPUTERS:
            raise ValueError(
                f"numeric_impute_strategy must be one of {sorted(_VALID_NUMERIC_IMPUTERS)}."
            )
        if self.categorical_impute_strategy not in _VALID_CATEGORICAL_IMPUTERS:
            raise ValueError(
                "categorical_impute_strategy must be one of "
                f"{sorted(_VALID_CATEGORICAL_IMPUTERS)}."
            )
        if self.knn_imputer_neighbors < 1:
            raise ValueError("knn_imputer_neighbors must be at least 1.")

    @property
    def train_ratio(self) -> float:
        """Fraction of the whole dataset left for training."""
        return 1.0 - self.test_ratio - self.val_ratio

    @property
    def val_ratio_of_train_val(self) -> float:
        """Validation share of the data that remains after removing the test set."""
        return self.val_ratio / (1.0 - self.test_ratio)

    def _validate_ratios(self) -> None:
        for name in ("test_ratio", "val_ratio"):
            value = getattr(self, name)
            if not 0.0 < value < 1.0:
                raise ValueError(f"{name} must be between 0 and 1, got {value}")
        if self.train_ratio <= 0.0:
            raise ValueError("test_ratio + val_ratio must leave data for training")

    def _validate_positive_values(self) -> None:
        if self.cv_folds < 2:
            raise ValueError("cv_folds must be at least 2")
        if self.min_rows < 1 or self.max_rows < self.min_rows:
            raise ValueError("require 1 <= min_rows <= max_rows")
        if self.overfit_lambda < 0.0:
            raise ValueError("overfit_lambda must not be negative")
