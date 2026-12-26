"""Leak-free variance and correlation feature selector compatible with scikit-learn pipelines."""

from collections.abc import Sequence
from types import MappingProxyType

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

from engine.contracts import FeatureSelectionReport


class FeatureSelector(TransformerMixin, BaseEstimator):
    """Prune zero/low-variance and highly correlated features using training data only."""

    def __init__(
        self, corr_threshold: float = 0.95, variance_threshold: float = 0.0
    ) -> None:
        self.corr_threshold = corr_threshold
        self.variance_threshold = variance_threshold

    def fit(self, X: pd.DataFrame | np.ndarray, y: object = None) -> "FeatureSelector":
        """Learn the boolean feature mask strictly from training features."""
        if not 0.0 < self.corr_threshold <= 1.0:
            raise ValueError(
                f"corr_threshold must be in (0.0, 1.0], got {self.corr_threshold}."
            )
        if self.variance_threshold < 0.0:
            raise ValueError(
                f"variance_threshold must be non-negative, got {self.variance_threshold}."
            )

        arr = _to_2d_float_array(X)
        if arr.shape[0] == 0:
            raise ValueError("Cannot fit FeatureSelector on an empty dataset.")
        if arr.shape[1] == 0:
            raise ValueError("Cannot fit FeatureSelector on zero features.")

        self.n_features_in_ = arr.shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_

        keep_mask = np.ones(self.n_features_in_, dtype=bool)
        dropped_details: dict[int, tuple[str, int | None]] = {}

        # Step 1: Drop all-NaN and zero/low-variance columns without triggering numpy warnings.
        low_var_reason = (
            "zero_variance" if self.variance_threshold == 0.0 else "low_variance"
        )
        for idx in range(self.n_features_in_):
            col = arr[:, idx]
            finite = col[np.isfinite(col)]
            if len(finite) == 0 or float(np.var(finite)) <= self.variance_threshold:
                keep_mask[idx] = False
                dropped_details[idx] = (low_var_reason, None)

        # Step 2: Greedy upper-triangle correlation pruning among surviving columns.
        active_indices = np.flatnonzero(keep_mask)
        if len(active_indices) >= 2:
            corr_df = pd.DataFrame(arr[:, active_indices]).corr()
            abs_corr = np.nan_to_num(np.abs(corr_df.to_numpy(dtype=float)), nan=0.0)
            abs_corr = np.clip(abs_corr, 0.0, 1.0)

            active_local = np.ones(len(active_indices), dtype=bool)
            for i in range(len(active_indices)):
                if not active_local[i]:
                    continue
                for j in range(i + 1, len(active_indices)):
                    if not active_local[j]:
                        continue
                    if abs_corr[i, j] > self.corr_threshold:
                        active_local[j] = False
                        orig_i = int(active_indices[i])
                        orig_j = int(active_indices[j])
                        keep_mask[orig_j] = False
                        dropped_details[orig_j] = ("high_correlation", orig_i)

        # Step 3: Safety fallback so downstream estimators never receive 0 features.
        fallback_kept_first = False
        if not np.any(keep_mask):
            keep_mask[0] = True
            dropped_details.pop(0, None)
            fallback_kept_first = True

        self.support_mask_ = keep_mask
        self.dropped_details_ = dropped_details
        self.fallback_kept_first_ = fallback_kept_first
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
        """Select the columns retained during fit without mutating input."""
        check_is_fitted(self, ["support_mask_", "n_features_in_"])

        if isinstance(X, pd.DataFrame):
            if X.shape[1] != self.n_features_in_:
                raise ValueError(
                    f"Expected {self.n_features_in_} features, got {X.shape[1]}."
                )
            return X.loc[:, self.support_mask_].copy()

        arr = _to_2d_float_array(X)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {arr.shape[1]}."
            )
        return arr[:, self.support_mask_].copy()

    def get_support(self, indices: bool = False) -> np.ndarray:
        """Return a boolean mask or integer indices of selected features."""
        check_is_fitted(self, ["support_mask_"])
        if indices:
            return np.flatnonzero(self.support_mask_)
        return self.support_mask_.copy()

    def get_feature_names_out(
        self, input_features: Sequence[str] | np.ndarray | None = None
    ) -> np.ndarray:
        """Return selected feature names matching scikit-learn's transformer interface."""
        check_is_fitted(self, ["support_mask_", "n_features_in_"])
        names = self._resolve_input_names(input_features)
        return np.asarray(names, dtype=object)[self.support_mask_]

    def build_report(
        self, input_features: Sequence[str] | np.ndarray | None = None
    ) -> FeatureSelectionReport:
        """Build a read-only report listing kept features and why others were dropped."""
        check_is_fitted(
            self,
            [
                "support_mask_",
                "dropped_details_",
                "fallback_kept_first_",
                "n_features_in_",
            ],
        )
        names = self._resolve_input_names(input_features)
        kept = tuple(names[idx] for idx, keep in enumerate(self.support_mask_) if keep)

        dropped: dict[str, str] = {}
        for idx, (reason, ref_idx) in sorted(self.dropped_details_.items()):
            if ref_idx is not None:
                dropped[names[idx]] = f"{reason}:{names[ref_idx]}"
            else:
                dropped[names[idx]] = reason

        return FeatureSelectionReport(
            n_features_in=self.n_features_in_,
            n_features_out=len(kept),
            kept_features=kept,
            dropped_features=MappingProxyType(dropped),
            fallback_kept_first=self.fallback_kept_first_,
        )

    def _resolve_input_names(
        self, input_features: Sequence[str] | np.ndarray | None
    ) -> list[str]:
        if input_features is not None:
            names = [str(name) for name in input_features]
        elif hasattr(self, "feature_names_in_"):
            names = [str(name) for name in self.feature_names_in_]
        else:
            names = [f"x{idx}" for idx in range(self.n_features_in_)]

        if len(names) != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} feature names, got {len(names)}."
            )
        return names


def summarize_feature_selection(pipeline: Pipeline) -> FeatureSelectionReport:
    """Extract a named FeatureSelectionReport from a fitted preprocessor+selector pipeline."""
    if "selector" not in pipeline.named_steps:
        raise ValueError("Pipeline does not contain a 'selector' step.")

    selector = pipeline.named_steps["selector"]
    if not isinstance(selector, FeatureSelector):
        raise TypeError("Pipeline 'selector' step must be a FeatureSelector instance.")

    input_names: np.ndarray | None = None
    if "preprocessor" in pipeline.named_steps:
        preprocessor = pipeline.named_steps["preprocessor"]
        if hasattr(preprocessor, "get_feature_names_out"):
            input_names = preprocessor.get_feature_names_out()

    return selector.build_report(input_features=input_names)


def _to_2d_float_array(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    if isinstance(X, pd.DataFrame):
        arr = X.to_numpy(dtype=float, na_value=np.nan)
    else:
        arr = np.asarray(X, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D array, got {arr.ndim}D.")
    return arr
