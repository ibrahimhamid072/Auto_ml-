"""IQR-based outlier clipper compatible with scikit-learn pipelines."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.utils.validation import check_is_fitted


class OutlierClipper(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Clip numeric features to [Q1 - k*IQR, Q3 + k*IQR] learned on training data only."""

    def __init__(self, iqr_factor: float = 1.5) -> None:
        self.iqr_factor = iqr_factor

    def fit(self, X: pd.DataFrame | np.ndarray, y: object = None) -> "OutlierClipper":
        """Learn per-column IQR clipping bounds from training features."""
        if self.iqr_factor < 0.0:
            raise ValueError(f"iqr_factor must be non-negative, got {self.iqr_factor}.")

        arr = _to_2d_float_array(X)
        if arr.shape[0] == 0:
            raise ValueError("Cannot fit OutlierClipper on an empty dataset.")

        self.n_features_in_ = arr.shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_

        lower = np.full(self.n_features_in_, -np.inf, dtype=float)
        upper = np.full(self.n_features_in_, np.inf, dtype=float)

        for idx in range(self.n_features_in_):
            col = arr[:, idx]
            finite = col[np.isfinite(col)]
            if len(finite) == 0:
                continue

            q1, q3 = np.percentile(finite, [25.0, 75.0])
            iqr = float(q3 - q1)
            # Leave zero-IQR columns (e.g. binary or zero-inflated) unclipped to preserve signal.
            if np.isclose(iqr, 0.0):
                continue

            lower[idx] = float(q1) - self.iqr_factor * iqr
            upper[idx] = float(q3) + self.iqr_factor * iqr

        self.lower_bounds_ = lower
        self.upper_bounds_ = upper
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
        """Clip values using bounds learned during fit without mutating input."""
        check_is_fitted(self, ["lower_bounds_", "upper_bounds_", "n_features_in_"])

        arr = _to_2d_float_array(X)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {arr.shape[1]}."
            )

        clipped = np.clip(arr, self.lower_bounds_, self.upper_bounds_)
        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(clipped, index=X.index, columns=X.columns)
        return clipped


def _to_2d_float_array(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    arr = np.asarray(X, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D array, got {arr.ndim}D.")
    return arr
