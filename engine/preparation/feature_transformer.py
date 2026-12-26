"""Leak-free feature preprocessing pipeline built strictly from training schema."""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, OneToOneFeatureMixin, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.utils.validation import check_is_fitted

from engine.contracts import FeatureSchema
from engine.errors import SchemaError
from engine.preparation.outlier_clipper import OutlierClipper
from settings.defaults import AutoMLConfig

_MISSING_CATEGORY_FILL = "__missing__"


class NumericCaster(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Convert numeric and nullable pandas numeric columns to dense float64 arrays."""

    def fit(self, X: pd.DataFrame | np.ndarray, y: object = None) -> "NumericCaster":
        """Record input feature count and names."""
        arr = _to_float_matrix(X)
        self.n_features_in_ = arr.shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Return a 2D float64 numpy array with missing values represented as np.nan."""
        check_is_fitted(self, ["n_features_in_"])
        arr = _to_float_matrix(X)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {arr.shape[1]}."
            )
        return arr


class CategoricalCaster(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Normalize booleans, strings, and nullable pandas missing values to object arrays."""

    def fit(
        self, X: pd.DataFrame | np.ndarray, y: object = None
    ) -> "CategoricalCaster":
        """Record input feature count and names."""
        arr = _to_object_matrix(X)
        self.n_features_in_ = arr.shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> np.ndarray:
        """Convert non-null values to str and all missing markers to np.nan."""
        check_is_fitted(self, ["n_features_in_"])
        arr = _to_object_matrix(X)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {arr.shape[1]}."
            )
        return arr


class FrequencyEncoder(OneToOneFeatureMixin, TransformerMixin, BaseEstimator):
    """Encode high-cardinality categories by their training-set relative frequency."""

    def fit(self, X: pd.DataFrame | np.ndarray, y: object = None) -> "FrequencyEncoder":
        """Learn per-column category frequency tables from training data only."""
        arr = _to_object_matrix(X)
        if arr.shape[0] == 0:
            raise ValueError("Cannot fit FrequencyEncoder on an empty dataset.")

        self.n_features_in_ = arr.shape[1]
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = np.asarray(X.columns, dtype=object)
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_

        freq_maps: list[dict[str, float]] = []
        for idx in range(self.n_features_in_):
            series = pd.Series(arr[:, idx], dtype=object).dropna()
            if len(series) == 0:
                freq_maps.append({})
            else:
                ratios = series.value_counts(normalize=True)
                freq_maps.append({str(k): float(v) for k, v in ratios.items()})

        self.frequency_maps_ = freq_maps
        return self

    def transform(self, X: pd.DataFrame | np.ndarray) -> pd.DataFrame | np.ndarray:
        """Map categories to learned training frequencies; unseen categories become 0.0."""
        check_is_fitted(self, ["frequency_maps_", "n_features_in_"])
        arr = _to_object_matrix(X)
        if arr.shape[1] != self.n_features_in_:
            raise ValueError(
                f"Expected {self.n_features_in_} features, got {arr.shape[1]}."
            )

        encoded = np.empty(arr.shape, dtype=float)
        for idx, mapping in enumerate(self.frequency_maps_):
            col = arr[:, idx]
            encoded[:, idx] = [
                np.nan if pd.isna(val) else mapping.get(str(val), 0.0) for val in col
            ]

        if isinstance(X, pd.DataFrame):
            return pd.DataFrame(encoded, index=X.index, columns=X.columns)
        return encoded


def infer_feature_schema(X_train: pd.DataFrame, config: AutoMLConfig) -> FeatureSchema:
    """Route columns into numeric, low-cardinality, and high-cardinality groups from X_train."""
    if X_train.shape[1] == 0:
        raise SchemaError(
            "Cannot build a feature preprocessor for an empty feature set."
        )

    numeric_cols: list[str] = []
    low_card_cols: list[str] = []
    high_card_cols: list[str] = []

    for col in X_train.columns:
        col_name = str(col)
        series = X_train[col]
        if pd.api.types.is_numeric_dtype(series) and not pd.api.types.is_bool_dtype(
            series
        ):
            numeric_cols.append(col_name)
        elif int(series.nunique(dropna=True)) <= config.high_cardinality_threshold:
            low_card_cols.append(col_name)
        else:
            high_card_cols.append(col_name)

    return FeatureSchema(
        numeric_columns=tuple(numeric_cols),
        low_cardinality_columns=tuple(low_card_cols),
        high_cardinality_columns=tuple(high_card_cols),
    )


def build_preprocessor(
    X_train: pd.DataFrame, config: AutoMLConfig
) -> tuple[ColumnTransformer, FeatureSchema]:
    """Build an unfitted ColumnTransformer configured strictly from X_train and AutoMLConfig."""
    schema = infer_feature_schema(X_train, config)
    transformers: list[tuple[str, Pipeline, list[str]]] = []

    if schema.numeric_columns:
        num_pipe = Pipeline(
            steps=[
                ("cast", NumericCaster()),
                ("imputer", _build_numeric_imputer(len(X_train), config)),
                ("clipper", OutlierClipper(iqr_factor=config.outlier_iqr_factor)),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("num", num_pipe, list(schema.numeric_columns)))

    if schema.low_cardinality_columns:
        ohe_pipe = Pipeline(
            steps=[
                ("cast", CategoricalCaster()),
                ("imputer", _build_categorical_imputer(config)),
                (
                    "encoder",
                    OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                    ),
                ),
            ]
        )
        transformers.append(("ohe", ohe_pipe, list(schema.low_cardinality_columns)))

    if schema.high_cardinality_columns:
        freq_pipe = Pipeline(
            steps=[
                ("cast", CategoricalCaster()),
                ("imputer", _build_categorical_imputer(config)),
                ("encoder", FrequencyEncoder()),
                ("scaler", StandardScaler()),
            ]
        )
        transformers.append(("freq", freq_pipe, list(schema.high_cardinality_columns)))

    preprocessor = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        sparse_threshold=0.0,
    )
    return preprocessor, schema


def _build_numeric_imputer(
    n_train_rows: int, config: AutoMLConfig
) -> SimpleImputer | KNNImputer:
    if config.numeric_impute_strategy == "knn":
        neighbors = min(config.knn_imputer_neighbors, max(1, n_train_rows))
        return KNNImputer(n_neighbors=neighbors)
    return SimpleImputer(strategy=config.numeric_impute_strategy)


def _build_categorical_imputer(config: AutoMLConfig) -> SimpleImputer:
    if config.categorical_impute_strategy == "constant":
        return SimpleImputer(
            missing_values=np.nan,
            strategy="constant",
            fill_value=_MISSING_CATEGORY_FILL,
        )
    return SimpleImputer(missing_values=np.nan, strategy="most_frequent")


def _to_float_matrix(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    if isinstance(X, pd.DataFrame):
        arr = X.to_numpy(dtype=float, na_value=np.nan)
    else:
        arr = np.asarray(X, dtype=float)
    if arr.ndim != 2:
        raise ValueError(f"Expected a 2D array, got {arr.ndim}D.")
    return arr


def _to_object_matrix(X: pd.DataFrame | np.ndarray) -> np.ndarray:
    raw = (
        X.to_numpy(dtype=object)
        if isinstance(X, pd.DataFrame)
        else np.asarray(X, dtype=object)
    )
    if raw.ndim != 2:
        raise ValueError(f"Expected a 2D array, got {raw.ndim}D.")

    out = np.empty(raw.shape, dtype=object)
    for row_idx in range(raw.shape[0]):
        for col_idx in range(raw.shape[1]):
            val = raw[row_idx, col_idx]
            out[row_idx, col_idx] = np.nan if pd.isna(val) else str(val)
    return out
