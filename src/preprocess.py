"""Fold-local preprocessing with optional training-fold percentile clipping."""
from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder, RobustScaler, StandardScaler


class PercentileClipper(BaseEstimator, TransformerMixin):
    """Learn 1st/99th percentiles on fit data only; retain all observations."""

    def __init__(self, lower: float = 1.0, upper: float = 99.0, skip_indices: tuple[int, ...] = ()):
        self.lower = lower
        self.upper = upper
        self.skip_indices = skip_indices

    def fit(self, X, y=None):
        values = np.asarray(X, dtype=np.float64)
        self.lower_bounds_ = np.nanpercentile(values, self.lower, axis=0)
        self.upper_bounds_ = np.nanpercentile(values, self.upper, axis=0)
        for index in self.skip_indices:
            self.lower_bounds_[index] = -np.inf
            self.upper_bounds_[index] = np.inf
        return self

    def transform(self, X):
        values = np.asarray(X, dtype=np.float64)
        return np.clip(values, self.lower_bounds_, self.upper_bounds_)


SCALERS = {"standard": StandardScaler, "minmax": MinMaxScaler, "robust": RobustScaler}


def build_preprocessor(X, config: dict) -> ColumnTransformer:
    numeric = list(X.select_dtypes(include=["number"]).columns)
    categorical = [column for column in X.columns if column not in numeric]
    scaler_name = str(config.get("scaler", "standard")).lower()
    if scaler_name not in SCALERS:
        raise ValueError(f"Unknown scaler: {scaler_name}")
    numeric_steps = [("imputer", SimpleImputer(strategy="median", keep_empty_features=True))]
    pdays_indices = (numeric.index("pdays"),) if "pdays" in numeric else ()
    numeric_steps.append(("clipper", PercentileClipper(skip_indices=pdays_indices) if config.get("clip_outliers", False) else "passthrough"))
    numeric_steps.append(("scaler", SCALERS[scaler_name]()))
    num_pipe = Pipeline(numeric_steps)
    cat_pipe = Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent", keep_empty_features=True)),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    return ColumnTransformer(
        [("numeric", num_pipe, numeric), ("categorical", cat_pipe, categorical)],
        remainder="drop", verbose_feature_names_out=False,
    )


def learned_preprocessing_summary(preprocessor: ColumnTransformer) -> dict:
    """Extract fitted imputation, scaling, category and optional clipping values."""
    out = {"numeric": {}, "categorical": {}}
    num = preprocessor.named_transformers_["numeric"]
    num_imputer = num.named_steps["imputer"]
    out["numeric"]["median_imputation_values"] = np.asarray(num_imputer.statistics_).tolist()
    scaler = num.named_steps["scaler"]
    for name in ("mean_", "scale_", "min_", "data_min_", "data_max_", "center_", "quantile_range"):
        if hasattr(scaler, name):
            value = getattr(scaler, name)
            if isinstance(value, tuple):
                out["numeric"][name] = list(value)
            elif value is not None:
                out["numeric"][name] = np.asarray(value).tolist()
    clipper = num.named_steps["clipper"]
    if clipper != "passthrough":
        numeric_columns = list(preprocessor.transformers_[0][2])
        protected = set(clipper.skip_indices)
        out["numeric"]["clip_protected_features"] = [numeric_columns[i] for i in sorted(protected)]
        out["numeric"]["clip_lower_1pct"] = [None if i in protected else float(v) for i,v in enumerate(clipper.lower_bounds_)]
        out["numeric"]["clip_upper_99pct"] = [None if i in protected else float(v) for i,v in enumerate(clipper.upper_bounds_)]
    cat = preprocessor.named_transformers_["categorical"]
    out["categorical"]["most_frequent_imputation_values"] = np.asarray(cat.named_steps["imputer"].statistics_, dtype=str).tolist()
    encoder = cat.named_steps["onehot"]
    out["categorical"]["category_levels"] = [np.asarray(level, dtype=str).tolist() for level in encoder.categories_]
    out["feature_names_out"] = preprocessor.get_feature_names_out().tolist()
    return out
