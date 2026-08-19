"""Model factories and target transformations for TWS forecasting.

The module intentionally keeps preprocessing inside each estimator so that
imputation and scaling are fitted on the training portion of every fold.
Optional boosting libraries are imported only when requested.
"""

from __future__ import annotations

import inspect
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


SUPPORTED_MODELS = ("persistence", "ridge", "lightgbm", "xgboost", "catboost")
SUPPORTED_TARGET_MODES = ("direct", "residual")


@dataclass(frozen=True)
class TargetTransform:
    """Description of how the estimator target maps to final TWS predictions."""

    mode: str = "direct"
    persistence_column: str = "TWS_t"

    def __post_init__(self) -> None:
        normalized = self.mode.lower().strip()
        if normalized not in SUPPORTED_TARGET_MODES:
            raise ValueError(
                "target mode must be one of %s, got %r"
                % (", ".join(SUPPORTED_TARGET_MODES), self.mode)
            )
        object.__setattr__(self, "mode", normalized)

    def training_target(
        self, y: Sequence[float], features: pd.DataFrame
    ) -> np.ndarray:
        target = np.asarray(y, dtype=float)
        if self.mode == "direct":
            return target
        return target - persistence_values(features, self.persistence_column)

    def restore_predictions(
        self, raw_predictions: Sequence[float], features: pd.DataFrame
    ) -> np.ndarray:
        predictions = np.asarray(raw_predictions, dtype=float)
        if self.mode == "direct":
            return predictions
        return predictions + persistence_values(features, self.persistence_column)


class PersistenceRegressor(BaseEstimator, RegressorMixin):
    """Forecast ``TWS(t+1)`` as the supplied ``TWS_t`` feature."""

    def __init__(self, persistence_column: str = "TWS_t", feature_index: Optional[int] = None):
        self.persistence_column = persistence_column
        self.feature_index = feature_index

    def fit(self, X: Any, y: Optional[Sequence[float]] = None) -> "PersistenceRegressor":
        persistence_values(X, self.persistence_column, self.feature_index)
        self.n_features_in_ = X.shape[1] if hasattr(X, "shape") and len(X.shape) > 1 else 1
        return self

    def predict(self, X: Any) -> np.ndarray:
        return persistence_values(X, self.persistence_column, self.feature_index)


class FoldPreprocessedRegressor(BaseEstimator, RegressorMixin):
    """Fit numeric imputation/scaling inside a fold, including validation transforms."""

    def __init__(
        self,
        estimator: BaseEstimator,
        imputer_strategy: Optional[str] = None,
        scale: bool = False,
    ) -> None:
        self.estimator = estimator
        self.imputer_strategy = imputer_strategy
        self.scale = scale

    def _make_preprocessor(self) -> Pipeline:
        steps = []
        if self.imputer_strategy:
            steps.append(
                (
                    "imputer",
                    SimpleImputer(strategy=self.imputer_strategy, keep_empty_features=True),
                )
            )
        if self.scale:
            steps.append(("scaler", StandardScaler()))
        return Pipeline(steps)

    @staticmethod
    def _frame(values: Any, reference: Any) -> Any:
        if isinstance(reference, pd.DataFrame):
            return pd.DataFrame(values, index=reference.index, columns=reference.columns)
        return values

    def fit(
        self,
        X: Any,
        y: Sequence[float],
        eval_set: Optional[Sequence[Tuple[Any, Sequence[float]]]] = None,
        **fit_params: Any,
    ) -> "FoldPreprocessedRegressor":
        self.preprocessor_ = self._make_preprocessor()
        transformed = self._frame(self.preprocessor_.fit_transform(X), X)
        transformed_eval = None
        if eval_set is not None:
            transformed_eval = [
                (self._frame(self.preprocessor_.transform(values), values), target)
                for values, target in eval_set
            ]
        self.estimator_ = _fit_estimator_impl(
            self.estimator,
            transformed,
            y,
            eval_set=transformed_eval,
            fit_params=fit_params,
        )
        if hasattr(X, "shape"):
            self.n_features_in_ = X.shape[1]
        return self

    def predict(self, X: Any) -> np.ndarray:
        if not hasattr(self, "preprocessor_") or not hasattr(self, "estimator_"):
            raise RuntimeError("FoldPreprocessedRegressor must be fitted before prediction")
        transformed = self._frame(self.preprocessor_.transform(X), X)
        return np.asarray(self.estimator_.predict(transformed), dtype=float)


def persistence_values(
    features: Any,
    persistence_column: str = "TWS_t",
    feature_index: Optional[int] = None,
) -> np.ndarray:
    """Extract and validate the persistence reference from a feature matrix."""

    if isinstance(features, pd.DataFrame):
        if persistence_column not in features.columns:
            raise KeyError(
                "Persistence feature %r is absent. Available columns: %s"
                % (persistence_column, list(features.columns))
            )
        values = features[persistence_column].to_numpy(dtype=float)
    else:
        array = np.asarray(features)
        if array.ndim == 1:
            values = array.astype(float)
        elif feature_index is not None:
            values = array[:, feature_index].astype(float)
        else:
            raise TypeError(
                "A pandas DataFrame or feature_index is required for persistence predictions"
            )
    if not np.isfinite(values).all():
        raise ValueError("Persistence predictions contain missing or non-finite TWS values")
    return values


def normalize_model_name(name: str) -> str:
    aliases = {
        "naive": "persistence",
        "baseline": "persistence",
        "linear": "ridge",
        "lgbm": "lightgbm",
        "lgbmregressor": "lightgbm",
        "xgb": "xgboost",
        "xgbregressor": "xgboost",
        "cat": "catboost",
        "catboostregressor": "catboost",
    }
    normalized = str(name).lower().strip().replace("-", "").replace("_", "")
    canonical = aliases.get(normalized, normalized)
    if canonical not in SUPPORTED_MODELS:
        raise ValueError(
            "Unknown model %r. Supported models: %s" % (name, ", ".join(SUPPORTED_MODELS))
        )
    return canonical


def split_model_config(model_config: Any) -> Tuple[str, Dict[str, Any], Dict[str, Any]]:
    """Return canonical model name, constructor parameters, and fit parameters."""

    if isinstance(model_config, str):
        return normalize_model_name(model_config), {}, {}
    if not isinstance(model_config, Mapping):
        raise TypeError("model configuration must be a name or mapping")
    backend = model_config.get("backend")
    # ``backend: native`` and ``backend: scikit_learn`` describe the runtime,
    # not a model family. Optional-library backends do name the family.
    if backend in {"lightgbm", "xgboost", "catboost"}:
        name = backend
    else:
        name = model_config.get("name", model_config.get("type", backend))
    if name is None:
        raise ValueError("model configuration requires 'name', 'type', or 'backend'")
    params = dict(model_config.get("params", model_config.get("parameters", {})) or {})
    fit_params = dict(model_config.get("fit_params", model_config.get("fit", {})) or {})
    return normalize_model_name(str(name)), params, fit_params


def target_transform_from_config(config: Mapping[str, Any]) -> TargetTransform:
    """Read direct/residual settings from common compact YAML layouts."""

    model_config = config.get("model", {})
    target_config = config.get("target", {})
    prediction_config = config.get("prediction", {})
    task_config = config.get("task", {})
    if not isinstance(model_config, Mapping):
        model_config = {}
    if not isinstance(target_config, Mapping):
        target_config = {}
    if not isinstance(prediction_config, Mapping):
        prediction_config = {}
    if not isinstance(task_config, Mapping):
        task_config = {}

    mode = config.get("target_mode")
    if mode is None:
        mode = model_config.get("target_mode", model_config.get("prediction_mode"))
    if mode is None:
        mode = target_config.get("mode", prediction_config.get("mode", "direct"))
    if mode == "direct" and "formulation" in task_config:
        mode = task_config["formulation"]

    persistence_column = config.get("persistence_column")
    if persistence_column is None:
        persistence_column = model_config.get("persistence_column")
    if persistence_column is None:
        persistence_column = target_config.get(
            "persistence_column", prediction_config.get("persistence_column", "TWS_t")
        )
    if persistence_column == "TWS_t" and "reference_column" in task_config:
        persistence_column = task_config["reference_column"]
    return TargetTransform(mode=str(mode), persistence_column=str(persistence_column))


def create_estimator(
    model_config: Any,
    seed: int = 42,
    persistence_column: str = "TWS_t",
    feature_index: Optional[int] = None,
    preprocessing_config: Optional[Mapping[str, Any]] = None,
) -> BaseEstimator:
    """Create a deterministic estimator from a small configuration mapping."""

    name, params, _ = split_model_config(model_config)
    if name == "persistence":
        return PersistenceRegressor(
            persistence_column=persistence_column, feature_index=feature_index
        )
    preprocessing = dict(preprocessing_config or {})
    if name == "ridge":
        alpha = float(params.pop("alpha", 1.0))
        imputer_value = preprocessing.get(
            "imputation", params.pop("imputer_strategy", "median")
        )
        imputer_strategy = None if imputer_value in (None, "none", False) else str(imputer_value)
        scaling_value = preprocessing.get("scaling", params.pop("scale", True))
        scale = scaling_value not in (None, "none", False)
        ridge_signature = inspect.signature(Ridge).parameters
        if "random_state" in ridge_signature and "random_state" not in params:
            params["random_state"] = seed
        ridge = Ridge(alpha=alpha, **params)
        return FoldPreprocessedRegressor(
            ridge, imputer_strategy=imputer_strategy, scale=scale
        )
    if name == "lightgbm":
        try:
            from lightgbm import LGBMRegressor
        except ImportError as exc:
            raise ImportError(
                "LightGBM is optional. Install the project's 'boosting' extra to use it."
            ) from exc
        params.setdefault("random_state", seed)
        params.setdefault("n_jobs", 1)
        params.setdefault("verbosity", -1)
        estimator: BaseEstimator = LGBMRegressor(**params)
        return _optional_preprocessing(estimator, preprocessing)
    if name == "xgboost":
        try:
            from xgboost import XGBRegressor
        except ImportError as exc:
            raise ImportError(
                "XGBoost is optional. Install the project's 'boosting' extra to use it."
            ) from exc
        params.setdefault("random_state", seed)
        params.setdefault("n_jobs", 1)
        params.setdefault("objective", "reg:squarederror")
        estimator = XGBRegressor(**params)
        return _optional_preprocessing(estimator, preprocessing)
    if name == "catboost":
        try:
            from catboost import CatBoostRegressor
        except ImportError as exc:
            raise ImportError(
                "CatBoost is optional. Install the project's 'boosting' extra to use it."
            ) from exc
        params.setdefault("random_seed", seed)
        params.setdefault("verbose", False)
        params.setdefault("allow_writing_files", False)
        params.setdefault("thread_count", 1)
        estimator = CatBoostRegressor(**params)
        return _optional_preprocessing(estimator, preprocessing)
    raise AssertionError("unreachable model branch")


def _optional_preprocessing(
    estimator: BaseEstimator, preprocessing: Mapping[str, Any]
) -> BaseEstimator:
    imputation = preprocessing.get("imputation")
    imputer_strategy = None if imputation in (None, "none", False) else str(imputation)
    scaling = preprocessing.get("scaling")
    scale = scaling not in (None, "none", False)
    if imputer_strategy is None and not scale:
        return estimator
    return FoldPreprocessedRegressor(
        estimator, imputer_strategy=imputer_strategy, scale=scale
    )


def _fit_estimator_impl(
    estimator: BaseEstimator,
    X_train: Any,
    y_train: Sequence[float],
    eval_set: Optional[Sequence[Tuple[Any, Sequence[float]]]],
    fit_params: Optional[Mapping[str, Any]],
) -> BaseEstimator:
    kwargs: Dict[str, Any] = dict(fit_params or {})
    signature = inspect.signature(estimator.fit).parameters
    if eval_set is not None and "eval_set" in signature:
        kwargs.setdefault("eval_set", eval_set)
    early_stopping_rounds = kwargs.pop("early_stopping_rounds", None)
    module_name = estimator.__class__.__module__.lower()
    if early_stopping_rounds and eval_set is not None:
        if "lightgbm" in module_name and "callbacks" in signature:
            from lightgbm import early_stopping

            callbacks = list(kwargs.get("callbacks", []) or [])
            callbacks.append(early_stopping(int(early_stopping_rounds), verbose=False))
            kwargs["callbacks"] = callbacks
        elif "xgboost" in module_name:
            estimator.set_params(early_stopping_rounds=int(early_stopping_rounds))
        else:
            kwargs["early_stopping_rounds"] = int(early_stopping_rounds)
    if "verbose" in signature:
        kwargs.setdefault("verbose", False)
    accepts_arbitrary = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD for parameter in signature.values()
    )
    accepted = {
        key: value
        for key, value in kwargs.items()
        if accepts_arbitrary or key in signature
    }
    estimator.fit(X_train, np.asarray(y_train, dtype=float), **accepted)
    return estimator


def fit_estimator(
    estimator: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: Sequence[float],
    X_valid: Optional[pd.DataFrame] = None,
    y_valid: Optional[Sequence[float]] = None,
    fit_params: Optional[Mapping[str, Any]] = None,
) -> BaseEstimator:
    """Fit an estimator, supplying validation data only when its API accepts it."""

    eval_set = None
    if X_valid is not None and y_valid is not None:
        eval_set = [(X_valid, np.asarray(y_valid, dtype=float))]
    return _fit_estimator_impl(
        estimator,
        X_train,
        y_train,
        eval_set=eval_set,
        fit_params=fit_params,
    )


def feature_importance(
    estimator: BaseEstimator, feature_names: Sequence[str]
) -> Optional[pd.DataFrame]:
    """Extract comparable absolute feature importance where the model exposes it."""

    model = unwrap_estimator(estimator)
    values: Optional[np.ndarray] = None
    if hasattr(model, "feature_importances_"):
        values = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        values = np.abs(np.asarray(model.coef_, dtype=float).reshape(-1))
    if values is None or len(values) != len(feature_names):
        return None
    frame = pd.DataFrame({"feature": list(feature_names), "importance": values})
    total = float(frame["importance"].sum())
    frame["normalized_importance"] = frame["importance"] / total if total > 0 else 0.0
    return frame.sort_values("importance", ascending=False, ignore_index=True)


def unwrap_estimator(estimator: BaseEstimator) -> Any:
    """Return the innermost fitted model for wrapped estimators."""

    model: Any = estimator
    if isinstance(model, FoldPreprocessedRegressor):
        model = getattr(model, "estimator_", model.estimator)
    if isinstance(model, Pipeline):
        model = model.named_steps.get("model", model.steps[-1][1])
    return model


def best_iteration(estimator: BaseEstimator) -> Optional[int]:
    """Return the fitted boosting iteration count when a model exposes one."""

    model = unwrap_estimator(estimator)
    candidates = [
        getattr(model, "best_iteration_", None),
        getattr(model, "best_iteration", None),
    ]
    booster = getattr(model, "booster_", None)
    if booster is not None and hasattr(booster, "best_iteration"):
        candidates.append(getattr(booster, "best_iteration"))
    for candidate in candidates:
        if candidate is None:
            continue
        try:
            value = int(candidate)
        except (TypeError, ValueError):
            continue
        if value > 0:
            return value
    return None
