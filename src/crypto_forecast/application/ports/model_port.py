"""Port for ML model operations - isolates LightGBM from domain."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any


@dataclass
class MLParams:
    """Parameters for ML model training."""

    lags: int = 30
    last_n_days_train: int = 365
    backtest_days: int = 60
    quantiles: list[float] | None = None
    num_threads: int = 4
    n_estimators: int = 500
    learning_rate: float = 0.05
    max_depth: int = 6
    num_leaves: int = 31
    min_data_in_leaf: int = 20
    seed: int = 42

    def __post_init__(self):
        if self.quantiles is None:
            self.quantiles = [0.1, 0.5, 0.9]


@dataclass
class ModelBundle:
    """Bundle of trained quantile models.

    This is an opaque object - the domain doesn't know its internals.
    """

    models: dict[float, Any]  # quantile -> model
    feature_names: list[str]
    horizon: int
    params: MLParams


@dataclass
class QuantilePrediction:
    """Quantile predictions for log returns."""

    predictions: dict[float, float]  # quantile -> predicted log return


class ModelPort(ABC):
    """Interface for ML model operations.

    This port isolates the ML framework (LightGBM) from the domain.
    """

    @abstractmethod
    def train_quantile_models(
        self,
        X_train: Any,  # np.ndarray
        y_train: Any,  # np.ndarray
        quantiles: list[float],
        params: MLParams,
    ) -> ModelBundle:
        """Train quantile regression models.

        Args:
            X_train: Training features (n_samples, n_features)
            y_train: Training targets (n_samples,)
            quantiles: List of quantiles to predict (e.g., [0.1, 0.5, 0.9])
            params: Training parameters

        Returns:
            ModelBundle containing trained models
        """
        pass

    @abstractmethod
    def predict_quantiles(
        self,
        model_bundle: ModelBundle,
        X_pred: Any,  # np.ndarray
    ) -> QuantilePrediction:
        """Predict quantiles using trained models.

        Args:
            model_bundle: Bundle of trained models
            X_pred: Features for prediction (n_samples, n_features)

        Returns:
            QuantilePrediction with predictions for each quantile
        """
        pass

    @abstractmethod
    def get_model_hash(
        self,
        params: MLParams,
        feature_names: list[str],
        horizon: int,
    ) -> str:
        """Get a hash for model caching.

        Args:
            params: Model parameters
            feature_names: Feature names
            horizon: Forecast horizon

        Returns:
            Hash string for cache key
        """
        pass
