"""Domain service for forecast model selection and strategy.

This service encapsulates the business rules for:
- Which forecasting model to use based on available data
- Minimum data requirements for each model type
- Fallback chain when primary models fail

This is pure domain logic with no framework dependencies.
"""

from dataclasses import dataclass
from enum import Enum
from typing import Literal, Sequence


class ModelType(str, Enum):
    """Available forecasting model types."""

    ML = "ml"
    ETS = "ets"
    ARIMA = "arima"
    DRIFT = "drift"
    AUTO = "auto"


@dataclass(frozen=True)
class ModelRequirements:
    """Data requirements for a forecasting model."""

    min_data_points: int
    description: str


@dataclass
class ForecastStrategy:
    """Result of strategy selection."""

    primary_model: ModelType
    fallback_chain: list[ModelType]
    can_use_ml: bool
    can_use_ets: bool
    can_use_arima: bool
    reason: str


# Minimum data requirements for each model
MODEL_REQUIREMENTS: dict[ModelType, ModelRequirements] = {
    ModelType.ML: ModelRequirements(
        min_data_points=200,
        description="LightGBM quantile regression requires sufficient training data",
    ),
    ModelType.ARIMA: ModelRequirements(
        min_data_points=60,
        description="ARIMA needs enough data for order selection",
    ),
    ModelType.ETS: ModelRequirements(
        min_data_points=30,
        description="Exponential smoothing needs trend estimation",
    ),
    ModelType.DRIFT: ModelRequirements(
        min_data_points=10,
        description="Drift only needs enough data for mean return",
    ),
}


class ForecastStrategyService:
    """Domain service for forecast model selection.

    Encapsulates business rules for choosing the appropriate
    forecasting model based on data characteristics.
    """

    def get_model_requirements(self, model: ModelType) -> ModelRequirements:
        """Get data requirements for a specific model.

        Args:
            model: The model type

        Returns:
            ModelRequirements for the model
        """
        return MODEL_REQUIREMENTS.get(
            model,
            ModelRequirements(min_data_points=10, description="Default requirements"),
        )

    def can_use_model(self, model: ModelType, data_points: int) -> bool:
        """Check if a model can be used with the available data.

        Args:
            model: The model type to check
            data_points: Number of available data points

        Returns:
            True if the model can be used
        """
        requirements = self.get_model_requirements(model)
        return data_points >= requirements.min_data_points

    def select_strategy(
        self,
        data_points: int,
        requested_model: Literal["ml", "ets", "arima", "auto", "drift"],
        horizon: int = 7,
        lags: int = 30,
        backtest_days: int = 60,
    ) -> ForecastStrategy:
        """Select the forecasting strategy based on data and request.

        Business rules:
        1. If specific model requested, try it with fallbacks
        2. For 'auto', try ML -> ARIMA -> ETS -> drift
        3. ML requires extra data for features and backtesting
        4. Always include drift as final fallback

        Args:
            data_points: Number of available price points
            requested_model: User's requested model type
            horizon: Forecast horizon in days
            lags: Number of lag features for ML
            backtest_days: Days reserved for backtesting

        Returns:
            ForecastStrategy with primary model and fallback chain
        """
        # Calculate effective ML requirement (needs room for features + backtest)
        ml_min = lags + horizon + 90 + backtest_days

        can_ml = data_points >= ml_min
        can_arima = self.can_use_model(ModelType.ARIMA, data_points)
        can_ets = self.can_use_model(ModelType.ETS, data_points)
        can_drift = self.can_use_model(ModelType.DRIFT, data_points)

        # Build fallback chain based on what's available
        available_models: list[ModelType] = []
        if can_ml:
            available_models.append(ModelType.ML)
        if can_arima:
            available_models.append(ModelType.ARIMA)
        if can_ets:
            available_models.append(ModelType.ETS)
        if can_drift:
            available_models.append(ModelType.DRIFT)

        # Determine primary model and chain
        if requested_model == "auto":
            return self._auto_strategy(
                available_models, can_ml, can_ets, can_arima, data_points, ml_min
            )
        elif requested_model == "ml":
            return self._ml_strategy(
                available_models, can_ml, can_ets, can_arima, data_points, ml_min
            )
        elif requested_model == "arima":
            return self._arima_strategy(
                available_models, can_ml, can_ets, can_arima, data_points
            )
        elif requested_model == "ets":
            return self._ets_strategy(
                available_models, can_ml, can_ets, can_arima, data_points
            )
        else:  # drift
            return self._drift_strategy(
                available_models, can_ml, can_ets, can_arima, data_points
            )

    def _auto_strategy(
        self,
        available: list[ModelType],
        can_ml: bool,
        can_ets: bool,
        can_arima: bool,
        data_points: int,
        ml_min: int,
    ) -> ForecastStrategy:
        """Auto strategy: ML -> ARIMA -> ETS -> drift."""
        if can_ml:
            return ForecastStrategy(
                primary_model=ModelType.ML,
                fallback_chain=[m for m in available if m != ModelType.ML],
                can_use_ml=can_ml,
                can_use_ets=can_ets,
                can_use_arima=can_arima,
                reason=f"Auto selected ML ({data_points} points >= {ml_min} required)",
            )
        elif can_arima:
            return ForecastStrategy(
                primary_model=ModelType.ARIMA,
                fallback_chain=[m for m in available if m != ModelType.ARIMA],
                can_use_ml=can_ml,
                can_use_ets=can_ets,
                can_use_arima=can_arima,
                reason=f"Auto selected ARIMA (insufficient data for ML: {data_points} < {ml_min})",
            )
        elif can_ets:
            return ForecastStrategy(
                primary_model=ModelType.ETS,
                fallback_chain=[m for m in available if m != ModelType.ETS],
                can_use_ml=can_ml,
                can_use_ets=can_ets,
                can_use_arima=can_arima,
                reason=f"Auto selected ETS (insufficient data for ARIMA)",
            )
        else:
            return ForecastStrategy(
                primary_model=ModelType.DRIFT,
                fallback_chain=[],
                can_use_ml=can_ml,
                can_use_ets=can_ets,
                can_use_arima=can_arima,
                reason=f"Auto selected drift (only {data_points} points available)",
            )

    def _ml_strategy(
        self,
        available: list[ModelType],
        can_ml: bool,
        can_ets: bool,
        can_arima: bool,
        data_points: int,
        ml_min: int,
    ) -> ForecastStrategy:
        """ML-first strategy with fallbacks."""
        fallback = [m for m in available if m != ModelType.ML]
        if can_ml:
            return ForecastStrategy(
                primary_model=ModelType.ML,
                fallback_chain=fallback,
                can_use_ml=can_ml,
                can_use_ets=can_ets,
                can_use_arima=can_arima,
                reason=f"ML requested and available ({data_points} >= {ml_min})",
            )
        else:
            # ML requested but not available, fall back to best available
            primary = fallback[0] if fallback else ModelType.DRIFT
            return ForecastStrategy(
                primary_model=primary,
                fallback_chain=fallback[1:] if len(fallback) > 1 else [],
                can_use_ml=can_ml,
                can_use_ets=can_ets,
                can_use_arima=can_arima,
                reason=f"ML requested but insufficient data ({data_points} < {ml_min}), using {primary.value}",
            )

    def _arima_strategy(
        self,
        available: list[ModelType],
        can_ml: bool,
        can_ets: bool,
        can_arima: bool,
        data_points: int,
    ) -> ForecastStrategy:
        """ARIMA-first strategy."""
        fallback = [m for m in available if m not in (ModelType.ML, ModelType.ARIMA)]
        if can_arima:
            return ForecastStrategy(
                primary_model=ModelType.ARIMA,
                fallback_chain=fallback,
                can_use_ml=can_ml,
                can_use_ets=can_ets,
                can_use_arima=can_arima,
                reason=f"ARIMA requested and available ({data_points} >= 60)",
            )
        else:
            primary = fallback[0] if fallback else ModelType.DRIFT
            return ForecastStrategy(
                primary_model=primary,
                fallback_chain=fallback[1:] if len(fallback) > 1 else [],
                can_use_ml=can_ml,
                can_use_ets=can_ets,
                can_use_arima=can_arima,
                reason=f"ARIMA requested but insufficient data, using {primary.value}",
            )

    def _ets_strategy(
        self,
        available: list[ModelType],
        can_ml: bool,
        can_ets: bool,
        can_arima: bool,
        data_points: int,
    ) -> ForecastStrategy:
        """ETS-first strategy."""
        fallback = [ModelType.DRIFT] if ModelType.DRIFT in available else []
        if can_ets:
            return ForecastStrategy(
                primary_model=ModelType.ETS,
                fallback_chain=fallback,
                can_use_ml=can_ml,
                can_use_ets=can_ets,
                can_use_arima=can_arima,
                reason=f"ETS requested and available ({data_points} >= 30)",
            )
        else:
            return ForecastStrategy(
                primary_model=ModelType.DRIFT,
                fallback_chain=[],
                can_use_ml=can_ml,
                can_use_ets=can_ets,
                can_use_arima=can_arima,
                reason=f"ETS requested but insufficient data, using drift",
            )

    def _drift_strategy(
        self,
        available: list[ModelType],
        can_ml: bool,
        can_ets: bool,
        can_arima: bool,
        data_points: int,
    ) -> ForecastStrategy:
        """Drift-only strategy."""
        return ForecastStrategy(
            primary_model=ModelType.DRIFT,
            fallback_chain=[],
            can_use_ml=can_ml,
            can_use_ets=can_ets,
            can_use_arima=can_arima,
            reason=f"Drift requested ({data_points} points)",
        )

    def get_fallback_order(self) -> list[ModelType]:
        """Get the default fallback order for models.

        Returns:
            List of models from most sophisticated to simplest
        """
        return [ModelType.ML, ModelType.ARIMA, ModelType.ETS, ModelType.DRIFT]
