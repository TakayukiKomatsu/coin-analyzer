"""Port for time series forecasting algorithms."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Literal, Sequence

from crypto_forecast.domain.entities import BacktestResult


@dataclass
class ForecastResult:
    """Result from a forecasting model."""

    point_forecast: float  # p50 prediction
    lower_bound: float | None  # p10
    upper_bound: float | None  # p90
    model_name: str


class ForecastingPort(ABC):
    """Interface for time series forecasting algorithms.

    Implementations may use statsmodels, prophet, or other libraries.
    The port abstracts the forecasting logic from the domain layer.
    """

    @abstractmethod
    def ets_forecast(
        self,
        prices: Sequence[float],
        horizon: int,
    ) -> ForecastResult:
        """Exponential smoothing forecast.

        Args:
            prices: Historical prices (oldest first)
            horizon: Forecast horizon in days

        Returns:
            ForecastResult with point forecast and prediction intervals

        Raises:
            InsufficientDataError: If not enough data points
            ForecastingError: If model fitting fails
        """
        pass

    @abstractmethod
    def arima_forecast(
        self,
        prices: Sequence[float],
        horizon: int,
        max_p: int = 3,
        max_d: int = 1,
        max_q: int = 3,
    ) -> ForecastResult:
        """ARIMA forecast with order selection.

        Args:
            prices: Historical prices (oldest first)
            horizon: Forecast horizon in days
            max_p: Maximum AR order
            max_d: Maximum differencing order
            max_q: Maximum MA order

        Returns:
            ForecastResult with point forecast and prediction intervals

        Raises:
            InsufficientDataError: If not enough data points
            ForecastingError: If model fitting fails
        """
        pass

    @abstractmethod
    def auto_forecast(
        self,
        prices: Sequence[float],
        horizon: int,
        model_preference: Literal["ets", "arima", "auto"] = "auto",
    ) -> ForecastResult:
        """Automatically select and run the best forecasting model.

        Args:
            prices: Historical prices (oldest first)
            horizon: Forecast horizon in days
            model_preference: Preferred model type

        Returns:
            ForecastResult from the best available model

        Raises:
            ForecastingError: If all models fail
        """
        pass

    @abstractmethod
    def walk_forward_backtest(
        self,
        prices: Sequence[float],
        horizon: int,
        test_window: int = 60,
        model_type: Literal["ets", "arima", "auto", "drift"] = "auto",
    ) -> BacktestResult | None:
        """Walk-forward backtest to evaluate forecast accuracy.

        Args:
            prices: Full price series (oldest first)
            horizon: Forecast horizon to test
            test_window: Number of days to use for testing
            model_type: Model to evaluate

        Returns:
            BacktestResult with MAE and MAPE, or None if insufficient data
        """
        pass
