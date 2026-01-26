"""Unit tests for forecasting - pure functions."""

import math
import random

import pytest

from crypto_forecast.domain import forecasting
from crypto_forecast.domain.errors import ForecastingError, InsufficientDataError


class TestDriftForecast:
    """Tests for drift (random walk with drift) forecasting."""

    def test_positive_drift(self):
        # Steadily increasing prices
        prices = [100 * (1.001**i) for i in range(100)]
        result = forecasting.drift_forecast(prices, horizon=7)

        assert result.point_forecast > prices[-1]  # Should predict higher
        assert result.model_name == "drift"

    def test_negative_drift(self):
        # Steadily decreasing prices
        prices = [100 * (0.999**i) for i in range(100)]
        result = forecasting.drift_forecast(prices, horizon=7)

        assert result.point_forecast < prices[-1]  # Should predict lower

    def test_with_volatility_intervals(self):
        prices = [100 + random.gauss(0, 5) for _ in range(100)]
        result = forecasting.drift_forecast(prices, horizon=7, vol_for_intervals=0.02)

        assert result.lower_bound is not None
        assert result.upper_bound is not None
        assert result.lower_bound < result.point_forecast < result.upper_bound

    def test_without_volatility_intervals(self):
        prices = [100 + i * 0.1 for i in range(100)]
        result = forecasting.drift_forecast(prices, horizon=7, vol_for_intervals=None)

        assert result.lower_bound is None
        assert result.upper_bound is None

    def test_insufficient_data(self):
        prices = [100, 101, 102]
        with pytest.raises(InsufficientDataError):
            forecasting.drift_forecast(prices, horizon=7)

    def test_longer_horizon_wider_range(self):
        prices = [100 + random.gauss(0, 2) for _ in range(100)]
        vol = 0.02

        result_7 = forecasting.drift_forecast(prices, horizon=7, vol_for_intervals=vol)
        result_30 = forecasting.drift_forecast(prices, horizon=30, vol_for_intervals=vol)

        # Longer horizon should have wider intervals
        range_7 = result_7.upper_bound - result_7.lower_bound
        range_30 = result_30.upper_bound - result_30.lower_bound
        assert range_30 > range_7


class TestETSForecast:
    """Tests for ETS (Exponential Smoothing) forecasting."""

    def test_basic_ets(self):
        # Generate trending data
        prices = [100 + i * 0.5 + random.gauss(0, 2) for i in range(100)]
        result = forecasting.ets_forecast(prices, horizon=7)

        assert result.point_forecast > 0
        assert result.model_name == "ets"
        assert result.lower_bound is not None
        assert result.upper_bound is not None

    def test_insufficient_data(self):
        prices = [100 + i for i in range(20)]
        with pytest.raises(InsufficientDataError):
            forecasting.ets_forecast(prices, horizon=7)


class TestARIMAForecast:
    """Tests for ARIMA forecasting."""

    def test_basic_arima(self):
        # Generate data with some autocorrelation
        prices = []
        price = 100
        for i in range(100):
            price = price + random.gauss(0.1, 1)
            prices.append(max(price, 1))

        result = forecasting.arima_forecast(prices, horizon=7)

        assert result.point_forecast > 0
        assert "arima" in result.model_name
        assert result.lower_bound is not None
        assert result.upper_bound is not None

    def test_insufficient_data(self):
        prices = [100 + i for i in range(30)]
        with pytest.raises(InsufficientDataError):
            forecasting.arima_forecast(prices, horizon=7)


class TestAutoForecast:
    """Tests for automatic model selection."""

    def test_auto_with_enough_data(self):
        # Generate enough data for ARIMA
        prices = []
        price = 100
        for i in range(150):
            price = price + random.gauss(0.05, 0.5)
            prices.append(max(price, 1))

        result = forecasting.auto_forecast(prices, horizon=7, model_preference="auto")

        assert result.point_forecast > 0
        # Should use arima or ets, not drift
        assert result.model_name != "drift" or "arima" in result.model_name or "ets" in result.model_name

    def test_auto_with_little_data(self):
        # Only enough data for drift
        prices = [100 + random.gauss(0, 2) for _ in range(15)]
        result = forecasting.auto_forecast(prices, horizon=7)

        assert result.point_forecast > 0
        assert result.model_name == "drift"

    def test_model_preference_ets(self):
        prices = [100 + i * 0.5 + random.gauss(0, 1) for i in range(100)]
        result = forecasting.auto_forecast(prices, horizon=7, model_preference="ets")

        assert result.model_name in ["ets", "drift"]

    def test_model_preference_arima(self):
        prices = [100 + i * 0.1 + random.gauss(0, 0.5) for i in range(100)]
        result = forecasting.auto_forecast(prices, horizon=7, model_preference="arima")

        assert "arima" in result.model_name or result.model_name == "drift"


class TestWalkForwardBacktest:
    """Tests for walk-forward backtesting."""

    def test_backtest_with_enough_data(self):
        # Need at least test_window + horizon + 60 data points
        prices = [100 + i * 0.1 + random.gauss(0, 1) for i in range(200)]

        result = forecasting.walk_forward_backtest(
            prices, horizon=7, test_window=60, model_type="drift"
        )

        assert result is not None
        assert result.mae >= 0
        assert result.mape >= 0

    def test_backtest_insufficient_data(self):
        prices = [100 + i for i in range(50)]

        result = forecasting.walk_forward_backtest(
            prices, horizon=7, test_window=60, model_type="drift"
        )

        assert result is None

    def test_backtest_mape_reasonable(self):
        # With predictable data, MAPE should be reasonable
        prices = [100 + i * 0.5 for i in range(200)]

        result = forecasting.walk_forward_backtest(
            prices, horizon=7, test_window=60, model_type="drift"
        )

        assert result is not None
        # For linear data, drift should be fairly accurate
        assert result.mape < 0.5  # Less than 50% error
