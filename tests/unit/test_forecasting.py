"""Unit tests for forecasting - pure domain functions and infrastructure adapter."""

import math
import random

import pytest

from crypto_forecast.domain import forecasting
from crypto_forecast.domain.errors import InsufficientDataError
from crypto_forecast.infrastructure.forecasting import StatsmodelsAdapter


class TestLogPrices:
    """Tests for log price conversion."""

    def test_basic_conversion(self):
        prices = [100, 200, 300]
        log_p = forecasting.log_prices(prices)
        assert len(log_p) == 3
        assert abs(log_p[0] - math.log(100)) < 1e-10
        assert abs(log_p[1] - math.log(200)) < 1e-10

    def test_skips_non_positive(self):
        prices = [100, 0, -50, 200]
        log_p = forecasting.log_prices(prices)
        assert len(log_p) == 2  # Only 100 and 200


class TestExpPrice:
    """Tests for exp price conversion."""

    def test_roundtrip(self):
        price = 12345.67
        log_p = math.log(price)
        recovered = forecasting.exp_price(log_p)
        assert abs(recovered - price) < 1e-10


class TestCalculateDrift:
    """Tests for drift calculation."""

    def test_positive_drift(self):
        # Increasing log prices
        log_prices = [math.log(100 * (1.01**i)) for i in range(50)]
        drift = forecasting.calculate_drift(log_prices)
        assert drift > 0

    def test_negative_drift(self):
        # Decreasing log prices
        log_prices = [math.log(100 * (0.99**i)) for i in range(50)]
        drift = forecasting.calculate_drift(log_prices)
        assert drift < 0

    def test_insufficient_data(self):
        with pytest.raises(InsufficientDataError):
            forecasting.calculate_drift([1.0])


class TestCalculateVolatility:
    """Tests for volatility calculation."""

    def test_zero_volatility(self):
        # Constant prices have zero volatility in log returns
        log_prices = [math.log(100) for _ in range(10)]
        vol = forecasting.calculate_volatility(log_prices)
        assert vol is not None
        assert vol == 0.0

    def test_positive_volatility(self):
        log_prices = [math.log(100 + random.gauss(0, 5)) for _ in range(100)]
        vol = forecasting.calculate_volatility(log_prices)
        assert vol is not None
        assert vol > 0

    def test_insufficient_data(self):
        vol = forecasting.calculate_volatility([1.0])
        assert vol is None


class TestDriftPointForecast:
    """Tests for drift point forecast."""

    def test_positive_drift_increases_price(self):
        last_log = math.log(100)
        drift = 0.01  # 1% daily return
        forecast = forecasting.drift_point_forecast(last_log, drift, horizon=7)
        # After 7 days with 1% drift: exp(log(100) + 7 * 0.01) = 100 * e^0.07
        expected = 100 * math.exp(0.07)
        assert abs(forecast - expected) < 1e-10

    def test_negative_drift_decreases_price(self):
        last_log = math.log(100)
        drift = -0.01
        forecast = forecasting.drift_point_forecast(last_log, drift, horizon=7)
        assert forecast < 100


class TestDriftPredictionIntervals:
    """Tests for drift prediction intervals."""

    def test_intervals_symmetric_around_forecast(self):
        last_log = math.log(100)
        drift = 0.01
        vol = 0.02

        lower, upper = forecasting.drift_prediction_intervals(
            last_log, drift, horizon=7, volatility=vol
        )

        point = forecasting.drift_point_forecast(last_log, drift, horizon=7)
        # Lower and upper should bracket the point forecast
        assert lower < point < upper

    def test_longer_horizon_wider_intervals(self):
        last_log = math.log(100)
        drift = 0.01
        vol = 0.02

        lower_7, upper_7 = forecasting.drift_prediction_intervals(
            last_log, drift, horizon=7, volatility=vol
        )
        lower_30, upper_30 = forecasting.drift_prediction_intervals(
            last_log, drift, horizon=30, volatility=vol
        )

        range_7 = upper_7 - lower_7
        range_30 = upper_30 - lower_30
        assert range_30 > range_7


class TestStatsmodelsAdapterETS:
    """Tests for ETS forecasting via StatsmodelsAdapter."""

    def test_basic_ets(self):
        adapter = StatsmodelsAdapter()
        prices = [100 + i * 0.5 + random.gauss(0, 2) for i in range(100)]
        result = adapter.ets_forecast(prices, horizon=7)

        assert result.point_forecast > 0
        assert result.model_name == "ets"
        assert result.lower_bound is not None
        assert result.upper_bound is not None

    def test_insufficient_data(self):
        adapter = StatsmodelsAdapter()
        prices = [100 + i for i in range(20)]
        with pytest.raises(InsufficientDataError):
            adapter.ets_forecast(prices, horizon=7)


class TestStatsmodelsAdapterARIMA:
    """Tests for ARIMA forecasting via StatsmodelsAdapter."""

    def test_basic_arima(self):
        adapter = StatsmodelsAdapter()
        prices = []
        price = 100
        for i in range(100):
            price = price + random.gauss(0.1, 1)
            prices.append(max(price, 1))

        result = adapter.arima_forecast(prices, horizon=7)

        assert result.point_forecast > 0
        assert "arima" in result.model_name
        assert result.lower_bound is not None
        assert result.upper_bound is not None

    def test_insufficient_data(self):
        adapter = StatsmodelsAdapter()
        prices = [100 + i for i in range(30)]
        with pytest.raises(InsufficientDataError):
            adapter.arima_forecast(prices, horizon=7)


class TestStatsmodelsAdapterAuto:
    """Tests for automatic model selection via StatsmodelsAdapter."""

    def test_auto_with_enough_data(self):
        adapter = StatsmodelsAdapter()
        prices = []
        price = 100
        for i in range(150):
            price = price + random.gauss(0.05, 0.5)
            prices.append(max(price, 1))

        result = adapter.auto_forecast(prices, horizon=7, model_preference="auto")

        assert result.point_forecast > 0
        # Should use arima or ets, not drift
        assert result.model_name != "drift" or "arima" in result.model_name or "ets" in result.model_name

    def test_auto_with_little_data(self):
        adapter = StatsmodelsAdapter()
        prices = [100 + random.gauss(0, 2) for _ in range(15)]
        result = adapter.auto_forecast(prices, horizon=7)

        assert result.point_forecast > 0
        assert result.model_name == "drift"

    def test_model_preference_ets(self):
        adapter = StatsmodelsAdapter()
        prices = [100 + i * 0.5 + random.gauss(0, 1) for i in range(100)]
        result = adapter.auto_forecast(prices, horizon=7, model_preference="ets")

        assert result.model_name in ["ets", "drift"]

    def test_model_preference_arima(self):
        adapter = StatsmodelsAdapter()
        prices = [100 + i * 0.1 + random.gauss(0, 0.5) for i in range(100)]
        result = adapter.auto_forecast(prices, horizon=7, model_preference="arima")

        assert "arima" in result.model_name or result.model_name == "drift"


class TestStatsmodelsAdapterBacktest:
    """Tests for walk-forward backtesting via StatsmodelsAdapter."""

    def test_backtest_with_enough_data(self):
        adapter = StatsmodelsAdapter()
        prices = [100 + i * 0.1 + random.gauss(0, 1) for i in range(200)]

        result = adapter.walk_forward_backtest(
            prices, horizon=7, test_window=60, model_type="drift"
        )

        assert result is not None
        assert result.mae >= 0
        assert result.mape >= 0

    def test_backtest_insufficient_data(self):
        adapter = StatsmodelsAdapter()
        prices = [100 + i for i in range(50)]

        result = adapter.walk_forward_backtest(
            prices, horizon=7, test_window=60, model_type="drift"
        )

        assert result is None

    def test_backtest_mape_reasonable(self):
        adapter = StatsmodelsAdapter()
        prices = [100 + i * 0.5 for i in range(200)]

        result = adapter.walk_forward_backtest(
            prices, horizon=7, test_window=60, model_type="drift"
        )

        assert result is not None
        assert result.mape < 0.5  # Less than 50% error
