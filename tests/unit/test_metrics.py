"""Unit tests for domain metrics - pure functions."""

import math

import pytest

from crypto_forecast.domain import metrics


class TestLogReturns:
    """Tests for log returns calculation."""

    def test_simple_returns(self):
        prices = [100, 110, 121]
        returns = metrics.log_returns(prices)
        assert len(returns) == 2
        assert abs(returns[0] - math.log(1.1)) < 1e-10
        assert abs(returns[1] - math.log(1.1)) < 1e-10

    def test_empty_prices(self):
        assert metrics.log_returns([]) == []

    def test_single_price(self):
        assert metrics.log_returns([100]) == []

    def test_decreasing_prices(self):
        prices = [100, 90, 81]
        returns = metrics.log_returns(prices)
        assert len(returns) == 2
        assert returns[0] < 0
        assert returns[1] < 0


class TestMean:
    """Tests for mean calculation."""

    def test_simple_mean(self):
        assert metrics.mean([1, 2, 3, 4, 5]) == 3.0

    def test_empty(self):
        assert metrics.mean([]) == 0.0

    def test_single_value(self):
        assert metrics.mean([42]) == 42.0


class TestStd:
    """Tests for standard deviation calculation."""

    def test_simple_std(self):
        values = [2, 4, 4, 4, 5, 5, 7, 9]
        std_val = metrics.std(values)
        # Sample std with ddof=1: ~2.138
        assert abs(std_val - 2.138) < 0.01

    def test_empty(self):
        assert metrics.std([]) == 0.0

    def test_single_value(self):
        assert metrics.std([42]) == 0.0


class TestVolatilityAnnualized:
    """Tests for annualized volatility."""

    def test_zero_volatility(self):
        returns = [0.01, 0.01, 0.01, 0.01]  # Constant returns
        vol = metrics.volatility_annualized(returns)
        assert vol == 0.0

    def test_positive_volatility(self):
        returns = [0.01, -0.02, 0.03, -0.01, 0.02]
        vol = metrics.volatility_annualized(returns)
        assert vol > 0

    def test_insufficient_data(self):
        assert metrics.volatility_annualized([0.01]) == 0.0


class TestSMA:
    """Tests for Simple Moving Average."""

    def test_simple_sma(self):
        prices = [1, 2, 3, 4, 5]
        assert metrics.sma(prices, 3) == 4.0  # (3+4+5)/3

    def test_insufficient_data(self):
        prices = [1, 2]
        assert metrics.sma(prices, 5) is None

    def test_exact_length(self):
        prices = [10, 20, 30]
        assert metrics.sma(prices, 3) == 20.0


class TestEMA:
    """Tests for Exponential Moving Average."""

    def test_simple_ema(self):
        prices = [10, 11, 12, 13, 14, 15]
        ema_val = metrics.ema(prices, 3)
        assert ema_val is not None
        assert 13 < ema_val < 15  # Should be weighted towards recent

    def test_insufficient_data(self):
        prices = [1, 2]
        assert metrics.ema(prices, 5) is None

    def test_ema_weights_recent(self):
        # EMA should be closer to recent values
        prices = [10, 10, 10, 10, 20]
        ema_val = metrics.ema(prices, 3)
        assert ema_val is not None
        assert ema_val > 10  # Weighted toward 20


class TestRSI:
    """Tests for Relative Strength Index."""

    def test_rsi_overbought(self):
        # Strongly upward trending prices
        prices = list(range(100, 120))
        rsi_val = metrics.rsi(prices, 14)
        assert rsi_val is not None
        assert rsi_val > 70  # Overbought territory

    def test_rsi_oversold(self):
        # Strongly downward trending prices
        prices = list(range(120, 100, -1))
        rsi_val = metrics.rsi(prices, 14)
        assert rsi_val is not None
        assert rsi_val < 30  # Oversold territory

    def test_rsi_neutral(self):
        # Oscillating prices
        prices = [100, 101, 100, 101, 100, 101, 100, 101, 100, 101, 100, 101, 100, 101, 100, 101]
        rsi_val = metrics.rsi(prices, 14)
        assert rsi_val is not None
        assert 40 < rsi_val < 60  # Near neutral

    def test_rsi_insufficient_data(self):
        prices = [100, 101, 102]
        assert metrics.rsi(prices, 14) is None


class TestMaxDrawdown:
    """Tests for maximum drawdown calculation."""

    def test_no_drawdown(self):
        prices = [100, 110, 120, 130]  # Always increasing
        assert metrics.max_drawdown(prices) == 0.0

    def test_simple_drawdown(self):
        prices = [100, 110, 90, 95]  # Peak at 110, trough at 90
        dd = metrics.max_drawdown(prices)
        expected = (110 - 90) / 110
        assert abs(dd - expected) < 1e-10

    def test_multiple_drawdowns(self):
        prices = [100, 120, 100, 140, 100]  # Multiple drawdowns
        dd = metrics.max_drawdown(prices)
        # Max drawdown is from 140 to 100 = 28.57%
        expected = (140 - 100) / 140
        assert abs(dd - expected) < 1e-10

    def test_insufficient_data(self):
        assert metrics.max_drawdown([100]) == 0.0


class TestCumulativeReturn:
    """Tests for cumulative return calculation."""

    def test_positive_return(self):
        # cumulative_return(prices, 4) compares prices[-4] to prices[-1]
        # With prices = [100, 105, 110, 115, 120], prices[-4] = 105, prices[-1] = 120
        # Return = (120 - 105) / 105 ≈ 0.1429
        prices = [100, 105, 110, 115, 120]
        ret = metrics.cumulative_return(prices, 4)
        assert ret is not None
        expected = (120 - 105) / 105  # ~14.29%
        assert abs(ret - expected) < 1e-10

    def test_negative_return(self):
        # cumulative_return(prices, 4) compares prices[-4] to prices[-1]
        # With prices = [100, 95, 90, 85, 80], prices[-4] = 95, prices[-1] = 80
        # Return = (80 - 95) / 95 ≈ -0.1579
        prices = [100, 95, 90, 85, 80]
        ret = metrics.cumulative_return(prices, 4)
        assert ret is not None
        expected = (80 - 95) / 95  # ~-15.79%
        assert abs(ret - expected) < 1e-10

    def test_insufficient_data(self):
        prices = [100, 110]
        assert metrics.cumulative_return(prices, 5) is None


class TestCalculateAllMetrics:
    """Tests for the complete metrics calculation."""

    def test_all_metrics_calculated(self):
        # Generate enough data for all metrics
        prices = [100 + i * 0.1 + (i % 5) for i in range(400)]
        result = metrics.calculate_all_metrics(prices)

        assert "last_price" in result
        assert "log_return_mean" in result
        assert "vol_annualized" in result
        assert "sma_7" in result
        assert "sma_30" in result
        assert "ema_12" in result
        assert "ema_26" in result
        assert "rsi_14" in result
        assert "max_drawdown" in result
        assert "cum_return_30d" in result
        assert "cum_return_90d" in result
        assert "cum_return_365d" in result

        assert result["last_price"] == prices[-1]
        assert result["sma_7"] is not None
        assert result["sma_30"] is not None
