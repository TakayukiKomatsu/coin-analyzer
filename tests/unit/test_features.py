"""Unit tests for feature engineering - pure functions."""

from datetime import date, timedelta

import numpy as np
import pytest

from crypto_forecast.domain import features


class TestLogReturnsArray:
    """Tests for log returns calculation."""

    def test_basic_returns(self):
        prices = np.array([100.0, 110.0, 121.0])
        returns = features.log_returns_array(prices)
        assert len(returns) == 2
        assert abs(returns[0] - np.log(1.1)) < 1e-10
        assert abs(returns[1] - np.log(1.1)) < 1e-10

    def test_single_price(self):
        prices = np.array([100.0])
        returns = features.log_returns_array(prices)
        assert len(returns) == 0


class TestRollingMean:
    """Tests for rolling mean calculation."""

    def test_basic_rolling_mean(self):
        arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = features.rolling_mean(arr, 3)
        assert np.isnan(result[0])
        assert np.isnan(result[1])
        assert abs(result[2] - 2.0) < 1e-10  # (1+2+3)/3
        assert abs(result[3] - 3.0) < 1e-10  # (2+3+4)/3
        assert abs(result[4] - 4.0) < 1e-10  # (3+4+5)/3


class TestRollingStd:
    """Tests for rolling standard deviation."""

    def test_basic_rolling_std(self):
        arr = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        result = features.rolling_std(arr, 3)
        assert np.isnan(result[0])
        assert np.isnan(result[1])
        assert result[2] > 0  # Should have positive std


class TestCalculateRSIArray:
    """Tests for RSI calculation."""

    def test_uptrend_rsi(self):
        # Steadily increasing prices
        prices = np.array([100 + i for i in range(20)], dtype=np.float64)
        rsi = features.calculate_rsi_array(prices, 14)
        # RSI should be high for uptrend
        assert rsi[-1] > 70

    def test_downtrend_rsi(self):
        # Steadily decreasing prices
        prices = np.array([100 - i for i in range(20)], dtype=np.float64)
        rsi = features.calculate_rsi_array(prices, 14)
        # RSI should be low for downtrend
        assert rsi[-1] < 30

    def test_insufficient_data(self):
        prices = np.array([100.0, 101.0, 102.0])
        rsi = features.calculate_rsi_array(prices, 14)
        assert all(np.isnan(rsi))


class TestBuildFeatures:
    """Tests for supervised dataset building."""

    def test_basic_feature_building(self):
        n_days = 200
        prices = [100 + i * 0.5 + np.random.randn() for i in range(n_days)]
        dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(n_days)]

        dataset = features.build_features(prices, dates, horizon=7, lags=30)

        # Check shapes
        assert dataset.X.shape[0] == dataset.y.shape[0]
        assert dataset.X.shape[0] == len(dataset.dates)
        assert len(dataset.feature_names) == dataset.X.shape[1]

        # Check no NaN in output
        assert not np.any(np.isnan(dataset.X))
        assert not np.any(np.isnan(dataset.y))

    def test_feature_names_match_columns(self):
        n_days = 200
        prices = [100 + i * 0.1 for i in range(n_days)]
        dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(n_days)]

        dataset = features.build_features(prices, dates, horizon=7, lags=30)

        # Check expected features
        assert "lag_1" in dataset.feature_names
        assert "lag_30" in dataset.feature_names
        assert "roll_mean_7" in dataset.feature_names
        assert "roll_mean_30" in dataset.feature_names
        assert "rsi_14" in dataset.feature_names
        assert "momentum_7" in dataset.feature_names
        assert "drawdown_90" in dataset.feature_names

        # Number of features: 30 lags + 9 other = 39
        expected_n_features = 30 + 9
        assert len(dataset.feature_names) == expected_n_features

    def test_causality_no_lookahead(self):
        """Ensure features only use past data."""
        n_days = 200
        prices = [100 + i * 0.1 for i in range(n_days)]
        dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(n_days)]

        dataset = features.build_features(prices, dates, horizon=7, lags=30)

        # The last sample's date should be before the end of the series minus horizon
        last_sample_date = dataset.dates[-1]
        # Target for this date would be prices[index + 7]
        # So there should be room for horizon after this date
        assert last_sample_date <= dates[-8]  # At least 7 days buffer

    def test_target_is_log_return(self):
        """Verify target is log(P_{t+h} / P_t)."""
        n_days = 200
        prices_arr = np.array([100 * (1.01 ** i) for i in range(n_days)])
        prices = list(prices_arr)
        dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(n_days)]

        dataset = features.build_features(prices, dates, horizon=7, lags=30)

        # All targets should be positive (since prices are increasing)
        assert all(y > 0 for y in dataset.y)

        # Check a specific target value
        # The first valid sample starts at index 90 (max of lags, 90)
        # Target should be log(prices[90+7] / prices[90])
        min_idx = 90
        expected_y = np.log(prices_arr[min_idx + 7] / prices_arr[min_idx])
        actual_y = dataset.y[0]
        assert abs(actual_y - expected_y) < 1e-6

    def test_insufficient_data_raises(self):
        prices = [100 + i for i in range(50)]  # Not enough
        dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(50)]

        with pytest.raises(ValueError):
            features.build_features(prices, dates, horizon=7, lags=30)


class TestPreparePredictionFeatures:
    """Tests for prediction feature preparation."""

    def test_output_shape(self):
        n_days = 200
        prices = [100 + i * 0.1 for i in range(n_days)]
        dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(n_days)]

        X, feature_names = features.prepare_prediction_features(prices, dates, lags=30)

        assert X.shape == (1, len(feature_names))
        assert len(feature_names) == 30 + 9  # lags + other features

    def test_feature_consistency(self):
        """Features from prepare_prediction should match build_features."""
        n_days = 200
        prices = [100 + i * 0.1 for i in range(n_days)]
        dates = [date(2024, 1, 1) + timedelta(days=i) for i in range(n_days)]

        X_pred, names_pred = features.prepare_prediction_features(prices, dates, lags=30)
        dataset = features.build_features(prices, dates, horizon=7, lags=30)

        # Feature names should be the same
        assert names_pred == dataset.feature_names


class TestReconstructPrice:
    """Tests for price reconstruction from log returns."""

    def test_positive_return(self):
        base_price = 100.0
        log_return = 0.1  # ~10.5% return
        expected = base_price * np.exp(0.1)
        result = features.reconstruct_price(base_price, log_return)
        assert abs(result - expected) < 1e-10

    def test_negative_return(self):
        base_price = 100.0
        log_return = -0.1  # ~-9.5% return
        expected = base_price * np.exp(-0.1)
        result = features.reconstruct_price(base_price, log_return)
        assert abs(result - expected) < 1e-10

    def test_zero_return(self):
        base_price = 100.0
        log_return = 0.0
        result = features.reconstruct_price(base_price, log_return)
        assert result == base_price

    def test_roundtrip(self):
        """log(P_hat/P_base) should equal the original log return."""
        base_price = 100.0
        log_return = 0.15
        p_hat = features.reconstruct_price(base_price, log_return)
        recovered = np.log(p_hat / base_price)
        assert abs(recovered - log_return) < 1e-10
