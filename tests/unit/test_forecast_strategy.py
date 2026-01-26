"""Unit tests for ForecastStrategyService domain service."""

import pytest

from crypto_forecast.domain.services import (
    ForecastStrategyService,
    ModelType,
)


class TestModelRequirements:
    """Tests for model requirements."""

    def test_get_ml_requirements(self):
        service = ForecastStrategyService()
        req = service.get_model_requirements(ModelType.ML)
        assert req.min_data_points == 200

    def test_get_arima_requirements(self):
        service = ForecastStrategyService()
        req = service.get_model_requirements(ModelType.ARIMA)
        assert req.min_data_points == 60

    def test_get_ets_requirements(self):
        service = ForecastStrategyService()
        req = service.get_model_requirements(ModelType.ETS)
        assert req.min_data_points == 30

    def test_get_drift_requirements(self):
        service = ForecastStrategyService()
        req = service.get_model_requirements(ModelType.DRIFT)
        assert req.min_data_points == 10


class TestCanUseModel:
    """Tests for can_use_model method."""

    def test_can_use_drift_with_enough_data(self):
        service = ForecastStrategyService()
        assert service.can_use_model(ModelType.DRIFT, 10) is True
        assert service.can_use_model(ModelType.DRIFT, 9) is False

    def test_can_use_ets_with_enough_data(self):
        service = ForecastStrategyService()
        assert service.can_use_model(ModelType.ETS, 30) is True
        assert service.can_use_model(ModelType.ETS, 29) is False

    def test_can_use_arima_with_enough_data(self):
        service = ForecastStrategyService()
        assert service.can_use_model(ModelType.ARIMA, 60) is True
        assert service.can_use_model(ModelType.ARIMA, 59) is False


class TestSelectStrategyAuto:
    """Tests for auto model selection."""

    def test_auto_selects_ml_with_enough_data(self):
        service = ForecastStrategyService()
        # ML needs: lags + horizon + 90 + backtest_days = 30 + 7 + 90 + 60 = 187
        strategy = service.select_strategy(
            data_points=200,
            requested_model="auto",
            horizon=7,
            lags=30,
            backtest_days=60,
        )
        assert strategy.primary_model == ModelType.ML
        assert strategy.can_use_ml is True

    def test_auto_falls_back_to_arima(self):
        service = ForecastStrategyService()
        # Not enough for ML, but enough for ARIMA
        strategy = service.select_strategy(
            data_points=100,
            requested_model="auto",
            horizon=7,
            lags=30,
            backtest_days=60,
        )
        assert strategy.primary_model == ModelType.ARIMA
        assert strategy.can_use_ml is False
        assert strategy.can_use_arima is True

    def test_auto_falls_back_to_ets(self):
        service = ForecastStrategyService()
        # Not enough for ARIMA, but enough for ETS
        strategy = service.select_strategy(
            data_points=50,
            requested_model="auto",
            horizon=7,
            lags=30,
            backtest_days=60,
        )
        assert strategy.primary_model == ModelType.ETS
        assert strategy.can_use_arima is False
        assert strategy.can_use_ets is True

    def test_auto_falls_back_to_drift(self):
        service = ForecastStrategyService()
        # Only enough for drift
        strategy = service.select_strategy(
            data_points=15,
            requested_model="auto",
            horizon=7,
            lags=30,
            backtest_days=60,
        )
        assert strategy.primary_model == ModelType.DRIFT
        assert strategy.can_use_ets is False


class TestSelectStrategyML:
    """Tests for ML model selection."""

    def test_ml_requested_and_available(self):
        service = ForecastStrategyService()
        strategy = service.select_strategy(
            data_points=200,
            requested_model="ml",
            horizon=7,
            lags=30,
            backtest_days=60,
        )
        assert strategy.primary_model == ModelType.ML
        assert "ML requested and available" in strategy.reason

    def test_ml_requested_but_insufficient_data(self):
        service = ForecastStrategyService()
        strategy = service.select_strategy(
            data_points=50,
            requested_model="ml",
            horizon=7,
            lags=30,
            backtest_days=60,
        )
        # Should fall back to best available
        assert strategy.primary_model != ModelType.ML
        assert "insufficient data" in strategy.reason.lower()


class TestSelectStrategyARIMA:
    """Tests for ARIMA model selection."""

    def test_arima_requested_and_available(self):
        service = ForecastStrategyService()
        strategy = service.select_strategy(
            data_points=100,
            requested_model="arima",
            horizon=7,
            lags=30,
            backtest_days=60,
        )
        assert strategy.primary_model == ModelType.ARIMA

    def test_arima_requested_but_insufficient_data(self):
        service = ForecastStrategyService()
        strategy = service.select_strategy(
            data_points=40,
            requested_model="arima",
            horizon=7,
            lags=30,
            backtest_days=60,
        )
        assert strategy.primary_model != ModelType.ARIMA


class TestSelectStrategyETS:
    """Tests for ETS model selection."""

    def test_ets_requested_and_available(self):
        service = ForecastStrategyService()
        strategy = service.select_strategy(
            data_points=50,
            requested_model="ets",
            horizon=7,
            lags=30,
            backtest_days=60,
        )
        assert strategy.primary_model == ModelType.ETS

    def test_ets_requested_but_insufficient_data(self):
        service = ForecastStrategyService()
        strategy = service.select_strategy(
            data_points=20,
            requested_model="ets",
            horizon=7,
            lags=30,
            backtest_days=60,
        )
        assert strategy.primary_model == ModelType.DRIFT


class TestSelectStrategyDrift:
    """Tests for drift model selection."""

    def test_drift_always_selected_when_requested(self):
        service = ForecastStrategyService()
        strategy = service.select_strategy(
            data_points=200,
            requested_model="drift",
            horizon=7,
            lags=30,
            backtest_days=60,
        )
        assert strategy.primary_model == ModelType.DRIFT
        assert strategy.fallback_chain == []


class TestFallbackChain:
    """Tests for fallback chain generation."""

    def test_ml_has_fallback_chain(self):
        service = ForecastStrategyService()
        strategy = service.select_strategy(
            data_points=200,
            requested_model="auto",
            horizon=7,
            lags=30,
            backtest_days=60,
        )
        assert strategy.primary_model == ModelType.ML
        assert len(strategy.fallback_chain) > 0
        assert ModelType.DRIFT in strategy.fallback_chain

    def test_fallback_order(self):
        service = ForecastStrategyService()
        order = service.get_fallback_order()
        assert order == [ModelType.ML, ModelType.ARIMA, ModelType.ETS, ModelType.DRIFT]


class TestStrategyReason:
    """Tests for strategy reason messages."""

    def test_reason_includes_data_points(self):
        service = ForecastStrategyService()
        strategy = service.select_strategy(
            data_points=200,
            requested_model="auto",
            horizon=7,
            lags=30,
            backtest_days=60,
        )
        assert "200" in strategy.reason

    def test_reason_explains_fallback(self):
        service = ForecastStrategyService()
        strategy = service.select_strategy(
            data_points=100,
            requested_model="ml",
            horizon=7,
            lags=30,
            backtest_days=60,
        )
        assert "insufficient" in strategy.reason.lower()
