"""Integration tests for the API with mocked CoinGecko."""

from datetime import date, datetime, timezone
from typing import Any, Literal

import numpy as np
import pytest
from fastapi.testclient import TestClient

from crypto_forecast.application.ports import (
    CachePort,
    ClockPort,
    ForecastingPort,
    ForecastResult,
    MarketDataPort,
    MLParams,
    ModelBundle,
    ModelPort,
    QuantilePrediction,
)
from crypto_forecast.domain.entities import BacktestResult, Coin, PricePoint, PriceSeries, ResolvedCoin
from crypto_forecast.infrastructure.web.dependencies import (
    get_cache,
    get_clock,
    get_forecaster,
    get_market_data,
    get_model,
)
from crypto_forecast.main import app


class MockClock(ClockPort):
    """Mock clock for testing."""

    def __init__(self):
        self._now = datetime(2024, 1, 15, 12, 0, 0, tzinfo=timezone.utc)

    def now(self) -> datetime:
        return self._now

    def now_iso(self) -> str:
        return self._now.isoformat()


class MockCache(CachePort):
    """Mock cache that always misses."""

    async def get(self, key: str) -> Any | None:
        return None

    async def set(self, key: str, value: Any, ttl_seconds: int) -> None:
        pass

    async def delete(self, key: str) -> None:
        pass


class MockMarketData(MarketDataPort):
    """Mock market data with realistic test data."""

    def __init__(self):
        self._coins = {
            "btc": Coin(coin_id="bitcoin", symbol="btc", name="Bitcoin"),
            "bitcoin": Coin(coin_id="bitcoin", symbol="btc", name="Bitcoin"),
            "eth": Coin(coin_id="ethereum", symbol="eth", name="Ethereum"),
            "ethereum": Coin(coin_id="ethereum", symbol="eth", name="Ethereum"),
            "sol": Coin(coin_id="solana", symbol="sol", name="Solana"),
            "solana": Coin(coin_id="solana", symbol="sol", name="Solana"),
        }

    async def resolve_coin(self, query: str) -> ResolvedCoin:
        query_lower = query.lower()
        if query_lower in self._coins:
            coin = self._coins[query_lower]
            return ResolvedCoin(
                input_value=query,
                coin=coin,
                resolution_reason=f"Mock resolution for '{query}'",
            )
        raise ValueError(f"Unknown coin: {query}")

    async def get_price_history(
        self,
        coin_id: str,
        vs_currency: str,
        days: int,
    ) -> PriceSeries:
        """Generate mock price data."""
        import random

        random.seed(42)  # Reproducible

        base_prices = {
            "bitcoin": 45000,
            "ethereum": 2500,
            "solana": 100,
        }

        base = base_prices.get(coin_id, 100)
        series = PriceSeries(coin_id=coin_id, vs_currency=vs_currency)

        # Generate realistic-looking price data
        price = base
        start_date = date(2023, 1, 15)

        for i in range(days):
            d = date.fromordinal(start_date.toordinal() + i)
            # Random walk with slight upward drift
            price = price * (1 + random.gauss(0.0002, 0.02))
            price = max(price, base * 0.1)  # Floor at 10% of base
            series.points.append(PricePoint(date=d, price=price))

        return series


class MockModelPort(ModelPort):
    """Mock ML model for testing."""

    def train_quantile_models(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        quantiles: list[float],
        params: MLParams,
    ) -> ModelBundle:
        """Return mock model bundle."""
        # Simple mock that stores mean of y for predictions
        mean_y = float(np.mean(y_train))
        std_y = float(np.std(y_train))

        models = {
            0.1: {"mean": mean_y - std_y, "type": "mock"},
            0.5: {"mean": mean_y, "type": "mock"},
            0.9: {"mean": mean_y + std_y, "type": "mock"},
        }

        return ModelBundle(
            models=models,
            feature_names=[],
            horizon=0,
            params=params,
        )

    def predict_quantiles(
        self,
        model_bundle: ModelBundle,
        X_pred: np.ndarray,
    ) -> QuantilePrediction:
        """Return mock predictions."""
        predictions = {}
        for q, model in model_bundle.models.items():
            if isinstance(model, dict):
                predictions[q] = model["mean"]
            else:
                predictions[q] = 0.0
        return QuantilePrediction(predictions=predictions)

    def get_model_hash(
        self,
        params: MLParams,
        feature_names: list[str],
        horizon: int,
    ) -> str:
        return "mock_hash"


class MockForecastingPort(ForecastingPort):
    """Mock forecasting for testing."""

    def ets_forecast(
        self,
        prices: list[float],
        horizon: int,
    ) -> ForecastResult:
        """Return mock ETS forecast."""
        last_price = prices[-1]
        return ForecastResult(
            point_forecast=last_price * 1.05,
            lower_bound=last_price * 0.95,
            upper_bound=last_price * 1.15,
            model_name="ets",
        )

    def arima_forecast(
        self,
        prices: list[float],
        horizon: int,
        max_p: int = 3,
        max_d: int = 1,
        max_q: int = 3,
    ) -> ForecastResult:
        """Return mock ARIMA forecast."""
        last_price = prices[-1]
        return ForecastResult(
            point_forecast=last_price * 1.03,
            lower_bound=last_price * 0.93,
            upper_bound=last_price * 1.13,
            model_name="arima(1,0,1)",
        )

    def auto_forecast(
        self,
        prices: list[float],
        horizon: int,
        model_preference: Literal["ets", "arima", "auto"] = "auto",
    ) -> ForecastResult:
        """Return mock auto forecast."""
        last_price = prices[-1]
        return ForecastResult(
            point_forecast=last_price * 1.04,
            lower_bound=last_price * 0.94,
            upper_bound=last_price * 1.14,
            model_name="arima(1,0,0)",
        )

    def walk_forward_backtest(
        self,
        prices: list[float],
        horizon: int,
        test_window: int = 60,
        model_type: Literal["ets", "arima", "auto", "drift"] = "auto",
    ) -> BacktestResult | None:
        """Return mock backtest result."""
        if len(prices) < test_window + horizon + 60:
            return None
        return BacktestResult(mae=1000.0, mape=0.05)


@pytest.fixture
def mock_dependencies():
    """Override dependencies with mocks."""
    mock_clock = MockClock()
    mock_cache = MockCache()
    mock_market = MockMarketData()
    mock_model = MockModelPort()
    mock_forecaster = MockForecastingPort()

    app.dependency_overrides[get_clock] = lambda: mock_clock
    app.dependency_overrides[get_cache] = lambda: mock_cache
    app.dependency_overrides[get_market_data] = lambda: mock_market
    app.dependency_overrides[get_model] = lambda: mock_model
    app.dependency_overrides[get_forecaster] = lambda: mock_forecaster

    yield

    app.dependency_overrides.clear()


@pytest.fixture
def client(mock_dependencies):
    """Create test client with mocked dependencies."""
    return TestClient(app)


class TestHealthEndpoint:
    """Tests for the health endpoint."""

    def test_health_returns_ok(self, client):
        response = client.get("/health")
        assert response.status_code == 200
        data = response.json()
        assert data["status"] == "healthy"
        assert "version" in data


class TestForecastEndpoint:
    """Tests for the forecast endpoint."""

    def test_single_coin_forecast(self, client):
        response = client.post(
            "/v1/forecast",
            json={
                "coins": ["BTC"],
                "vs_currency": "usd",
                "days_history": 365,
                "horizons_days": [7, 30],
                "model": "auto",
                "use_cache": False,
            },
        )

        assert response.status_code == 200
        data = response.json()

        # Check structure
        assert "request_id" in data
        assert "timestamp" in data
        assert "resolved_coins" in data
        assert "results" in data
        assert "disclaimer" in data

        # Check resolved coin
        assert len(data["resolved_coins"]) == 1
        resolved = data["resolved_coins"][0]
        assert resolved["input"] == "BTC"
        assert resolved["coin_id"] == "bitcoin"
        assert resolved["symbol"] == "btc"

        # Check results
        assert len(data["results"]) == 1
        result = data["results"][0]
        assert result["coin_id"] == "bitcoin"

        # Check metrics
        metrics = result["metrics"]
        assert "last_price" in metrics
        assert "vol_annualized" in metrics
        assert "rsi_14" in metrics
        assert "max_drawdown" in metrics

        # Check forecasts
        forecasts = result["forecast"]
        assert len(forecasts) == 2
        horizons = [f["horizon_days"] for f in forecasts]
        assert 7 in horizons
        assert 30 in horizons

        for forecast in forecasts:
            assert "p50" in forecast
            assert "model_used" in forecast
            assert forecast["p50"] > 0

    def test_multiple_coins_forecast(self, client):
        response = client.post(
            "/v1/forecast",
            json={
                "coins": ["BTC", "ETH", "SOL"],
                "horizons_days": [7],
                "use_cache": False,
            },
        )

        assert response.status_code == 200
        data = response.json()

        assert len(data["resolved_coins"]) == 3
        assert len(data["results"]) == 3

        coin_ids = {r["coin_id"] for r in data["results"]}
        assert "bitcoin" in coin_ids
        assert "ethereum" in coin_ids
        assert "solana" in coin_ids

    def test_include_series(self, client):
        response = client.post(
            "/v1/forecast",
            json={
                "coins": ["BTC"],
                "days_history": 30,
                "horizons_days": [7],
                "include_series": True,
                "use_cache": False,
            },
        )

        assert response.status_code == 200
        data = response.json()

        result = data["results"][0]
        assert result["series"] is not None
        assert len(result["series"]) > 0
        assert "date" in result["series"][0]
        assert "price" in result["series"][0]

    def test_ml_model(self, client):
        """Test ML model with custom configuration."""
        response = client.post(
            "/v1/forecast",
            json={
                "coins": ["BTC"],
                "days_history": 365,
                "horizons_days": [7],
                "model": "ml",
                "use_cache": False,
                "ml": {
                    "lags": 20,
                    "n_estimators": 200,
                    "backtest_days": 30,
                },
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data["results"]) == 1

    def test_auto_model_with_fallback(self, client):
        """Test auto model selection."""
        response = client.post(
            "/v1/forecast",
            json={
                "coins": ["BTC"],
                "days_history": 365,
                "horizons_days": [7, 30],
                "model": "auto",
                "use_cache": False,
            },
        )

        assert response.status_code == 200
        data = response.json()
        assert len(data["results"]) == 1

        # Check that some model was used
        for forecast in data["results"][0]["forecast"]:
            assert forecast["model_used"] != "failed"

    def test_validation_error_empty_coins(self, client):
        response = client.post(
            "/v1/forecast",
            json={"coins": []},
        )

        assert response.status_code == 422  # Validation error

    def test_validation_error_invalid_days(self, client):
        response = client.post(
            "/v1/forecast",
            json={
                "coins": ["BTC"],
                "days_history": 10,  # Below minimum
            },
        )

        assert response.status_code == 422

    def test_disclaimer_present(self, client):
        response = client.post(
            "/v1/forecast",
            json={"coins": ["BTC"], "use_cache": False},
        )

        assert response.status_code == 200
        data = response.json()
        assert "disclaimer" in data
        assert "not financial advice" in data["disclaimer"].lower()

    def test_request_id_in_response(self, client):
        response = client.post(
            "/v1/forecast",
            json={"coins": ["BTC"], "use_cache": False},
        )

        assert response.status_code == 200
        data = response.json()
        assert "request_id" in data
        assert len(data["request_id"]) > 0

        # Also check header
        assert "X-Request-ID" in response.headers


class TestMetricsCalculation:
    """Tests for correct metrics in response."""

    def test_metrics_values_reasonable(self, client):
        response = client.post(
            "/v1/forecast",
            json={
                "coins": ["BTC"],
                "days_history": 365,
                "use_cache": False,
            },
        )

        assert response.status_code == 200
        metrics = response.json()["results"][0]["metrics"]

        # Price should be positive
        assert metrics["last_price"] > 0

        # Volatility should be positive
        assert metrics["vol_annualized"] >= 0

        # RSI should be 0-100
        if metrics["rsi_14"] is not None:
            assert 0 <= metrics["rsi_14"] <= 100

        # Max drawdown should be 0-1
        assert 0 <= metrics["max_drawdown"] <= 1

    def test_sma_values(self, client):
        response = client.post(
            "/v1/forecast",
            json={
                "coins": ["BTC"],
                "days_history": 100,
                "use_cache": False,
            },
        )

        assert response.status_code == 200
        metrics = response.json()["results"][0]["metrics"]

        # With 100 days of data, should have all SMAs
        assert metrics["sma_7"] is not None
        assert metrics["sma_30"] is not None
        assert metrics["sma_7"] > 0
        assert metrics["sma_30"] > 0


class TestBacktestResults:
    """Tests for backtest results in response."""

    def test_backtest_included(self, client):
        response = client.post(
            "/v1/forecast",
            json={
                "coins": ["BTC"],
                "days_history": 365,
                "horizons_days": [7],
                "model": "auto",
                "use_cache": False,
            },
        )

        assert response.status_code == 200
        forecast = response.json()["results"][0]["forecast"][0]

        # Backtest should be present (or None with warning)
        if forecast["backtest"] is not None:
            assert "mae" in forecast["backtest"]
            assert "mape" in forecast["backtest"]
            assert forecast["backtest"]["mae"] >= 0
            assert forecast["backtest"]["mape"] >= 0
