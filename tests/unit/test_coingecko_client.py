"""Unit tests for CoinGeckoClient infrastructure adapter."""

import asyncio
from datetime import date, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from crypto_forecast.domain.entities import Coin, PricePoint, ResolvedCoin
from crypto_forecast.domain.errors import CoinResolutionError, ExternalApiError
from crypto_forecast.infrastructure.apis.coingecko_client import (
    BASE_DELAY,
    CoinGeckoClient,
    MAX_RETRIES,
)


class TestCoinGeckoClientInit:
    """Tests for CoinGeckoClient initialization."""

    def test_default_timeout(self):
        client = CoinGeckoClient()
        assert client._timeout == 30.0

    def test_custom_timeout(self):
        client = CoinGeckoClient(timeout=60.0)
        assert client._timeout == 60.0

    def test_api_key_stored(self):
        client = CoinGeckoClient(api_key="test_key")
        assert client._api_key == "test_key"

    def test_client_starts_as_none(self):
        client = CoinGeckoClient()
        assert client._client is None


class TestCoinGeckoClientGetClient:
    """Tests for _get_client method."""

    def test_creates_client_on_first_call(self):
        client = CoinGeckoClient()
        http_client = asyncio.run(client._get_client())

        assert http_client is not None
        assert isinstance(http_client, httpx.AsyncClient)
        asyncio.run(client.close())

    def test_reuses_existing_client(self):
        client = CoinGeckoClient()
        http_client1 = asyncio.run(client._get_client())
        http_client2 = asyncio.run(client._get_client())

        assert http_client1 is http_client2
        asyncio.run(client.close())

    def test_includes_api_key_header_when_provided(self):
        client = CoinGeckoClient(api_key="test_key")
        http_client = asyncio.run(client._get_client())

        assert http_client.headers.get("x-cg-pro-api-key") == "test_key"
        asyncio.run(client.close())


class TestCoinGeckoClientClose:
    """Tests for close method."""

    def test_close_sets_client_to_none(self):
        client = CoinGeckoClient()
        asyncio.run(client._get_client())  # Create client
        asyncio.run(client.close())

        assert client._client is None

    def test_close_when_no_client_does_not_raise(self):
        client = CoinGeckoClient()
        asyncio.run(client.close())  # Should not raise


class TestCoinGeckoClientBackoff:
    """Tests for _calculate_backoff method."""

    def test_backoff_increases_exponentially(self):
        client = CoinGeckoClient()

        delays = [client._calculate_backoff(i) for i in range(5)]

        # Each delay should be larger than the previous (without jitter)
        # Base delay: 1 * 2^0 = 1, 1 * 2^1 = 2, 1 * 2^2 = 4, etc.
        assert delays[1] > delays[0]
        assert delays[2] > delays[1]

    def test_backoff_respects_max_delay(self):
        client = CoinGeckoClient()

        # With large attempt number, should be capped at max
        delay = client._calculate_backoff(100)

        # Max is 60 + up to 50% jitter = 90
        assert delay <= 90.0

    def test_backoff_includes_jitter(self):
        client = CoinGeckoClient()

        # Run multiple times and check for variation
        delays = [client._calculate_backoff(0) for _ in range(10)]

        # With jitter, not all delays should be exactly the same
        assert len(set(delays)) > 1


class TestCoinGeckoClientResolveCoin:
    """Tests for resolve_coin method."""

    @pytest.fixture
    def client(self):
        return CoinGeckoClient()

    @pytest.fixture
    def mock_coins_list(self):
        return [
            {"id": "bitcoin", "symbol": "btc", "name": "Bitcoin"},
            {"id": "ethereum", "symbol": "eth", "name": "Ethereum"},
            {"id": "bitcoin-cash", "symbol": "bch", "name": "Bitcoin Cash"},
            {"id": "wrapped-bitcoin", "symbol": "wbtc", "name": "Wrapped Bitcoin"},
        ]

    def test_resolve_by_exact_id(self, client, mock_coins_list):
        client._coins_list = mock_coins_list

        result = asyncio.run(client.resolve_coin("bitcoin"))

        assert result.coin.coin_id == "bitcoin"
        assert "Exact match on coin_id" in result.resolution_reason

    def test_resolve_by_symbol(self, client, mock_coins_list):
        client._coins_list = mock_coins_list

        result = asyncio.run(client.resolve_coin("ETH"))

        assert result.coin.coin_id == "ethereum"
        assert "symbol match" in result.resolution_reason.lower()

    def test_resolve_by_name(self, client, mock_coins_list):
        client._coins_list = mock_coins_list

        result = asyncio.run(client.resolve_coin("Ethereum"))

        assert result.coin.coin_id == "ethereum"

    def test_resolve_unknown_coin_raises_error(self, client, mock_coins_list):
        client._coins_list = mock_coins_list

        with pytest.raises(CoinResolutionError):
            asyncio.run(client.resolve_coin("unknowncoin123"))

    def test_resolve_returns_resolved_coin_with_input_value(
        self, client, mock_coins_list
    ):
        client._coins_list = mock_coins_list

        result = asyncio.run(client.resolve_coin("BTC"))

        assert isinstance(result, ResolvedCoin)
        assert result.input_value == "BTC"
        assert isinstance(result.coin, Coin)


class TestCoinGeckoClientGetPriceHistory:
    """Tests for get_price_history method."""

    @pytest.fixture
    def client(self):
        return CoinGeckoClient()

    def test_get_price_history_returns_price_series(self, client):
        mock_response = {
            "prices": [
                [1704067200000, 42000.0],  # Jan 1, 2024
                [1704153600000, 43000.0],  # Jan 2, 2024
                [1704240000000, 44000.0],  # Jan 3, 2024
            ]
        }

        async def mock_request(*args, **kwargs):
            return mock_response

        client._request_with_backoff = mock_request

        result = asyncio.run(
            client.get_price_history("bitcoin", "usd", 3)
        )

        assert result.coin_id == "bitcoin"
        assert result.vs_currency == "usd"
        assert len(result.points) == 3

    def test_get_price_history_deduplicates_same_date(self, client):
        mock_response = {
            "prices": [
                [1704067200000, 42000.0],  # Same date
                [1704067200001, 42500.0],  # Same date (1ms later)
                [1704153600000, 43000.0],  # Different date
            ]
        }

        async def mock_request(*args, **kwargs):
            return mock_response

        client._request_with_backoff = mock_request

        result = asyncio.run(
            client.get_price_history("bitcoin", "usd", 3)
        )

        # Should deduplicate to 2 points
        assert len(result.points) == 2

    def test_get_price_history_sorts_by_date(self, client):
        mock_response = {
            "prices": [
                [1704240000000, 44000.0],  # Jan 3 (out of order)
                [1704067200000, 42000.0],  # Jan 1
                [1704153600000, 43000.0],  # Jan 2
            ]
        }

        async def mock_request(*args, **kwargs):
            return mock_response

        client._request_with_backoff = mock_request

        result = asyncio.run(
            client.get_price_history("bitcoin", "usd", 3)
        )

        dates = [p.date for p in result.points]
        assert dates == sorted(dates)


class TestCoinGeckoClientRequestWithBackoff:
    """Tests for _request_with_backoff method."""

    @pytest.fixture
    def client(self):
        return CoinGeckoClient()

    def test_successful_request_returns_data(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 200
        mock_response.json.return_value = {"data": "test"}

        mock_http_client = AsyncMock()
        mock_http_client.request.return_value = mock_response
        client._client = mock_http_client

        result = asyncio.run(
            client._request_with_backoff("GET", "/test")
        )

        assert result == {"data": "test"}

    def test_rate_limit_retries(self, client):
        mock_rate_limited = MagicMock()
        mock_rate_limited.status_code = 429

        mock_success = MagicMock()
        mock_success.status_code = 200
        mock_success.json.return_value = {"data": "success"}

        mock_http_client = AsyncMock()
        mock_http_client.request.side_effect = [
            mock_rate_limited,
            mock_success,
        ]
        client._client = mock_http_client

        with patch("asyncio.sleep", new_callable=AsyncMock):
            result = asyncio.run(
                client._request_with_backoff("GET", "/test")
            )

        assert result == {"data": "success"}
        assert mock_http_client.request.call_count == 2

    def test_client_error_raises_immediately(self, client):
        mock_response = MagicMock()
        mock_response.status_code = 400
        mock_response.text = "Bad Request"

        mock_http_client = AsyncMock()
        mock_http_client.request.return_value = mock_response
        mock_http_client.request.return_value.raise_for_status.side_effect = (
            httpx.HTTPStatusError(
                "400 Bad Request",
                request=MagicMock(),
                response=mock_response,
            )
        )
        client._client = mock_http_client

        with pytest.raises(ExternalApiError):
            asyncio.run(client._request_with_backoff("GET", "/test"))

    def test_max_retries_exceeded_raises_error(self, client):
        mock_rate_limited = MagicMock()
        mock_rate_limited.status_code = 429

        mock_http_client = AsyncMock()
        mock_http_client.request.return_value = mock_rate_limited
        client._client = mock_http_client

        with patch("asyncio.sleep", new_callable=AsyncMock):
            with pytest.raises(ExternalApiError) as exc_info:
                asyncio.run(
                    client._request_with_backoff("GET", "/test")
                )

        assert "Max retries exceeded" in str(exc_info.value)
