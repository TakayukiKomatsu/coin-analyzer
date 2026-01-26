"""CoinGecko API adapter with rate limiting and backoff."""

import asyncio
import logging
import random
from datetime import date, datetime, timezone
from typing import Any

import httpx

from crypto_forecast.application.ports import MarketDataPort
from crypto_forecast.domain.entities import Coin, PricePoint, PriceSeries, ResolvedCoin
from crypto_forecast.domain.errors import CoinResolutionError, ExternalApiError

logger = logging.getLogger(__name__)

# CoinGecko API v3 base URL
BASE_URL = "https://api.coingecko.com/api/v3"

# Rate limiting settings
MAX_RETRIES = 5
BASE_DELAY = 1.0  # seconds
MAX_DELAY = 60.0  # seconds
JITTER_FACTOR = 0.5


class CoinGeckoClient(MarketDataPort):
    """CoinGecko API client with rate limiting and backoff."""

    def __init__(
        self,
        timeout: float = 30.0,
        api_key: str | None = None,
    ):
        """Initialize the client.

        Args:
            timeout: Request timeout in seconds
            api_key: Optional CoinGecko Pro API key
        """
        self._timeout = timeout
        self._api_key = api_key
        self._coins_list: list[dict[str, str]] | None = None
        self._client: httpx.AsyncClient | None = None

    async def _get_client(self) -> httpx.AsyncClient:
        """Get or create HTTP client."""
        if self._client is None:
            headers = {"Accept": "application/json"}
            if self._api_key:
                headers["x-cg-pro-api-key"] = self._api_key
            self._client = httpx.AsyncClient(
                base_url=BASE_URL,
                timeout=self._timeout,
                headers=headers,
            )
        return self._client

    async def close(self) -> None:
        """Close the HTTP client."""
        if self._client:
            await self._client.aclose()
            self._client = None

    async def _request_with_backoff(
        self,
        method: str,
        path: str,
        params: dict[str, Any] | None = None,
    ) -> Any:
        """Make request with exponential backoff on rate limit.

        Args:
            method: HTTP method
            path: API path
            params: Query parameters

        Returns:
            JSON response data

        Raises:
            ExternalApiError: On API errors or max retries exceeded
        """
        client = await self._get_client()
        last_error: Exception | None = None

        for attempt in range(MAX_RETRIES):
            try:
                response = await client.request(method, path, params=params)

                # Handle rate limiting (429)
                if response.status_code == 429:
                    delay = self._calculate_backoff(attempt)
                    logger.warning(
                        f"Rate limited, attempt {attempt + 1}/{MAX_RETRIES}, "
                        f"waiting {delay:.2f}s"
                    )
                    await asyncio.sleep(delay)
                    continue

                response.raise_for_status()
                return response.json()

            except httpx.HTTPStatusError as e:
                last_error = e
                if e.response.status_code >= 500:
                    # Server error, retry with backoff
                    delay = self._calculate_backoff(attempt)
                    logger.warning(
                        f"Server error {e.response.status_code}, "
                        f"attempt {attempt + 1}/{MAX_RETRIES}, waiting {delay:.2f}s"
                    )
                    await asyncio.sleep(delay)
                    continue
                # Client error, don't retry
                raise ExternalApiError(
                    f"CoinGecko API error: {e.response.status_code}",
                    status_code=e.response.status_code,
                    details={"path": path, "response": e.response.text[:500]},
                )

            except httpx.TimeoutException as e:
                last_error = e
                delay = self._calculate_backoff(attempt)
                logger.warning(
                    f"Timeout, attempt {attempt + 1}/{MAX_RETRIES}, waiting {delay:.2f}s"
                )
                await asyncio.sleep(delay)
                continue

            except httpx.RequestError as e:
                last_error = e
                delay = self._calculate_backoff(attempt)
                logger.warning(
                    f"Request error: {e}, attempt {attempt + 1}/{MAX_RETRIES}, "
                    f"waiting {delay:.2f}s"
                )
                await asyncio.sleep(delay)
                continue

        raise ExternalApiError(
            f"Max retries exceeded: {last_error}",
            details={"path": path, "last_error": str(last_error)},
        )

    def _calculate_backoff(self, attempt: int) -> float:
        """Calculate backoff delay with jitter.

        Args:
            attempt: Current attempt number (0-indexed)

        Returns:
            Delay in seconds
        """
        delay = BASE_DELAY * (2**attempt)
        delay = min(delay, MAX_DELAY)
        # Add jitter
        jitter = delay * JITTER_FACTOR * random.random()
        return delay + jitter

    async def _ensure_coins_list(self) -> list[dict[str, str]]:
        """Fetch and cache the coins list."""
        if self._coins_list is None:
            logger.info("Fetching CoinGecko coins list")
            self._coins_list = await self._request_with_backoff("GET", "/coins/list")
        return self._coins_list

    async def resolve_coin(self, query: str) -> ResolvedCoin:
        """Resolve a coin query to a CoinGecko coin ID.

        Resolution strategy:
        1. Exact match on coin_id
        2. Exact match on symbol (case-insensitive)
        3. Exact match on name (case-insensitive)
        4. If multiple matches by symbol, use market cap to disambiguate

        Args:
            query: Coin symbol or name

        Returns:
            ResolvedCoin with resolution details

        Raises:
            CoinResolutionError: If coin cannot be resolved
        """
        query_lower = query.lower().strip()
        coins_list = await self._ensure_coins_list()

        # Try exact match on id
        for coin in coins_list:
            if coin["id"] == query_lower:
                return ResolvedCoin(
                    input_value=query,
                    coin=Coin(
                        coin_id=coin["id"],
                        symbol=coin["symbol"],
                        name=coin["name"],
                    ),
                    resolution_reason=f"Exact match on coin_id '{coin['id']}'",
                )

        # Find matches by symbol
        symbol_matches = [c for c in coins_list if c["symbol"].lower() == query_lower]

        if len(symbol_matches) == 1:
            coin = symbol_matches[0]
            return ResolvedCoin(
                input_value=query,
                coin=Coin(
                    coin_id=coin["id"],
                    symbol=coin["symbol"],
                    name=coin["name"],
                ),
                resolution_reason=f"Unique symbol match '{coin['symbol']}'",
            )

        if len(symbol_matches) > 1:
            # Disambiguate by market cap
            return await self._resolve_by_market_cap(query, symbol_matches)

        # Try match by name
        name_matches = [c for c in coins_list if c["name"].lower() == query_lower]

        if len(name_matches) == 1:
            coin = name_matches[0]
            return ResolvedCoin(
                input_value=query,
                coin=Coin(
                    coin_id=coin["id"],
                    symbol=coin["symbol"],
                    name=coin["name"],
                ),
                resolution_reason=f"Exact name match '{coin['name']}'",
            )

        if len(name_matches) > 1:
            return await self._resolve_by_market_cap(query, name_matches)

        # Partial name match as last resort
        partial_matches = [c for c in coins_list if query_lower in c["name"].lower()]
        if partial_matches:
            return await self._resolve_by_market_cap(query, partial_matches[:10])

        raise CoinResolutionError(
            f"Could not resolve coin: '{query}'",
            details={"query": query},
        )

    async def _resolve_by_market_cap(
        self,
        query: str,
        candidates: list[dict[str, str]],
    ) -> ResolvedCoin:
        """Resolve ambiguous coins by market cap.

        Args:
            query: Original query
            candidates: List of candidate coins

        Returns:
            ResolvedCoin with highest market cap
        """
        ids = [c["id"] for c in candidates[:50]]  # Limit to 50

        # Fetch market data for candidates
        try:
            markets = await self._request_with_backoff(
                "GET",
                "/coins/markets",
                params={
                    "vs_currency": "usd",
                    "ids": ",".join(ids),
                    "order": "market_cap_desc",
                    "per_page": 50,
                    "page": 1,
                },
            )

            if markets:
                top = markets[0]
                return ResolvedCoin(
                    input_value=query,
                    coin=Coin(
                        coin_id=top["id"],
                        symbol=top["symbol"],
                        name=top["name"],
                    ),
                    resolution_reason=(
                        f"Selected '{top['name']}' from {len(candidates)} candidates "
                        f"by highest market cap (${top.get('market_cap', 'N/A'):,})"
                    ),
                )
        except ExternalApiError:
            pass

        # Fallback to first candidate
        coin = candidates[0]
        return ResolvedCoin(
            input_value=query,
            coin=Coin(
                coin_id=coin["id"],
                symbol=coin["symbol"],
                name=coin["name"],
            ),
            resolution_reason=f"First match (market cap lookup failed): '{coin['name']}'",
        )

    async def get_price_history(
        self,
        coin_id: str,
        vs_currency: str,
        days: int,
    ) -> PriceSeries:
        """Get historical price data from CoinGecko.

        Uses the /coins/{id}/market_chart endpoint.

        Args:
            coin_id: CoinGecko coin ID
            vs_currency: Quote currency
            days: Number of days of history

        Returns:
            PriceSeries with daily price points
        """
        logger.info(f"Fetching {days} days of price history for {coin_id}")

        data = await self._request_with_backoff(
            "GET",
            f"/coins/{coin_id}/market_chart",
            params={
                "vs_currency": vs_currency,
                "days": days,
                "interval": "daily",
            },
        )

        series = PriceSeries(coin_id=coin_id, vs_currency=vs_currency)

        prices_data = data.get("prices", [])
        seen_dates: set[date] = set()

        for timestamp_ms, price in prices_data:
            # Convert timestamp to date (using timezone-aware method)
            dt = datetime.fromtimestamp(timestamp_ms / 1000, tz=timezone.utc)
            d = dt.date()

            # Skip duplicates (keep first occurrence)
            if d in seen_dates:
                continue
            seen_dates.add(d)

            series.points.append(PricePoint(date=d, price=price))

        # Sort by date
        series.points.sort(key=lambda p: p.date)

        logger.info(f"Retrieved {len(series.points)} data points for {coin_id}")
        return series
