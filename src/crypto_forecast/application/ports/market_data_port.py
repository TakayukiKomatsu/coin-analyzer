"""Port for market data retrieval."""

from abc import ABC, abstractmethod

from crypto_forecast.domain.entities import PriceSeries, ResolvedCoin


class MarketDataPort(ABC):
    """Interface for market data providers."""

    @abstractmethod
    async def resolve_coin(self, query: str) -> ResolvedCoin:
        """Resolve a coin query (symbol or name) to a coin ID.

        Args:
            query: Coin symbol (e.g., 'BTC') or name (e.g., 'bitcoin')

        Returns:
            ResolvedCoin with coin details and resolution reason

        Raises:
            CoinResolutionError: If coin cannot be resolved
        """
        pass

    @abstractmethod
    async def get_price_history(
        self,
        coin_id: str,
        vs_currency: str,
        days: int,
    ) -> PriceSeries:
        """Get historical price data for a coin.

        Args:
            coin_id: CoinGecko coin ID (e.g., 'bitcoin')
            vs_currency: Quote currency (e.g., 'usd')
            days: Number of days of history

        Returns:
            PriceSeries with daily price points

        Raises:
            ExternalApiError: If API call fails
        """
        pass
