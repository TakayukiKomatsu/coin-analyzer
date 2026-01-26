"""Dependency injection wiring for FastAPI."""

from datetime import datetime, timezone
from functools import lru_cache
from typing import Annotated

from fastapi import Depends

from crypto_forecast.application.ports import CachePort, ClockPort, MarketDataPort, ModelPort
from crypto_forecast.application.use_cases import AnalyzeAndForecastUseCase
from crypto_forecast.infrastructure.apis import CoinGeckoClient
from crypto_forecast.infrastructure.cache import FileCache
from crypto_forecast.infrastructure.ml import LightGBMModelAdapter


class SystemClock(ClockPort):
    """Real system clock implementation."""

    def now(self) -> datetime:
        return datetime.now(timezone.utc)

    def now_iso(self) -> str:
        return self.now().isoformat()


@lru_cache(maxsize=1)
def get_cache() -> CachePort:
    """Get singleton cache instance."""
    return FileCache()


@lru_cache(maxsize=1)
def get_market_data() -> MarketDataPort:
    """Get singleton market data client."""
    return CoinGeckoClient()


@lru_cache(maxsize=1)
def get_clock() -> ClockPort:
    """Get singleton clock instance."""
    return SystemClock()


@lru_cache(maxsize=1)
def get_model() -> ModelPort:
    """Get singleton model adapter instance."""
    return LightGBMModelAdapter()


def get_use_case(
    market_data: Annotated[MarketDataPort, Depends(get_market_data)],
    cache: Annotated[CachePort, Depends(get_cache)],
    clock: Annotated[ClockPort, Depends(get_clock)],
    model: Annotated[ModelPort, Depends(get_model)],
) -> AnalyzeAndForecastUseCase:
    """Create the main use case with dependencies."""
    return AnalyzeAndForecastUseCase(
        market_data=market_data,
        cache=cache,
        clock=clock,
        model=model,
    )


# Type alias for dependency injection
UseCaseDep = Annotated[AnalyzeAndForecastUseCase, Depends(get_use_case)]
