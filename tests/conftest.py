"""Pytest configuration and shared fixtures."""

import pytest


@pytest.fixture(autouse=True)
def reset_singletons():
    """Reset singleton caches between tests."""
    from crypto_forecast.infrastructure.web.dependencies import (
        get_cache,
        get_clock,
        get_forecaster,
        get_market_data,
        get_model,
        get_model_cache,
    )

    # Clear LRU caches
    get_cache.cache_clear()
    get_clock.cache_clear()
    get_forecaster.cache_clear()
    get_market_data.cache_clear()
    get_model.cache_clear()
    get_model_cache.cache_clear()

    yield

    # Clear again after test
    get_cache.cache_clear()
    get_clock.cache_clear()
    get_forecaster.cache_clear()
    get_market_data.cache_clear()
    get_model.cache_clear()
    get_model_cache.cache_clear()
