"""Application settings using pydantic-settings."""

import os
from functools import lru_cache

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_prefix="CRYPTO_FORECAST_",
        case_sensitive=False,
    )

    # API Keys (comma-separated for multiple keys)
    api_keys: str = ""

    # Rate limiting
    rate_limit_enabled: bool = True
    rate_limit_requests: int = 60
    rate_limit_window: str = "minute"

    # CoinGecko settings
    coingecko_api_key: str = ""
    coingecko_timeout: float = 30.0

    # Cache settings
    cache_dir: str = ".cache"

    @property
    def valid_api_keys(self) -> set[str]:
        """Get set of valid API keys."""
        if not self.api_keys:
            return set()
        return {k.strip() for k in self.api_keys.split(",") if k.strip()}

    @property
    def auth_enabled(self) -> bool:
        """Check if authentication is enabled (has any API keys configured)."""
        return len(self.valid_api_keys) > 0


@lru_cache
def get_settings() -> Settings:
    """Get cached settings instance."""
    return Settings()
