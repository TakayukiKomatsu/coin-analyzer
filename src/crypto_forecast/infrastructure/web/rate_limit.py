"""Rate limiting configuration for API endpoints."""

from slowapi import Limiter
from slowapi.util import get_remote_address

from .settings import get_settings


def get_rate_limit_key(request) -> str:
    """Get rate limit key from request.

    Uses X-API-Key header if present, otherwise falls back to IP address.
    This allows per-key rate limiting for authenticated requests.
    """
    api_key = request.headers.get("X-API-Key")
    if api_key:
        return f"api_key:{api_key}"
    return get_remote_address(request)


# Create limiter instance
limiter = Limiter(key_func=get_rate_limit_key)


def get_rate_limit_string() -> str:
    """Get rate limit string from settings."""
    settings = get_settings()
    return f"{settings.rate_limit_requests}/{settings.rate_limit_window}"
