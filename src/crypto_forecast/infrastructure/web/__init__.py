"""Web infrastructure - FastAPI adapters."""

from .api import router
from .auth import verify_api_key
from .middleware import RequestIdMiddleware
from .rate_limit import limiter
from .settings import Settings, get_settings

__all__ = [
    "router",
    "RequestIdMiddleware",
    "limiter",
    "verify_api_key",
    "Settings",
    "get_settings",
]
