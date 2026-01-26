"""Web infrastructure - FastAPI adapters."""

from .api import router
from .middleware import RequestIdMiddleware

__all__ = ["router", "RequestIdMiddleware"]
