"""Domain errors - typed exceptions for business logic."""

from typing import Any


class DomainError(Exception):
    """Base domain error."""

    def __init__(self, message: str, details: dict[str, Any] | None = None):
        super().__init__(message)
        self.message = message
        self.details = details or {}


class InsufficientDataError(DomainError):
    """Raised when there's not enough data for calculations."""

    pass


class ForecastingError(DomainError):
    """Raised when forecasting model fails."""

    pass


class CoinResolutionError(DomainError):
    """Raised when a coin cannot be resolved."""

    pass


class ExternalApiError(Exception):
    """Error from external API calls."""

    def __init__(
        self,
        message: str,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ):
        super().__init__(message)
        self.message = message
        self.status_code = status_code
        self.details = details or {}


class CacheError(Exception):
    """Error from cache operations."""

    pass
