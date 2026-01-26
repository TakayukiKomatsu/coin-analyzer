"""Port for caching."""

from abc import ABC, abstractmethod
from typing import Any


class CachePort(ABC):
    """Interface for cache operations."""

    @abstractmethod
    async def get(self, key: str) -> Any | None:
        """Get a value from cache.

        Args:
            key: Cache key

        Returns:
            Cached value or None if not found/expired
        """
        pass

    @abstractmethod
    async def set(self, key: str, value: Any, ttl_seconds: int) -> None:
        """Set a value in cache.

        Args:
            key: Cache key
            value: Value to cache (must be JSON serializable)
            ttl_seconds: Time to live in seconds
        """
        pass

    @abstractmethod
    async def delete(self, key: str) -> None:
        """Delete a value from cache.

        Args:
            key: Cache key
        """
        pass
