"""Port for caching trained ML models."""

from abc import ABC, abstractmethod

from .model_port import ModelBundle


class ModelCachePort(ABC):
    """Interface for caching ML model bundles.

    This port handles serialization and persistence of trained models,
    allowing expensive training operations to be cached and reused.
    """

    @abstractmethod
    async def get(self, cache_key: str) -> ModelBundle | None:
        """Retrieve a cached model bundle.

        Args:
            cache_key: Unique key for the model

        Returns:
            ModelBundle if found, None otherwise
        """
        pass

    @abstractmethod
    async def set(
        self,
        cache_key: str,
        bundle: ModelBundle,
        ttl_seconds: int = 86400,
    ) -> None:
        """Store a model bundle in cache.

        Args:
            cache_key: Unique key for the model
            bundle: The trained model bundle to cache
            ttl_seconds: Time to live in seconds (default: 24 hours)
        """
        pass

    @abstractmethod
    async def delete(self, cache_key: str) -> None:
        """Delete a cached model.

        Args:
            cache_key: Unique key for the model
        """
        pass
