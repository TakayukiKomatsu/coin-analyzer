"""LightGBM model cache using file system storage."""

import json
import logging
import time
from pathlib import Path
from typing import Any

from crypto_forecast.application.ports import MLParams, ModelBundle, ModelCachePort

logger = logging.getLogger(__name__)


class LightGBMModelCache(ModelCachePort):
    """File-based cache for LightGBM model bundles.

    Stores each quantile model as a separate file, along with metadata
    about feature names, horizon, and parameters.
    """

    def __init__(self, cache_dir: str | Path = ".cache/models"):
        """Initialize the model cache.

        Args:
            cache_dir: Directory for cached models
        """
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)

    def _get_cache_path(self, cache_key: str) -> Path:
        """Get path for a cache entry."""
        # Sanitize cache key for filesystem
        safe_key = cache_key.replace(":", "_").replace("/", "_")
        return self._cache_dir / safe_key

    async def get(self, cache_key: str) -> ModelBundle | None:
        """Retrieve a cached model bundle.

        Args:
            cache_key: Unique key for the model

        Returns:
            ModelBundle if found and not expired, None otherwise
        """
        cache_path = self._get_cache_path(cache_key)
        metadata_path = cache_path / "metadata.json"

        if not metadata_path.exists():
            return None

        try:
            # Load metadata
            with open(metadata_path) as f:
                metadata = json.load(f)

            # Check expiration
            if time.time() > metadata.get("expires_at", 0):
                logger.info(f"Model cache expired for {cache_key}")
                await self.delete(cache_key)
                return None

            # Load LightGBM models
            import lightgbm as lgb

            models: dict[float, Any] = {}
            for q_str in metadata["quantiles"]:
                q = float(q_str)
                model_path = cache_path / f"model_q{q_str}.txt"
                if model_path.exists():
                    models[q] = lgb.Booster(model_file=str(model_path))
                else:
                    logger.warning(f"Missing model file for quantile {q}")
                    return None

            # Reconstruct MLParams
            params_data = metadata["params"]
            params = MLParams(
                lags=params_data["lags"],
                last_n_days_train=params_data["last_n_days_train"],
                backtest_days=params_data["backtest_days"],
                quantiles=params_data["quantiles"],
                num_threads=params_data["num_threads"],
                n_estimators=params_data["n_estimators"],
                learning_rate=params_data["learning_rate"],
                max_depth=params_data["max_depth"],
                num_leaves=params_data["num_leaves"],
                min_data_in_leaf=params_data["min_data_in_leaf"],
                seed=params_data.get("seed", 42),
            )

            bundle = ModelBundle(
                models=models,
                feature_names=metadata["feature_names"],
                horizon=metadata["horizon"],
                params=params,
            )

            logger.info(f"Loaded cached model for {cache_key}")
            return bundle

        except (json.JSONDecodeError, KeyError, OSError) as e:
            logger.warning(f"Failed to load cached model {cache_key}: {e}")
            return None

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
        cache_path = self._get_cache_path(cache_key)
        cache_path.mkdir(parents=True, exist_ok=True)

        try:
            # Save each quantile model
            quantile_strs: list[str] = []
            for q, model in bundle.models.items():
                q_str = str(q)
                quantile_strs.append(q_str)
                model_path = cache_path / f"model_q{q_str}.txt"
                model.save_model(str(model_path))

            # Save metadata
            metadata = {
                "cache_key": cache_key,
                "created_at": time.time(),
                "expires_at": time.time() + ttl_seconds,
                "quantiles": quantile_strs,
                "feature_names": bundle.feature_names,
                "horizon": bundle.horizon,
                "params": {
                    "lags": bundle.params.lags,
                    "last_n_days_train": bundle.params.last_n_days_train,
                    "backtest_days": bundle.params.backtest_days,
                    "quantiles": bundle.params.quantiles,
                    "num_threads": bundle.params.num_threads,
                    "n_estimators": bundle.params.n_estimators,
                    "learning_rate": bundle.params.learning_rate,
                    "max_depth": bundle.params.max_depth,
                    "num_leaves": bundle.params.num_leaves,
                    "min_data_in_leaf": bundle.params.min_data_in_leaf,
                    "seed": bundle.params.seed,
                },
            }

            metadata_path = cache_path / "metadata.json"
            with open(metadata_path, "w") as f:
                json.dump(metadata, f, indent=2)

            logger.info(f"Cached model for {cache_key}")

        except OSError as e:
            logger.error(f"Failed to cache model {cache_key}: {e}")

    async def delete(self, cache_key: str) -> None:
        """Delete a cached model.

        Args:
            cache_key: Unique key for the model
        """
        import shutil

        cache_path = self._get_cache_path(cache_key)
        if cache_path.exists():
            shutil.rmtree(cache_path)
            logger.info(f"Deleted cached model {cache_key}")
