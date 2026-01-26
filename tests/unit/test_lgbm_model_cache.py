"""Unit tests for LightGBMModelCache infrastructure adapter."""

import asyncio
import json
import tempfile
from pathlib import Path

import numpy as np
import pytest

from crypto_forecast.application.ports import MLParams, ModelBundle
from crypto_forecast.infrastructure.ml.lgbm_model_cache import LightGBMModelCache


# Check if LightGBM can actually be loaded (requires libomp on macOS)
def _can_load_lightgbm() -> bool:
    try:
        import lightgbm as lgb

        # Try to create a small model to verify it works
        lgb.Dataset(np.array([[1, 2], [3, 4]]), label=np.array([0, 1]))
        return True
    except (ImportError, OSError):
        return False


LIGHTGBM_AVAILABLE = _can_load_lightgbm()
requires_lightgbm = pytest.mark.skipif(
    not LIGHTGBM_AVAILABLE, reason="LightGBM not available (missing libomp?)"
)


class TestLightGBMModelCacheInit:
    """Tests for LightGBMModelCache initialization."""

    def test_creates_cache_directory(self, tmp_path: Path):
        cache_dir = tmp_path / "model_cache"
        assert not cache_dir.exists()

        LightGBMModelCache(cache_dir=cache_dir)

        assert cache_dir.exists()
        assert cache_dir.is_dir()

    def test_uses_default_directory(self):
        cache = LightGBMModelCache()
        assert cache._cache_dir.name == "models"


class TestLightGBMModelCacheGet:
    """Tests for LightGBMModelCache.get method."""

    @pytest.fixture
    def cache(self, tmp_path: Path) -> LightGBMModelCache:
        return LightGBMModelCache(cache_dir=tmp_path)

    def test_get_nonexistent_returns_none(self, cache: LightGBMModelCache):
        result = asyncio.run(cache.get("nonexistent_key"))
        assert result is None

    def test_get_expired_returns_none(self, cache: LightGBMModelCache, tmp_path: Path):
        # Create a metadata file with expired timestamp
        cache_path = tmp_path / "expired_key"
        cache_path.mkdir()

        metadata = {
            "cache_key": "expired_key",
            "created_at": 0,
            "expires_at": 0,  # Already expired
            "quantiles": ["0.5"],
            "feature_names": ["f1", "f2"],
            "horizon": 7,
            "params": {
                "lags": 30,
                "last_n_days_train": 365,
                "backtest_days": 60,
                "quantiles": [0.5],
                "num_threads": 4,
                "n_estimators": 100,
                "learning_rate": 0.05,
                "max_depth": 6,
                "num_leaves": 31,
                "min_data_in_leaf": 20,
            },
        }

        with open(cache_path / "metadata.json", "w") as f:
            json.dump(metadata, f)

        result = asyncio.run(cache.get("expired_key"))
        assert result is None


@requires_lightgbm
class TestLightGBMModelCacheSetAndGet:
    """Tests for set and get with actual LightGBM models."""

    @pytest.fixture
    def cache(self, tmp_path: Path) -> LightGBMModelCache:
        return LightGBMModelCache(cache_dir=tmp_path)

    @pytest.fixture
    def trained_bundle(self):
        import lightgbm as lgb

        np.random.seed(42)
        X_train = np.random.randn(100, 5)
        y_train = np.random.randn(100)

        models = {}
        for q in [0.1, 0.5, 0.9]:
            train_data = lgb.Dataset(X_train, label=y_train)
            params = {
                "objective": "quantile",
                "alpha": q,
                "num_threads": 1,
                "verbose": -1,
                "seed": 42,
            }
            model = lgb.train(params, train_data, num_boost_round=10)
            models[q] = model

        return ModelBundle(
            models=models,
            feature_names=["f1", "f2", "f3", "f4", "f5"],
            horizon=7,
            params=MLParams(n_estimators=10, quantiles=[0.1, 0.5, 0.9]),
        )

    def test_set_and_get_roundtrip(
        self, cache: LightGBMModelCache, trained_bundle: ModelBundle
    ):
        # Set
        asyncio.run(cache.set("test_key", trained_bundle, ttl_seconds=3600))

        # Get
        loaded = asyncio.run(cache.get("test_key"))

        assert loaded is not None
        assert loaded.horizon == trained_bundle.horizon
        assert loaded.feature_names == trained_bundle.feature_names
        assert set(loaded.models.keys()) == set(trained_bundle.models.keys())

    def test_get_preserves_predictions(
        self, cache: LightGBMModelCache, trained_bundle: ModelBundle
    ):
        asyncio.run(cache.set("test_key", trained_bundle, ttl_seconds=3600))
        loaded = asyncio.run(cache.get("test_key"))

        # Make predictions with both bundles
        X_test = np.random.randn(1, 5)

        for q in [0.1, 0.5, 0.9]:
            original_pred = trained_bundle.models[q].predict(X_test)
            loaded_pred = loaded.models[q].predict(X_test)

            np.testing.assert_array_almost_equal(original_pred, loaded_pred)

    def test_get_preserves_params(
        self, cache: LightGBMModelCache, trained_bundle: ModelBundle
    ):
        asyncio.run(cache.set("test_key", trained_bundle, ttl_seconds=3600))
        loaded = asyncio.run(cache.get("test_key"))

        assert loaded.params.n_estimators == trained_bundle.params.n_estimators
        assert loaded.params.quantiles == trained_bundle.params.quantiles
        assert loaded.params.lags == trained_bundle.params.lags


class TestLightGBMModelCacheDelete:
    """Tests for LightGBMModelCache.delete method."""

    @pytest.fixture
    def cache(self, tmp_path: Path) -> LightGBMModelCache:
        return LightGBMModelCache(cache_dir=tmp_path)

    def test_delete_removes_directory(self, cache: LightGBMModelCache, tmp_path: Path):
        # Create a cache entry manually
        cache_path = tmp_path / "delete_key"
        cache_path.mkdir()
        (cache_path / "test.txt").write_text("test")

        assert cache_path.exists()

        asyncio.run(cache.delete("delete_key"))

        assert not cache_path.exists()

    def test_delete_nonexistent_does_not_raise(self, cache: LightGBMModelCache):
        # Should not raise
        asyncio.run(cache.delete("nonexistent"))
