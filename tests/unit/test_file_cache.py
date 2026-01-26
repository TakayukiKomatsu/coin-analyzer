"""Unit tests for FileCache infrastructure adapter."""

import asyncio
import tempfile
from pathlib import Path

import pytest

from crypto_forecast.infrastructure.cache.file_cache import FileCache


class TestFileCacheInit:
    """Tests for FileCache initialization."""

    def test_creates_cache_directory(self, tmp_path: Path):
        cache_dir = tmp_path / "new_cache"
        assert not cache_dir.exists()

        FileCache(cache_dir=cache_dir)

        assert cache_dir.exists()
        assert cache_dir.is_dir()

    def test_creates_database_file(self, tmp_path: Path):
        FileCache(cache_dir=tmp_path)

        db_path = tmp_path / "cache.db"
        assert db_path.exists()

    def test_creates_cache_table(self, tmp_path: Path):
        import sqlite3

        FileCache(cache_dir=tmp_path)

        with sqlite3.connect(tmp_path / "cache.db") as conn:
            cursor = conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table' AND name='cache'"
            )
            assert cursor.fetchone() is not None


class TestFileCacheGet:
    """Tests for FileCache.get method."""

    @pytest.fixture
    def cache(self, tmp_path: Path) -> FileCache:
        return FileCache(cache_dir=tmp_path)

    def test_get_nonexistent_key_returns_none(self, cache: FileCache):
        result = asyncio.run(cache.get("nonexistent"))
        assert result is None

    def test_get_existing_key_returns_value(self, cache: FileCache):
        asyncio.run(cache.set("key", {"data": "value"}, ttl_seconds=60))
        result = asyncio.run(cache.get("key"))
        assert result == {"data": "value"}

    def test_get_expired_key_returns_none(self, cache: FileCache):
        asyncio.run(cache.set("key", "value", ttl_seconds=0))
        result = asyncio.run(cache.get("key"))
        assert result is None

    def test_get_handles_various_json_types(self, cache: FileCache):
        test_cases = [
            ("str", "string_value"),
            ("int", 42),
            ("float", 3.14),
            ("list", [1, 2, 3]),
            ("dict", {"nested": {"data": True}}),
            ("null", None),
            ("bool", True),
        ]

        for key, value in test_cases:
            asyncio.run(cache.set(key, value, ttl_seconds=60))
            result = asyncio.run(cache.get(key))
            assert result == value, f"Failed for {key}"


class TestFileCacheSet:
    """Tests for FileCache.set method."""

    @pytest.fixture
    def cache(self, tmp_path: Path) -> FileCache:
        return FileCache(cache_dir=tmp_path)

    def test_set_creates_entry(self, cache: FileCache):
        asyncio.run(cache.set("key", "value", ttl_seconds=60))
        assert asyncio.run(cache.get("key")) == "value"

    def test_set_overwrites_existing_entry(self, cache: FileCache):
        asyncio.run(cache.set("key", "old_value", ttl_seconds=60))
        asyncio.run(cache.set("key", "new_value", ttl_seconds=60))
        assert asyncio.run(cache.get("key")) == "new_value"

    def test_set_with_ttl(self, cache: FileCache):
        import sqlite3
        import time

        asyncio.run(cache.set("key", "value", ttl_seconds=100))

        # Verify expires_at is set correctly
        with sqlite3.connect(cache._db_path) as conn:
            cursor = conn.execute(
                "SELECT expires_at FROM cache WHERE key = ?", ("key",)
            )
            expires_at = cursor.fetchone()[0]
            expected = time.time() + 100
            assert abs(expires_at - expected) < 2  # Within 2 seconds


class TestFileCacheDelete:
    """Tests for FileCache.delete method."""

    @pytest.fixture
    def cache(self, tmp_path: Path) -> FileCache:
        return FileCache(cache_dir=tmp_path)

    def test_delete_removes_entry(self, cache: FileCache):
        asyncio.run(cache.set("key", "value", ttl_seconds=60))
        asyncio.run(cache.delete("key"))
        assert asyncio.run(cache.get("key")) is None

    def test_delete_nonexistent_key_does_not_raise(self, cache: FileCache):
        # Should not raise
        asyncio.run(cache.delete("nonexistent"))


class TestFileCacheClear:
    """Tests for FileCache.clear method."""

    @pytest.fixture
    def cache(self, tmp_path: Path) -> FileCache:
        return FileCache(cache_dir=tmp_path)

    def test_clear_removes_all_entries(self, cache: FileCache):
        asyncio.run(cache.set("key1", "value1", ttl_seconds=60))
        asyncio.run(cache.set("key2", "value2", ttl_seconds=60))
        asyncio.run(cache.set("key3", "value3", ttl_seconds=60))

        asyncio.run(cache.clear())

        assert asyncio.run(cache.get("key1")) is None
        assert asyncio.run(cache.get("key2")) is None
        assert asyncio.run(cache.get("key3")) is None
