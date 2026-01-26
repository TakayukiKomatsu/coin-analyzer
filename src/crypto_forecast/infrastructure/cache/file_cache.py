"""File-based cache with TTL using SQLite."""

import json
import logging
import sqlite3
import time
from pathlib import Path
from typing import Any

from crypto_forecast.application.ports import CachePort

logger = logging.getLogger(__name__)


class FileCache(CachePort):
    """SQLite-based file cache with TTL support."""

    def __init__(self, cache_dir: str | Path = ".cache"):
        """Initialize the file cache.

        Args:
            cache_dir: Directory for cache files
        """
        self._cache_dir = Path(cache_dir)
        self._cache_dir.mkdir(parents=True, exist_ok=True)
        self._db_path = self._cache_dir / "cache.db"
        self._init_db()

    def _init_db(self) -> None:
        """Initialize the SQLite database."""
        with sqlite3.connect(self._db_path) as conn:
            conn.execute("""
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL,
                    expires_at REAL NOT NULL
                )
            """)
            conn.execute("CREATE INDEX IF NOT EXISTS idx_expires ON cache(expires_at)")
            conn.commit()

    def _cleanup_expired(self, conn: sqlite3.Connection) -> None:
        """Remove expired entries."""
        now = time.time()
        conn.execute("DELETE FROM cache WHERE expires_at < ?", (now,))

    async def get(self, key: str) -> Any | None:
        """Get a value from cache.

        Args:
            key: Cache key

        Returns:
            Cached value or None if not found/expired
        """
        now = time.time()

        with sqlite3.connect(self._db_path) as conn:
            cursor = conn.execute(
                "SELECT value, expires_at FROM cache WHERE key = ?",
                (key,),
            )
            row = cursor.fetchone()

            if row is None:
                return None

            value, expires_at = row
            if expires_at < now:
                # Expired, delete it
                conn.execute("DELETE FROM cache WHERE key = ?", (key,))
                conn.commit()
                return None

            try:
                return json.loads(value)
            except json.JSONDecodeError:
                logger.warning(f"Invalid JSON in cache for key: {key}")
                return None

    async def set(self, key: str, value: Any, ttl_seconds: int) -> None:
        """Set a value in cache.

        Args:
            key: Cache key
            value: Value to cache (must be JSON serializable)
            ttl_seconds: Time to live in seconds
        """
        expires_at = time.time() + ttl_seconds

        with sqlite3.connect(self._db_path) as conn:
            # Periodically cleanup (1% chance per write)
            import random

            if random.random() < 0.01:
                self._cleanup_expired(conn)

            conn.execute(
                """
                INSERT OR REPLACE INTO cache (key, value, expires_at)
                VALUES (?, ?, ?)
                """,
                (key, json.dumps(value), expires_at),
            )
            conn.commit()

    async def delete(self, key: str) -> None:
        """Delete a value from cache.

        Args:
            key: Cache key
        """
        with sqlite3.connect(self._db_path) as conn:
            conn.execute("DELETE FROM cache WHERE key = ?", (key,))
            conn.commit()

    async def clear(self) -> None:
        """Clear all cache entries."""
        with sqlite3.connect(self._db_path) as conn:
            conn.execute("DELETE FROM cache")
            conn.commit()
