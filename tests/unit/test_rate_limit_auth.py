"""Unit tests for rate limiting and authentication."""

import os
from unittest.mock import patch

import pytest
from fastapi import HTTPException
from fastapi.testclient import TestClient

from crypto_forecast.infrastructure.web.auth import verify_api_key
from crypto_forecast.infrastructure.web.settings import Settings, get_settings


class TestSettings:
    """Tests for Settings configuration."""

    def test_default_settings(self):
        settings = Settings()
        assert settings.api_keys == ""
        assert settings.rate_limit_enabled is True
        assert settings.rate_limit_requests == 60
        assert settings.rate_limit_window == "minute"

    def test_auth_disabled_when_no_keys(self):
        settings = Settings()
        assert settings.auth_enabled is False
        assert settings.valid_api_keys == set()

    def test_auth_enabled_when_keys_present(self):
        settings = Settings(api_keys="key1,key2")
        assert settings.auth_enabled is True
        assert settings.valid_api_keys == {"key1", "key2"}

    def test_api_keys_parsing_with_whitespace(self):
        settings = Settings(api_keys=" key1 , key2 , key3 ")
        assert settings.valid_api_keys == {"key1", "key2", "key3"}

    def test_api_keys_ignores_empty_values(self):
        settings = Settings(api_keys="key1,,key2,")
        assert settings.valid_api_keys == {"key1", "key2"}


class TestVerifyApiKey:
    """Tests for API key verification."""

    @pytest.fixture
    def mock_request(self):
        from starlette.requests import Request
        from starlette.testclient import TestClient

        from crypto_forecast.main import app

        # Create a mock request
        client = TestClient(app)
        # Return a simple mock
        class MockRequest:
            pass
        return MockRequest()

    @pytest.mark.asyncio
    async def test_auth_disabled_allows_all(self, mock_request):
        """When no API keys configured, all requests allowed."""
        with patch(
            "crypto_forecast.infrastructure.web.auth.get_settings"
        ) as mock_settings:
            mock_settings.return_value = Settings(api_keys="")

            result = await verify_api_key(mock_request, None)
            assert result is None

    @pytest.mark.asyncio
    async def test_auth_enabled_requires_key(self, mock_request):
        """When API keys configured, key is required."""
        with patch(
            "crypto_forecast.infrastructure.web.auth.get_settings"
        ) as mock_settings:
            mock_settings.return_value = Settings(api_keys="valid_key")

            with pytest.raises(HTTPException) as exc_info:
                await verify_api_key(mock_request, None)

            assert exc_info.value.status_code == 401
            assert "Missing API key" in exc_info.value.detail

    @pytest.mark.asyncio
    async def test_auth_enabled_valid_key_accepted(self, mock_request):
        """Valid API key is accepted."""
        with patch(
            "crypto_forecast.infrastructure.web.auth.get_settings"
        ) as mock_settings:
            mock_settings.return_value = Settings(api_keys="valid_key")

            result = await verify_api_key(mock_request, "valid_key")
            assert result == "valid_key"

    @pytest.mark.asyncio
    async def test_auth_enabled_invalid_key_rejected(self, mock_request):
        """Invalid API key is rejected."""
        with patch(
            "crypto_forecast.infrastructure.web.auth.get_settings"
        ) as mock_settings:
            mock_settings.return_value = Settings(api_keys="valid_key")

            with pytest.raises(HTTPException) as exc_info:
                await verify_api_key(mock_request, "invalid_key")

            assert exc_info.value.status_code == 401
            assert "Invalid API key" in exc_info.value.detail


class TestRateLimitKey:
    """Tests for rate limit key generation."""

    def test_rate_limit_key_uses_api_key_when_present(self):
        from crypto_forecast.infrastructure.web.rate_limit import get_rate_limit_key

        class MockRequest:
            headers = {"X-API-Key": "test_key"}
            client = type("Client", (), {"host": "127.0.0.1"})()

        result = get_rate_limit_key(MockRequest())
        assert result == "api_key:test_key"

    def test_rate_limit_key_uses_ip_when_no_key(self):
        from crypto_forecast.infrastructure.web.rate_limit import get_rate_limit_key

        class MockRequest:
            headers = {}
            client = type("Client", (), {"host": "192.168.1.1"})()
            scope = {"type": "http"}

        result = get_rate_limit_key(MockRequest())
        # Should fall back to IP address
        assert "192.168.1.1" in result or "api_key" not in result


class TestRateLimitIntegration:
    """Integration tests for rate limiting."""

    @pytest.fixture
    def client(self):
        from crypto_forecast.main import app

        return TestClient(app)

    def test_rate_limit_string_from_settings(self):
        from crypto_forecast.infrastructure.web.rate_limit import get_rate_limit_string

        with patch(
            "crypto_forecast.infrastructure.web.rate_limit.get_settings"
        ) as mock_settings:
            mock_settings.return_value = Settings(
                rate_limit_requests=100, rate_limit_window="hour"
            )

            result = get_rate_limit_string()
            assert result == "100/hour"
