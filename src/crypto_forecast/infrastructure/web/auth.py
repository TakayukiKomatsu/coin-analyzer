"""API authentication using API keys."""

from fastapi import HTTPException, Request, Security, status
from fastapi.security import APIKeyHeader

from .settings import get_settings

# API key header
api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


async def verify_api_key(
    request: Request,
    api_key: str | None = Security(api_key_header),
) -> str | None:
    """Verify API key from header.

    If authentication is enabled (API keys are configured), validates the key.
    If authentication is disabled, allows all requests.

    Args:
        request: FastAPI request
        api_key: API key from header

    Returns:
        The API key if valid, None if auth is disabled

    Raises:
        HTTPException: If authentication is enabled and key is invalid/missing
    """
    settings = get_settings()

    # If no API keys configured, auth is disabled
    if not settings.auth_enabled:
        return None

    # Auth is enabled, require valid key
    if not api_key:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Missing API key. Provide X-API-Key header.",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    if api_key not in settings.valid_api_keys:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid API key",
            headers={"WWW-Authenticate": "ApiKey"},
        )

    return api_key
