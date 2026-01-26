"""FastAPI application entry point."""

import logging
import sys
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from pythonjsonlogger import jsonlogger
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded

from crypto_forecast import __version__
from crypto_forecast.infrastructure.web import RequestIdMiddleware, router
from crypto_forecast.infrastructure.web.middleware import get_request_id
from crypto_forecast.infrastructure.web.rate_limit import limiter
from crypto_forecast.infrastructure.web.settings import get_settings


def setup_logging() -> None:
    """Configure structured JSON logging."""

    class CustomJsonFormatter(jsonlogger.JsonFormatter):
        """Custom JSON formatter with request ID."""

        def add_fields(self, log_record, record, message_dict):
            super().add_fields(log_record, record, message_dict)
            log_record["level"] = record.levelname
            log_record["logger"] = record.name
            # Add request ID if available
            request_id = get_request_id()
            if request_id:
                log_record["request_id"] = request_id

    # Configure root logger
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(
        CustomJsonFormatter(
            fmt="%(timestamp)s %(level)s %(name)s %(message)s",
            rename_fields={"timestamp": "time"},
        )
    )

    logging.basicConfig(
        level=logging.INFO,
        handlers=[handler],
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan manager."""
    setup_logging()
    logger = logging.getLogger(__name__)
    logger.info(f"Starting crypto-forecast-service v{__version__}")
    yield
    logger.info("Shutting down crypto-forecast-service")


app = FastAPI(
    title="Crypto Forecast Service",
    description="Cryptocurrency price analysis and forecasting API",
    version=__version__,
    lifespan=lifespan,
)

# Configure rate limiting
settings = get_settings()
if settings.rate_limit_enabled:
    app.state.limiter = limiter
    app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)

# Add middleware
app.add_middleware(RequestIdMiddleware)

# Include routers
app.include_router(router)
