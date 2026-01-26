"""FastAPI router and endpoints."""

from typing import Literal

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field

from crypto_forecast import __version__
from crypto_forecast.application.dto import ForecastRequestDTO, MLConfigDTO

from .auth import verify_api_key
from .dependencies import UseCaseDep
from .rate_limit import get_rate_limit_string, limiter
from .settings import get_settings

router = APIRouter()


# Pydantic models for API
class MLConfig(BaseModel):
    """ML configuration for request."""

    lags: int = Field(default=30, ge=5, le=60)
    last_n_days_train: int = Field(default=365, ge=60, le=730)
    backtest_days: int = Field(default=60, ge=10, le=120)
    quantiles: list[float] = Field(default=[0.1, 0.5, 0.9])
    num_threads: int = Field(default=4, ge=1, le=8)
    n_estimators: int = Field(default=500, ge=100, le=1000)
    learning_rate: float = Field(default=0.05, ge=0.01, le=0.3)
    max_depth: int = Field(default=6, ge=2, le=10)
    num_leaves: int = Field(default=31, ge=8, le=64)
    min_data_in_leaf: int = Field(default=20, ge=5, le=50)


class ForecastRequest(BaseModel):
    """Request model for forecast endpoint."""

    coins: list[str] = Field(..., min_length=1, max_length=10)
    vs_currency: str = Field(default="usd", pattern="^[a-z]{3,5}$")
    days_history: int = Field(default=365, ge=30, le=730)
    horizons_days: list[int] = Field(default=[7, 30])
    model: Literal["ml", "ets", "arima", "auto", "drift"] = Field(default="auto")
    use_cache: bool = Field(default=True)
    include_series: bool = Field(default=False)
    backend: Literal["polars", "pandas"] = Field(default="polars")
    ml: MLConfig | None = Field(default=None)


class BacktestResponse(BaseModel):
    """Backtest results in response."""

    mae: float
    mape: float
    mae_return: float | None = None


class ForecastPointResponse(BaseModel):
    """Single forecast point in response."""

    horizon_days: int
    p50: float
    p10: float | None
    p90: float | None
    model_used: str
    backtest: BacktestResponse | None


class MetricsResponse(BaseModel):
    """Metrics in response."""

    last_price: float
    log_return_mean: float
    vol_annualized: float
    sma_7: float | None
    sma_30: float | None
    ema_12: float | None
    ema_26: float | None
    rsi_14: float | None
    max_drawdown: float
    cum_return_30d: float | None
    cum_return_90d: float | None
    cum_return_365d: float | None


class ResolvedCoinResponse(BaseModel):
    """Resolved coin in response."""

    input: str
    coin_id: str
    symbol: str
    name: str
    resolution_reason: str


class CoinResultResponse(BaseModel):
    """Single coin result in response."""

    coin_id: str
    metrics: MetricsResponse
    forecast: list[ForecastPointResponse]
    warnings: list[str]
    series: list[dict] | None = None


class ForecastResponse(BaseModel):
    """Complete forecast response."""

    request_id: str
    timestamp: str
    resolved_coins: list[ResolvedCoinResponse]
    results: list[CoinResultResponse]
    disclaimer: str


class HealthResponse(BaseModel):
    """Health check response."""

    status: str
    version: str


@router.get("/health", response_model=HealthResponse)
async def health_check() -> HealthResponse:
    """Health check endpoint."""
    return HealthResponse(status="healthy", version=__version__)


@router.post("/v1/forecast", response_model=ForecastResponse)
@limiter.limit(get_rate_limit_string)
async def forecast(
    request: Request,
    body: ForecastRequest,
    use_case: UseCaseDep,
    api_key: str | None = Depends(verify_api_key),
) -> ForecastResponse:
    """Analyze and forecast cryptocurrency prices.

    This endpoint:
    1. Resolves coin symbols/names to CoinGecko IDs
    2. Fetches historical price data
    3. Calculates technical metrics (SMA, EMA, RSI, volatility, etc.)
    4. Generates price forecasts for specified horizons using ML or statistical models
    5. Returns backtest results where available

    Model options:
    - ml: LightGBM quantile regression
    - ets: Exponential smoothing
    - arima: ARIMA with automatic order selection
    - auto: Try ML first, fallback to ETS, then drift
    - drift: Simple random walk with drift
    """
    try:
        # Convert ML config
        ml_config = MLConfigDTO()
        if body.ml:
            ml_config = MLConfigDTO(
                lags=body.ml.lags,
                last_n_days_train=body.ml.last_n_days_train,
                backtest_days=body.ml.backtest_days,
                quantiles=body.ml.quantiles,
                num_threads=body.ml.num_threads,
                n_estimators=body.ml.n_estimators,
                learning_rate=body.ml.learning_rate,
                max_depth=body.ml.max_depth,
                num_leaves=body.ml.num_leaves,
                min_data_in_leaf=body.ml.min_data_in_leaf,
            )

        # Convert to internal DTO
        dto = ForecastRequestDTO(
            coins=body.coins,
            vs_currency=body.vs_currency,
            days_history=body.days_history,
            horizons_days=body.horizons_days,
            model=body.model,
            use_cache=body.use_cache,
            include_series=body.include_series,
            backend=body.backend,
            ml=ml_config,
        )

        # Execute use case
        result = await use_case.execute(dto)

        # Convert to response model
        return ForecastResponse(
            request_id=result.request_id,
            timestamp=result.timestamp,
            resolved_coins=[
                ResolvedCoinResponse(
                    input=rc.input,
                    coin_id=rc.coin_id,
                    symbol=rc.symbol,
                    name=rc.name,
                    resolution_reason=rc.resolution_reason,
                )
                for rc in result.resolved_coins
            ],
            results=[
                CoinResultResponse(
                    coin_id=cr.coin_id,
                    metrics=MetricsResponse(
                        last_price=cr.metrics.last_price,
                        log_return_mean=cr.metrics.log_return_mean,
                        vol_annualized=cr.metrics.vol_annualized,
                        sma_7=cr.metrics.sma_7,
                        sma_30=cr.metrics.sma_30,
                        ema_12=cr.metrics.ema_12,
                        ema_26=cr.metrics.ema_26,
                        rsi_14=cr.metrics.rsi_14,
                        max_drawdown=cr.metrics.max_drawdown,
                        cum_return_30d=cr.metrics.cum_return_30d,
                        cum_return_90d=cr.metrics.cum_return_90d,
                        cum_return_365d=cr.metrics.cum_return_365d,
                    ),
                    forecast=[
                        ForecastPointResponse(
                            horizon_days=fp.horizon_days,
                            p50=fp.p50,
                            p10=fp.p10,
                            p90=fp.p90,
                            model_used=fp.model_used,
                            backtest=(
                                BacktestResponse(
                                    mae=fp.backtest.mae,
                                    mape=fp.backtest.mape,
                                    mae_return=fp.backtest.mae_return,
                                )
                                if fp.backtest
                                else None
                            ),
                        )
                        for fp in cr.forecast
                    ],
                    warnings=cr.warnings,
                    series=cr.series,
                )
                for cr in result.results
            ],
            disclaimer=result.disclaimer,
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
