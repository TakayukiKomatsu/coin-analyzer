"""Data Transfer Objects for application layer."""

from dataclasses import dataclass, field
from typing import Literal


@dataclass
class MLConfigDTO:
    """ML configuration for forecast request."""

    lags: int = 30
    last_n_days_train: int = 365
    backtest_days: int = 60
    quantiles: list[float] = field(default_factory=lambda: [0.1, 0.5, 0.9])
    num_threads: int = 4
    n_estimators: int = 500
    learning_rate: float = 0.05
    max_depth: int = 6
    num_leaves: int = 31
    min_data_in_leaf: int = 20


@dataclass
class ForecastRequestDTO:
    """Input DTO for forecast request."""

    coins: list[str]
    vs_currency: str = "usd"
    days_history: int = 365
    horizons_days: list[int] = field(default_factory=lambda: [7, 30])
    model: Literal["ml", "ets", "arima", "auto", "drift"] = "auto"
    use_cache: bool = True
    include_series: bool = False
    backend: Literal["polars", "pandas"] = "polars"
    ml: MLConfigDTO = field(default_factory=MLConfigDTO)


@dataclass
class ResolvedCoinDTO:
    """Output DTO for resolved coin."""

    input: str
    coin_id: str
    symbol: str
    name: str
    resolution_reason: str


@dataclass
class MetricsDTO:
    """Output DTO for metrics."""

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


@dataclass
class BacktestDTO:
    """Output DTO for backtest results."""

    mae: float
    mape: float
    mae_return: float | None = None  # MAE on log returns


@dataclass
class ForecastPointDTO:
    """Output DTO for a single forecast."""

    horizon_days: int
    p50: float
    p10: float | None
    p90: float | None
    model_used: str
    backtest: BacktestDTO | None


@dataclass
class CoinResultDTO:
    """Output DTO for a single coin's analysis."""

    coin_id: str
    metrics: MetricsDTO
    forecast: list[ForecastPointDTO]
    warnings: list[str]
    series: list[dict[str, str | float]] | None = None  # Optional price series


@dataclass
class ForecastResponseDTO:
    """Output DTO for complete forecast response."""

    request_id: str
    timestamp: str
    resolved_coins: list[ResolvedCoinDTO]
    results: list[CoinResultDTO]
    disclaimer: str = (
        "This is not financial advice. Cryptocurrency investments carry high risk. "
        "Past performance does not guarantee future results. Forecasts are uncertain and may fail."
    )
