"""Domain entities and value objects - framework independent."""

from dataclasses import dataclass, field
from datetime import date, datetime
from typing import Literal


@dataclass(frozen=True)
class Coin:
    """Value object representing a cryptocurrency."""

    coin_id: str
    symbol: str
    name: str


@dataclass(frozen=True)
class ResolvedCoin:
    """Coin resolution result with reason."""

    input_value: str
    coin: Coin
    resolution_reason: str


@dataclass(frozen=True)
class PricePoint:
    """Single price data point."""

    date: date
    price: float


@dataclass
class PriceSeries:
    """Time series of prices - mutable for building."""

    coin_id: str
    vs_currency: str
    points: list[PricePoint] = field(default_factory=list)

    def dates(self) -> list[date]:
        """Return list of dates."""
        return [p.date for p in self.points]

    def prices(self) -> list[float]:
        """Return list of prices."""
        return [p.price for p in self.points]

    def __len__(self) -> int:
        return len(self.points)


@dataclass(frozen=True)
class Metrics:
    """Calculated metrics for a coin."""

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


@dataclass(frozen=True)
class BacktestResult:
    """Backtest metrics for forecast validation."""

    mae: float
    mape: float


@dataclass(frozen=True)
class ForecastPoint:
    """Single forecast result."""

    horizon_days: int
    p50: float
    p10: float | None
    p90: float | None
    model_used: str
    backtest: BacktestResult | None


@dataclass
class CoinAnalysisResult:
    """Complete analysis result for a single coin."""

    coin_id: str
    metrics: Metrics
    forecasts: list[ForecastPoint] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


ModelType = Literal["ets", "arima", "auto", "drift"]
BackendType = Literal["polars", "pandas"]
