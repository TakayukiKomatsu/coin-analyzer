"""Pure forecasting utilities - framework independent.

This module contains only pure mathematical functions for forecasting.
Statistical model implementations (ETS, ARIMA) are in infrastructure layer.

We model log-prices because:
1. Log-prices are more suitable for time series modeling (approximately linear trends)
2. Prevents negative price predictions when converting back
3. Returns are additive in log space
"""

import math
from typing import Sequence

from .errors import InsufficientDataError


def log_prices(prices: Sequence[float]) -> list[float]:
    """Convert prices to log prices.

    Args:
        prices: Sequence of positive prices

    Returns:
        List of log prices (skips non-positive values)
    """
    return [math.log(p) for p in prices if p > 0]


def exp_price(log_price: float) -> float:
    """Convert log price back to price.

    Args:
        log_price: Log of price

    Returns:
        Original price
    """
    return math.exp(log_price)


def calculate_drift(log_prices_seq: Sequence[float]) -> float:
    """Calculate drift (mean log return) from log prices.

    Args:
        log_prices_seq: Sequence of log prices

    Returns:
        Mean log return (drift)

    Raises:
        InsufficientDataError: If not enough data points
    """
    if len(log_prices_seq) < 2:
        raise InsufficientDataError("Need at least 2 data points to calculate drift")

    log_returns = [
        log_prices_seq[i] - log_prices_seq[i - 1] for i in range(1, len(log_prices_seq))
    ]
    return sum(log_returns) / len(log_returns)


def calculate_volatility(log_prices_seq: Sequence[float]) -> float | None:
    """Calculate volatility from log prices.

    Args:
        log_prices_seq: Sequence of log prices

    Returns:
        Volatility (std of log returns), or None if insufficient data
    """
    if len(log_prices_seq) < 2:
        return None

    log_returns = [
        log_prices_seq[i] - log_prices_seq[i - 1] for i in range(1, len(log_prices_seq))
    ]
    return (sum(r**2 for r in log_returns) / len(log_returns)) ** 0.5


def drift_point_forecast(
    last_log_price: float,
    drift: float,
    horizon: int,
) -> float:
    """Calculate drift point forecast in price space.

    Forecast: P_hat = exp(log_P_T + h * drift)

    Args:
        last_log_price: Most recent log price
        drift: Mean log return
        horizon: Forecast horizon in days

    Returns:
        Forecasted price
    """
    forecast_log = last_log_price + horizon * drift
    return exp_price(forecast_log)


def drift_prediction_intervals(
    last_log_price: float,
    drift: float,
    horizon: int,
    volatility: float,
    z_score: float = 1.28,
) -> tuple[float, float]:
    """Calculate prediction intervals for drift forecast.

    Intervals are approximated assuming normal distribution:
    - p10/p90 approx= forecast +/- z * sigma * sqrt(h)

    Args:
        last_log_price: Most recent log price
        drift: Mean log return
        horizon: Forecast horizon in days
        volatility: Daily volatility (std of log returns)
        z_score: Z-score for confidence level (1.28 for 80% CI)

    Returns:
        Tuple of (lower_bound, upper_bound) prices
    """
    forecast_log = last_log_price + horizon * drift
    std_h = volatility * math.sqrt(horizon)

    lower_log = forecast_log - z_score * std_h
    upper_log = forecast_log + z_score * std_h

    return exp_price(lower_log), exp_price(upper_log)
