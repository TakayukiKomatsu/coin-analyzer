"""Pure functions for calculating financial metrics.

All functions are framework-independent, working with plain Python lists/floats.
"""

import math
from typing import Sequence


def log_returns(prices: Sequence[float]) -> list[float]:
    """Calculate log returns from price series.

    log_return[i] = ln(price[i] / price[i-1])

    Args:
        prices: List of prices (oldest first)

    Returns:
        List of log returns (length = len(prices) - 1)
    """
    if len(prices) < 2:
        return []
    return [math.log(prices[i] / prices[i - 1]) for i in range(1, len(prices))]


def mean(values: Sequence[float]) -> float:
    """Calculate arithmetic mean."""
    if not values:
        return 0.0
    return sum(values) / len(values)


def std(values: Sequence[float], ddof: int = 1) -> float:
    """Calculate standard deviation.

    Args:
        values: Sequence of values
        ddof: Delta degrees of freedom (1 for sample std)

    Returns:
        Standard deviation
    """
    n = len(values)
    if n <= ddof:
        return 0.0
    m = mean(values)
    variance = sum((x - m) ** 2 for x in values) / (n - ddof)
    return math.sqrt(variance)


def volatility_annualized(returns: Sequence[float], trading_days: int = 365) -> float:
    """Calculate annualized volatility from returns.

    Args:
        returns: Log returns (daily)
        trading_days: Number of trading days per year (365 for crypto)

    Returns:
        Annualized volatility
    """
    if len(returns) < 2:
        return 0.0
    return std(returns) * math.sqrt(trading_days)


def sma(prices: Sequence[float], period: int) -> float | None:
    """Calculate Simple Moving Average.

    Args:
        prices: Price series (oldest first)
        period: Number of periods

    Returns:
        SMA value or None if insufficient data
    """
    if len(prices) < period:
        return None
    return mean(prices[-period:])


def ema(prices: Sequence[float], period: int) -> float | None:
    """Calculate Exponential Moving Average.

    Args:
        prices: Price series (oldest first)
        period: Number of periods for smoothing factor

    Returns:
        EMA value or None if insufficient data
    """
    if len(prices) < period:
        return None

    # Smoothing factor
    alpha = 2 / (period + 1)

    # Initialize with SMA of first 'period' values
    ema_value = mean(prices[:period])

    # Apply EMA formula for remaining values
    for price in prices[period:]:
        ema_value = alpha * price + (1 - alpha) * ema_value

    return ema_value


def rsi(prices: Sequence[float], period: int = 14) -> float | None:
    """Calculate Relative Strength Index.

    RSI = 100 - (100 / (1 + RS))
    RS = Average Gain / Average Loss

    Args:
        prices: Price series (oldest first)
        period: RSI period (default 14)

    Returns:
        RSI value (0-100) or None if insufficient data
    """
    if len(prices) < period + 1:
        return None

    # Calculate price changes
    changes = [prices[i] - prices[i - 1] for i in range(1, len(prices))]

    # Separate gains and losses
    gains = [max(0, c) for c in changes]
    losses = [max(0, -c) for c in changes]

    # Initial average (SMA of first 'period' values)
    avg_gain = mean(gains[:period])
    avg_loss = mean(losses[:period])

    # Smooth with Wilder's smoothing (RMA)
    for i in range(period, len(gains)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period

    if avg_loss == 0:
        return 100.0 if avg_gain > 0 else 50.0

    rs = avg_gain / avg_loss
    return 100 - (100 / (1 + rs))


def max_drawdown(prices: Sequence[float]) -> float:
    """Calculate maximum drawdown.

    Max drawdown = max((peak - trough) / peak)

    Args:
        prices: Price series (oldest first)

    Returns:
        Maximum drawdown as a positive decimal (e.g., 0.25 = 25% drawdown)
    """
    if len(prices) < 2:
        return 0.0

    peak = prices[0]
    max_dd = 0.0

    for price in prices:
        if price > peak:
            peak = price
        dd = (peak - price) / peak
        if dd > max_dd:
            max_dd = dd

    return max_dd


def cumulative_return(prices: Sequence[float], days: int) -> float | None:
    """Calculate cumulative return over a period.

    Args:
        prices: Price series (oldest first, most recent at end)
        days: Number of days to look back

    Returns:
        Cumulative return as decimal or None if insufficient data
    """
    if len(prices) < days:
        return None

    # Get price 'days' ago and current price
    start_price = prices[-days]
    end_price = prices[-1]

    if start_price == 0:
        return None

    return (end_price - start_price) / start_price


def calculate_all_metrics(prices: Sequence[float]) -> dict[str, float | None]:
    """Calculate all metrics for a price series.

    Args:
        prices: Price series (oldest first)

    Returns:
        Dictionary with all calculated metrics
    """
    returns = log_returns(prices)

    return {
        "last_price": prices[-1] if prices else 0.0,
        "log_return_mean": mean(returns) if returns else 0.0,
        "vol_annualized": volatility_annualized(returns),
        "sma_7": sma(prices, 7),
        "sma_30": sma(prices, 30),
        "ema_12": ema(prices, 12),
        "ema_26": ema(prices, 26),
        "rsi_14": rsi(prices, 14),
        "max_drawdown": max_drawdown(prices),
        "cum_return_30d": cumulative_return(prices, 30),
        "cum_return_90d": cumulative_return(prices, 90),
        "cum_return_365d": cumulative_return(prices, 365),
    }
