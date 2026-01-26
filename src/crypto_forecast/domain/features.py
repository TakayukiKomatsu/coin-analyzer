"""Pure feature engineering for ML - numpy only, framework independent.

Features are designed to be causal (no future data leakage).
All features use only data up to time t to predict y_{t+h}.
"""

import numpy as np
from dataclasses import dataclass
from typing import Sequence


@dataclass
class FeatureDataset:
    """Dataset for supervised learning.

    Attributes:
        X: Feature matrix (n_samples, n_features)
        y: Target array (n_samples,)
        dates: List of dates corresponding to each sample (prediction base date)
        feature_names: Names of features for interpretability
        horizon: Forecast horizon used to create targets
    """

    X: np.ndarray
    y: np.ndarray
    dates: list
    feature_names: list[str]
    horizon: int


def log_returns_array(prices: np.ndarray) -> np.ndarray:
    """Calculate log returns from price array.

    Args:
        prices: 1D price array

    Returns:
        Log returns array (length = len(prices) - 1)
    """
    return np.diff(np.log(prices))


def rolling_mean(arr: np.ndarray, window: int) -> np.ndarray:
    """Calculate rolling mean with NaN for insufficient data.

    Args:
        arr: Input array
        window: Window size

    Returns:
        Rolling mean array (same length as input)
    """
    result = np.full_like(arr, np.nan, dtype=np.float64)
    for i in range(window - 1, len(arr)):
        result[i] = np.mean(arr[i - window + 1 : i + 1])
    return result


def rolling_std(arr: np.ndarray, window: int) -> np.ndarray:
    """Calculate rolling standard deviation with NaN for insufficient data.

    Args:
        arr: Input array
        window: Window size

    Returns:
        Rolling std array (same length as input)
    """
    result = np.full_like(arr, np.nan, dtype=np.float64)
    for i in range(window - 1, len(arr)):
        result[i] = np.std(arr[i - window + 1 : i + 1], ddof=1)
    return result


def rolling_max(arr: np.ndarray, window: int) -> np.ndarray:
    """Calculate rolling maximum.

    Args:
        arr: Input array
        window: Window size

    Returns:
        Rolling max array
    """
    result = np.full_like(arr, np.nan, dtype=np.float64)
    for i in range(window - 1, len(arr)):
        result[i] = np.max(arr[i - window + 1 : i + 1])
    return result


def calculate_rsi_array(prices: np.ndarray, period: int = 14) -> np.ndarray:
    """Calculate RSI for full price array.

    Args:
        prices: Price array
        period: RSI period

    Returns:
        RSI array (same length, NaN where insufficient data)
    """
    result = np.full(len(prices), np.nan, dtype=np.float64)

    if len(prices) < period + 1:
        return result

    changes = np.diff(prices)
    gains = np.maximum(changes, 0)
    losses = np.maximum(-changes, 0)

    # Initial averages
    avg_gain = np.mean(gains[:period])
    avg_loss = np.mean(losses[:period])

    # First RSI value
    if avg_loss == 0:
        result[period] = 100.0 if avg_gain > 0 else 50.0
    else:
        rs = avg_gain / avg_loss
        result[period] = 100 - (100 / (1 + rs))

    # Smoothed RSI
    for i in range(period, len(changes)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period

        if avg_loss == 0:
            result[i + 1] = 100.0 if avg_gain > 0 else 50.0
        else:
            rs = avg_gain / avg_loss
            result[i + 1] = 100 - (100 / (1 + rs))

    return result


def build_features(
    prices: Sequence[float],
    dates: Sequence,
    horizon: int,
    lags: int = 30,
) -> FeatureDataset:
    """Build supervised dataset for ML forecasting.

    Creates features that are strictly causal (no lookahead).

    Target: y_h(t) = log(P_{t+h} / P_t) = future log return over horizon h

    Features (all using data up to and including time t):
    - Lags of returns: r_{t-1}, r_{t-2}, ..., r_{t-lags}
    - Rolling mean of returns (7, 30 days)
    - Rolling std of returns (7, 30 days)
    - Momentum: log(P_t / P_{t-7}), log(P_t / P_{t-30})
    - RSI(14)
    - Z-score of price vs SMA(30)
    - Current drawdown from 90-day rolling peak

    Args:
        prices: Price series (oldest first)
        dates: Corresponding dates
        horizon: Forecast horizon in days
        lags: Number of return lags to include

    Returns:
        FeatureDataset with X, y, dates, and feature names
    """
    prices_arr = np.array(prices, dtype=np.float64)
    n = len(prices_arr)

    if n < lags + horizon + 30:
        raise ValueError(
            f"Need at least {lags + horizon + 30} data points, got {n}"
        )

    # Log returns: r_t = log(P_t / P_{t-1})
    log_returns = log_returns_array(prices_arr)  # length n-1

    # Pad returns to align with prices (index 0 is NaN)
    returns_aligned = np.full(n, np.nan, dtype=np.float64)
    returns_aligned[1:] = log_returns

    # Rolling statistics of returns
    roll_mean_7 = rolling_mean(returns_aligned, 7)
    roll_mean_30 = rolling_mean(returns_aligned, 30)
    roll_std_7 = rolling_std(returns_aligned, 7)
    roll_std_30 = rolling_std(returns_aligned, 30)

    # Momentum: log(P_t / P_{t-k})
    momentum_7 = np.full(n, np.nan, dtype=np.float64)
    momentum_7[7:] = np.log(prices_arr[7:] / prices_arr[:-7])

    momentum_30 = np.full(n, np.nan, dtype=np.float64)
    momentum_30[30:] = np.log(prices_arr[30:] / prices_arr[:-30])

    # RSI
    rsi = calculate_rsi_array(prices_arr, 14)

    # SMA(30) and Z-score
    sma_30 = rolling_mean(prices_arr, 30)
    price_zscore = np.full(n, np.nan, dtype=np.float64)
    std_30 = rolling_std(prices_arr, 30)
    valid_std = std_30 > 0
    price_zscore[valid_std] = (prices_arr[valid_std] - sma_30[valid_std]) / std_30[valid_std]

    # Drawdown from 90-day rolling peak
    peak_90 = rolling_max(prices_arr, 90)
    drawdown = np.full(n, np.nan, dtype=np.float64)
    valid_peak = peak_90 > 0
    drawdown[valid_peak] = (peak_90[valid_peak] - prices_arr[valid_peak]) / peak_90[valid_peak]

    # Build feature matrix
    # We need enough history for lags and enough future for target
    # Valid range: [max(lags, 30, 90) ... n - horizon - 1]
    min_idx = max(lags, 90)
    max_idx = n - horizon

    if max_idx <= min_idx:
        raise ValueError("Not enough data points after accounting for lags and horizon")

    valid_indices = list(range(min_idx, max_idx))
    n_samples = len(valid_indices)

    # Feature names
    feature_names = []
    feature_names.extend([f"lag_{i+1}" for i in range(lags)])
    feature_names.extend([
        "roll_mean_7", "roll_mean_30",
        "roll_std_7", "roll_std_30",
        "momentum_7", "momentum_30",
        "rsi_14",
        "price_zscore_30",
        "drawdown_90",
    ])

    n_features = len(feature_names)
    X = np.zeros((n_samples, n_features), dtype=np.float64)
    y = np.zeros(n_samples, dtype=np.float64)
    sample_dates = []

    for row, t in enumerate(valid_indices):
        col = 0

        # Lag features: r_{t-1}, r_{t-2}, ..., r_{t-lags}
        for lag in range(1, lags + 1):
            X[row, col] = returns_aligned[t - lag + 1] if t - lag + 1 >= 0 else np.nan
            col += 1

        # Rolling stats
        X[row, col] = roll_mean_7[t]
        col += 1
        X[row, col] = roll_mean_30[t]
        col += 1
        X[row, col] = roll_std_7[t]
        col += 1
        X[row, col] = roll_std_30[t]
        col += 1

        # Momentum
        X[row, col] = momentum_7[t]
        col += 1
        X[row, col] = momentum_30[t]
        col += 1

        # RSI
        X[row, col] = rsi[t]
        col += 1

        # Price Z-score
        X[row, col] = price_zscore[t]
        col += 1

        # Drawdown
        X[row, col] = drawdown[t]
        col += 1

        # Target: log return over horizon
        y[row] = np.log(prices_arr[t + horizon] / prices_arr[t])

        sample_dates.append(dates[t])

    # Handle any remaining NaN in features (fill with 0)
    X = np.nan_to_num(X, nan=0.0)

    return FeatureDataset(
        X=X,
        y=y,
        dates=sample_dates,
        feature_names=feature_names,
        horizon=horizon,
    )


def prepare_prediction_features(
    prices: Sequence[float],
    dates: Sequence,
    lags: int = 30,
) -> tuple[np.ndarray, list[str]]:
    """Prepare features for the latest data point (for prediction).

    Args:
        prices: Price series (oldest first)
        dates: Corresponding dates
        lags: Number of return lags

    Returns:
        Tuple of (feature vector shape (1, n_features), feature_names)
    """
    prices_arr = np.array(prices, dtype=np.float64)
    n = len(prices_arr)

    if n < max(lags, 90) + 1:
        raise ValueError(f"Need at least {max(lags, 90) + 1} data points")

    # Calculate all the same features for the last point
    log_returns = log_returns_array(prices_arr)
    returns_aligned = np.full(n, np.nan, dtype=np.float64)
    returns_aligned[1:] = log_returns

    roll_mean_7 = rolling_mean(returns_aligned, 7)
    roll_mean_30 = rolling_mean(returns_aligned, 30)
    roll_std_7 = rolling_std(returns_aligned, 7)
    roll_std_30 = rolling_std(returns_aligned, 30)

    momentum_7 = np.log(prices_arr[-1] / prices_arr[-8]) if n >= 8 else 0.0
    momentum_30 = np.log(prices_arr[-1] / prices_arr[-31]) if n >= 31 else 0.0

    rsi = calculate_rsi_array(prices_arr, 14)

    sma_30 = rolling_mean(prices_arr, 30)
    std_30 = rolling_std(prices_arr, 30)
    price_zscore = (
        (prices_arr[-1] - sma_30[-1]) / std_30[-1]
        if std_30[-1] > 0 else 0.0
    )

    peak_90 = rolling_max(prices_arr, 90)
    drawdown = (peak_90[-1] - prices_arr[-1]) / peak_90[-1] if peak_90[-1] > 0 else 0.0

    # Build feature vector
    feature_names = []
    feature_names.extend([f"lag_{i+1}" for i in range(lags)])
    feature_names.extend([
        "roll_mean_7", "roll_mean_30",
        "roll_std_7", "roll_std_30",
        "momentum_7", "momentum_30",
        "rsi_14",
        "price_zscore_30",
        "drawdown_90",
    ])

    X = np.zeros((1, len(feature_names)), dtype=np.float64)
    col = 0

    # Lags
    t = n - 1
    for lag in range(1, lags + 1):
        X[0, col] = returns_aligned[t - lag + 1] if t - lag + 1 >= 0 else 0.0
        col += 1

    X[0, col] = roll_mean_7[t] if not np.isnan(roll_mean_7[t]) else 0.0
    col += 1
    X[0, col] = roll_mean_30[t] if not np.isnan(roll_mean_30[t]) else 0.0
    col += 1
    X[0, col] = roll_std_7[t] if not np.isnan(roll_std_7[t]) else 0.0
    col += 1
    X[0, col] = roll_std_30[t] if not np.isnan(roll_std_30[t]) else 0.0
    col += 1

    X[0, col] = momentum_7
    col += 1
    X[0, col] = momentum_30
    col += 1

    X[0, col] = rsi[t] if not np.isnan(rsi[t]) else 50.0
    col += 1

    X[0, col] = price_zscore
    col += 1

    X[0, col] = drawdown
    col += 1

    return X, feature_names


def reconstruct_price(
    base_price: float,
    log_return_forecast: float,
) -> float:
    """Reconstruct price from log return forecast.

    P_hat = P_base * exp(y_hat)

    Args:
        base_price: Price at prediction time (P_t)
        log_return_forecast: Predicted log return over horizon

    Returns:
        Predicted price
    """
    return base_price * np.exp(log_return_forecast)
