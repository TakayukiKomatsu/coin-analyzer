"""Pure forecasting algorithms - framework independent.

We model log-prices because:
1. Log-prices are more suitable for time series modeling (approximately linear trends)
2. Prevents negative price predictions when converting back
3. Returns are additive in log space

Approaches:
- ETS: Exponential smoothing (Holt-Winters without seasonality for daily data)
- ARIMA: Auto-regressive with simple order selection
- Drift: Random walk with drift (baseline/fallback)
"""

import math
from dataclasses import dataclass
from typing import Literal, Sequence

from .entities import BacktestResult
from .errors import ForecastingError, InsufficientDataError


@dataclass
class ForecastResult:
    """Result from a forecasting model."""

    point_forecast: float  # p50 prediction
    lower_bound: float | None  # p10
    upper_bound: float | None  # p90
    model_name: str


def _log_prices(prices: Sequence[float]) -> list[float]:
    """Convert prices to log prices."""
    return [math.log(p) for p in prices if p > 0]


def _exp_price(log_price: float) -> float:
    """Convert log price back to price."""
    return math.exp(log_price)


def drift_forecast(
    prices: Sequence[float],
    horizon: int,
    vol_for_intervals: float | None = None,
) -> ForecastResult:
    """Random walk with drift forecast.

    The drift is estimated as the mean log return.
    Forecast: log_price_T+h = log_price_T + h * drift

    Intervals are approximated using historical volatility:
    - p10/p90 ≈ forecast ± 1.28 * σ * √h (assuming normal distribution)

    Args:
        prices: Historical prices (oldest first)
        horizon: Forecast horizon in days
        vol_for_intervals: Daily volatility for interval calculation

    Returns:
        ForecastResult with point forecast and optional intervals
    """
    if len(prices) < 10:
        raise InsufficientDataError("Need at least 10 data points for drift forecast")

    log_prices = _log_prices(prices)
    if len(log_prices) < 10:
        raise InsufficientDataError("Not enough positive prices for log transformation")

    # Calculate drift (mean log return)
    log_returns = [log_prices[i] - log_prices[i - 1] for i in range(1, len(log_prices))]
    drift = sum(log_returns) / len(log_returns)

    # Point forecast
    last_log_price = log_prices[-1]
    forecast_log = last_log_price + horizon * drift
    point_forecast = _exp_price(forecast_log)

    # Intervals using volatility
    lower, upper = None, None
    if vol_for_intervals is not None and vol_for_intervals > 0:
        # z-score for 10th/90th percentile
        z = 1.28
        std_h = vol_for_intervals * math.sqrt(horizon)
        lower = _exp_price(forecast_log - z * std_h)
        upper = _exp_price(forecast_log + z * std_h)

    return ForecastResult(
        point_forecast=point_forecast,
        lower_bound=lower,
        upper_bound=upper,
        model_name="drift",
    )


def ets_forecast(
    prices: Sequence[float],
    horizon: int,
) -> ForecastResult:
    """Exponential smoothing forecast using statsmodels.

    Uses Holt's linear trend method (additive trend, no seasonality).
    Applied to log-prices for better properties.

    Note: This function imports statsmodels lazily to keep domain pure
    for simple use cases. The dependency is injected at runtime.

    Args:
        prices: Historical prices (oldest first)
        horizon: Forecast horizon in days

    Returns:
        ForecastResult with point forecast and prediction intervals
    """
    if len(prices) < 30:
        raise InsufficientDataError("Need at least 30 data points for ETS forecast")

    log_prices = _log_prices(prices)
    if len(log_prices) < 30:
        raise InsufficientDataError("Not enough positive prices for ETS")

    try:
        # Lazy import to avoid hard dependency in domain
        from statsmodels.tsa.holtwinters import ExponentialSmoothing

        # Fit Holt's linear trend model
        model = ExponentialSmoothing(
            log_prices,
            trend="add",
            seasonal=None,
            damped_trend=True,
        )
        fitted = model.fit(optimized=True)

        # Forecast
        forecast = fitted.forecast(horizon)
        point_log = forecast[-1] if hasattr(forecast, "__len__") else forecast

        # Get prediction intervals from simulation
        # statsmodels doesn't directly give intervals for ETS, approximate with residuals
        residuals = fitted.resid
        residual_std = (sum(r**2 for r in residuals) / len(residuals)) ** 0.5

        z = 1.28
        std_h = residual_std * math.sqrt(horizon)
        lower_log = point_log - z * std_h
        upper_log = point_log + z * std_h

        return ForecastResult(
            point_forecast=_exp_price(point_log),
            lower_bound=_exp_price(lower_log),
            upper_bound=_exp_price(upper_log),
            model_name="ets",
        )

    except Exception as e:
        raise ForecastingError(f"ETS model failed: {e}")


def arima_forecast(
    prices: Sequence[float],
    horizon: int,
    max_p: int = 3,
    max_d: int = 1,
    max_q: int = 3,
) -> ForecastResult:
    """ARIMA forecast with simple order selection.

    Tries a grid of (p,d,q) combinations and selects by AIC.
    Limited orders to prevent overfitting.

    Args:
        prices: Historical prices (oldest first)
        horizon: Forecast horizon in days
        max_p: Maximum AR order
        max_d: Maximum differencing order
        max_q: Maximum MA order

    Returns:
        ForecastResult with point forecast and prediction intervals
    """
    if len(prices) < 60:
        raise InsufficientDataError("Need at least 60 data points for ARIMA forecast")

    log_prices = _log_prices(prices)
    if len(log_prices) < 60:
        raise InsufficientDataError("Not enough positive prices for ARIMA")

    try:
        from statsmodels.tsa.arima.model import ARIMA
        import warnings

        best_aic = float("inf")
        best_result = None
        best_order = (1, 1, 1)

        # Grid search for best order
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")

            for p in range(max_p + 1):
                for d in range(max_d + 1):
                    for q in range(max_q + 1):
                        if p == 0 and q == 0:
                            continue
                        try:
                            model = ARIMA(log_prices, order=(p, d, q))
                            result = model.fit()
                            if result.aic < best_aic:
                                best_aic = result.aic
                                best_result = result
                                best_order = (p, d, q)
                        except Exception:
                            continue

        if best_result is None:
            raise ForecastingError("No valid ARIMA model found")

        # Forecast with intervals
        forecast_obj = best_result.get_forecast(steps=horizon)
        predicted_mean = forecast_obj.predicted_mean
        # Handle both pandas Series and numpy array
        if hasattr(predicted_mean, "iloc"):
            point_log = predicted_mean.iloc[-1]
        else:
            point_log = predicted_mean[-1]

        # Get confidence intervals (default is 95%, we'll approximate 80% from it)
        conf_int = forecast_obj.conf_int(alpha=0.20)  # 80% CI = p10/p90
        # Handle both pandas DataFrame and numpy array
        if hasattr(conf_int, "iloc"):
            lower_log = conf_int.iloc[-1, 0]
            upper_log = conf_int.iloc[-1, 1]
        else:
            lower_log = conf_int[-1, 0]
            upper_log = conf_int[-1, 1]

        return ForecastResult(
            point_forecast=_exp_price(point_log),
            lower_bound=_exp_price(lower_log),
            upper_bound=_exp_price(upper_log),
            model_name=f"arima{best_order}",
        )

    except ForecastingError:
        raise
    except Exception as e:
        raise ForecastingError(f"ARIMA model failed: {e}")


def auto_forecast(
    prices: Sequence[float],
    horizon: int,
    model_preference: Literal["ets", "arima", "auto"] = "auto",
) -> ForecastResult:
    """Automatically select and run the best forecasting model.

    Tries models in order of preference, falling back to simpler models on failure.

    Args:
        prices: Historical prices (oldest first)
        horizon: Forecast horizon in days
        model_preference: Preferred model type

    Returns:
        ForecastResult from the best available model
    """
    # Calculate volatility for drift fallback
    log_prices = _log_prices(prices)
    vol = None
    if len(log_prices) > 1:
        log_returns = [log_prices[i] - log_prices[i - 1] for i in range(1, len(log_prices))]
        vol = (sum(r**2 for r in log_returns) / len(log_returns)) ** 0.5

    errors: list[str] = []

    if model_preference in ("arima", "auto"):
        try:
            return arima_forecast(prices, horizon)
        except (InsufficientDataError, ForecastingError) as e:
            errors.append(f"ARIMA: {e}")

    if model_preference in ("ets", "auto"):
        try:
            return ets_forecast(prices, horizon)
        except (InsufficientDataError, ForecastingError) as e:
            errors.append(f"ETS: {e}")

    # Fallback to drift
    try:
        return drift_forecast(prices, horizon, vol)
    except InsufficientDataError as e:
        errors.append(f"Drift: {e}")
        raise ForecastingError(f"All models failed: {'; '.join(errors)}")


def walk_forward_backtest(
    prices: Sequence[float],
    horizon: int,
    test_window: int = 60,
    model_type: Literal["ets", "arima", "auto", "drift"] = "auto",
) -> BacktestResult | None:
    """Walk-forward backtest to evaluate forecast accuracy.

    Uses the last `test_window` days for testing, making `horizon`-day
    ahead predictions and comparing to actuals.

    Args:
        prices: Full price series (oldest first)
        horizon: Forecast horizon to test
        test_window: Number of days to use for testing
        model_type: Model to evaluate

    Returns:
        BacktestResult with MAE and MAPE, or None if insufficient data
    """
    if len(prices) < test_window + horizon + 60:
        return None  # Not enough data for meaningful backtest

    errors_abs: list[float] = []
    errors_pct: list[float] = []

    # Number of forecast points we can make
    n_forecasts = min(test_window // horizon, 10)  # Cap at 10 to limit computation

    for i in range(n_forecasts):
        # Training data ends at this point
        train_end = len(prices) - test_window + i * horizon
        if train_end < 60:
            continue

        train_prices = list(prices[:train_end])
        actual_idx = train_end + horizon - 1

        if actual_idx >= len(prices):
            break

        actual = prices[actual_idx]

        try:
            if model_type == "drift":
                log_p = _log_prices(train_prices)
                vol = None
                if len(log_p) > 1:
                    log_r = [log_p[i] - log_p[i - 1] for i in range(1, len(log_p))]
                    vol = (sum(r**2 for r in log_r) / len(log_r)) ** 0.5
                result = drift_forecast(train_prices, horizon, vol)
            else:
                result = auto_forecast(train_prices, horizon, model_type)  # type: ignore

            predicted = result.point_forecast
            error = abs(predicted - actual)
            errors_abs.append(error)
            if actual > 0:
                errors_pct.append(error / actual)
        except (InsufficientDataError, ForecastingError):
            continue

    if not errors_abs:
        return None

    mae = sum(errors_abs) / len(errors_abs)
    mape = sum(errors_pct) / len(errors_pct) if errors_pct else 0.0

    return BacktestResult(mae=mae, mape=mape)
