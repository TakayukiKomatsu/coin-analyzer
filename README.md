# Crypto Forecast Service

A cryptocurrency price analysis and forecasting service built with Python, FastAPI, and hexagonal architecture. Supports both Machine Learning (LightGBM) and statistical (ETS/ARIMA) forecasting models.

## Features

- **Cryptocurrency Analysis**: Fetch historical price data from CoinGecko API
- **Technical Metrics**: Calculate SMA, EMA, RSI, volatility, max drawdown, cumulative returns
- **ML Forecasting**: LightGBM quantile regression for price prediction with p10/p50/p90 intervals
- **Statistical Fallback**: ETS, ARIMA, and drift models when ML isn't suitable
- **Walk-Forward Backtesting**: Validate forecasts with MAE, MAPE, and MAE_return metrics
- **Caching**: Built-in SQLite cache to reduce external API calls
- **Structured Logging**: JSON logging with correlation IDs

## Architecture

This service follows **Hexagonal Architecture** (Ports & Adapters):

```
src/crypto_forecast/
├── domain/           # Pure business logic (no framework dependencies)
│   ├── entities.py   # Value objects and entities
│   ├── metrics.py    # Financial metrics (pure functions)
│   ├── features.py   # ML feature engineering (pure numpy)
│   ├── forecasting.py # ETS/ARIMA/drift algorithms
│   └── errors.py     # Domain errors
├── application/      # Use cases and ports
│   ├── dto.py        # Data Transfer Objects
│   ├── ports/        # Interfaces for external dependencies
│   │   ├── market_data_port.py
│   │   ├── cache_port.py
│   │   ├── model_port.py   # ML model interface
│   │   └── clock_port.py
│   └── use_cases/    # Application services
└── infrastructure/   # External adapters
    ├── apis/         # CoinGecko client
    ├── cache/        # SQLite cache
    ├── ml/           # LightGBM adapter
    └── web/          # FastAPI endpoints
```

## Requirements

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) package manager

## Installation

1. Install uv if you haven't already:

```bash
# macOS/Linux
curl -LsSf https://astral.sh/uv/install.sh | sh

# Or with Homebrew
brew install uv
```

2. Clone and setup:

```bash
cd crypto-forecast-service
uv sync
```

This will create a virtual environment and install all dependencies.

## Running the Service

### Development

```bash
uv run uvicorn crypto_forecast.main:app --reload
```

The API will be available at http://localhost:8000

### Production

```bash
uv run uvicorn crypto_forecast.main:app --host 0.0.0.0 --port 8000
```

## API Endpoints

### Health Check

```bash
curl http://localhost:8000/health
```

Response:
```json
{
  "status": "healthy",
  "version": "0.1.0"
}
```

### Forecast Endpoint

#### Basic Request (Auto Model Selection)

```bash
curl -X POST http://localhost:8000/v1/forecast \
  -H "Content-Type: application/json" \
  -d '{
    "coins": ["BTC", "ETH"],
    "vs_currency": "usd",
    "days_history": 365,
    "horizons_days": [7, 30],
    "model": "auto",
    "use_cache": true
  }'
```

#### ML Model with Custom Configuration

```bash
curl -X POST http://localhost:8000/v1/forecast \
  -H "Content-Type: application/json" \
  -d '{
    "coins": ["BTC"],
    "days_history": 365,
    "horizons_days": [7, 30],
    "model": "ml",
    "ml": {
      "lags": 30,
      "n_estimators": 500,
      "learning_rate": 0.05,
      "max_depth": 6,
      "backtest_days": 60,
      "quantiles": [0.1, 0.5, 0.9]
    }
  }'
```

#### Request Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| coins | string[] | required | Cryptocurrency symbols or names (max 10) |
| vs_currency | string | "usd" | Quote currency |
| days_history | int | 365 | Days of historical data (30-730) |
| horizons_days | int[] | [7, 30] | Forecast horizons in days |
| model | string | "auto" | Model type: "ml", "ets", "arima", "auto", "drift" |
| use_cache | bool | true | Use cached data when available |
| include_series | bool | false | Include raw price series in response |
| backend | string | "polars" | Data backend: "polars" or "pandas" |
| ml | object | {} | ML model configuration (see below) |

#### ML Configuration

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| lags | int | 30 | Number of return lags for features |
| last_n_days_train | int | 365 | Training data window |
| backtest_days | int | 60 | Days for walk-forward backtest |
| quantiles | float[] | [0.1, 0.5, 0.9] | Prediction quantiles |
| num_threads | int | 4 | LightGBM threads |
| n_estimators | int | 500 | Number of boosting rounds |
| learning_rate | float | 0.05 | Learning rate |
| max_depth | int | 6 | Maximum tree depth |
| num_leaves | int | 31 | Maximum leaves per tree |
| min_data_in_leaf | int | 20 | Minimum samples per leaf |

#### Response Example

```json
{
  "request_id": "550e8400-e29b-41d4-a716-446655440000",
  "timestamp": "2024-01-15T12:00:00+00:00",
  "resolved_coins": [
    {
      "input": "BTC",
      "coin_id": "bitcoin",
      "symbol": "btc",
      "name": "Bitcoin",
      "resolution_reason": "Unique symbol match 'btc'"
    }
  ],
  "results": [
    {
      "coin_id": "bitcoin",
      "metrics": {
        "last_price": 42500.0,
        "log_return_mean": 0.0012,
        "vol_annualized": 0.65,
        "sma_7": 42000.0,
        "sma_30": 41500.0,
        "ema_12": 42100.0,
        "ema_26": 41800.0,
        "rsi_14": 55.3,
        "max_drawdown": 0.15,
        "cum_return_30d": 0.08,
        "cum_return_90d": 0.25,
        "cum_return_365d": 0.45
      },
      "forecast": [
        {
          "horizon_days": 7,
          "p50": 43000.0,
          "p10": 40000.0,
          "p90": 46000.0,
          "model_used": "lgbm_quantile",
          "backtest": {
            "mae": 1500.0,
            "mape": 0.035,
            "mae_return": 0.02
          }
        }
      ],
      "warnings": []
    }
  ],
  "disclaimer": "This is not financial advice..."
}
```

## Running Tests

```bash
uv run pytest -q
```

With coverage:

```bash
uv run pytest --cov=crypto_forecast --cov-report=html
```

## Code Quality

Lint and format:

```bash
# Lint
uv run ruff check src tests

# Format
uv run black src tests

# Type check (optional)
uv run mypy src
```

## Docker

Build and run:

```bash
docker build -t crypto-forecast-service .
docker run -p 8000:8000 crypto-forecast-service
```

Or with docker-compose:

```bash
docker-compose up
```

## Forecasting Models

### LightGBM Quantile Regression (ML)
- Trains separate models for each quantile (p10, p50, p90)
- Features include: return lags, rolling statistics, momentum, RSI, drawdown
- Best for sufficient data (200+ days)
- Provides MAE_return for log return accuracy

### ETS (Exponential Smoothing)
- Uses Holt's linear trend method on log-prices
- Good for trending data
- Requires 30+ data points

### ARIMA
- Auto-regressive integrated moving average
- Grid search for optimal (p,d,q) parameters
- Requires 60+ data points

### Drift (Fallback)
- Random walk with drift
- Uses mean log return as drift
- Works with 10+ data points

### Model Selection (auto)
1. Try ML (LightGBM quantile) if enough data
2. Fall back to ETS if ML fails
3. Fall back to drift if ETS fails

## Rate Limiting

This service uses the free CoinGecko API which has rate limits:
- ~10-30 requests per minute

The client implements:
- Exponential backoff with jitter on rate limit (429) responses
- Automatic retries on server errors (5xx)
- Configurable timeouts

Caching helps reduce API calls - enable `use_cache: true` in requests.

## Feature Engineering (ML)

Features are designed to be strictly causal (no lookahead):

- **Return lags**: r_{t-1}, r_{t-2}, ..., r_{t-lags}
- **Rolling mean**: 7-day and 30-day mean of returns
- **Rolling std**: 7-day and 30-day volatility of returns
- **Momentum**: log(P_t / P_{t-7}), log(P_t / P_{t-30})
- **RSI(14)**: Relative Strength Index
- **Z-score**: Price deviation from 30-day SMA
- **Drawdown**: Distance from 90-day rolling peak

Target: y_h(t) = log(P_{t+h} / P_t) = future log return

## Disclaimer

This service is for educational and research purposes only. Cryptocurrency investments carry high risk. Past performance does not guarantee future results. The forecasts provided should not be considered financial advice. Always do your own research before making investment decisions.
