"""Main use case - analyze coins and generate forecasts."""

import logging
import uuid
from datetime import date
from typing import Any, Literal

import numpy as np

from crypto_forecast.application.dto import (
    BacktestDTO,
    CoinResultDTO,
    ForecastPointDTO,
    ForecastRequestDTO,
    ForecastResponseDTO,
    MetricsDTO,
    MLConfigDTO,
    ResolvedCoinDTO,
)
from crypto_forecast.application.ports import (
    CachePort,
    ClockPort,
    ForecastingPort,
    MarketDataPort,
    MLParams,
    ModelCachePort,
    ModelPort,
)
from crypto_forecast.domain import features, forecasting, metrics
from crypto_forecast.domain.entities import Coin, PricePoint, PriceSeries, ResolvedCoin
from crypto_forecast.domain.errors import (
    CoinResolutionError,
    DomainError,
    ExternalApiError,
    ForecastingError,
    InsufficientDataError,
)
from crypto_forecast.domain.services import ForecastStrategyService, ModelType

logger = logging.getLogger(__name__)


class AnalyzeAndForecastUseCase:
    """Orchestrates coin analysis and forecasting.

    This use case handles:
    - Coin resolution and caching
    - Price history retrieval
    - Metrics calculation
    - Forecast generation with model selection

    Model selection logic is delegated to ForecastStrategyService (domain service).
    """

    def __init__(
        self,
        market_data: MarketDataPort,
        cache: CachePort,
        clock: ClockPort,
        forecaster: ForecastingPort,
        model: ModelPort | None = None,
        model_cache: ModelCachePort | None = None,
    ):
        self._market_data = market_data
        self._cache = cache
        self._clock = clock
        self._forecaster = forecaster
        self._model = model
        self._model_cache = model_cache
        self._strategy_service = ForecastStrategyService()

    async def execute(self, request: ForecastRequestDTO) -> ForecastResponseDTO:
        """Execute the analysis and forecast for requested coins.

        Args:
            request: Forecast request with coins and parameters

        Returns:
            Complete forecast response with metrics and predictions
        """
        request_id = str(uuid.uuid4())
        timestamp = self._clock.now_iso()

        resolved_coins: list[ResolvedCoinDTO] = []
        results: list[CoinResultDTO] = []

        # Limit coins per request
        max_coins = 10
        coins_to_process = request.coins[:max_coins]
        if len(request.coins) > max_coins:
            logger.warning(f"Limiting to {max_coins} coins (requested {len(request.coins)})")

        for coin_query in coins_to_process:
            try:
                # Resolve coin
                resolved = await self._resolve_with_cache(coin_query, request.use_cache)
                resolved_coins.append(
                    ResolvedCoinDTO(
                        input=coin_query,
                        coin_id=resolved.coin.coin_id,
                        symbol=resolved.coin.symbol,
                        name=resolved.coin.name,
                        resolution_reason=resolved.resolution_reason,
                    )
                )

                # Get price history
                price_series = await self._get_history_with_cache(
                    resolved.coin.coin_id,
                    request.vs_currency,
                    request.days_history,
                    request.use_cache,
                )

                # Analyze and forecast
                result = await self._analyze_coin(
                    price_series,
                    request.horizons_days,
                    request.model,
                    request.include_series,
                    request.ml,
                    request.use_cache,
                )
                results.append(result)

            except CoinResolutionError as e:
                logger.warning(f"Could not resolve coin '{coin_query}': {e}")
                resolved_coins.append(
                    ResolvedCoinDTO(
                        input=coin_query,
                        coin_id="",
                        symbol="",
                        name="",
                        resolution_reason=f"Resolution failed: {e.message}",
                    )
                )
            except ExternalApiError as e:
                logger.error(f"API error for coin '{coin_query}': {e}")
                continue
            except DomainError as e:
                logger.error(f"Domain error for coin '{coin_query}': {e}")
                continue

        return ForecastResponseDTO(
            request_id=request_id,
            timestamp=timestamp,
            resolved_coins=resolved_coins,
            results=results,
        )

    async def _resolve_with_cache(
        self,
        query: str,
        use_cache: bool,
    ) -> ResolvedCoin:
        """Resolve coin with optional caching."""
        cache_key = f"coin_resolve:{query.lower()}"

        if use_cache:
            cached = await self._cache.get(cache_key)
            if cached:
                return self._deserialize_resolved_coin(query, cached)

        resolved = await self._market_data.resolve_coin(query)

        if use_cache:
            await self._cache.set(
                cache_key,
                self._serialize_resolved_coin(resolved),
                ttl_seconds=86400,  # 24 hours
            )

        return resolved

    def _serialize_resolved_coin(self, resolved: ResolvedCoin) -> dict[str, Any]:
        """Serialize resolved coin for cache storage."""
        return {
            "coin_id": resolved.coin.coin_id,
            "symbol": resolved.coin.symbol,
            "name": resolved.coin.name,
            "reason": resolved.resolution_reason,
        }

    def _deserialize_resolved_coin(self, query: str, data: dict[str, Any]) -> ResolvedCoin:
        """Deserialize resolved coin from cache."""
        return ResolvedCoin(
            input_value=query,
            coin=Coin(
                coin_id=data["coin_id"],
                symbol=data["symbol"],
                name=data["name"],
            ),
            resolution_reason=data["reason"] + " (cached)",
        )

    async def _get_history_with_cache(
        self,
        coin_id: str,
        vs_currency: str,
        days: int,
        use_cache: bool,
    ) -> PriceSeries:
        """Get price history with optional caching."""
        cache_key = f"history:{coin_id}:{vs_currency}:{days}"

        if use_cache:
            cached = await self._cache.get(cache_key)
            if cached:
                return self._deserialize_price_series(coin_id, vs_currency, cached)

        series = await self._market_data.get_price_history(coin_id, vs_currency, days)

        if use_cache and series.points:
            await self._cache.set(
                cache_key,
                self._serialize_price_series(series),
                ttl_seconds=1800,  # 30 minutes
            )

        return series

    def _serialize_price_series(self, series: PriceSeries) -> dict[str, Any]:
        """Serialize price series for cache storage."""
        return {
            "points": [
                {"date": p.date.isoformat(), "price": p.price} for p in series.points
            ]
        }

    def _deserialize_price_series(
        self, coin_id: str, vs_currency: str, data: dict[str, Any]
    ) -> PriceSeries:
        """Deserialize price series from cache."""
        series = PriceSeries(coin_id=coin_id, vs_currency=vs_currency)
        for point in data["points"]:
            series.points.append(
                PricePoint(
                    date=date.fromisoformat(point["date"]),
                    price=point["price"],
                )
            )
        return series

    async def _analyze_coin(
        self,
        series: PriceSeries,
        horizons: list[int],
        model_type: Literal["ml", "ets", "arima", "auto", "drift"],
        include_series: bool,
        ml_config: MLConfigDTO,
        use_cache: bool,
    ) -> CoinResultDTO:
        """Analyze a coin's price series and generate forecasts."""
        prices = series.prices()
        dates = series.dates()
        warnings: list[str] = []

        # Calculate metrics
        if len(prices) < 2:
            raise InsufficientDataError(f"Not enough price data for {series.coin_id}")

        metrics_dict = metrics.calculate_all_metrics(prices)
        metrics_dto = MetricsDTO(
            last_price=metrics_dict["last_price"] or 0.0,
            log_return_mean=metrics_dict["log_return_mean"] or 0.0,
            vol_annualized=metrics_dict["vol_annualized"] or 0.0,
            sma_7=metrics_dict["sma_7"],
            sma_30=metrics_dict["sma_30"],
            ema_12=metrics_dict["ema_12"],
            ema_26=metrics_dict["ema_26"],
            rsi_14=metrics_dict["rsi_14"],
            max_drawdown=metrics_dict["max_drawdown"] or 0.0,
            cum_return_30d=metrics_dict["cum_return_30d"],
            cum_return_90d=metrics_dict["cum_return_90d"],
            cum_return_365d=metrics_dict["cum_return_365d"],
        )

        # Generate forecasts for each horizon
        forecast_dtos: list[ForecastPointDTO] = []
        for horizon in horizons:
            forecast_dto = await self._forecast_horizon(
                prices=prices,
                dates=dates,
                horizon=horizon,
                model_type=model_type,
                ml_config=ml_config,
                coin_id=series.coin_id,
                use_cache=use_cache,
                vol_annualized=metrics_dict["vol_annualized"] or 0.0,
                warnings=warnings,
            )
            forecast_dtos.append(forecast_dto)

        # Optionally include series data
        series_data = None
        if include_series:
            series_data = [
                {"date": p.date.isoformat(), "price": p.price} for p in series.points
            ]

        return CoinResultDTO(
            coin_id=series.coin_id,
            metrics=metrics_dto,
            forecast=forecast_dtos,
            warnings=warnings,
            series=series_data,
        )

    async def _forecast_horizon(
        self,
        prices: list[float],
        dates: list,
        horizon: int,
        model_type: Literal["ml", "ets", "arima", "auto", "drift"],
        ml_config: MLConfigDTO,
        coin_id: str,
        use_cache: bool,
        vol_annualized: float,
        warnings: list[str],
    ) -> ForecastPointDTO:
        """Generate forecast for a single horizon.

        Uses ForecastStrategyService to determine model selection,
        then orchestrates the actual forecasting via ports.
        """
        # Use domain service to determine strategy
        strategy = self._strategy_service.select_strategy(
            data_points=len(prices),
            requested_model=model_type,
            horizon=horizon,
            lags=ml_config.lags,
            backtest_days=ml_config.backtest_days,
        )

        logger.debug(f"Forecast strategy for {horizon}d: {strategy.reason}")

        # Execute primary model with fallback chain
        models_to_try = [strategy.primary_model] + strategy.fallback_chain

        for current_model in models_to_try:
            try:
                return await self._execute_model(
                    model=current_model,
                    prices=prices,
                    dates=dates,
                    horizon=horizon,
                    ml_config=ml_config,
                    coin_id=coin_id,
                    use_cache=use_cache,
                    warnings=warnings,
                )
            except (InsufficientDataError, ForecastingError, Exception) as e:
                logger.info(f"{current_model.value} failed for {horizon}d: {e}")
                if current_model == strategy.primary_model:
                    warnings.append(f"{current_model.value} failed: {e}")
                continue

        # All models failed - return placeholder
        warnings.append(f"All forecasts failed for {horizon}d")
        return ForecastPointDTO(
            horizon_days=horizon,
            p50=prices[-1] if prices else 0.0,
            p10=None,
            p90=None,
            model_used="failed",
            backtest=None,
        )

    async def _execute_model(
        self,
        model: ModelType,
        prices: list[float],
        dates: list,
        horizon: int,
        ml_config: MLConfigDTO,
        coin_id: str,
        use_cache: bool,
        warnings: list[str],
    ) -> ForecastPointDTO:
        """Execute a specific forecasting model.

        Args:
            model: The model type to execute
            prices: Price data
            dates: Date data
            horizon: Forecast horizon
            ml_config: ML configuration
            coin_id: Coin identifier
            use_cache: Whether to use cache
            warnings: List to append warnings to

        Returns:
            ForecastPointDTO with results

        Raises:
            InsufficientDataError: If not enough data
            ForecastingError: If model fails
        """
        if model == ModelType.ML:
            if self._model is None:
                raise ForecastingError("ML model port not configured")
            return await self._ml_forecast(
                prices=prices,
                dates=dates,
                horizon=horizon,
                ml_config=ml_config,
                coin_id=coin_id,
                use_cache=use_cache,
                warnings=warnings,
            )

        elif model in (ModelType.ARIMA, ModelType.ETS, ModelType.AUTO):
            preference = "ets" if model == ModelType.ETS else "auto"
            result = self._forecaster.auto_forecast(prices, horizon, model_preference=preference)

            # Backtest
            backtest = self._forecaster.walk_forward_backtest(
                prices, horizon, test_window=ml_config.backtest_days, model_type="auto"
            )
            backtest_dto = None
            if backtest:
                backtest_dto = BacktestDTO(mae=backtest.mae, mape=backtest.mape)
            else:
                warnings.append(f"Insufficient data for {horizon}-day backtest")

            return ForecastPointDTO(
                horizon_days=horizon,
                p50=result.point_forecast,
                p10=result.lower_bound,
                p90=result.upper_bound,
                model_used=result.model_name,
                backtest=backtest_dto,
            )

        else:  # DRIFT
            return self._execute_drift(prices, horizon)

    def _execute_drift(self, prices: list[float], horizon: int) -> ForecastPointDTO:
        """Execute drift forecast using pure domain functions."""
        log_prices_list = forecasting.log_prices(prices)
        if len(log_prices_list) < 10:
            raise InsufficientDataError("Not enough data for drift forecast")

        drift = forecasting.calculate_drift(log_prices_list)
        last_log_price = log_prices_list[-1]
        point_forecast = forecasting.drift_point_forecast(last_log_price, drift, horizon)

        lower, upper = None, None
        vol = forecasting.calculate_volatility(log_prices_list)
        if vol is not None and vol > 0:
            lower, upper = forecasting.drift_prediction_intervals(
                last_log_price, drift, horizon, vol
            )

        return ForecastPointDTO(
            horizon_days=horizon,
            p50=point_forecast,
            p10=lower,
            p90=upper,
            model_used="drift",
            backtest=None,
        )

    async def _ml_forecast(
        self,
        prices: list[float],
        dates: list,
        horizon: int,
        ml_config: MLConfigDTO,
        coin_id: str,
        use_cache: bool,
        warnings: list[str],
    ) -> ForecastPointDTO:
        """Generate ML-based forecast using LightGBM."""
        if self._model is None:
            raise ValueError("ModelPort not configured")

        # Convert to ML params
        ml_params = MLParams(
            lags=ml_config.lags,
            last_n_days_train=ml_config.last_n_days_train,
            backtest_days=ml_config.backtest_days,
            quantiles=ml_config.quantiles,
            num_threads=ml_config.num_threads,
            n_estimators=ml_config.n_estimators,
            learning_rate=ml_config.learning_rate,
            max_depth=ml_config.max_depth,
            num_leaves=ml_config.num_leaves,
            min_data_in_leaf=ml_config.min_data_in_leaf,
        )

        # Check if we have enough data
        min_data = ml_config.lags + horizon + 90 + ml_config.backtest_days
        if len(prices) < min_data:
            raise InsufficientDataError(
                f"Need at least {min_data} data points for ML, got {len(prices)}"
            )

        # Build features
        try:
            dataset = features.build_features(
                prices=prices,
                dates=dates,
                horizon=horizon,
                lags=ml_config.lags,
            )
        except ValueError as e:
            raise InsufficientDataError(f"Feature building failed: {e}")

        # Split for training
        n_samples = len(dataset.y)
        train_size = n_samples - ml_config.backtest_days

        if train_size < 60:
            raise InsufficientDataError("Not enough training data after backtest split")

        X_train = dataset.X[:train_size]
        y_train = dataset.y[:train_size]
        X_test = dataset.X[train_size:]
        y_test = dataset.y[train_size:]

        # Check cache for trained model
        model_hash = self._model.get_model_hash(ml_params, dataset.feature_names, horizon)
        cache_key = f"model:{coin_id}:{horizon}:{model_hash}"

        model_bundle = None
        if use_cache and self._model_cache is not None:
            try:
                model_bundle = await self._model_cache.get(cache_key)
                if model_bundle:
                    logger.info(f"Using cached model for {coin_id} {horizon}d")
            except Exception as e:
                logger.warning(f"Model cache get failed: {e}")
                model_bundle = None

        # Train models if not cached
        if model_bundle is None:
            model_bundle = self._model.train_quantile_models(
                X_train=X_train,
                y_train=y_train,
                quantiles=ml_config.quantiles,
                params=ml_params,
            )
            model_bundle.feature_names = dataset.feature_names
            model_bundle.horizon = horizon

            # Cache the trained model
            if use_cache and self._model_cache is not None:
                try:
                    await self._model_cache.set(
                        cache_key,
                        model_bundle,
                        ttl_seconds=86400,  # 24 hours
                    )
                except Exception as e:
                    logger.warning(f"Model cache set failed: {e}")

        # Backtest on held-out data
        backtest_dto = self._run_ml_backtest(
            model_bundle=model_bundle,
            X_test=X_test,
            y_test=y_test,
            base_prices=[prices[i] for i in range(train_size, n_samples)],
            actual_prices=[prices[i + horizon] for i in range(train_size, min(n_samples, len(prices) - horizon))],
            warnings=warnings,
            horizon=horizon,
        )

        # Prepare features for final prediction (latest data point)
        X_pred, _ = features.prepare_prediction_features(
            prices=prices,
            dates=dates,
            lags=ml_config.lags,
        )

        # Get quantile predictions
        predictions = self._model.predict_quantiles(model_bundle, X_pred)

        # Reconstruct prices
        base_price = prices[-1]
        p10 = features.reconstruct_price(base_price, predictions.predictions.get(0.1, 0.0))
        p50 = features.reconstruct_price(base_price, predictions.predictions.get(0.5, 0.0))
        p90 = features.reconstruct_price(base_price, predictions.predictions.get(0.9, 0.0))

        return ForecastPointDTO(
            horizon_days=horizon,
            p50=p50,
            p10=p10,
            p90=p90,
            model_used="lgbm_quantile",
            backtest=backtest_dto,
        )

    def _run_ml_backtest(
        self,
        model_bundle,
        X_test: np.ndarray,
        y_test: np.ndarray,
        base_prices: list[float],
        actual_prices: list[float],
        warnings: list[str],
        horizon: int,
    ) -> BacktestDTO | None:
        """Run backtest on ML model."""
        if len(X_test) == 0 or len(y_test) == 0:
            warnings.append(f"No test data for {horizon}d ML backtest")
            return None

        # Predict on test set
        n_test = min(len(X_test), len(base_prices), len(actual_prices))
        if n_test == 0:
            return None

        errors_price: list[float] = []
        errors_pct: list[float] = []
        errors_return: list[float] = []

        for i in range(n_test):
            X_i = X_test[i : i + 1]
            pred = self._model.predict_quantiles(model_bundle, X_i)
            y_hat = pred.predictions.get(0.5, 0.0)

            # Actual log return
            y_actual = y_test[i]

            # MAE on log return
            errors_return.append(abs(y_hat - y_actual))

            # Reconstruct prices
            if i < len(base_prices) and i < len(actual_prices):
                pred_price = features.reconstruct_price(base_prices[i], y_hat)
                actual_price = actual_prices[i]

                error = abs(pred_price - actual_price)
                errors_price.append(error)
                if actual_price > 0:
                    errors_pct.append(error / actual_price)

        if not errors_price:
            return None

        mae = sum(errors_price) / len(errors_price)
        mape = sum(errors_pct) / len(errors_pct) if errors_pct else 0.0
        mae_return = sum(errors_return) / len(errors_return) if errors_return else None

        return BacktestDTO(mae=mae, mape=mape, mae_return=mae_return)
