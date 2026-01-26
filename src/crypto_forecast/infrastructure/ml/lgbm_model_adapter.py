"""LightGBM adapter implementing ModelPort."""

import hashlib
import logging

import numpy as np

from crypto_forecast.application.ports import (
    MLParams,
    ModelBundle,
    ModelPort,
    QuantilePrediction,
)

logger = logging.getLogger(__name__)


class LightGBMModelAdapter(ModelPort):
    """LightGBM implementation of ModelPort for quantile regression."""

    def train_quantile_models(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        quantiles: list[float],
        params: MLParams,
    ) -> ModelBundle:
        """Train LightGBM quantile regression models.

        Trains one model per quantile using the quantile objective.

        Args:
            X_train: Training features
            y_train: Training targets (log returns)
            quantiles: Quantiles to predict
            params: Training parameters

        Returns:
            ModelBundle with trained models
        """
        import lightgbm as lgb

        models: dict[float, lgb.Booster] = {}

        lgb_params = {
            "objective": "quantile",
            "metric": "quantile",
            "boosting_type": "gbdt",
            "num_threads": params.num_threads,
            "learning_rate": params.learning_rate,
            "max_depth": params.max_depth,
            "num_leaves": params.num_leaves,
            "min_data_in_leaf": params.min_data_in_leaf,
            "verbose": -1,
            "seed": params.seed,
            "deterministic": True,
            "force_row_wise": True,
        }

        train_data = lgb.Dataset(X_train, label=y_train, free_raw_data=False)

        for q in quantiles:
            logger.info(f"Training quantile model for q={q}")
            lgb_params["alpha"] = q

            model = lgb.train(
                lgb_params,
                train_data,
                num_boost_round=params.n_estimators,
            )
            models[q] = model

        return ModelBundle(
            models=models,
            feature_names=[],  # Will be set by caller
            horizon=0,  # Will be set by caller
            params=params,
        )

    def predict_quantiles(
        self,
        model_bundle: ModelBundle,
        X_pred: np.ndarray,
    ) -> QuantilePrediction:
        """Predict quantiles using trained models.

        Args:
            model_bundle: Trained model bundle
            X_pred: Features for prediction

        Returns:
            QuantilePrediction with log return predictions
        """
        predictions: dict[float, float] = {}

        for q, model in model_bundle.models.items():
            pred = model.predict(X_pred)
            # Return single value if single sample
            predictions[q] = float(pred[0]) if len(pred) == 1 else float(np.mean(pred))

        return QuantilePrediction(predictions=predictions)

    def get_model_hash(
        self,
        params: MLParams,
        feature_names: list[str],
        horizon: int,
    ) -> str:
        """Generate hash for model caching.

        Args:
            params: Model parameters
            feature_names: Feature names
            horizon: Forecast horizon

        Returns:
            Hash string
        """
        hash_input = (
            f"{params.lags}_{params.n_estimators}_{params.learning_rate}_"
            f"{params.max_depth}_{params.num_leaves}_{params.min_data_in_leaf}_"
            f"{params.quantiles}_{horizon}_{len(feature_names)}"
        )
        return hashlib.md5(hash_input.encode()).hexdigest()[:16]
