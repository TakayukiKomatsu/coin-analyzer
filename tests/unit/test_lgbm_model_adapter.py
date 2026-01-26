"""Unit tests for LightGBMModelAdapter infrastructure adapter."""

import numpy as np
import pytest

from crypto_forecast.application.ports import MLParams, ModelBundle
from crypto_forecast.infrastructure.ml.lgbm_model_adapter import LightGBMModelAdapter


# Check if LightGBM can actually be loaded (requires libomp on macOS)
def _can_load_lightgbm() -> bool:
    try:
        import lightgbm as lgb

        # Try to create a small model to verify it works
        lgb.Dataset(np.array([[1, 2], [3, 4]]), label=np.array([0, 1]))
        return True
    except (ImportError, OSError):
        return False


LIGHTGBM_AVAILABLE = _can_load_lightgbm()
requires_lightgbm = pytest.mark.skipif(
    not LIGHTGBM_AVAILABLE, reason="LightGBM not available (missing libomp?)"
)


class TestLightGBMModelAdapterTrainQuantileModels:
    """Tests for train_quantile_models method."""

    @pytest.fixture
    def adapter(self):
        return LightGBMModelAdapter()

    @pytest.fixture
    def training_data(self):
        np.random.seed(42)
        n_samples = 100
        n_features = 5

        X_train = np.random.randn(n_samples, n_features)
        y_train = np.random.randn(n_samples)

        return X_train, y_train

    @requires_lightgbm
    def test_returns_model_bundle(self, adapter, training_data):
        X_train, y_train = training_data
        params = MLParams(n_estimators=10, quantiles=[0.5])

        result = adapter.train_quantile_models(X_train, y_train, [0.5], params)

        assert isinstance(result, ModelBundle)

    @requires_lightgbm
    def test_trains_model_for_each_quantile(self, adapter, training_data):
        X_train, y_train = training_data
        quantiles = [0.1, 0.5, 0.9]
        params = MLParams(n_estimators=10, quantiles=quantiles)

        result = adapter.train_quantile_models(X_train, y_train, quantiles, params)

        assert len(result.models) == 3
        assert set(result.models.keys()) == {0.1, 0.5, 0.9}

    @requires_lightgbm
    def test_models_can_predict(self, adapter, training_data):
        X_train, y_train = training_data
        params = MLParams(n_estimators=10, quantiles=[0.5])

        bundle = adapter.train_quantile_models(X_train, y_train, [0.5], params)

        # Model should be able to predict
        model = bundle.models[0.5]
        predictions = model.predict(X_train[:5])
        assert len(predictions) == 5

    @requires_lightgbm
    def test_respects_seed_for_reproducibility(self, adapter, training_data):
        X_train, y_train = training_data
        params = MLParams(n_estimators=10, quantiles=[0.5], seed=42)

        bundle1 = adapter.train_quantile_models(X_train, y_train, [0.5], params)
        bundle2 = adapter.train_quantile_models(X_train, y_train, [0.5], params)

        pred1 = bundle1.models[0.5].predict(X_train[:5])
        pred2 = bundle2.models[0.5].predict(X_train[:5])

        np.testing.assert_array_almost_equal(pred1, pred2)


class TestLightGBMModelAdapterPredictQuantiles:
    """Tests for predict_quantiles method."""

    @pytest.fixture
    def adapter(self):
        return LightGBMModelAdapter()

    @pytest.fixture
    def trained_bundle(self, adapter):
        if not LIGHTGBM_AVAILABLE:
            pytest.skip("LightGBM not available")

        np.random.seed(42)
        X_train = np.random.randn(100, 5)
        y_train = np.random.randn(100)
        params = MLParams(n_estimators=10, quantiles=[0.1, 0.5, 0.9])

        return adapter.train_quantile_models(X_train, y_train, [0.1, 0.5, 0.9], params)

    @requires_lightgbm
    def test_returns_prediction_for_each_quantile(self, adapter, trained_bundle):
        X_pred = np.random.randn(1, 5)

        result = adapter.predict_quantiles(trained_bundle, X_pred)

        assert len(result.predictions) == 3
        assert set(result.predictions.keys()) == {0.1, 0.5, 0.9}

    @requires_lightgbm
    def test_predictions_are_floats(self, adapter, trained_bundle):
        X_pred = np.random.randn(1, 5)

        result = adapter.predict_quantiles(trained_bundle, X_pred)

        for q, pred in result.predictions.items():
            assert isinstance(pred, float)

    @requires_lightgbm
    def test_quantile_ordering(self, adapter, trained_bundle):
        # For a single prediction, lower quantiles should generally
        # predict lower values (though not strictly guaranteed)
        X_pred = np.random.randn(1, 5)

        result = adapter.predict_quantiles(trained_bundle, X_pred)

        # q10 <= q50 <= q90 should generally hold
        # We test this property averaged over multiple predictions
        all_correct = 0
        for _ in range(10):
            X_test = np.random.randn(1, 5)
            preds = adapter.predict_quantiles(trained_bundle, X_test)
            if preds.predictions[0.1] <= preds.predictions[0.9]:
                all_correct += 1

        # Should be correct most of the time
        assert all_correct >= 7

    @requires_lightgbm
    def test_multiple_samples_averages(self, adapter, trained_bundle):
        # When predicting multiple samples, should return mean
        X_pred = np.random.randn(10, 5)

        result = adapter.predict_quantiles(trained_bundle, X_pred)

        # Should still return single float per quantile
        for q, pred in result.predictions.items():
            assert isinstance(pred, float)


class TestLightGBMModelAdapterGetModelHash:
    """Tests for get_model_hash method."""

    @pytest.fixture
    def adapter(self):
        return LightGBMModelAdapter()

    def test_returns_string_hash(self, adapter):
        params = MLParams()
        feature_names = ["f1", "f2", "f3"]

        result = adapter.get_model_hash(params, feature_names, horizon=7)

        assert isinstance(result, str)
        assert len(result) == 16  # MD5 hash truncated to 16 chars

    def test_same_inputs_produce_same_hash(self, adapter):
        params = MLParams()
        feature_names = ["f1", "f2", "f3"]

        hash1 = adapter.get_model_hash(params, feature_names, horizon=7)
        hash2 = adapter.get_model_hash(params, feature_names, horizon=7)

        assert hash1 == hash2

    def test_different_params_produce_different_hash(self, adapter):
        params1 = MLParams(lags=30)
        params2 = MLParams(lags=60)
        feature_names = ["f1", "f2", "f3"]

        hash1 = adapter.get_model_hash(params1, feature_names, horizon=7)
        hash2 = adapter.get_model_hash(params2, feature_names, horizon=7)

        assert hash1 != hash2

    def test_different_horizon_produces_different_hash(self, adapter):
        params = MLParams()
        feature_names = ["f1", "f2", "f3"]

        hash1 = adapter.get_model_hash(params, feature_names, horizon=7)
        hash2 = adapter.get_model_hash(params, feature_names, horizon=14)

        assert hash1 != hash2

    def test_different_feature_count_produces_different_hash(self, adapter):
        params = MLParams()
        features1 = ["f1", "f2", "f3"]
        features2 = ["f1", "f2", "f3", "f4"]

        hash1 = adapter.get_model_hash(params, features1, horizon=7)
        hash2 = adapter.get_model_hash(params, features2, horizon=7)

        assert hash1 != hash2


class TestMLParams:
    """Tests for MLParams dataclass."""

    def test_default_quantiles(self):
        params = MLParams()
        assert params.quantiles == [0.1, 0.5, 0.9]

    def test_custom_quantiles(self):
        params = MLParams(quantiles=[0.25, 0.5, 0.75])
        assert params.quantiles == [0.25, 0.5, 0.75]

    def test_default_values(self):
        params = MLParams()
        assert params.lags == 30
        assert params.n_estimators == 500
        assert params.learning_rate == 0.05
        assert params.max_depth == 6
        assert params.seed == 42
