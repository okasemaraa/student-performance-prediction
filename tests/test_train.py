import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.pipeline import Pipeline
from sklearn.utils.validation import check_is_fitted

import src.config as config
import src.train as train_mod
from src.config import MODEL_KEYS, RANDOM_STATE, SCENARIOS
from src.preprocessing import load_data, make_train_test_split


@pytest.fixture(scope="module")
def dataset_df():
    return load_data()


@pytest.fixture(scope="module")
def trained_by_scenario():
    return {scenario: train_mod.train_scenario(scenario) for scenario in SCENARIOS}


@pytest.mark.parametrize("scenario", list(SCENARIOS))
@pytest.mark.parametrize("model_key", MODEL_KEYS)
def test_build_model_returns_unfitted_pipeline(scenario, model_key):
    pipeline = train_mod.build_model(model_key, scenario)

    assert isinstance(pipeline, Pipeline)
    assert [name for name, _ in pipeline.steps] == ["preprocess", "model"]

    with pytest.raises(NotFittedError):
        check_is_fitted(pipeline.named_steps["model"])

    estimator = pipeline.named_steps["model"]
    if model_key in ("decision_tree", "random_forest"):
        assert estimator.random_state == RANDOM_STATE


def test_build_model_scale_numeric_only_for_linear_regression(monkeypatch):
    calls = []
    real_build_preprocessor = train_mod.build_preprocessor

    def spy_build_preprocessor(scenario, scale_numeric=False):
        calls.append((scenario, scale_numeric))
        return real_build_preprocessor(scenario, scale_numeric=scale_numeric)

    monkeypatch.setattr(train_mod, "build_preprocessor", spy_build_preprocessor)

    for scenario in SCENARIOS:
        for model_key in MODEL_KEYS:
            calls.clear()
            train_mod.build_model(model_key, scenario)
            expected_scale = model_key == "linear_regression"
            assert calls == [(scenario, expected_scale)]


def test_build_model_invalid_keys():
    with pytest.raises(ValueError):
        train_mod.build_model("xgboost", "B")

    with pytest.raises(ValueError):
        train_mod.build_model("random_forest", "C")


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_train_scenario_uses_training_split_only(dataset_df, trained_by_scenario, scenario):
    models = trained_by_scenario[scenario]
    assert list(models.keys()) == list(MODEL_KEYS)

    X_train, X_test, y_train, _y_test = make_train_test_split(dataset_df, scenario)

    for model_key, pipeline in models.items():
        assert isinstance(pipeline, Pipeline)
        check_is_fitted(pipeline.named_steps["model"])

        ref_model = train_mod.build_model(model_key, scenario)
        ref_model.fit(X_train, y_train)
        np.testing.assert_array_equal(pipeline.predict(X_test), ref_model.predict(X_test))


def test_train_scenario_invalid_scenario():
    with pytest.raises(ValueError):
        train_mod.train_scenario("Z")


@pytest.mark.parametrize("scenario", list(SCENARIOS))
@pytest.mark.parametrize("model_key", MODEL_KEYS)
def test_save_and_load_model_identical_predictions(
    tmp_path, monkeypatch, dataset_df, trained_by_scenario, scenario, model_key
):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")

    original = trained_by_scenario[scenario][model_key]
    saved_path = train_mod.save_model(original, scenario, model_key)

    assert saved_path == config.model_path(scenario, model_key)
    assert saved_path.exists()

    loaded = train_mod.load_model(scenario, model_key)
    _X_train, X_test, _y_train, _y_test = make_train_test_split(dataset_df, scenario)
    np.testing.assert_array_equal(loaded.predict(X_test), original.predict(X_test))


def test_load_model_missing_file_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models_empty")
    with pytest.raises(FileNotFoundError):
        train_mod.load_model("B", "random_forest")


def test_train_cli_saves_all_six_models(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    train_mod.main()

    for scenario in SCENARIOS:
        for model_key in MODEL_KEYS:
            assert config.model_path(scenario, model_key).exists()