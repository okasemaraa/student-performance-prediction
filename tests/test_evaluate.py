import math

import numpy as np
import pandas as pd
import pytest

import src.config as config
import src.evaluate as evaluate_mod
import src.train as train_mod
from src.config import MODEL_KEYS, SCENARIOS


class _StubModel:
    def __init__(self, preds):
        self._preds = np.asarray(preds, dtype=float)

    def predict(self, _X):
        return self._preds


def test_evaluate_regression_matches_manual_calculation():
    y_true = [0.0, 10.0, 10.0, 20.0]
    y_pred = [2.0, 10.0, 14.0, 20.0]

    result = evaluate_mod.evaluate_regression(y_true, y_pred)

    assert set(result.keys()) == {"MAE", "MSE", "RMSE", "R2"}
    assert all(isinstance(v, float) for v in result.values())

    assert result["MAE"] == pytest.approx(1.5)
    assert result["MSE"] == pytest.approx(5.0)
    assert result["RMSE"] == pytest.approx(math.sqrt(5.0))
    assert result["R2"] == pytest.approx(0.9)


def test_evaluate_regression_perfect_prediction():
    y_true = [1.0, 5.0, 9.0]
    result = evaluate_mod.evaluate_regression(y_true, y_true)

    assert result["MAE"] == pytest.approx(0.0)
    assert result["MSE"] == pytest.approx(0.0)
    assert result["RMSE"] == pytest.approx(0.0)
    assert result["R2"] == pytest.approx(1.0)


def test_evaluate_models_returns_expected_dataframe():
    y_test = np.array([0.0, 10.0, 10.0, 20.0])
    X_test = np.zeros((4, 2))
    models = {
        "linear_regression": _StubModel([2.0, 10.0, 14.0, 20.0]),
        "random_forest": _StubModel(y_test),
    }

    df = evaluate_mod.evaluate_models(models, X_test, y_test)

    assert list(df.columns) == ["model", "MAE", "MSE", "RMSE", "R2"]
    assert list(df["model"]) == ["linear_regression", "random_forest"]
    assert df.loc[0, "MAE"] == pytest.approx(1.5)
    assert df.loc[0, "R2"] == pytest.approx(0.9)
    assert df.loc[1, "MAE"] == pytest.approx(0.0)
    assert df.loc[1, "R2"] == pytest.approx(1.0)


@pytest.mark.parametrize("scenario", list(SCENARIOS))
def test_save_results_writes_csv(tmp_path, monkeypatch, scenario):
    monkeypatch.setattr(evaluate_mod, "OUTPUTS_DIR", tmp_path / "outputs")
    sample = pd.DataFrame(
        [{"model": "random_forest", "MAE": 1.2, "MSE": 2.25, "RMSE": 1.5, "R2": 0.8}]
    )

    saved_path = evaluate_mod.save_results(sample, scenario)

    assert saved_path == tmp_path / "outputs" / f"metrics_{scenario}.csv"
    assert saved_path.exists()

    loaded = pd.read_csv(saved_path)
    pd.testing.assert_frame_equal(loaded, sample)


def test_save_results_invalid_scenario(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluate_mod, "OUTPUTS_DIR", tmp_path / "outputs")
    sample = pd.DataFrame(columns=["model", "MAE", "MSE", "RMSE", "R2"])

    with pytest.raises(ValueError):
        evaluate_mod.save_results(sample, "X")


def test_evaluate_cli_generates_metrics_for_both_scenarios(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "MODELS_DIR", tmp_path / "models")
    monkeypatch.setattr(evaluate_mod, "OUTPUTS_DIR", tmp_path / "outputs")

    train_mod.main()
    evaluate_mod.main()

    for scenario in SCENARIOS:
        csv_path = tmp_path / "outputs" / f"metrics_{scenario}.csv"
        assert csv_path.exists()

        df = pd.read_csv(csv_path)
        assert list(df.columns) == ["model", "MAE", "MSE", "RMSE", "R2"]
        assert list(df["model"]) == list(MODEL_KEYS)
        np.testing.assert_allclose(df["RMSE"], np.sqrt(df["MSE"]))