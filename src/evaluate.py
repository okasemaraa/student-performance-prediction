"""
evaluate.py : mengevaluasi model regresi pada data testing.

Pemilik file : Anggota 2 (Machine Learning Engineer).
Kontrak lengkap: docs/KONTRAK_MODUL.md
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.config import MODEL_KEYS, OUTPUTS_DIR, SCENARIOS, check_scenario
from src.preprocessing import load_data, make_train_test_split
from src.train import load_model


def evaluate_regression(y_true, y_pred) -> dict:
    """
    Menghitung metrik regresi.

    Output : dict dengan kunci persis "MAE", "MSE", "RMSE", "R2" (nilai float).
    """
    mae = float(mean_absolute_error(y_true, y_pred))
    mse = float(mean_squared_error(y_true, y_pred))
    rmse = float(np.sqrt(mse))
    r2 = float(r2_score(y_true, y_pred))
    return {"MAE": mae, "MSE": mse, "RMSE": rmse, "R2": r2}


def evaluate_models(models: dict, X_test, y_test) -> pd.DataFrame:
    """
    Mengevaluasi beberapa model sekaligus.

    Input  : models = {model_key: Pipeline terlatih}, X_test, y_test dari data testing
    Output : DataFrame dengan kolom ["model", "MAE", "MSE", "RMSE", "R2"], satu baris per model.
    """
    rows = []
    for model_key, pipeline in models.items():
        y_pred = pipeline.predict(X_test)
        metrics = evaluate_regression(y_test, y_pred)
        rows.append({"model": model_key, **metrics})

    return pd.DataFrame(rows, columns=["model", "MAE", "MSE", "RMSE", "R2"])


def save_results(results: pd.DataFrame, scenario: str) -> Path:
    """Menyimpan tabel hasil evaluasi ke outputs/metrics_<scenario>.csv."""
    check_scenario(scenario)
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    path = OUTPUTS_DIR / f"metrics_{scenario}.csv"
    results.to_csv(path, index=False)
    return path


def main():
    """Titik masuk: python -m src.evaluate (evaluasi skenario B dan A, simpan ke outputs/)."""
    df = load_data()
    for scenario in SCENARIOS:
        _X_train, X_test, _y_train, y_test = make_train_test_split(df, scenario)
        models = {model_key: load_model(scenario, model_key) for model_key in MODEL_KEYS}
        results = evaluate_models(models, X_test, y_test)
        saved = save_results(results, scenario)

        print(f"\n=== {SCENARIOS[scenario]['nama']} ===")
        print(results.to_string(index=False))
        print(f"Tersimpan: {saved}")


if __name__ == "__main__":
    main()