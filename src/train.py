"""
train.py : melatih tiga model regresi (Linear Regression, Decision Tree, Random Forest).

Pemilik file : Anggota 2 (Machine Learning Engineer).
Kontrak lengkap: docs/KONTRAK_MODUL.md
"""

from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeRegressor

from src.config import (
    MODEL_KEYS,
    RANDOM_STATE,
    SCENARIOS,
    check_model_key,
    check_scenario,
    model_path,
)
from src.preprocessing import build_preprocessor, load_data, make_train_test_split


def build_model(model_key: str, scenario: str) -> Pipeline:
    """
    Membuat Pipeline BELUM terlatih: [("preprocess", build_preprocessor(...)), ("model", Regressor)].

    Aturan: Linear Regression memakai scale_numeric=True; model pohon memakai scale_numeric=False;
            model yang bersifat stokastik memakai random_state=src.config.RANDOM_STATE.
    """
    check_model_key(model_key)
    check_scenario(scenario)

    scale_numeric = model_key == "linear_regression"
    preprocessor = build_preprocessor(scenario, scale_numeric=scale_numeric)

    if model_key == "linear_regression":
        estimator = LinearRegression()
    elif model_key == "decision_tree":
        estimator = DecisionTreeRegressor(random_state=RANDOM_STATE)
    elif model_key == "random_forest":
        estimator = RandomForestRegressor(random_state=RANDOM_STATE)
    else:
        raise ValueError(f"Model tidak dikenal: {model_key!r}")

    return Pipeline([("preprocess", preprocessor), ("model", estimator)])


def train_scenario(scenario: str) -> dict:
    """
    Melatih ketiga model pada data training skenario tersebut.

    Output : dict {model_key: Pipeline terlatih}, kunci mengikuti src.config.MODEL_KEYS.
    """
    check_scenario(scenario)

    df = load_data()
    X_train, _X_test, y_train, _y_test = make_train_test_split(df, scenario)

    models = {}
    for model_key in MODEL_KEYS:
        pipeline = build_model(model_key, scenario)
        pipeline.fit(X_train, y_train)
        models[model_key] = pipeline

    return models


def save_model(pipeline: Pipeline, scenario: str, model_key: str) -> Path:
    """Menyimpan pipeline terlatih ke src.config.model_path(scenario, model_key)."""
    path = model_path(scenario, model_key)
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipeline, path)
    return path


def load_model(scenario: str, model_key: str) -> Pipeline:
    """Memuat pipeline terlatih dari src.config.model_path(...). Error jika file belum ada."""
    path = model_path(scenario, model_key)
    if not path.exists():
        raise FileNotFoundError(
            f"Model belum ditemukan: {path}. Jalankan 'python -m src.train' terlebih dahulu."
        )
    return joblib.load(path)


def main():
    """Titik masuk: python -m src.train (melatih dan menyimpan semua model skenario B dan A)."""
    for scenario in SCENARIOS:
        print(f"Melatih {SCENARIOS[scenario]['nama']}...")
        models = train_scenario(scenario)
        for model_key, pipeline in models.items():
            saved = save_model(pipeline, scenario, model_key)
            print(f"  Tersimpan: {saved}")


if __name__ == "__main__":
    main()