"""
predict.py : menerima data satu siswa dan menghasilkan prediksi nilai akhir (G3).

Pemilik file : Anggota 2 (Machine Learning Engineer). Dipanggil oleh app/app.py (Anggota 3).
Kontrak lengkap: docs/KONTRAK_MODUL.md
"""

import numbers

import pandas as pd

from src.config import FEATURE_SPECS, check_model_key, check_scenario
from src.preprocessing import get_feature_columns
from src.train import load_model


def _validate_student_input(student: dict, feature_cols: list[str], scenario: str) -> dict:
    """Memvalidasi kelengkapan kunci dan nilai fitur siswa sesuai FEATURE_SPECS."""
    if not isinstance(student, dict):
        raise ValueError("Input student harus berupa dictionary.")

    expected_keys = set(feature_cols)
    given_keys = set(student.keys())

    missing = sorted(expected_keys - given_keys)
    extra = sorted(given_keys - expected_keys)
    if missing or extra:
        details = []
        if missing:
            details.append(f"kurang: {missing}")
        if extra:
            details.append(f"berlebih: {extra}")
        raise ValueError(
            f"Kunci fitur tidak sesuai untuk skenario {scenario!r} ({'; '.join(details)})."
        )

    cleaned = {}
    for col in feature_cols:
        value = student[col]
        spec = FEATURE_SPECS[col]

        if spec["kind"] == "categorical":
            options = spec["options"]
            if not isinstance(value, str) or value not in options:
                raise ValueError(
                    f"Nilai tidak valid untuk {col!r}: {value!r}. Pilihan sah: {options}."
                )
            cleaned[col] = value
        elif spec["kind"] == "int":
            if isinstance(value, bool) or not isinstance(value, numbers.Integral):
                raise ValueError(
                    f"Nilai untuk {col!r} harus bilangan bulat, bukan {type(value).__name__} ({value!r})."
                )
            int_val = int(value)
            if int_val < spec["min"] or int_val > spec["max"]:
                raise ValueError(
                    f"Nilai untuk {col!r} di luar rentang [{spec['min']}, {spec['max']}]: {int_val}."
                )
            cleaned[col] = int_val
        else:
            raise ValueError(f"Spesifikasi fitur tidak dikenal untuk {col!r}: {spec!r}")

    return cleaned


def predict_grade(student: dict, scenario: str = "B", model_key: str = "random_forest") -> float:
    """
    Memprediksi nilai akhir satu siswa (G3).

    Output : float, nilai prediksi G3 yang dipotong ke rentang 0.0 - 20.0.
    Error  : ValueError jika kunci kurang/berlebih atau nilai di luar FEATURE_SPECS;
             FileNotFoundError jika model belum dilatih.
    """
    check_scenario(scenario)
    check_model_key(model_key)

    feature_cols = get_feature_columns(scenario)
    row = _validate_student_input(student, feature_cols, scenario)

    pipeline = load_model(scenario, model_key)
    X_input = pd.DataFrame([row], columns=feature_cols)

    prediction = float(pipeline.predict(X_input)[0])
    return max(0.0, min(20.0, prediction))