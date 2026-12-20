"""
preprocessing.py : membaca dataset dan menyiapkan data agar siap dipakai model.

Pemilik file : Anggota 1 (Project Lead & Data Preparation).
Status       : IMPLEMENTASI DASAR SUDAH ADA dan diuji (tests/test_preprocessing.py).
               Anggota 1 masih boleh memperluasnya (misalnya transformasi tambahan) lewat Pull Request,
               selama tanda tangan fungsi di bawah ini TIDAK diubah (lihat docs/KONTRAK_MODUL.md).

Prinsip anti data leakage:
    build_preprocessor() hanya MEMBUAT transformer, belum mempelajari data apa pun.
    Transformer baru "belajar" (fit) saat dipasang di dalam Pipeline bersama model dan dilatih
    HANYA pada data training. Jangan pernah fit pada seluruh dataset sebelum train/test split.
"""

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALL_COLUMNS,
    CSV_SEPARATOR,
    DATA_PATH,
    RANDOM_STATE,
    SCENARIOS,
    TARGET,
    TEST_SIZE,
    check_scenario,
)


def load_data(path=DATA_PATH) -> pd.DataFrame:
    """
    Membaca student-mat.csv apa adanya (tanpa mengubah isi).

    Input  : path file CSV (default dataset/student-mat.csv)
    Output : DataFrame 395 baris x 33 kolom, termasuk kolom target G3
    Error  : FileNotFoundError jika file tidak ada, ValueError jika kolom tidak lengkap
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di: {path}\n"
            "Unduh student.zip dari https://archive.ics.uci.edu/dataset/320/student+performance, "
            "ekstrak, lalu letakkan student-mat.csv di folder dataset/ (lihat dataset/README.md)."
        )
    df = pd.read_csv(path, sep=CSV_SEPARATOR)  # pemisahnya titik koma (;)
    kolom_hilang = [c for c in ALL_COLUMNS if c not in df.columns]
    if kolom_hilang:
        raise ValueError(f"Kolom berikut tidak ada di CSV: {kolom_hilang}")
    return df


def get_feature_columns(scenario: str) -> list:
    """
    Daftar kolom fitur (X) untuk sebuah skenario.

    Input  : scenario "B" (30 fitur, tanpa G1/G2) atau "A" (32 fitur, dengan G1/G2)
    Output : list nama kolom (numerik dulu, lalu kategorikal)
    """
    check_scenario(scenario)
    spec = SCENARIOS[scenario]
    return spec["numeric"] + spec["categorical"]


def split_features_target(df: pd.DataFrame, scenario: str):
    """
    Memisahkan fitur X dan target y.

    Output : (X, y) dengan X = DataFrame berisi kolom fitur skenario, y = Series G3.
    Data asli (df) tidak diubah.
    """
    X = df[get_feature_columns(scenario)].copy()
    y = df[TARGET].copy()
    return X, y


def build_preprocessor(scenario: str, scale_numeric: bool = False) -> ColumnTransformer:
    """
    Membuat ColumnTransformer yang BELUM di-fit.

    - Kolom kategorikal -> OneHotEncoder (kategori tak dikenal diabaikan saat prediksi).
    - Kolom numerik     -> StandardScaler jika scale_numeric=True, selain itu dibiarkan apa adanya.

    Pemakaian yang benar (Anggota 2):
        Linear Regression : scale_numeric=True
        Decision Tree / Random Forest : scale_numeric=False (tree tidak peduli skala)
        pipeline = Pipeline([("preprocess", build_preprocessor("B", ...)), ("model", Regressor(...))])
        pipeline.fit(X_train, y_train)   # fit hanya pada data training
    """
    check_scenario(scenario)
    spec = SCENARIOS[scenario]
    numeric_step = StandardScaler() if scale_numeric else "passthrough"
    return ColumnTransformer(
        transformers=[
            ("num", numeric_step, spec["numeric"]),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), spec["categorical"]),
        ],
        remainder="drop",
    )


def make_train_test_split(df: pd.DataFrame, scenario: str,
                          test_size: float = TEST_SIZE, random_state: int = RANDOM_STATE):
    """
    Membagi data menjadi training dan testing (default 80/20, random_state=42).

    Output : X_train, X_test, y_train, y_test
    Catatan: semua anggota memakai random_state yang sama (src/config.py) agar hasil bisa dibandingkan.
             Dengan kedua skenario memakai random_state yang sama, baris yang masuk data testing identik.
    """
    X, y = split_features_target(df, scenario)
    return train_test_split(X, y, test_size=test_size, random_state=random_state)
