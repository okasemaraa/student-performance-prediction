"""
evaluate.py : mengevaluasi model regresi pada data testing.

Pemilik file : Anggota 2 (Machine Learning Engineer).
STATUS       : BELUM DIIMPLEMENTASIKAN. Hanya kontrak (nama, input, output).
               Tidak ada hasil evaluasi pada saat ini.

Kontrak lengkap: docs/KONTRAK_MODUL.md
"""

import pandas as pd


def evaluate_regression(y_true, y_pred) -> dict:
    """
    Menghitung metrik regresi.

    Output : dict dengan kunci persis "MAE", "MSE", "RMSE", "R2" (nilai float).
    """
    raise NotImplementedError("Belum diimplementasikan (tugas Anggota 2).")


def evaluate_models(models: dict, X_test, y_test) -> pd.DataFrame:
    """
    Mengevaluasi beberapa model sekaligus.

    Input  : models = {model_key: Pipeline terlatih}, X_test, y_test dari data testing
    Output : DataFrame dengan kolom ["model", "MAE", "MSE", "RMSE", "R2"], satu baris per model
    """
    raise NotImplementedError("Belum diimplementasikan (tugas Anggota 2).")


def save_results(results: pd.DataFrame, scenario: str):
    """Menyimpan tabel hasil evaluasi ke outputs/metrics_<scenario>.csv. Output: Path file."""
    raise NotImplementedError("Belum diimplementasikan (tugas Anggota 2).")


def main():
    """Titik masuk: python -m src.evaluate  (evaluasi skenario A dan B, simpan hasil ke outputs/)."""
    raise NotImplementedError("Belum diimplementasikan (tugas Anggota 2).")


if __name__ == "__main__":
    main()
