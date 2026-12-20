"""
train.py : melatih tiga model regresi (Linear Regression, Decision Tree, Random Forest).

Pemilik file : Anggota 2 (Machine Learning Engineer).
STATUS       : BELUM DIIMPLEMENTASIKAN. Semua fungsi di bawah hanya mendefinisikan KONTRAK
               (nama, input, output). Memanggilnya akan menghasilkan NotImplementedError.
               Tidak ada model yang sudah dilatih pada saat ini.

Kontrak lengkap: docs/KONTRAK_MODUL.md
"""

from sklearn.pipeline import Pipeline


def build_model(model_key: str, scenario: str) -> Pipeline:
    """
    Membuat Pipeline BELUM terlatih: [("preprocess", build_preprocessor(...)), ("model", Regressor)].

    Input  : model_key salah satu dari src.config.MODEL_KEYS, scenario "A" atau "B"
    Output : sklearn Pipeline (belum di-fit)
    Aturan : Linear Regression memakai scale_numeric=True; model pohon memakai scale_numeric=False;
             random_state=src.config.RANDOM_STATE.
    """
    raise NotImplementedError("Belum diimplementasikan (tugas Anggota 2).")


def train_scenario(scenario: str) -> dict:
    """
    Melatih ketiga model pada data training skenario tersebut.

    Input  : scenario "A" atau "B"
    Output : dict {model_key: Pipeline terlatih}, kunci mengikuti src.config.MODEL_KEYS
    Data   : memakai preprocessing.make_train_test_split (tanpa menyentuh data testing saat fit).
    """
    raise NotImplementedError("Belum diimplementasikan (tugas Anggota 2).")


def save_model(pipeline: Pipeline, scenario: str, model_key: str):
    """Menyimpan pipeline terlatih ke src.config.model_path(scenario, model_key). Output: Path file."""
    raise NotImplementedError("Belum diimplementasikan (tugas Anggota 2).")


def load_model(scenario: str, model_key: str) -> Pipeline:
    """Memuat pipeline terlatih dari src.config.model_path(...). Error jika file belum ada."""
    raise NotImplementedError("Belum diimplementasikan (tugas Anggota 2).")


def main():
    """Titik masuk: python -m src.train  (melatih dan menyimpan semua model untuk skenario A dan B)."""
    raise NotImplementedError("Belum diimplementasikan (tugas Anggota 2).")


if __name__ == "__main__":
    main()
