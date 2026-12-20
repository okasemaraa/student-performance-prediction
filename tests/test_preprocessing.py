"""
Pengujian awal project (belum menguji model, karena model belum dibuat).

Menjalankan:
    python -m pytest -v
"""

import importlib
from pathlib import Path

import pandas as pd
import pytest

from src import config
from src.preprocessing import (
    build_preprocessor,
    get_feature_columns,
    load_data,
    make_train_test_split,
    split_features_target,
)

ROOT = Path(__file__).resolve().parent.parent


# ------------------------------------------------------------------
# 1. Struktur folder
# ------------------------------------------------------------------
@pytest.mark.parametrize("path", [
    "dataset", "notebooks", "src", "models", "outputs", "app", "docs/laporan", "docs/screenshots", "tests",
])
def test_folder_ada(path):
    assert (ROOT / path).is_dir(), f"Folder {path}/ tidak ditemukan"


@pytest.mark.parametrize("path", [
    "src/__init__.py", "src/config.py", "src/preprocessing.py", "src/train.py", "src/evaluate.py",
    "src/predict.py", "app/app.py", "models/.gitkeep", "outputs/.gitkeep",
    ".gitignore", "requirements.txt", "README.md", "CONTRIBUTING.md",
])
def test_file_ada(path):
    assert (ROOT / path).is_file(), f"File {path} tidak ditemukan"


# ------------------------------------------------------------------
# 2. Modul src dapat diimpor
# ------------------------------------------------------------------
@pytest.mark.parametrize("modul", [
    "src", "src.config", "src.preprocessing", "src.train", "src.evaluate", "src.predict",
])
def test_modul_src_bisa_diimpor(modul):
    importlib.import_module(modul)


# ------------------------------------------------------------------
# 3. Dependency
# ------------------------------------------------------------------
@pytest.mark.parametrize("paket", ["pandas", "numpy", "sklearn", "matplotlib", "seaborn", "joblib"])
def test_dependency_inti_terpasang(paket):
    importlib.import_module(paket)


def test_streamlit_terpasang():
    # Dilewati (skip) jika Streamlit belum diinstal; bukan dianggap lulus.
    pytest.importorskip("streamlit")


# ------------------------------------------------------------------
# 4. Dataset
# ------------------------------------------------------------------
@pytest.fixture(scope="module")
def df():
    return load_data()


def test_dataset_terbaca_dengan_titik_koma(df):
    assert df.shape == (395, 33)


def test_dataset_punya_target_g3(df):
    assert config.TARGET in df.columns


def test_dataset_punya_semua_kolom(df):
    assert set(df.columns) == set(config.ALL_COLUMNS)


def test_load_data_error_jika_file_tidak_ada(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_data(tmp_path / "tidak_ada.csv")


def test_load_data_tidak_mengubah_dataset(df):
    # Dataset hasil EDA: tidak ada missing value, tidak ada duplikat, 38 siswa G3 = 0 (tetap dipertahankan)
    assert int(df.isnull().sum().sum()) == 0
    assert int(df.duplicated().sum()) == 0
    assert int((df[config.TARGET] == 0).sum()) == 38


# ------------------------------------------------------------------
# 5. Skenario dan preprocessing dasar
# ------------------------------------------------------------------
def test_jumlah_fitur_skenario():
    assert len(get_feature_columns("B")) == 30
    assert len(get_feature_columns("A")) == 32


def test_skenario_b_tanpa_g1_g2_dan_target():
    fitur_b = get_feature_columns("B")
    assert "G1" not in fitur_b and "G2" not in fitur_b and config.TARGET not in fitur_b


def test_skenario_a_adalah_b_ditambah_g1_g2():
    assert set(get_feature_columns("A")) == set(get_feature_columns("B")) | {"G1", "G2"}


def test_skenario_tidak_valid():
    with pytest.raises(ValueError):
        get_feature_columns("C")


def test_split_features_target(df):
    X, y = split_features_target(df, "B")
    assert X.shape == (395, 30)
    assert y.name == "G3" and len(y) == 395


def test_train_test_split_80_20_dan_identik_antar_skenario(df):
    Xb_tr, Xb_te, yb_tr, yb_te = make_train_test_split(df, "B")
    Xa_tr, Xa_te, ya_tr, ya_te = make_train_test_split(df, "A")
    assert len(Xb_tr) == 316 and len(Xb_te) == 79
    assert list(Xb_te.index) == list(Xa_te.index)   # data testing sama persis di kedua skenario
    assert set(Xb_tr.index).isdisjoint(set(Xb_te.index))


def test_preprocessor_menghasilkan_matriks_numerik(df):
    X_tr, X_te, _, _ = make_train_test_split(df, "B")
    prep = build_preprocessor("B", scale_numeric=True)
    hasil_train = prep.fit_transform(X_tr)   # fit hanya pada data training
    hasil_test = prep.transform(X_te)
    assert hasil_train.shape[0] == len(X_tr) and hasil_test.shape[0] == len(X_te)
    assert hasil_train.shape[1] == hasil_test.shape[1]
    assert not pd.DataFrame(hasil_train).isnull().any().any()


# ------------------------------------------------------------------
# 6. FEATURE_SPECS harus cocok dengan isi dataset sebenarnya
# ------------------------------------------------------------------
def test_feature_specs_mencakup_semua_fitur():
    assert set(config.FEATURE_SPECS) == set(config.ALL_COLUMNS) - {config.TARGET}


def test_nilai_dataset_sesuai_feature_specs(df):
    for kolom, spec in config.FEATURE_SPECS.items():
        if spec["kind"] == "categorical":
            assert set(df[kolom].unique()) <= set(spec["options"]), f"{kolom}: kategori di luar spesifikasi"
        else:
            assert df[kolom].min() >= spec["min"] and df[kolom].max() <= spec["max"], f"{kolom}: di luar rentang"
