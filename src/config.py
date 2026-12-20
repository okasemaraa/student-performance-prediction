"""
config.py : konstanta bersama untuk seluruh modul (path, target, daftar fitur, skenario).

Pemilik file : Anggota 1 (Project Lead).
Tujuan       : satu sumber kebenaran untuk nama kolom dan skenario, supaya preprocessing.py,
               train.py, evaluate.py, predict.py, dan app/app.py tidak saling berbeda definisi.
Status       : SUDAH DIIMPLEMENTASIKAN (hanya konstanta dan fungsi kecil, tanpa Machine Learning).

Sumber nilai/rentang fitur: dokumentasi dataset UCI Student Performance
https://archive.ics.uci.edu/dataset/320/student+performance
Kesesuaian dengan isi student-mat.csv diperiksa oleh tests/test_preprocessing.py.
"""

from pathlib import Path

# ------------------------------------------------------------------
# PATH
# ------------------------------------------------------------------
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "dataset" / "student-mat.csv"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"

# ------------------------------------------------------------------
# DATASET
# ------------------------------------------------------------------
CSV_SEPARATOR = ";"          # file UCI memakai titik koma, bukan koma
TARGET = "G3"                # nilai akhir siswa, skala 0-20
GRADE_FEATURES = ["G1", "G2"]  # nilai periode 1 dan 2 (hanya dipakai di Skenario A)

# Parameter pembagian data. Semua anggota WAJIB memakai nilai yang sama agar hasil bisa dibandingkan.
RANDOM_STATE = 42
TEST_SIZE = 0.2

# 13 fitur numerik (di luar G1, G2, G3)
NUMERIC_FEATURES = [
    "age", "Medu", "Fedu", "traveltime", "studytime", "failures",
    "famrel", "freetime", "goout", "Dalc", "Walc", "health", "absences",
]

# 17 fitur kategorikal
CATEGORICAL_FEATURES = [
    "school", "sex", "address", "famsize", "Pstatus", "Mjob", "Fjob",
    "reason", "guardian", "schoolsup", "famsup", "paid", "activities",
    "nursery", "higher", "internet", "romantic",
]

# Semua 33 kolom yang harus ada di CSV
ALL_COLUMNS = NUMERIC_FEATURES + CATEGORICAL_FEATURES + GRADE_FEATURES + [TARGET]

# ------------------------------------------------------------------
# SKENARIO EKSPERIMEN (keputusan penelitian)
#   B = eksperimen UTAMA   : tanpa G1 dan G2 (30 fitur)
#   A = eksperimen PEMBANDING: fitur B + G1 + G2 (32 fitur)
# Seluruh data G3 = 0 tetap dipertahankan.
# ------------------------------------------------------------------
SCENARIOS = {
    "B": {
        "nama": "Skenario B (utama): tanpa G1 dan G2",
        "numeric": list(NUMERIC_FEATURES),
        "categorical": list(CATEGORICAL_FEATURES),
    },
    "A": {
        "nama": "Skenario A (pembanding): dengan G1 dan G2",
        "numeric": list(NUMERIC_FEATURES) + list(GRADE_FEATURES),
        "categorical": list(CATEGORICAL_FEATURES),
    },
}

# ------------------------------------------------------------------
# NAMA MODEL (dipakai sebagai kunci dictionary dan nama file model)
# ------------------------------------------------------------------
MODEL_KEYS = ("linear_regression", "decision_tree", "random_forest")
MODEL_LABELS = {
    "linear_regression": "Linear Regression",
    "decision_tree": "Decision Tree Regressor",
    "random_forest": "Random Forest Regressor",
}


def check_scenario(scenario: str) -> str:
    """Pastikan nama skenario valid ('A' atau 'B'). Mengembalikan nama yang sama."""
    if scenario not in SCENARIOS:
        raise ValueError(f"Skenario tidak dikenal: {scenario!r}. Pilihan: {sorted(SCENARIOS)}")
    return scenario


def check_model_key(model_key: str) -> str:
    """Pastikan kunci model valid. Mengembalikan kunci yang sama."""
    if model_key not in MODEL_KEYS:
        raise ValueError(f"Model tidak dikenal: {model_key!r}. Pilihan: {list(MODEL_KEYS)}")
    return model_key


def model_path(scenario: str, model_key: str) -> Path:
    """Lokasi file model terlatih, contoh: models/B_random_forest.joblib"""
    check_scenario(scenario)
    check_model_key(model_key)
    return MODELS_DIR / f"{scenario}_{model_key}.joblib"


# ------------------------------------------------------------------
# SPESIFIKASI INPUT (untuk membuat form Streamlit dan validasi input)
# kind = "categorical" -> pilih salah satu dari "options"
# kind = "int"         -> angka bulat antara "min" dan "max"
# ------------------------------------------------------------------
_YES_NO = ["yes", "no"]
_JOBS = ["at_home", "health", "other", "services", "teacher"]

FEATURE_SPECS = {
    # --- kategorikal ---
    "school":     {"kind": "categorical", "options": ["GP", "MS"], "label": "Sekolah (GP / MS)"},
    "sex":        {"kind": "categorical", "options": ["F", "M"], "label": "Jenis kelamin (F = perempuan, M = laki-laki)"},
    "address":    {"kind": "categorical", "options": ["U", "R"], "label": "Tempat tinggal (U = perkotaan, R = pedesaan)"},
    "famsize":    {"kind": "categorical", "options": ["LE3", "GT3"], "label": "Ukuran keluarga (LE3 = maks. 3 orang, GT3 = lebih dari 3)"},
    "Pstatus":    {"kind": "categorical", "options": ["T", "A"], "label": "Status orang tua (T = bersama, A = terpisah)"},
    "Mjob":       {"kind": "categorical", "options": _JOBS, "label": "Pekerjaan ibu"},
    "Fjob":       {"kind": "categorical", "options": _JOBS, "label": "Pekerjaan ayah"},
    "reason":     {"kind": "categorical", "options": ["course", "home", "other", "reputation"], "label": "Alasan memilih sekolah"},
    "guardian":   {"kind": "categorical", "options": ["father", "mother", "other"], "label": "Wali siswa"},
    "schoolsup":  {"kind": "categorical", "options": _YES_NO, "label": "Dukungan belajar tambahan dari sekolah"},
    "famsup":     {"kind": "categorical", "options": _YES_NO, "label": "Dukungan belajar dari keluarga"},
    "paid":       {"kind": "categorical", "options": _YES_NO, "label": "Les berbayar pada mata pelajaran ini"},
    "activities": {"kind": "categorical", "options": _YES_NO, "label": "Kegiatan ekstrakurikuler"},
    "nursery":    {"kind": "categorical", "options": _YES_NO, "label": "Pernah mengikuti TK/PAUD"},
    "higher":     {"kind": "categorical", "options": _YES_NO, "label": "Ingin melanjutkan ke pendidikan tinggi"},
    "internet":   {"kind": "categorical", "options": _YES_NO, "label": "Ada akses internet di rumah"},
    "romantic":   {"kind": "categorical", "options": _YES_NO, "label": "Sedang menjalin hubungan romantis"},
    # --- numerik / ordinal ---
    "age":        {"kind": "int", "min": 15, "max": 22, "label": "Usia (tahun)"},
    "Medu":       {"kind": "int", "min": 0, "max": 4, "label": "Pendidikan ibu (0 = tidak ada ... 4 = perguruan tinggi)"},
    "Fedu":       {"kind": "int", "min": 0, "max": 4, "label": "Pendidikan ayah (0 = tidak ada ... 4 = perguruan tinggi)"},
    "traveltime": {"kind": "int", "min": 1, "max": 4, "label": "Waktu tempuh ke sekolah (1 = <15 mnt ... 4 = >1 jam)"},
    "studytime":  {"kind": "int", "min": 1, "max": 4, "label": "Waktu belajar mingguan (1 = <2 jam ... 4 = >10 jam)"},
    "failures":   {"kind": "int", "min": 0, "max": 4, "label": "Jumlah kegagalan kelas sebelumnya"},
    "famrel":     {"kind": "int", "min": 1, "max": 5, "label": "Kualitas hubungan keluarga (1 = buruk ... 5 = sangat baik)"},
    "freetime":   {"kind": "int", "min": 1, "max": 5, "label": "Waktu luang setelah sekolah (1 = sedikit ... 5 = banyak)"},
    "goout":      {"kind": "int", "min": 1, "max": 5, "label": "Frekuensi keluar bersama teman (1 = jarang ... 5 = sering)"},
    "Dalc":       {"kind": "int", "min": 1, "max": 5, "label": "Konsumsi alkohol hari kerja (1 = sangat rendah ... 5 = sangat tinggi)"},
    "Walc":       {"kind": "int", "min": 1, "max": 5, "label": "Konsumsi alkohol akhir pekan (1 = sangat rendah ... 5 = sangat tinggi)"},
    "health":     {"kind": "int", "min": 1, "max": 5, "label": "Kondisi kesehatan (1 = sangat buruk ... 5 = sangat baik)"},
    "absences":   {"kind": "int", "min": 0, "max": 93, "label": "Jumlah absen"},
    "G1":         {"kind": "int", "min": 0, "max": 20, "label": "Nilai periode 1 (hanya Skenario A)"},
    "G2":         {"kind": "int", "min": 0, "max": 20, "label": "Nilai periode 2 (hanya Skenario A)"},
}
