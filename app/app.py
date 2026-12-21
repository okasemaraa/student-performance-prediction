"""
app/app.py : antarmuka Streamlit.

Pemilik file : Anggota 3 (Application & Documentation Developer).
STATUS       : Tahap A3-01 (form input dari FEATURE_SPECS). Prediksi BELUM terhubung:
               integrasi predict_grade menunggu Anggota 2 (A2-08) dan dikerjakan di A3-04.

Jalankan dari folder utama project:
    streamlit run app/app.py
"""

import sys
from pathlib import Path

# Streamlit hanya menambahkan folder app/ ke sys.path; tambahkan folder utama agar `import src...` bisa.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from src.config import FEATURE_SPECS, SCENARIOS, check_scenario  # noqa: E402

# Skenario yang dipakai form. Pemilihan skenario oleh pengguna dibuat di tahap A3-02.
DEFAULT_SCENARIO = "B"

# Nilai awal form (hanya untuk tampilan, bukan data siswa). Fitur yang tidak ada di sini
# memakai nilai minimum dari FEATURE_SPECS atau pilihan pertama.
FORM_DEFAULTS = {
    "school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "GT3", "Pstatus": "T",
    "Medu": 3, "Fedu": 3, "Mjob": "other", "Fjob": "other", "reason": "course", "guardian": "mother",
    "traveltime": 1, "studytime": 2, "failures": 0, "schoolsup": "no", "famsup": "yes", "paid": "no",
    "activities": "yes", "nursery": "yes", "higher": "yes", "internet": "yes", "romantic": "no",
    "famrel": 4, "freetime": 3, "goout": 3, "Dalc": 1, "Walc": 2, "health": 4, "absences": 4,
    "G1": 10, "G2": 10,
}


def feature_names(scenario: str) -> list[str]:
    """Nama fitur untuk satu skenario, diambil dari SCENARIOS di config.py (kategorikal dulu, lalu numerik)."""
    check_scenario(scenario)
    return list(SCENARIOS[scenario]["categorical"]) + list(SCENARIOS[scenario]["numeric"])


def render_input(name: str, scenario: str):
    """Buat satu widget dari FEATURE_SPECS[name] dan kembalikan nilainya.

    Fitur 'int' selalu dikembalikan sebagai int Python (syarat validasi predict_grade).
    """
    spec = FEATURE_SPECS[name]
    key = f"{scenario}_{name}"
    default = FORM_DEFAULTS.get(name)

    if spec["kind"] == "categorical":
        options = list(spec["options"])
        index = options.index(default) if default in options else 0
        return st.selectbox(spec["label"], options, index=index, key=key)

    if spec["kind"] == "int":
        low, high = int(spec["min"]), int(spec["max"])
        value = default if default is not None and low <= default <= high else low
        return int(
            st.number_input(
                spec["label"], min_value=low, max_value=high, value=int(value), step=1, key=key
            )
        )

    raise ValueError(f"kind tidak dikenal untuk fitur {name!r}: {spec['kind']!r}")


def render_form(scenario: str):
    """Tampilkan form berisi semua fitur skenario. Mengembalikan (dikirim, student_dict)."""
    names = feature_names(scenario)
    student = {}
    with st.form(f"form_{scenario}"):
        left, right = st.columns(2)
        for i, name in enumerate(names):
            with (left if i % 2 == 0 else right):
                student[name] = render_input(name, scenario)
        submitted = st.form_submit_button("Prediksi nilai akhir")
    return submitted, student


st.set_page_config(page_title="Student Performance Prediction", layout="centered")

st.title("Student Performance Prediction")
st.write(
    "Prediksi nilai akhir siswa (G3, skala 0-20) berdasarkan faktor akademik dan sosial "
    "menggunakan dataset Student Performance (UCI)."
)
st.caption(SCENARIOS[DEFAULT_SCENARIO]["nama"])

submitted, student = render_form(DEFAULT_SCENARIO)

if submitted:
    # Prediksi belum terhubung (tahap A3-04). Tidak ada angka prediksi yang ditampilkan.
    st.info(
        "Input diterima, tetapi prediksi belum tersedia: integrasi predict_grade menunggu "
        "implementasi dari Anggota 2."
    )
    with st.expander("Data input yang akan dikirim ke predict_grade"):
        st.json(student)
