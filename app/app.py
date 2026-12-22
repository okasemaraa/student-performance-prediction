"""
app/app.py : antarmuka Streamlit.

Pemilik file : Anggota 3 (Application & Documentation Developer).
STATUS       : Tahap A3-04 (integrasi predict_grade dan tampilan hasil). Form, pilihan
               skenario/model, dan penanganan error sudah ada. Angka hanya berasal dari
               src.predict.predict_grade; bila model belum ada, tampil "model belum tersedia".

Jalankan dari folder utama project:
    streamlit run app/app.py
"""

import sys
from pathlib import Path

# Streamlit hanya menambahkan folder app/ ke sys.path; tambahkan folder utama agar `import src...` bisa.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from src.config import (  # noqa: E402
    FEATURE_SPECS,
    MODEL_KEYS,
    MODEL_LABELS,
    SCENARIOS,
    check_scenario,
)
from src.predict import predict_grade  # noqa: E402

DEFAULT_SCENARIO = "B"          # Skenario B = eksperimen utama
DEFAULT_MODEL = "random_forest"  # sama dengan default predict_grade

# Urutan tampilan form = urutan kolom di student-mat.csv (diperiksa dari header CSV).
# Hanya mengatur urutan; daftar fitur tiap skenario tetap dari SCENARIOS di config.py.
DISPLAY_ORDER = [
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob",
    "reason", "guardian", "traveltime", "studytime", "failures", "schoolsup", "famsup", "paid",
    "activities", "nursery", "higher", "internet", "romantic", "famrel", "freetime", "goout",
    "Dalc", "Walc", "health", "absences", "G1", "G2",
]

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
    """Nama fitur satu skenario (dari SCENARIOS di config.py), diurutkan seperti kolom dataset."""
    check_scenario(scenario)
    wanted = set(SCENARIOS[scenario]["categorical"]) | set(SCENARIOS[scenario]["numeric"])
    ordered = [name for name in DISPLAY_ORDER if name in wanted]
    # Bila config menambah fitur yang belum ada di DISPLAY_ORDER, tetap ditampilkan (di akhir).
    leftover = sorted(wanted - set(ordered))
    return ordered + leftover


def run_prediction(student: dict, scenario: str, model_key: str):
    """Panggil predict_grade dan ubah error kontrak menjadi pesan untuk pengguna.

    Mengembalikan (nilai, None) bila berhasil atau (None, pesan_error) bila gagal.
    Tidak pernah mengembalikan angka pengganti.
    """
    try:
        return predict_grade(student, scenario=scenario, model_key=model_key), None
    except (NotImplementedError, FileNotFoundError):
        return None, (
            "Model belum tersedia. Model untuk skenario "
            f"{scenario} dan {MODEL_LABELS[model_key]} belum diimplementasikan atau belum dilatih."
        )
    except ValueError as exc:
        return None, f"Input tidak valid: {exc}"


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
        # Satu pasang kolom per baris, supaya tiap baris sejajar walau label berbeda panjang.
        for start in range(0, len(names), 2):
            cols = st.columns(2)
            for col, name in zip(cols, names[start:start + 2]):
                with col:
                    student[name] = render_input(name, scenario)
        submitted = st.form_submit_button("Prediksi nilai akhir")
    return submitted, student


st.set_page_config(page_title="Student Performance Prediction", layout="centered")

st.title("Student Performance Prediction")
st.write(
    "Prediksi nilai akhir siswa (G3, skala 0-20) berdasarkan faktor akademik dan sosial "
    "menggunakan dataset Student Performance (UCI)."
)
# Pilihan skenario dan model ada DI LUAR st.form agar form langsung berganti saat skenario diubah.
pick_scenario, pick_model = st.columns(2)
with pick_scenario:
    scenario = st.selectbox(
        "Skenario",
        list(SCENARIOS),
        index=list(SCENARIOS).index(DEFAULT_SCENARIO),
        format_func=lambda key: SCENARIOS[key]["nama"],
    )
with pick_model:
    model_key = st.selectbox(
        "Model",
        list(MODEL_KEYS),
        index=list(MODEL_KEYS).index(DEFAULT_MODEL),
        format_func=lambda key: MODEL_LABELS[key],
    )

st.caption(f"{len(feature_names(scenario))} fitur input")

submitted, student = render_form(scenario)

if submitted:
    value, error = run_prediction(student, scenario, model_key)
    if error is not None:
        if error.startswith("Input tidak valid"):
            st.error(error)
        else:
            st.warning(error)
    else:
        st.success(f"Prediksi nilai akhir (G3): {value:.1f} dari 20")
        st.caption(f"{SCENARIOS[scenario]['nama']} · {MODEL_LABELS[model_key]}")
    with st.expander("Data yang dikirim ke predict_grade"):
        st.write(f"Skenario: {scenario} · Model: {model_key}")
        st.json(student)
