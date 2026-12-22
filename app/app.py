"""
app/app.py : antarmuka Streamlit.

Pemilik file : Anggota 3 (Application & Documentation Developer).
STATUS       : Tahap A3-06 (informasi model). Tab "Prediksi": pilihan skenario/model, informasi
               model, form, penanganan error; angka prediksi hanya dari
               src.predict.predict_grade. Tab "Evaluasi model": tabel dan grafik dibaca dari
               outputs/metrics_A.csv dan metrics_B.csv (hasil src.evaluate); bila file belum ada,
               tampil pesan, bukan angka.

Jalankan dari folder utama project:
    streamlit run app/app.py
"""

import sys
from pathlib import Path

# Streamlit hanya menambahkan folder app/ ke sys.path; tambahkan folder utama agar `import src...` bisa.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from src.config import (  # noqa: E402
    FEATURE_SPECS,
    MODEL_KEYS,
    MODEL_LABELS,
    OUTPUTS_DIR,
    SCENARIOS,
    TARGET,
    TEST_SIZE,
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


REQUIRED_METRIC_COLUMNS = ["model", "MAE", "MSE", "RMSE", "R2"]

# Nama metrik -> (label, arah yang lebih baik)
METRIC_INFO = {
    "R2": ("R²", "lebih tinggi lebih baik"),
    "MAE": ("MAE", "lebih rendah lebih baik"),
    "MSE": ("MSE", "lebih rendah lebih baik"),
    "RMSE": ("RMSE", "lebih rendah lebih baik"),
}


def load_metrics(scenario: str):
    """Baca outputs/metrics_<skenario>.csv. Mengembalikan (DataFrame, None) atau (None, pesan)."""
    check_scenario(scenario)
    path = OUTPUTS_DIR / f"metrics_{scenario}.csv"
    if not path.exists():
        return None, (
            f"Tabel metrik Skenario {scenario} belum tersedia. "
            "Jalankan `python -m src.train` lalu `python -m src.evaluate` terlebih dahulu."
        )
    try:
        df = pd.read_csv(path)
    except Exception as exc:  # file rusak/kosong: tampilkan pesan, jangan menebak isinya
        return None, f"File {path.name} tidak bisa dibaca: {exc}"
    missing = [col for col in REQUIRED_METRIC_COLUMNS if col not in df.columns]
    if missing:
        return None, f"File {path.name} tidak memiliki kolom: {missing}."
    return df, None


def render_model_info(scenario: str, model_key: str):
    """Ringkasan skenario dan model terpilih. Metrik hanya tampil bila metrics_<skenario>.csv nyata ada."""
    with st.expander("Informasi model terpilih"):
        st.markdown(
            f"- **Skenario:** {SCENARIOS[scenario]['nama']}\n"
            f"- **Jumlah fitur:** {len(feature_names(scenario))}\n"
            f"- **Algoritma:** {MODEL_LABELS[model_key]}\n"
            f"- **Target:** {TARGET} (nilai akhir siswa, skala 0-20)"
        )
        df, problem = load_metrics(scenario)
        if problem is not None:
            st.caption("Metrik model ini belum tersedia. Jalankan `python -m src.evaluate` terlebih dahulu.")
            return
        row = df[df["model"] == model_key]
        if row.empty:
            st.caption("Metrik untuk model ini tidak ditemukan di file hasil evaluasi.")
            return
        row = row.iloc[0]
        col_mae, col_rmse, col_r2 = st.columns(3)
        col_mae.metric("MAE", f"{row['MAE']:.3f}")
        col_rmse.metric("RMSE", f"{row['RMSE']:.3f}")
        col_r2.metric("R²", f"{row['R2']:.3f}")
        st.caption(f"Metrik dihitung pada data uji ({int(TEST_SIZE * 100)}% data), dari outputs/metrics_{scenario}.csv.")


def render_metrics_chart(frames: dict, metric: str):
    """Bagan batang berkelompok: satu kelompok per model, satu batang per skenario."""
    models = [key for key in MODEL_KEYS if any(key in df["model"].values for df in frames.values())]
    width = 0.8 / len(frames)
    fig, ax = plt.subplots(figsize=(7, 4))
    for i, (sc, df) in enumerate(frames.items()):
        values = df.set_index("model")[metric]
        heights = [float(values[key]) if key in values.index else 0.0 for key in models]
        positions = [x + (i - (len(frames) - 1) / 2) * width for x in range(len(models))]
        bars = ax.bar(positions, heights, width=width, label=f"Skenario {sc}")
        ax.bar_label(bars, fmt="%.2f", fontsize=8, padding=2)
    ax.set_xticks(range(len(models)))
    ax.set_xticklabels([MODEL_LABELS[key] for key in models], fontsize=9)
    ax.axhline(0, color="black", linewidth=0.8)
    label, direction = METRIC_INFO[metric]
    ax.set_ylabel(label)
    ax.set_title(f"{label} per model ({direction})")
    ax.margins(y=0.15)  # ruang untuk label angka di atas/bawah batang
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=len(frames), frameon=False)
    fig.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def render_metrics():
    """Tab evaluasi: tabel tiap skenario dan bagan perbandingan, semua dari file metrics_*.csv."""
    st.caption(
        "Hasil evaluasi pada data uji (20% data), dibaca dari outputs/metrics_*.csv. "
        "R² mendekati 0 atau negatif berarti model tidak lebih baik daripada menebak nilai rata-rata."
    )
    frames = {}
    for sc in SCENARIOS:
        st.subheader(SCENARIOS[sc]["nama"])
        df, problem = load_metrics(sc)
        if problem:
            st.info(problem)
            continue
        table = df.copy()
        table["model"] = table["model"].map(lambda key: MODEL_LABELS.get(key, key))
        st.dataframe(table.rename(columns={"model": "Model"}).round(4), hide_index=True)
        frames[sc] = df

    if not frames:
        return
    metric = st.selectbox(
        "Metrik untuk dibandingkan",
        list(METRIC_INFO),
        index=list(METRIC_INFO).index("R2"),
        format_func=lambda m: f"{METRIC_INFO[m][0]} ({METRIC_INFO[m][1]})",
    )
    render_metrics_chart(frames, metric)


st.set_page_config(page_title="Student Performance Prediction", layout="centered")

st.title("Student Performance Prediction")
st.write(
    "Prediksi nilai akhir siswa (G3, skala 0-20) berdasarkan faktor akademik dan sosial "
    "menggunakan dataset Student Performance (UCI)."
)
tab_predict, tab_eval = st.tabs(["Prediksi", "Evaluasi model"])

with tab_predict:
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

    render_model_info(scenario, model_key)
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

with tab_eval:
    render_metrics()
