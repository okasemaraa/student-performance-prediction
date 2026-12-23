"""
app/app.py : antarmuka Streamlit.

Pemilik file : Anggota 3 (Application & Documentation Developer).
STATUS       : Tab "Prediksi": pilihan skenario/model, informasi model, form terkelompok dengan
               dropdown deskriptif yang tetap mengirim kode asli dataset ke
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

# Urutan tampilan dasar (mengikuti urutan kolom student-mat.csv).
DISPLAY_ORDER = [
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob",
    "reason", "guardian", "traveltime", "studytime", "failures", "schoolsup", "famsup", "paid",
    "activities", "nursery", "higher", "internet", "romantic", "famrel", "freetime", "goout",
    "Dalc", "Walc", "health", "absences", "G1", "G2",
]

# Pengelompokan form agar mudah dipahami pengguna awam (G1 & G2 hanya muncul di Skenario A).
FORM_SECTIONS = [
    (
        "Informasi Pribadi Siswa",
        "Data identitas dasar, wilayah tempat tinggal, dan kondisi kesehatan siswa.",
        ["school", "sex", "age", "address", "health", "romantic"],
    ),
    (
        "Informasi Keluarga",
        "Latar belakang pendidikan, pekerjaan, wali, serta dukungan keluarga siswa.",
        ["famsize", "Pstatus", "Medu", "Fedu", "Mjob", "Fjob", "guardian", "famrel", "famsup"],
    ),
    (
        "Kebiasaan Belajar",
        "Durasi belajar mingguan, riwayat akademik sebelumnya, les, dan kehadiran.",
        ["traveltime", "studytime", "failures", "schoolsup", "paid", "higher", "absences"],
    ),
    (
        "Lingkungan dan Aktivitas Siswa",
        "Alasan memilih sekolah, fasilitas, aktivitas di luar kelas, dan kebiasaan sosial.",
        ["reason", "nursery", "activities", "internet", "freetime", "goout", "Dalc", "Walc"],
    ),
    (
        "Riwayat Akademik (Khusus Skenario A)",
        "Nilai matematika pada dua periode sebelumnya (hanya digunakan pada Skenario A).",
        ["G1", "G2"],
    ),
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

# Pemetaan label tampilan untuk pilihan dropdown (nilai yang dikirim ke model tetap kode asli).
_YES_NO_LABELS = {
    "yes": "Yes — Ya",
    "no": "No — Tidak",
}
_PARENT_EDU_LABELS = {
    0: "0 — Tidak berpendidikan formal",
    1: "1 — Pendidikan sampai kelas 4 SD",
    2: "2 — Pendidikan kelas 5–9",
    3: "3 — Pendidikan menengah atas",
    4: "4 — Pendidikan tinggi",
}
_QUALITY_5_LABELS = {
    1: "1 — Sangat buruk",
    2: "2 — Buruk",
    3: "3 — Cukup",
    4: "4 — Baik",
    5: "5 — Sangat baik",
}
_ALCOHOL_5_LABELS = {
    1: "1 — Sangat rendah",
    2: "2 — Rendah",
    3: "3 — Sedang",
    4: "4 — Tinggi",
    5: "5 — Sangat tinggi",
}
_JOB_LABELS = {
    "at_home": "at_home — Mengurus rumah tangga",
    "health": "health — Bidang kesehatan",
    "other": "other — Lainnya",
    "services": "services — Layanan publik / jasa",
    "teacher": "teacher — Guru / pengajar",
}

INPUT_UI_SPECS = {
    # --- Informasi Pribadi Siswa ---
    "school": {
        "label": "Sekolah Siswa",
        "description": "Sekolah tempat siswa menempuh pendidikan (sesuai kode dataset UCI).",
        "option_labels": {
            "GP": "GP — Gabriel Pereira",
            "MS": "MS — Mousinho da Silveira",
        },
    },
    "sex": {
        "label": "Jenis Kelamin",
        "description": "Jenis kelamin siswa.",
        "option_labels": {
            "F": "F — Perempuan",
            "M": "M — Laki-laki",
        },
    },
    "age": {
        "label": "Usia Siswa (tahun)",
        "description": "Usia siswa saat ini dalam satuan tahun (rentang 15–22 tahun).",
    },
    "address": {
        "label": "Lokasi Tempat Tinggal",
        "description": "Kategori wilayah tempat tinggal siswa (perkotaan atau pedesaan).",
        "option_labels": {
            "U": "U — Perkotaan (Urban)",
            "R": "R — Pedesaan (Rural)",
        },
    },
    "health": {
        "label": "Kondisi Kesehatan",
        "description": "Bagaimana kondisi kesehatan siswa secara umum?",
        "option_labels": _QUALITY_5_LABELS,
    },
    "romantic": {
        "label": "Hubungan Romantis",
        "description": "Apakah siswa sedang menjalin hubungan romantis?",
        "option_labels": _YES_NO_LABELS,
    },
    # --- Informasi Keluarga ---
    "famsize": {
        "label": "Ukuran Keluarga",
        "description": "Jumlah anggota keluarga yang tinggal bersama siswa.",
        "option_labels": {
            "LE3": "LE3 — Maksimal 3 orang",
            "GT3": "GT3 — Lebih dari 3 orang",
        },
    },
    "Pstatus": {
        "label": "Status Tinggal Orang Tua",
        "description": "Status tempat tinggal kedua orang tua siswa (bersama atau terpisah).",
        "option_labels": {
            "T": "T — Tinggal bersama",
            "A": "A — Tinggal terpisah",
        },
    },
    "Medu": {
        "label": "Pendidikan Terakhir Ibu",
        "description": "Masukkan tingkat pendidikan terakhir orang tua siswa.",
        "option_labels": _PARENT_EDU_LABELS,
    },
    "Fedu": {
        "label": "Pendidikan Terakhir Ayah",
        "description": "Masukkan tingkat pendidikan terakhir orang tua siswa.",
        "option_labels": _PARENT_EDU_LABELS,
    },
    "Mjob": {
        "label": "Pekerjaan Ibu",
        "description": "Kategori pekerjaan utama ibu siswa.",
        "option_labels": _JOB_LABELS,
    },
    "Fjob": {
        "label": "Pekerjaan Ayah",
        "description": "Kategori pekerjaan utama ayah siswa.",
        "option_labels": _JOB_LABELS,
    },
    "guardian": {
        "label": "Wali Utama Siswa",
        "description": "Pihak yang menjadi wali utama siswa.",
        "option_labels": {
            "mother": "mother — Ibu",
            "father": "father — Ayah",
            "other": "other — Wali lainnya",
        },
    },
    "famrel": {
        "label": "Kualitas Hubungan Keluarga",
        "description": "Bagaimana kualitas hubungan siswa dengan keluarganya?",
        "option_labels": _QUALITY_5_LABELS,
    },
    "famsup": {
        "label": "Dukungan Belajar dari Keluarga",
        "description": "Apakah siswa mendapat dukungan belajar pendidikan dari keluarga?",
        "option_labels": _YES_NO_LABELS,
    },
    # --- Kebiasaan Belajar ---
    "traveltime": {
        "label": "Waktu Tempuh ke Sekolah",
        "description": "Berapa lama waktu yang dibutuhkan siswa untuk perjalanan dari rumah ke sekolah?",
        "option_labels": {
            1: "1 — Kurang dari 15 menit",
            2: "2 — 15–30 menit",
            3: "3 — 30 menit hingga 1 jam",
            4: "4 — Lebih dari 1 jam",
        },
    },
    "studytime": {
        "label": "Waktu Belajar Mingguan",
        "description": "Berapa lama rata-rata siswa belajar di luar jam sekolah setiap minggu?",
        "option_labels": {
            1: "1 — Kurang dari 2 jam per minggu",
            2: "2 — 2–5 jam per minggu",
            3: "3 — 5–10 jam per minggu",
            4: "4 — Lebih dari 10 jam per minggu",
        },
    },
    "failures": {
        "label": "Riwayat Tidak Naik Kelas",
        "description": "Jumlah kegagalan kelas (tidak naik kelas) pada periode sebelumnya.",
        "option_labels": {
            0: "0 — Tidak pernah tidak naik kelas",
            1: "1 — 1 kali tidak naik kelas",
            2: "2 — 2 kali tidak naik kelas",
            3: "3 — 3 kali tidak naik kelas",
            4: "4 — 4 kali atau lebih",
        },
    },
    "schoolsup": {
        "label": "Dukungan Belajar Tambahan Sekolah",
        "description": "Apakah siswa mendapat dukungan belajar tambahan dari pihak sekolah?",
        "option_labels": _YES_NO_LABELS,
    },
    "paid": {
        "label": "Les Tambahan Berbayar",
        "description": "Apakah siswa mengikuti les berbayar pada mata pelajaran matematika?",
        "option_labels": _YES_NO_LABELS,
    },
    "higher": {
        "label": "Minat Pendidikan Tinggi",
        "description": "Apakah siswa ingin melanjutkan pendidikan ke perguruan tinggi?",
        "option_labels": _YES_NO_LABELS,
    },
    "absences": {
        "label": "Jumlah Ketidakhadiran (Absen)",
        "description": "Total jumlah absensi siswa di sekolah selama periode belajar (0–93).",
    },
    # --- Lingkungan dan Aktivitas Siswa ---
    "reason": {
        "label": "Alasan Memilih Sekolah",
        "description": "Alasan utama siswa memilih bersekolah di sekolah ini.",
        "option_labels": {
            "course": "course — Minat program studi / pelajaran",
            "home": "home — Dekat dengan rumah",
            "reputation": "reputation — Reputasi sekolah",
            "other": "other — Alasan lainnya",
        },
    },
    "nursery": {
        "label": "Riwayat Pendidikan TK / PAUD",
        "description": "Apakah siswa pernah mengikuti pendidikan anak usia dini (TK/PAUD)?",
        "option_labels": _YES_NO_LABELS,
    },
    "activities": {
        "label": "Kegiatan Ekstrakurikuler",
        "description": "Apakah siswa mengikuti kegiatan ekstrakurikuler di luar jam pelajaran?",
        "option_labels": _YES_NO_LABELS,
    },
    "internet": {
        "label": "Akses Internet di Rumah",
        "description": "Apakah siswa memiliki akses internet di rumah?",
        "option_labels": _YES_NO_LABELS,
    },
    "freetime": {
        "label": "Waktu Luang Setelah Sekolah",
        "description": "Seberapa banyak waktu luang yang dimiliki siswa setelah sekolah?",
        "option_labels": {
            1: "1 — Sangat sedikit",
            2: "2 — Sedikit",
            3: "3 — Sedang",
            4: "4 — Banyak",
            5: "5 — Sangat banyak",
        },
    },
    "goout": {
        "label": "Frekuensi Keluar Bersama Teman",
        "description": "Seberapa sering siswa pergi atau menghabiskan waktu bersama teman-temannya?",
        "option_labels": {
            1: "1 — Sangat jarang",
            2: "2 — Jarang",
            3: "3 — Kadang-kadang",
            4: "4 — Sering",
            5: "5 — Sangat sering",
        },
    },
    "Dalc": {
        "label": "Konsumsi Alkohol Hari Kerja",
        "description": "Tingkat konsumsi alkohol siswa pada hari kerja.",
        "option_labels": _ALCOHOL_5_LABELS,
    },
    "Walc": {
        "label": "Konsumsi Alkohol Akhir Pekan",
        "description": "Tingkat konsumsi alkohol siswa pada akhir pekan.",
        "option_labels": _ALCOHOL_5_LABELS,
    },
    # --- Riwayat Akademik (khusus Skenario A) ---
    "G1": {
        "label": "Nilai Periode 1 (G1)",
        "description": "Nilai rapor matematika periode pertama siswa (skala 0–20).",
    },
    "G2": {
        "label": "Nilai Periode 2 (G2)",
        "description": "Nilai rapor matematika periode kedua siswa (skala 0–20).",
    },
}


def feature_names(scenario: str) -> list[str]:
    """Nama fitur satu skenario (dari SCENARIOS di config.py), diurutkan seperti kolom dataset."""
    check_scenario(scenario)
    wanted = set(SCENARIOS[scenario]["categorical"]) | set(SCENARIOS[scenario]["numeric"])
    ordered = [name for name in DISPLAY_ORDER if name in wanted]
    # Bila config menambah fitur yang belum ada di DISPLAY_ORDER, tetap ditampilkan (di akhir).
    leftover = sorted(wanted - set(ordered))
    return ordered + leftover


def grouped_feature_sections(scenario: str) -> list[tuple[str, str, list[str]]]:
    """Susun fitur skenario ke dalam kelompok informasi sesuai kategori."""
    allowed = set(feature_names(scenario))
    sections = []
    covered = set()

    for title, subtitle, candidates in FORM_SECTIONS:
        items = [name for name in candidates if name in allowed]
        if items:
            sections.append((title, subtitle, items))
            covered.update(items)

    leftover = [name for name in feature_names(scenario) if name not in covered]
    if leftover:
        sections.append(("Fitur Tambahan", "Fitur lain yang terdaftar pada konfigurasi skenario.", leftover))

    return sections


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
    """Buat satu widget dari FEATURE_SPECS[name] & INPUT_UI_SPECS[name] dan kembalikan kode aslinya.

    Untuk dropdown berkode angka (mis. Medu, traveltime), tampilan memakai keterangan deskriptif
    melalui format_func, sementara nilai kembali tetap berupa int/str asli dataset.
    """
    spec = FEATURE_SPECS[name]
    ui = INPUT_UI_SPECS.get(name, {})
    label = ui.get("label", spec["label"])
    description = ui.get("description")
    option_labels = ui.get("option_labels")
    key = f"{scenario}_{name}"
    default = FORM_DEFAULTS.get(name)

    if spec["kind"] == "categorical":
        options = list(spec["options"])
        index = options.index(default) if default in options else 0
        if option_labels:
            selected = st.selectbox(
                label,
                options,
                index=index,
                format_func=lambda opt: option_labels.get(opt, str(opt)),
                key=key,
            )
        else:
            selected = st.selectbox(label, options, index=index, key=key)
        if description:
            st.caption(description)
        return selected

    if spec["kind"] == "int":
        low, high = int(spec["min"]), int(spec["max"])
        value = default if default is not None and low <= default <= high else low
        if option_labels:
            options = list(range(low, high + 1))
            index = options.index(int(value)) if int(value) in options else 0
            selected = int(
                st.selectbox(
                    label,
                    options,
                    index=index,
                    format_func=lambda opt: option_labels.get(opt, str(opt)),
                    key=key,
                )
            )
        else:
            selected = int(
                st.number_input(
                    label, min_value=low, max_value=high, value=int(value), step=1, key=key
                )
            )
        if description:
            st.caption(description)
        return selected

    raise ValueError(f"kind tidak dikenal untuk fitur {name!r}: {spec['kind']!r}")


def render_form(scenario: str):
    """Tampilkan form terkelompok berisi semua fitur skenario. Mengembalikan (dikirim, student_dict)."""
    sections = grouped_feature_sections(scenario)
    student = {}
    with st.form(f"form_{scenario}"):
        for title, subtitle, names in sections:
            with st.container(border=True):
                st.markdown(f"#### {title}")
                st.caption(subtitle)
                for start in range(0, len(names), 2):
                    cols = st.columns(2)
                    for col, name in zip(cols, names[start:start + 2]):
                        with col:
                            student[name] = render_input(name, scenario)
        submitted = st.form_submit_button("Prediksi nilai akhir", type="primary", use_container_width=True)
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
    "Prediksi nilai akhir matematika siswa (**G3**, skala 0–20) berdasarkan faktor akademik dan sosial "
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
    st.caption(
        f"{len(feature_names(scenario))} fitur input · "
        + (
            "Skenario B (utama): memprediksi tanpa nilai periode sebelumnya (G1 & G2)."
            if scenario == "B"
            else "Skenario A (pembanding): menyertakan nilai periode 1 (G1) dan periode 2 (G2)."
        )
    )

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
