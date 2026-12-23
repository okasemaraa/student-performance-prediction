"""
test_app.py : pengujian aplikasi Streamlit (app/app.py), tahap A3-07.

Pemilik file : Anggota 3.
Cara kerja   : memakai streamlit.testing.v1.AppTest (aplikasi dijalankan tanpa browser).
Isolasi      : setiap test memakai folder models/ dan outputs/ sementara yang kosong, sehingga tidak
               membaca atau menulis model dan hasil milik pengguna.
Catatan      : angka metrik pada test adalah DATA UJI buatan sendiri, bukan hasil model. Test hanya
               memeriksa bahwa aplikasi menampilkan apa yang dibacanya, bukan seberapa baik model.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # tanpa jendela grafik saat pengujian

import pytest  # noqa: E402

pytest.importorskip(
    "streamlit",
    reason="Streamlit belum terpasang: test aplikasi dilewati (skip bukan bukti lulus).",
)
from streamlit.testing.v1 import AppTest  # noqa: E402

import src.config as config  # noqa: E402
import src.predict as predict_mod  # noqa: E402
from src.config import FEATURE_SPECS, MODEL_KEYS, MODEL_LABELS, SCENARIOS  # noqa: E402

APP_PATH = Path(__file__).resolve().parent.parent / "app" / "app.py"

# DATA UJI (bukan hasil model): satu skenario berbeda dari yang lain agar pemetaan file -> tabel terlihat.
METRIK_UJI = {
    "B": [
        ("linear_regression", 1.0, 2.0, 1.5, 0.5),
        ("decision_tree", 2.0, 4.0, 2.5, 0.25),
        ("random_forest", 0.5, 1.0, 1.0, 0.75),
    ],
    "A": [
        ("linear_regression", 3.0, 9.0, 3.0, 0.1),
        ("decision_tree", 4.0, 16.0, 4.0, 0.2),
        ("random_forest", 5.0, 25.0, 5.0, 0.3),
    ],
}


# ------------------------------------------------------------------
# Alat bantu
# ------------------------------------------------------------------
@pytest.fixture(autouse=True)
def folder_sementara_kosong(monkeypatch, tmp_path):
    """Arahkan models/ dan outputs/ ke folder sementara kosong untuk setiap test."""
    models_dir = tmp_path / "models"
    outputs_dir = tmp_path / "outputs"
    models_dir.mkdir()
    outputs_dir.mkdir()
    monkeypatch.setattr(config, "MODELS_DIR", models_dir)
    monkeypatch.setattr(config, "OUTPUTS_DIR", outputs_dir)
    return tmp_path


def jalankan_app() -> AppTest:
    return AppTest.from_file(str(APP_PATH), default_timeout=30).run()


def tulis_metrik(skenario: str, baris=None):
    lines = ["model,MAE,MSE,RMSE,R2"]
    for row in baris if baris is not None else METRIK_UJI[skenario]:
        lines.append(",".join(str(v) for v in row))
    (config.OUTPUTS_DIR / f"metrics_{skenario}.csv").write_text("\n".join(lines) + "\n")


def fitur_skenario(skenario: str) -> set:
    return set(SCENARIOS[skenario]["numeric"]) | set(SCENARIOS[skenario]["categorical"])


def widget_fitur(at: AppTest, skenario: str) -> dict:
    """Peta nama fitur -> widget form untuk satu skenario (kunci widget: '<skenario>_<fitur>')."""
    prefix = f"{skenario}_"
    widgets = list(at.selectbox) + list(at.number_input)
    return {w.key[len(prefix):]: w for w in widgets if w.key and w.key.startswith(prefix)}


def pilihan(at: AppTest, label: str):
    return next(w for w in at.selectbox if w.label == label)


def pasang_predict(monkeypatch, hasil=None, error=None):
    """Ganti predict_grade dengan fungsi uji. Mengembalikan dict berisi argumen yang diterimanya."""
    diterima = {}

    def palsu(student, scenario="B", model_key="random_forest"):
        diterima.update(student=dict(student), scenario=scenario, model_key=model_key)
        if error is not None:
            raise error
        return hasil

    monkeypatch.setattr(predict_mod, "predict_grade", palsu)
    return diterima


# ------------------------------------------------------------------
# Render awal dan form
# ------------------------------------------------------------------
def test_render_awal_tanpa_error():
    at = jalankan_app()
    assert not at.exception
    assert at.title[0].value == "Student Performance Prediction"


def test_form_skenario_b_sesuai_feature_specs():
    at = jalankan_app()
    fields = widget_fitur(at, "B")

    assert set(fields) == fitur_skenario("B")
    assert len(fields) == 30
    selectbox_keys = {w.key[len("B_"):] for w in at.selectbox if w.key and w.key.startswith("B_")}
    number_keys = {w.key[len("B_"):] for w in at.number_input if w.key and w.key.startswith("B_")}

    # Semua fitur kategorikal dan skala/kode ordinal memakai dropdown (st.selectbox)
    expected_dropdowns = set(SCENARIOS["B"]["categorical"]) | {
        "Medu", "Fedu", "traveltime", "studytime", "failures",
        "famrel", "freetime", "goout", "Dalc", "Walc", "health",
    }
    assert selectbox_keys == expected_dropdowns
    assert number_keys == {"age", "absences"}

    for name, widget in fields.items():
        spec = FEATURE_SPECS[name]
        assert widget.label
        if name in selectbox_keys:
            expected_count = (
                len(spec["options"])
                if spec["kind"] == "categorical"
                else (spec["max"] - spec["min"] + 1)
            )
            assert len(widget.options) == expected_count
            assert all("—" in opt for opt in widget.options)
            if spec["kind"] == "categorical":
                assert widget.value in spec["options"]
            else:
                assert type(widget.value) is int
                assert spec["min"] <= widget.value <= spec["max"]
        else:
            assert widget.min == spec["min"]
            assert widget.max == spec["max"]


def test_dropdown_mengirim_kode_asli_ke_predict_grade(monkeypatch):
    diterima = pasang_predict(monkeypatch, hasil=12.0)
    at = jalankan_app()
    fields = widget_fitur(at, "B")

    pilihan_kode = {
        "school": "MS",
        "sex": "M",
        "address": "R",
        "famsize": "LE3",
        "Pstatus": "A",
        "Mjob": "teacher",
        "Fjob": "health",
        "reason": "reputation",
        "guardian": "father",
        "schoolsup": "yes",
        "famsup": "no",
        "paid": "yes",
        "activities": "no",
        "nursery": "no",
        "higher": "no",
        "internet": "no",
        "romantic": "yes",
        "Medu": 2,
        "Fedu": 4,
        "traveltime": 3,
        "studytime": 4,
        "failures": 1,
        "famrel": 5,
        "freetime": 2,
        "goout": 4,
        "Dalc": 2,
        "Walc": 3,
        "health": 5,
    }
    for name, code in pilihan_kode.items():
        fields[name].select(code)
    fields["age"].set_value(19)
    fields["absences"].set_value(6)
    at.button[0].click().run()

    assert not at.exception
    student = diterima["student"]
    for name, expected_code in pilihan_kode.items():
        assert student[name] == expected_code
        assert type(student[name]) is type(expected_code)
    assert student["age"] == 19 and type(student["age"]) is int
    assert student["absences"] == 6 and type(student["absences"]) is int


def test_skenario_b_tidak_menampilkan_g1_g2():
    fields = widget_fitur(jalankan_app(), "B")
    assert "G1" not in fields
    assert "G2" not in fields


def test_skenario_a_menambah_g1_g2():
    at = jalankan_app()
    pilihan(at, "Skenario").select("A").run()
    assert not at.exception

    fields = widget_fitur(at, "A")
    assert set(fields) == fitur_skenario("A")
    assert len(fields) == 32
    assert {"G1", "G2"} <= set(fields)


def test_pilihan_model_sesuai_model_labels():
    model_box = pilihan(jalankan_app(), "Model")
    assert list(model_box.options) == [MODEL_LABELS[key] for key in MODEL_KEYS]


@pytest.mark.parametrize("skenario", ["B", "A"])
@pytest.mark.parametrize("model_key", MODEL_KEYS)
def test_prediksi_nyata_semua_skenario_dan_model(monkeypatch, tmp_path, skenario, model_key):
    import src.train as train_mod

    models_dir = tmp_path / "trained_models"
    monkeypatch.setattr(config, "MODELS_DIR", models_dir)
    for key in MODEL_KEYS:
        pipeline = train_mod.build_model(key, skenario)
        df_train = train_mod.load_data()
        X_tr, _X_te, y_tr, _y_te = train_mod.make_train_test_split(df_train, skenario)
        pipeline.fit(X_tr, y_tr)
        train_mod.save_model(pipeline, skenario, key)

    at = jalankan_app()
    pilihan(at, "Skenario").select(skenario).run()
    pilihan(at, "Model").select(model_key).run()
    at.button[0].click().run()

    assert not at.exception
    assert len(at.success) == 1
    assert "dari 20" in at.success[0].value


# ------------------------------------------------------------------
# Pengiriman data ke predict_grade dan tampilan hasil
# ------------------------------------------------------------------
@pytest.mark.parametrize("skenario", ["B", "A"])
def test_submit_mengirim_kunci_dan_tipe_yang_benar(monkeypatch, skenario):
    diterima = pasang_predict(monkeypatch, hasil=10.0)
    at = jalankan_app()
    pilihan(at, "Skenario").select(skenario).run()
    pilihan(at, "Model").select("decision_tree").run()
    at.button[0].click().run()
    assert not at.exception

    student = diterima["student"]
    assert set(student) == fitur_skenario(skenario)
    assert diterima["scenario"] == skenario
    assert diterima["model_key"] == "decision_tree"
    for name, value in student.items():
        spec = FEATURE_SPECS[name]
        if spec["kind"] == "int":
            assert type(value) is int  # bukan float atau bool: syarat validasi predict_grade
            assert spec["min"] <= value <= spec["max"]
        else:
            assert value in spec["options"]


def test_hasil_menampilkan_nilai_dari_predict_grade(monkeypatch):
    pasang_predict(monkeypatch, hasil=13.456)  # nilai uji, bukan prediksi model
    at = jalankan_app()
    at.button[0].click().run()

    assert not at.exception
    assert "13.5 dari 20" in at.success[0].value
    assert any(MODEL_LABELS["random_forest"] in c.value for c in at.caption)
    assert len(at.warning) == 0
    assert len(at.error) == 0


# ------------------------------------------------------------------
# Jalur error
# ------------------------------------------------------------------
@pytest.mark.parametrize("error", [NotImplementedError("belum ada"), FileNotFoundError("tidak ada")])
def test_model_belum_tersedia_menampilkan_peringatan(monkeypatch, error):
    pasang_predict(monkeypatch, error=error)
    at = jalankan_app()
    at.button[0].click().run()

    assert not at.exception
    assert "Model belum tersedia" in at.warning[0].value
    assert len(at.success) == 0  # tidak ada angka prediksi
    assert len(at.error) == 0


def test_input_tidak_valid_menampilkan_pesan_error(monkeypatch):
    pasang_predict(monkeypatch, error=ValueError("kunci kurang: ['age']"))
    at = jalankan_app()
    at.button[0].click().run()

    assert not at.exception
    assert "Input tidak valid" in at.error[0].value
    assert "kunci kurang" in at.error[0].value
    assert len(at.success) == 0
    assert len(at.warning) == 0


def test_model_belum_dilatih_dengan_predict_grade_asli():
    """Tanpa monkeypatch predict_grade: folder models/ sementara kosong -> FileNotFoundError asli."""
    at = jalankan_app()
    at.button[0].click().run()

    assert not at.exception
    assert "Model belum tersedia" in at.warning[0].value
    assert len(at.success) == 0


# ------------------------------------------------------------------
# Tab Evaluasi model (membaca outputs/metrics_*.csv)
# ------------------------------------------------------------------
def test_evaluasi_tanpa_file_menampilkan_pesan_bukan_angka():
    at = jalankan_app()

    assert not at.exception
    assert len(at.dataframe) == 0
    pesan = [i.value for i in at.info]
    assert len(pesan) == len(SCENARIOS)
    assert all("belum tersedia" in p for p in pesan)
    assert not [s for s in at.selectbox if s.label.startswith("Metrik")]


def test_evaluasi_membaca_file_metrik():
    tulis_metrik("B")
    tulis_metrik("A")
    at = jalankan_app()

    assert not at.exception
    assert len(at.dataframe) == 2
    tabel_b = at.dataframe[0].value  # SCENARIOS berurutan B lalu A
    tabel_a = at.dataframe[1].value
    assert list(tabel_b.columns) == ["Model", "MAE", "MSE", "RMSE", "R2"]
    assert list(tabel_b["Model"]) == [MODEL_LABELS[key] for key in MODEL_KEYS]

    rf_b = tabel_b[tabel_b["Model"] == MODEL_LABELS["random_forest"]].iloc[0]
    rf_a = tabel_a[tabel_a["Model"] == MODEL_LABELS["random_forest"]].iloc[0]
    assert rf_b["R2"] == pytest.approx(0.75)  # dari data uji skenario B
    assert rf_a["R2"] == pytest.approx(0.3)  # dari data uji skenario A

    metrik = next(s for s in at.selectbox if s.label.startswith("Metrik"))
    metrik.select("MAE").run()
    assert not at.exception


def test_evaluasi_satu_file_saja():
    tulis_metrik("B")
    at = jalankan_app()

    assert not at.exception
    assert len(at.dataframe) == 1
    assert len(at.info) == 1
    assert "Skenario A" in at.info[0].value


def test_evaluasi_file_kolom_salah_menampilkan_pesan():
    (config.OUTPUTS_DIR / "metrics_B.csv").write_text("foo,bar\n1,2\n")
    at = jalankan_app()

    assert not at.exception
    assert any("tidak memiliki kolom" in i.value for i in at.info)


# ------------------------------------------------------------------
# Bagian Informasi model
# ------------------------------------------------------------------
def test_informasi_model_menampilkan_metrik_dari_file():
    tulis_metrik("B")
    at = jalankan_app()

    nilai = {m.label: m.value for m in at.metric}
    assert nilai == {"MAE": "0.500", "RMSE": "1.000", "R²": "0.750"}  # random_forest, data uji B

    pilihan(at, "Model").select("decision_tree").run()
    nilai = {m.label: m.value for m in at.metric}
    assert nilai["MAE"] == "2.000"


def test_informasi_model_ringkasan_skenario_dan_algoritma():
    at = jalankan_app()
    teks = " ".join(m.value for m in at.markdown)

    assert SCENARIOS["B"]["nama"] in teks
    assert "30" in teks
    assert MODEL_LABELS["random_forest"] in teks
    assert config.TARGET in teks


def test_informasi_model_tanpa_file_tidak_menampilkan_angka():
    at = jalankan_app()

    assert len(at.metric) == 0
    assert any("belum tersedia" in c.value for c in at.caption)
