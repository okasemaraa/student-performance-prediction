# Student Performance Prediction

**Judul penelitian:** Implementasi Algoritma Machine Learning untuk Prediksi Nilai Akhir Siswa Berdasarkan Faktor Akademik dan Sosial.

Tugas Besar mata kuliah Machine Learning (kelompok 3 orang).

## Deskripsi

Aplikasi Machine Learning berbasis **Regression** untuk memprediksi nilai akhir siswa (**G3**, skala 0–20) berdasarkan faktor akademik dan sosial, menggunakan dataset *Student Performance* dari UCI Machine Learning Repository.

## Tujuan

1. Membangun dan membandingkan tiga algoritma regresi (Linear Regression, Decision Tree Regressor, dan Random Forest Regressor).
2. Memprediksi nilai akhir siswa (`G3`) pada skala 0–20.
3. Menguji dan membandingkan dua skenario fitur, yaitu Skenario B (utama, tanpa `G1` dan `G2`) dan Skenario A (pembanding, dengan `G1` dan `G2`).
4. Mengembangkan antarmuka aplikasi prediksi berbasis web menggunakan Streamlit.

## Dataset

- **File:** `student-mat.csv` (mata pelajaran Matematika), 395 baris x 33 kolom (16 kolom numerik, 17 kolom kategorikal), pemisah titik koma (`;`).
- **Sumber:** https://archive.ics.uci.edu/dataset/320/student+performance
- **Target prediksi:** `G3` (nilai akhir siswa, skala 0–20).
- **Hasil EDA:** tidak ada *missing value*, tidak ada data duplikat, dan terdapat 38 siswa dengan `G3 = 0` serta 15 outlier `absences` (berdasarkan aturan IQR) yang seluruhnya tetap dipertahankan.
- **File CSV tidak ikut disimpan di Git.** Petunjuk pengunduhan dan penempatan file tersedia di [`dataset/README.md`](dataset/README.md).

## Skenario eksperimen

| Skenario | Peran | Fitur |
|---|---|---|
| **B** | Eksperimen **utama** | 30 fitur sosial, keluarga, kebiasaan belajar, dan karakteristik siswa (tanpa `G1` dan `G2`) |
| **A** | Eksperimen **pembanding** | Fitur Skenario B + `G1` + `G2` (32 fitur) |

## Algoritma

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

## Teknologi

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Joblib, Pytest, Streamlit, Git, dan GitHub.

## Struktur folder

```text
student-performance-prediction/
├── dataset/              # student-mat.csv (tidak di-Git) + README cara unduh
├── notebooks/
│   └── eda.ipynb         # notebook Exploratory Data Analysis lengkap (Anggota 1)
├── src/
│   ├── __init__.py
│   ├── config.py         # konfigurasi terpusat: path, fitur, skenario, model, FEATURE_SPECS
│   ├── preprocessing.py  # pemuatan data, pembagian dataset (80:20), dan preprocessing
│   ├── eda.py            # script EDA terstruktur (menghasilkan grafik & laporan ke outputs/)
│   ├── train.py          # pelatihan model (pekerjaan Anggota 2 — kerangka kontrak)
│   ├── evaluate.py       # evaluasi model (pekerjaan Anggota 2 — kerangka kontrak)
│   └── predict.py        # prediksi satu siswa (pekerjaan Anggota 2 — kerangka kontrak)
├── models/               # model terlatih .joblib (tidak di-Git; saat ini hanya .gitkeep)
├── outputs/              # grafik dan tabel hasil (tidak di-Git; grafik EDA dapat dibuat ulang)
├── app/
│   └── app.py            # antarmuka Streamlit (pekerjaan Anggota 3 — halaman status awal)
├── docs/
│   ├── KONTRAK_MODUL.md  # kontrak input/output antarmodul
│   ├── laporan/          # dokumen laporan (Anggota 3 — saat ini hanya .gitkeep)
│   └── screenshots/      # tangkapan layar aplikasi (Anggota 3 — saat ini hanya .gitkeep)
├── tests/
│   └── test_preprocessing.py  # pengujian struktur proyek, config, preprocessing, dan anti-leakage
├── .github/
│   └── PULL_REQUEST_TEMPLATE.md
├── .vscode/              # pengaturan VS Code yang dibagikan
├── .gitignore
├── pytest.ini
├── requirements.txt
├── README.md
└── CONTRIBUTING.md
```

Catatan penambahan terhadap struktur awal yang disepakati: ditambahkan `src/config.py` (agar definisi fitur dan skenario terpusat), `src/eda.py`, `pytest.ini`, `.vscode/`, `.github/`, dan `docs/KONTRAK_MODUL.md`.

## Instalasi dan environment

Prasyarat: Python (pada `requirements.txt` ditargetkan Python 3.11 atau versi lain yang didukung library; environment `.venv` yang terverifikasi di workspace ini menggunakan Python 3.13.0), Git, dan VS Code.

```bash
# 1. Masuk ke folder utama proyek
cd student-performance-prediction

# 2. Buat virtual environment
python -m venv .venv

# 3. Aktifkan virtual environment
#    Windows (PowerShell) : .venv\Scripts\Activate.ps1
#    Windows (CMD)        : .venv\Scripts\activate.bat
#    macOS / Linux        : source .venv/bin/activate

# 4. Periksa versi Python pada virtual environment aktif
python --version

# 5. Instal seluruh dependency
pip install -r requirements.txt

# 6. Unduh dan letakkan dataset di dataset/student-mat.csv (lihat dataset/README.md)
```

Di VS Code: tekan `Ctrl+Shift+P`, pilih **Python: Select Interpreter**, lalu pilih interpreter `.venv` milik proyek.

## Cara menjalankan proyek

Jalankan seluruh perintah berikut dari folder utama proyek setelah virtual environment `.venv` diaktifkan:

```bash
# Menjalankan pengujian preprocessing dan struktur proyek
python -m pytest -v

# Menjalankan script EDA (menghasilkan outputs/eda_report.txt dan 8 grafik PNG di outputs/)
python -m src.eda

# Melatih model (MASIH DALAM PENGEMBANGAN — tugas Anggota 2, saat ini NotImplementedError)
python -m src.train

# Mengevaluasi model (MASIH DALAM PENGEMBANGAN — tugas Anggota 2, saat ini NotImplementedError)
python -m src.evaluate

# Menjalankan aplikasi Streamlit (MASIH DALAM PENGEMBANGAN — tugas Anggota 3, baru menampilkan halaman status)
streamlit run app/app.py
```

Catatan:
- Notebook [`notebooks/eda.ipynb`](notebooks/eda.ipynb) dapat dibuka di VS Code dengan kernel `.venv`. Verifikasi interaktif melalui Jupyter *Restart Kernel & Run All* belum dilakukan secara langsung karena paket `jupyter`/`nbconvert` tidak tercantum di [`requirements.txt`](requirements.txt).
- Perintah `python -m src.train` dan `python -m src.evaluate` belum berfungsi karena modulnya masih berupa kerangka kontrak (`NotImplementedError`).
- Perintah `streamlit run app/app.py` belum diuji eksekusinya pada audit terbaru; kode [`app/app.py`](app/app.py) saat ini baru menampilkan halaman status.

## Pembagian anggota kelompok

| No. | Nama | NIM | Peran | Branch | Tanggung jawab utama |
|---|---|---|---|---|---|
| 1 | I Putu Oka Semara Putra | 2505551169 | Project Lead & Data Preparation | `feat/data-preprocessing` | Repository, struktur, environment, dataset, EDA, preprocessing, pengujian, integrasi |
| 2 | Ni Putu Niniek Anjaswari | 2505551170 | Machine Learning Engineer | `feat/model-training` | Tiga algoritma regresi, eksperimen Skenario A dan B, training, evaluasi, simpan model |
| 3 | Anak Agung Ayu Alisha Maheswari | 2505551063 | Application & Documentation Developer | `feat/streamlit-interface` | Antarmuka Streamlit, form prediksi, visualisasi hasil, laporan, screenshot |

Aturan kolaborasi lengkap tersedia di [`CONTRIBUTING.md`](CONTRIBUTING.md), sedangkan kontrak antarmodul terdokumentasi di [`docs/KONTRAK_MODUL.md`](docs/KONTRAK_MODUL.md).

## Status pengembangan

### Anggota 1 — Project Lead & Data Preparation (`feat/data-preprocessing`, ter-merge ke `main` hingga PR #2)

| Komponen | Status | Keterangan terverifikasi |
|---|---|---|
| Struktur repository, konfigurasi, & dokumentasi | **Selesai** | `CONTRIBUTING.md`, `docs/KONTRAK_MODUL.md`, `dataset/README.md`, `.gitignore`, `pytest.ini`, `requirements.txt`, `.vscode/`, `.github/` tersedia |
| Pengelolaan dataset | **Selesai** | Panduan pengunduhan tersedia; validasi struktur `student-mat.csv` (395 x 33) lulus uji |
| [`src/config.py`](src/config.py) | **Selesai, teruji** | Konstanta path, Skenario A/B, `MODEL_KEYS`, `RANDOM_STATE`, `TEST_SIZE`, `FEATURE_SPECS` |
| [`src/preprocessing.py`](src/preprocessing.py) | **Selesai, teruji** | `load_data`, `get_feature_columns`, `split_features_target`, `build_preprocessor`, `make_train_test_split` |
| [`src/eda.py`](src/eda.py) | **Selesai** | Script EDA menghasilkan `outputs/eda_report.txt` dan 8 grafik di `outputs/` |
| [`notebooks/eda.ipynb`](notebooks/eda.ipynb) | **Selesai** (di-commit `b9f2db0`, PR #2 ke `main`) | Notebook EDA 15 bagian; verifikasi interaktif *Jupyter Restart & Run All* belum dilakukan secara langsung |
| [`tests/test_preprocessing.py`](tests/test_preprocessing.py) | **Selesai, teruji** | `56 passed` pada pengujian `pytest -v` (mencakup struktur, loading, skenario, preprocessing, dan anti-data-leakage) |

### Anggota 2 — Machine Learning Engineer (`feat/model-training`)

| Komponen | Status | Bukti pada repository |
|---|---|---|
| [`src/train.py`](src/train.py) | **Belum diimplementasikan** | Branch `feat/model-training` masih pada commit awal `c121061`; fungsi masih melempar `NotImplementedError` |
| [`src/evaluate.py`](src/evaluate.py) | **Belum diimplementasikan** | Hanya berisi kerangka kontrak fungsi (`NotImplementedError`) |
| [`src/predict.py`](src/predict.py) | **Belum diimplementasikan** | Hanya berisi kerangka kontrak fungsi (`NotImplementedError`) |
| Model terlatih (`models/`) & tabel evaluasi (`outputs/metrics_*.csv`) | **Belum ada** | Folder `models/` hanya berisi `.gitkeep`; belum ada file `.joblib` maupun `metrics_*.csv` |

### Anggota 3 — Application & Documentation Developer (`feat/streamlit-interface`)

| Komponen | Status | Bukti pada repository |
|---|---|---|
| [`app/app.py`](app/app.py) | **Belum diimplementasikan penuh** | Branch `feat/streamlit-interface` masih pada commit awal `c121061`; baru menampilkan halaman status awal |
| `docs/laporan/` & `docs/screenshots/` | **Belum dimulai** | Kedua folder baru berisi `.gitkeep` |

## Sumber dataset

P. Cortez dan A. Silva, 2008, *Using Data Mining to Predict Secondary School Student Performance*.  
UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/320/student+performance
