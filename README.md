# Student Performance Prediction

**Judul penelitian:** Implementasi Algoritma Machine Learning untuk Prediksi Nilai Akhir Siswa Berdasarkan Faktor Akademik dan Sosial.

Tugas Besar mata kuliah Machine Learning (kelompok 3 orang).

## Deskripsi

Aplikasi Machine Learning berbasis **Regression** untuk memprediksi nilai akhir siswa (**G3**, skala 0-20) berdasarkan
faktor akademik dan sosial, menggunakan dataset *Student Performance* dari UCI Machine Learning Repository.

## Tujuan

1. Membangun dan membandingkan tiga model regresi untuk memprediksi G3.
2. Menguji dua skenario fitur untuk melihat seberapa besar pengaruh nilai periode sebelumnya (G1 dan G2).
3. Menyediakan aplikasi Streamlit untuk mencoba prediksi.

## Dataset

- File: `student-mat.csv` (mata pelajaran Matematika), 395 baris x 33 kolom, pemisah `;`
- Sumber: https://archive.ics.uci.edu/dataset/320/student+performance
- Target: `G3`
- Hasil EDA: tidak ada missing value, tidak ada duplikat, 38 siswa dengan G3 = 0 (tetap dipertahankan)
- **File CSV tidak ikut di Git.** Cara memperolehnya ada di [`dataset/README.md`](dataset/README.md)

## Skenario eksperimen

| Skenario | Peran | Fitur |
|---|---|---|
| **B** | Eksperimen **utama** | 30 fitur sosial, keluarga, kebiasaan belajar, dan karakteristik siswa (tanpa G1 dan G2) |
| **A** | Eksperimen **pembanding** | Fitur Skenario B + G1 + G2 (32 fitur) |

## Algoritma

1. Linear Regression
2. Decision Tree Regressor
3. Random Forest Regressor

## Teknologi

Python, Pandas, NumPy, Scikit-learn, Matplotlib, Seaborn, Streamlit, Git dan GitHub.

## Struktur folder

```
student-performance-prediction/
├── dataset/              # student-mat.csv (tidak di-Git) + README cara unduh
├── notebooks/eda.ipynb   # kerangka EDA (Anggota 1)
├── src/
│   ├── __init__.py
│   ├── config.py         # konstanta bersama: path, fitur, skenario, nama model, FEATURE_SPECS
│   ├── preprocessing.py  # memuat dan menyiapkan data
│   ├── eda.py            # script EDA dari Tahap 2
│   ├── train.py          # pelatihan model
│   ├── evaluate.py       # evaluasi model
│   └── predict.py        # prediksi satu siswa
├── models/               # model terlatih (tidak di-Git)
├── outputs/              # grafik dan tabel hasil (tidak di-Git)
├── app/app.py            # antarmuka Streamlit
├── docs/
│   ├── KONTRAK_MODUL.md  # kontrak input/output antarmodul
│   ├── laporan/
│   └── screenshots/
├── tests/test_preprocessing.py
├── .github/PULL_REQUEST_TEMPLATE.md
├── .vscode/              # pengaturan VS Code yang dibagikan
├── .gitignore
├── pytest.ini
├── requirements.txt
├── README.md
└── CONTRIBUTING.md
```

Perubahan dari struktur awal yang disepakati: ditambah `src/config.py` (agar nama kolom dan skenario tidak
didefinisikan ulang di tiap file), `src/eda.py`, `pytest.ini`, `.vscode/`, `.github/`, dan `docs/KONTRAK_MODUL.md`.

## Instalasi

Prasyarat: Python 3.11 (atau versi lain yang didukung library), Git, VS Code.

```bash
# 1. Masuk ke folder project
cd student-performance-prediction

# 2. Buat virtual environment
python -m venv .venv

# 3. Aktifkan
#    Windows (PowerShell) : .venv\Scripts\Activate.ps1
#    Windows (CMD)        : .venv\Scripts\activate.bat
#    macOS / Linux        : source .venv/bin/activate

# 4. Periksa versi Python
python --version

# 5. Instal dependency
pip install -r requirements.txt

# 6. Letakkan dataset di dataset/student-mat.csv (lihat dataset/README.md)
```

Di VS Code: tekan `Ctrl+Shift+P`, pilih **Python: Select Interpreter**, lalu pilih `.venv`.

## Cara menjalankan

```bash
# Pengujian awal
python -m pytest -v

# EDA (hasil grafik masuk ke outputs/)
python -m src.eda

# Melatih model (BELUM TERSEDIA, tugas Anggota 2)
python -m src.train

# Evaluasi (BELUM TERSEDIA, tugas Anggota 2)
python -m src.evaluate

# Aplikasi Streamlit (baru menampilkan halaman status, tugas Anggota 3)
streamlit run app/app.py
```

Jalankan semua perintah dari folder utama project.

## Pembagian anggota kelompok

| Anggota | Peran | Branch | Tanggung jawab utama |
|---|---|---|---|
| Anggota 1: [isi nama] | Project Lead & Data Preparation | `feat/data-preprocessing` | Repository, struktur, environment, dataset, EDA, preprocessing, integrasi |
| Anggota 2: [isi nama] | Machine Learning Engineer | `feat/model-training` | Tiga algoritma, eksperimen Skenario A dan B, training, evaluasi, simpan model |
| Anggota 3: [isi nama] | Application & Documentation Developer | `feat/streamlit-interface` | Streamlit, form prediksi, visualisasi, laporan, screenshot |

Aturan kolaborasi lengkap: [`CONTRIBUTING.md`](CONTRIBUTING.md). Kontrak antarmodul: [`docs/KONTRAK_MODUL.md`](docs/KONTRAK_MODUL.md).

## Status pengembangan

| Komponen | Status |
|---|---|
| Struktur project, konfigurasi, dokumentasi | Selesai |
| `src/config.py` (konstanta, skenario, FEATURE_SPECS) | Selesai, diuji |
| `src/preprocessing.py` (load, split, preprocessor) | Implementasi dasar selesai, diuji |
| `src/eda.py` | Selesai (hasil dari Tahap 2) |
| `notebooks/eda.ipynb` | Kerangka awal |
| `src/train.py` | **Belum diimplementasikan** (kontrak saja) |
| `src/evaluate.py` | **Belum diimplementasikan** (kontrak saja) |
| `src/predict.py` | **Belum diimplementasikan** (kontrak saja) |
| `app/app.py` | **Belum diimplementasikan** (hanya halaman status) |
| Model terlatih dan hasil evaluasi | **Belum ada** |
| Laporan | Belum dimulai |

## Sumber dataset

P. Cortez dan A. Silva, 2008, *Using Data Mining to Predict Secondary School Student Performance*.
UCI Machine Learning Repository: https://archive.ics.uci.edu/dataset/320/student+performance
