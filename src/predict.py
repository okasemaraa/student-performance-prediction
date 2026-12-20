"""
predict.py : menerima data satu siswa dan menghasilkan prediksi nilai akhir (G3).

Pemilik file : Anggota 2 (Machine Learning Engineer). Dipanggil oleh app/app.py (Anggota 3).
STATUS       : BELUM DIIMPLEMENTASIKAN. Hanya kontrak (nama, input, output).
               Belum ada model terlatih, sehingga belum ada prediksi apa pun.

Kontrak lengkap: docs/KONTRAK_MODUL.md
"""


def predict_grade(student: dict, scenario: str = "B", model_key: str = "random_forest") -> float:
    """
    Memprediksi nilai akhir satu siswa.

    Input  : student = dict {nama_kolom: nilai} berisi SEMUA fitur skenario tersebut
             (B: 30 kunci; A: 32 kunci termasuk G1 dan G2). Nama kunci dan rentang nilai mengikuti
             src.config.FEATURE_SPECS.
    Output : float, nilai prediksi G3 yang sudah dipotong ke rentang 0.0 - 20.0
    Error  : ValueError jika ada kunci yang kurang/berlebih atau nilai di luar FEATURE_SPECS;
             FileNotFoundError jika model belum dilatih (jalankan python -m src.train).
    """
    raise NotImplementedError("Belum diimplementasikan (tugas Anggota 2).")
