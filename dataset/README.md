# Dataset

Project ini memakai **`student-mat.csv`** (mata pelajaran Matematika) dari dataset *Student Performance*,
UCI Machine Learning Repository.

- Halaman resmi: https://archive.ics.uci.edu/dataset/320/student+performance
- Referensi: P. Cortez dan A. Silva, 2008, *Using Data Mining to Predict Secondary School Student Performance*,
  Proceedings of 5th Future Business Technology Conference.

## Cara memperoleh

1. Buka halaman resmi di atas, lalu unduh arsip dataset (`student.zip`).
2. Ekstrak arsipnya.
3. Salin **`student-mat.csv`** ke folder ini, sehingga lokasinya menjadi `dataset/student-mat.csv`.

## Aturan

- File CSV **tidak ikut di Git** (lihat `.gitignore`), karena kepastian lisensinya belum diverifikasi.
  Jika lisensi sudah dipastikan boleh dibagikan, Project Lead dapat menghapus baris `dataset/*` dari `.gitignore`.
- **Jangan mengubah isi file asli.** Semua pembersihan atau transformasi dilakukan di kode (src/preprocessing.py).
- Format: pemisah **titik koma (`;`)**, 395 baris, 33 kolom, target `G3`.
- File yang benar dapat dicek dengan `python -m pytest tests -v`.
