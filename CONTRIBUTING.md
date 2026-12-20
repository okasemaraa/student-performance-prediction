# Panduan Kontribusi

Berlaku untuk ketiga anggota kelompok. Tujuannya agar kerja paralel tidak saling merusak.

## 1. Aturan branch

`main` adalah branch **stabil**. **Jangan bekerja atau push langsung ke `main`.**

```
main
├── feat/data-preprocessing   -> Anggota 1
├── feat/model-training       -> Anggota 2
└── feat/streamlit-interface  -> Anggota 3
```

Untuk pekerjaan kecil di luar branch utama, buat branch baru dari `main` dengan awalan:
`feat/` (fitur), `fix/` (perbaikan), `docs/` (dokumentasi), `test/` (pengujian). Contoh: `fix/input-validation`.

Pengaturan di GitHub (dilakukan Project Lead): Settings > Branches > tambahkan aturan untuk `main`:
*Require a pull request before merging* dan *Require approvals* (minimal 1).

## 2. Format commit

Format: `jenis: kalimat singkat dalam bentuk perintah`

| Jenis | Dipakai untuk |
|---|---|
| `feat` | Fitur baru |
| `fix` | Perbaikan bug |
| `docs` | Dokumentasi |
| `test` | Pengujian |
| `refactor` | Merapikan kode tanpa mengubah perilaku |
| `chore` | Pengaturan, dependency |

Contoh:

```
feat: implement data preprocessing
feat: train regression models
feat: build streamlit prediction interface
docs: update project documentation
fix: correct prediction input validation
```

Satu commit = satu perubahan yang masuk akal. Jangan membuat commit "update" atau "revisi".

## 3. Prosedur pull dan push

```bash
# Pertama kali: ambil project
git clone <URL-repository>
cd student-performance-prediction

# Pindah ke branch Anda
git switch feat/model-training          # contoh untuk Anggota 2

# SEBELUM mulai bekerja setiap hari: ambil perubahan terbaru dari main
git fetch origin
git merge origin/main

# Kerjakan, lalu simpan
git status
git add <file-yang-diubah>              # hindari "git add ." jika tidak yakin isinya
git commit -m "feat: implement model training"

# Kirim ke GitHub
git push origin feat/model-training
```

Aturan: **pull dulu sebelum push**, jalankan `python -m pytest` sebelum commit, dan jangan melakukan
`git push --force`.

## 4. Pull Request

1. Buka GitHub, buat Pull Request dari branch Anda ke `main`, lalu isi template yang tersedia.
2. Pastikan `python -m pytest` lulus.
3. **Project Lead** memeriksa hasil sebelum merge. Untuk PR milik Project Lead, anggota lain yang memeriksa.
4. Merge hanya setelah ada persetujuan, memakai *Squash and merge*.
5. Setelah merge, semua anggota menjalankan `git fetch origin` lalu `git merge origin/main` di branch masing-masing.

## 5. Aturan menghindari konflik

- Ubah **hanya file milik Anda** (tabel di bawah). File milik orang lain diubah lewat permintaan ke pemiliknya.
- File bersama (`src/config.py`, `requirements.txt`, `README.md`) hanya diubah lewat PR kecil dan terpisah,
  diberi tahu ke grup.
- Tambah dependency baru: ubah `requirements.txt` lewat PR sendiri dan beri tahu semua anggota.
- Notebook (`.ipynb`) rawan konflik: hanya Anggota 1 yang mengedit. Hapus output sel sebelum commit.
- Jangan mengubah tanda tangan fungsi (nama, parameter, tipe output) di
  [`docs/KONTRAK_MODUL.md`](docs/KONTRAK_MODUL.md) tanpa kesepakatan ketiga anggota.
- Jangan commit: dataset, model (`models/*`), hasil (`outputs/*`), `.venv`, atau file rahasia. Semuanya sudah
  tercantum di `.gitignore`.
- Beri kabar di grup sebelum mengerjakan file yang bukan milik Anda.

## 6. Kepemilikan file

| File / folder | Pemilik |
|---|---|
| `dataset/`, `notebooks/`, `src/config.py`, `src/preprocessing.py`, `src/eda.py`, `tests/`, `.gitignore`, `requirements.txt`, `pytest.ini`, `CONTRIBUTING.md`, `.github/` | **Anggota 1** |
| `src/train.py`, `src/evaluate.py`, `src/predict.py`, `models/`, `outputs/` (hasil evaluasi) | **Anggota 2** |
| `app/`, `docs/laporan/`, `docs/screenshots/` | **Anggota 3** |
| `README.md`, `docs/KONTRAK_MODUL.md` | Dipegang Anggota 1; Anggota 2 dan 3 mengusulkan perubahan lewat PR |

## 7. Aturan umum

- Gunakan `random_state` dan `test_size` dari `src/config.py`; jangan menulis angka sendiri.
- Jangan melaporkan angka hasil yang tidak berasal dari eksekusi nyata kode di repository ini.
- Jangan membuat fungsi yang berpura-pura berfungsi. Jika belum dikerjakan, biarkan `NotImplementedError`
  dan catat di tabel status README.
