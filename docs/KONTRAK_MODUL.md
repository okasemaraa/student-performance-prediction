# Kontrak Antarmodul

Dokumen ini mengatur **apa yang masuk dan keluar** dari tiap modul, supaya Anggota 2 dan Anggota 3 bisa bekerja
paralel tanpa saling menunggu. **Mengubah kontrak = harus disetujui ketiga anggota.**

## Alur data

```
dataset/student-mat.csv
        │  load_data()
        ▼
   DataFrame 395 x 33
        │  make_train_test_split(df, scenario)
        ▼
X_train, X_test, y_train, y_test
        │  train.build_model(...)  -> Pipeline[ preprocess + regressor ]  -> fit(X_train, y_train)
        ▼
Pipeline terlatih ──► models/<skenario>_<model>.joblib
        │                              │
        │ evaluate.evaluate_models     │ predict.predict_grade(student_dict)
        ▼                              ▼
 tabel metrik (outputs/)         angka 0-20  ──►  app/app.py (Streamlit)
```

## Nilai tetap (src/config.py)

| Konstanta | Nilai |
|---|---|
| `TARGET` | `"G3"` |
| `SCENARIOS` | `"B"` (utama, 30 fitur) dan `"A"` (pembanding, 32 fitur) |
| `MODEL_KEYS` | `"linear_regression"`, `"decision_tree"`, `"random_forest"` |
| `RANDOM_STATE`, `TEST_SIZE` | `42`, `0.2` |
| Lokasi model | `model_path(scenario, model_key)` -> `models/B_random_forest.joblib` dst. |
| Data G3 = 0 (38 siswa) | **Dipertahankan**, tidak dibuang |

## Kontrak per modul

### `src/preprocessing.py` (Anggota 1) — SUDAH ADA

| Fungsi | Input | Output |
|---|---|---|
| `load_data(path=DATA_PATH)` | path CSV | `DataFrame` 395 x 33 (apa adanya) |
| `get_feature_columns(scenario)` | `"A"` / `"B"` | `list[str]` nama fitur (B = 30, A = 32) |
| `split_features_target(df, scenario)` | DataFrame, skenario | `(X: DataFrame, y: Series)` |
| `build_preprocessor(scenario, scale_numeric=False)` | skenario, bool | `ColumnTransformer` **belum di-fit** |
| `make_train_test_split(df, scenario, ...)` | DataFrame, skenario | `X_train, X_test, y_train, y_test` (80/20) |

Aturan anti data leakage: preprocessor hanya di-fit di dalam Pipeline pada data training.

### `src/train.py` (Anggota 2) — BELUM ADA

| Fungsi | Input | Output |
|---|---|---|
| `build_model(model_key, scenario)` | kunci model, skenario | `Pipeline([("preprocess", ...), ("model", ...)])` belum terlatih |
| `train_scenario(scenario)` | skenario | `dict {model_key: Pipeline terlatih}` |
| `save_model(pipeline, scenario, model_key)` | pipeline, skenario, kunci | `Path` file `.joblib` |
| `load_model(scenario, model_key)` | skenario, kunci | `Pipeline` terlatih |
| `main()` | - | melatih dan menyimpan semua model (`python -m src.train`) |

Aturan: `scale_numeric=True` hanya untuk Linear Regression; semua model memakai `random_state=RANDOM_STATE`.

### `src/evaluate.py` (Anggota 2) — BELUM ADA

| Fungsi | Input | Output |
|---|---|---|
| `evaluate_regression(y_true, y_pred)` | dua array | `dict` kunci persis `"MAE"`, `"MSE"`, `"RMSE"`, `"R2"` |
| `evaluate_models(models, X_test, y_test)` | `dict` pipeline, data testing | `DataFrame` kolom `model, MAE, MSE, RMSE, R2` |
| `save_results(results, scenario)` | DataFrame, skenario | `Path` ke `outputs/metrics_<skenario>.csv` |

### `src/predict.py` (Anggota 2; dipakai Anggota 3) — BELUM ADA

```python
predict_grade(student: dict, scenario: str = "B", model_key: str = "random_forest") -> float
```

- **Input:** dict `{nama_kolom: nilai}` berisi semua fitur skenario (B: 30 kunci; A: 32 kunci termasuk `G1`, `G2`).
  Nama kunci dan nilai yang sah ada di `src.config.FEATURE_SPECS`.
- **Output:** `float` 0.0 sampai 20.0 (dipotong ke rentang nilai).
- **Error:** `ValueError` bila kunci kurang/berlebih atau nilai di luar spesifikasi; `FileNotFoundError` bila model
  belum dilatih.

Contoh bentuk input Skenario B:

```python
{"school": "GP", "sex": "F", "age": 17, "address": "U", "famsize": "GT3", "Pstatus": "T",
 "Medu": 3, "Fedu": 3, "Mjob": "other", "Fjob": "other", "reason": "course", "guardian": "mother",
 "traveltime": 1, "studytime": 2, "failures": 0, "schoolsup": "no", "famsup": "yes", "paid": "no",
 "activities": "yes", "nursery": "yes", "higher": "yes", "internet": "yes", "romantic": "no",
 "famrel": 4, "freetime": 3, "goout": 3, "Dalc": 1, "Walc": 2, "health": 4, "absences": 4}
```

(Contoh ini hanya menunjukkan format kunci dan tipe, bukan data siswa sungguhan dan bukan hasil prediksi.)

### `app/app.py` (Anggota 3) — BELUM ADA (hanya halaman status)

- Membuat form dari `FEATURE_SPECS` (kategorikal = pilihan, `int` = angka dengan `min` dan `max`).
- Memanggil `predict_grade(...)` dan menampilkan hasilnya.
- Menampilkan tabel metrik dari `outputs/metrics_*.csv` (dibuat Anggota 2).
- **Sebelum `predict.py` dan model selesai:** bangun form dan tata letaknya lebih dulu. Tangkap
  `NotImplementedError` dan `FileNotFoundError`, lalu tampilkan pesan "model belum tersedia". **Jangan menampilkan
  angka prediksi palsu.**
- Pilihan Skenario A di aplikasi menampilkan input G1 dan G2 tambahan.

## Hal yang belum diputuskan (dibahas saat Tahap 3)

- Hyperparameter tiap model.
- Cara menampilkan error pada siswa G3 = 0 di laporan (data tetap dipertahankan; ini keterbatasan yang dijelaskan).
- Nama grafik hasil evaluasi di `outputs/`.
