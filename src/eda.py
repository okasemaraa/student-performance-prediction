"""
eda.py : Exploratory Data Analysis (EDA) untuk dataset Student Performance (student-mat.csv)
Tahap 2 Tugas Besar Machine Learning.

Script ini HANYA melakukan analisis/pemeriksaan data.
Tidak ada training model dan tidak ada perubahan permanen pada dataset asli.

Cara menjalankan (dari folder proyek):
    python -m src.eda

Output:
    - Semua tabel/angka hasil analisis  -> outputs/eda_report.txt (sekaligus tampil di terminal)
    - Semua grafik                      -> outputs/*.png
"""

import io
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # backend tanpa jendela, supaya bisa jalan di terminal/server
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.feature_selection import mutual_info_regression

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURE_SPECS,
    GRADE_FEATURES,
    NUMERIC_FEATURES,
    OUTPUTS_DIR,
    RANDOM_STATE,
    TARGET,
)
from src.preprocessing import load_data

# ------------------------------------------------------------------
# 0. KONFIGURASI
# ------------------------------------------------------------------
OUT_DIR = OUTPUTS_DIR

NUMERIC_COLS = NUMERIC_FEATURES + GRADE_FEATURES + [TARGET]
CATEGORICAL_COLS = list(CATEGORICAL_FEATURES)


def _create_logger():
    """Membuat helper say/title/save_fig dengan buffer laporan lokal per eksekusi."""
    report = io.StringIO()

    def say(*args, **kwargs):
        print(*args, **kwargs)
        print(*args, **kwargs, file=report)

    def title(text):
        say("\n" + "=" * 78)
        say(text)
        say("=" * 78)

    def save_fig(name, out_dir: Path):
        path = out_dir / name
        plt.tight_layout()
        plt.savefig(path, dpi=150, bbox_inches="tight")
        plt.close()
        say(f"[grafik disimpan] outputs/{name}")

    return report, say, title, save_fig


def main(out_dir: Path = OUT_DIR) -> Path:
    """Menjalankan seluruh EDA dan menyimpan grafik serta laporan ke out_dir."""
    out_dir = Path(out_dir)
    out_dir.mkdir(exist_ok=True)

    sns.set_theme(style="whitegrid", context="notebook")
    pd.set_option("display.max_columns", None)
    pd.set_option("display.width", 220)

    report, say, title, save_fig = _create_logger()

    # ------------------------------------------------------------------
    # 1. MEMUAT DATA
    # ------------------------------------------------------------------
    df = load_data()

    title("1. UKURAN DATASET")
    say(f"Jumlah baris  : {df.shape[0]}")
    say(f"Jumlah kolom  : {df.shape[1]}")

    title("2. LIMA DATA PERTAMA (head)")
    say(df.head().to_string())

    title("3. LIMA DATA TERAKHIR (tail)")
    say(df.tail().to_string())

    title("4. INFO DATASET (tipe data & non-null)")
    buf = io.StringIO()
    df.info(buf=buf)
    say(buf.getvalue())

    title("5. STATISTIK DESKRIPTIF (kolom numerik)")
    say(df[NUMERIC_COLS].describe().T.round(2).to_string())

    title("5b. KOLOM KATEGORIKAL: jumlah nilai unik & frekuensi")
    for col in CATEGORICAL_COLS:
        say(f"- {col:<11}: {df[col].value_counts().to_dict()}")

    # Validasi: pastikan pengelompokan kolom lengkap dan tidak ada yang terlewat
    assert set(NUMERIC_COLS + CATEGORICAL_COLS) == set(df.columns), "Ada kolom yang belum dikelompokkan"

    # ------------------------------------------------------------------
    # 2. KUALITAS DATA
    # ------------------------------------------------------------------
    title("6. MISSING VALUES")
    missing = df.isnull().sum()
    say(f"Total missing value di seluruh dataset: {int(missing.sum())}")
    say(missing[missing > 0].to_string() if missing.sum() > 0 else "Tidak ada kolom yang memiliki missing value.")

    title("7. DATA DUPLIKAT")
    say(f"Jumlah baris duplikat (seluruh kolom sama): {int(df.duplicated().sum())}")

    title("8. PEMERIKSAAN KONSISTENSI (rentang nilai sesuai dokumentasi UCI)")
    rules = {
        col: (FEATURE_SPECS[col]["min"], FEATURE_SPECS[col]["max"])
        for col in NUMERIC_FEATURES + GRADE_FEATURES
    }
    rules[TARGET] = (0, 20)
    bad_any = False
    for col, (lo, hi) in rules.items():
        n_bad = int(((df[col] < lo) | (df[col] > hi)).sum())
        if n_bad:
            bad_any = True
        say(f"- {col:<10} rentang valid [{lo}-{hi}] | min={df[col].min()} max={df[col].max()} | di luar rentang: {n_bad}")
    say("Kesimpulan: " + ("ADA nilai di luar rentang." if bad_any else "semua nilai berada dalam rentang yang valid."))

    # Spasi tersembunyi pada teks
    ws = sum(int((df[c].astype(str) != df[c].astype(str).str.strip()).sum()) for c in CATEGORICAL_COLS)
    say(f"Sel kategorikal dengan spasi berlebih: {ws}")

    # ------------------------------------------------------------------
    # 3. DISTRIBUSI TARGET G3
    # ------------------------------------------------------------------
    title("9. DISTRIBUSI TARGET G3")
    say(df[TARGET].describe().round(2).to_string())
    say(f"\nSkewness G3 : {df[TARGET].skew():.3f}")
    say(f"Kurtosis G3 : {df[TARGET].kurt():.3f}")
    n_zero = int((df[TARGET] == 0).sum())
    say(f"\nJumlah siswa dengan G3 = 0 : {n_zero} ({n_zero / len(df) * 100:.1f}%)")
    say(f"Rata-rata G3 tanpa nilai 0  : {df.loc[df[TARGET] > 0, TARGET].mean():.2f}")
    say("Frekuensi tiap nilai G3:")
    say(df[TARGET].value_counts().sort_index().to_string())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    sns.histplot(df[TARGET], bins=21, kde=True, ax=axes[0], color="#4C72B0")
    axes[0].axvline(df[TARGET].mean(), color="red", ls="--", label=f"Mean = {df[TARGET].mean():.2f}")
    axes[0].axvline(df[TARGET].median(), color="green", ls="--", label=f"Median = {df[TARGET].median():.1f}")
    axes[0].set_title("Distribusi Nilai Akhir (G3)")
    axes[0].set_xlabel("G3")
    axes[0].legend()
    sns.boxplot(x=df[TARGET], ax=axes[1], color="#55A868")
    axes[1].set_title("Boxplot G3")
    save_fig("01_distribusi_G3.png", out_dir)

    # Pemeriksaan siswa dengan G3 = 0 (kemungkinan tidak mengikuti ujian akhir / putus)
    zero = df[df[TARGET] == 0]
    title("9b. SISWA DENGAN G3 = 0: BAGAIMANA G1, G2, absences mereka?")
    say(f"G2 = 0 pada kelompok ini      : {int((zero['G2'] == 0).sum())} dari {len(zero)} siswa")
    say(f"G2 > 0 pada kelompok ini      : {int((zero['G2'] > 0).sum())} dari {len(zero)} siswa")
    say(f"Rata-rata G1 (G3=0)           : {zero['G1'].mean():.2f}")
    say(f"Rata-rata G2 (G3=0)           : {zero['G2'].mean():.2f}")
    say(f"Rata-rata absences (G3=0)     : {zero['absences'].mean():.2f}  | (G3>0): {df.loc[df[TARGET] > 0, 'absences'].mean():.2f}")
    say(f"Siswa dengan absences = 0 pada G3=0 : {int((zero['absences'] == 0).sum())} dari {len(zero)}")
    say(f"Siswa dengan absences = 0 pada G3>0 : {int((df.loc[df[TARGET] > 0, 'absences'] == 0).sum())} dari {int((df[TARGET] > 0).sum())}")

    # ------------------------------------------------------------------
    # 4. DISTRIBUSI FITUR
    # ------------------------------------------------------------------
    title("10. DISTRIBUSI FITUR NUMERIK")
    feat_num = [c for c in NUMERIC_COLS if c != TARGET]
    fig, axes = plt.subplots(4, 4, figsize=(16, 12))
    for ax, col in zip(axes.ravel(), feat_num):
        sns.histplot(df[col], bins=min(20, df[col].nunique()), ax=ax, color="#4C72B0")
        ax.set_title(col)
        ax.set_xlabel("")
    for ax in axes.ravel()[len(feat_num):]:
        ax.axis("off")
    save_fig("02_distribusi_fitur_numerik.png", out_dir)

    title("10b. DISTRIBUSI FITUR KATEGORIKAL")
    fig, axes = plt.subplots(3, 6, figsize=(20, 9))
    for ax, col in zip(axes.ravel(), CATEGORICAL_COLS):
        order = df[col].value_counts().index
        sns.countplot(x=df[col], order=order, ax=ax, color="#8172B2")
        ax.set_title(col)
        ax.set_xlabel("")
        ax.tick_params(axis="x", rotation=30)
    for ax in axes.ravel()[len(CATEGORICAL_COLS):]:
        ax.axis("off")
    save_fig("03_distribusi_fitur_kategorikal.png", out_dir)

    # ------------------------------------------------------------------
    # 5. OUTLIER (metode IQR)
    # ------------------------------------------------------------------
    title("11. OUTLIER (aturan IQR: di luar Q1-1.5*IQR atau Q3+1.5*IQR)")
    rows = []
    for col in ["age", "absences", "G1", "G2", "G3", "failures"]:
        q1, q3 = df[col].quantile([0.25, 0.75])
        iqr = q3 - q1
        lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
        n_out = int(((df[col] < lo) | (df[col] > hi)).sum())
        rows.append([col, q1, q3, round(lo, 2), round(hi, 2), n_out, df[col].max()])
    say(pd.DataFrame(rows, columns=["kolom", "Q1", "Q3", "batas_bawah", "batas_atas", "jml_outlier", "nilai_max"]).to_string(index=False))
    say(f"\nNilai absences terbesar (10 teratas): {sorted(df['absences'], reverse=True)[:10]}")

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, col in zip(axes, ["absences", "age", "G1", "G2"]):
        sns.boxplot(y=df[col], ax=ax, color="#C44E52")
        ax.set_title(col)
    save_fig("04_outlier_boxplot.png", out_dir)

    # ------------------------------------------------------------------
    # 6. KORELASI
    # ------------------------------------------------------------------
    title("12. KORELASI (Pearson) ANTAR VARIABEL NUMERIK")
    corr = df[NUMERIC_COLS].corr(method="pearson")
    corr_target = corr[TARGET].drop(TARGET).sort_values(ascending=False)
    say("Korelasi tiap fitur numerik terhadap G3 (urut dari terbesar):")
    say(corr_target.round(3).to_string())

    plt.figure(figsize=(12, 9))
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0, linewidths=0.4, annot_kws={"size": 8})
    plt.title("Heatmap Korelasi Variabel Numerik")
    save_fig("05_heatmap_korelasi.png", out_dir)

    plt.figure(figsize=(8, 7))
    colors = ["#C44E52" if v < 0 else "#4C72B0" for v in corr_target.values]
    plt.barh(corr_target.index[::-1], corr_target.values[::-1], color=colors[::-1])
    plt.axvline(0, color="black", lw=0.8)
    plt.title("Korelasi Fitur Numerik terhadap G3")
    plt.xlabel("Koefisien korelasi Pearson")
    save_fig("06_korelasi_terhadap_G3.png", out_dir)

    title("12b. KORELASI SPEARMAN (lebih cocok untuk skala ordinal 1-5)")
    sp = df[NUMERIC_COLS].corr(method="spearman")[TARGET].drop(TARGET).sort_values(ascending=False)
    say(sp.round(3).to_string())

    # ------------------------------------------------------------------
    # 7. FITUR KATEGORIKAL vs G3
    # ------------------------------------------------------------------
    title("13. RATA-RATA G3 PER KATEGORI + eta-squared (kekuatan hubungan kategori-G3)")
    say("eta^2 = proporsi variasi G3 yang dijelaskan oleh kategori (0 s.d. 1). Ini ukuran deskriptif, bukan bukti sebab-akibat.\n")
    grand_mean = df[TARGET].mean()
    ss_total = ((df[TARGET] - grand_mean) ** 2).sum()
    eta_rows = []
    for col in CATEGORICAL_COLS:
        grp = df.groupby(col)[TARGET]
        ss_between = (grp.size() * (grp.mean() - grand_mean) ** 2).sum()
        eta_rows.append([col, round(ss_between / ss_total, 4), grp.mean().round(2).to_dict()])
    eta_df = pd.DataFrame(eta_rows, columns=["fitur", "eta_squared", "rata2_G3_per_kategori"]).sort_values("eta_squared", ascending=False)
    say(eta_df.to_string(index=False))

    key_cat = ["failures", "higher", "schoolsup", "studytime", "Medu", "school", "sex", "address"]
    fig, axes = plt.subplots(2, 4, figsize=(18, 8))
    for ax, col in zip(axes.ravel(), key_cat):
        sns.boxplot(x=df[col], y=df[TARGET], ax=ax, color="#64B5CD")
        ax.set_title(f"G3 berdasarkan {col}")
    save_fig("07_G3_vs_fitur_penting.png", out_dir)

    # ------------------------------------------------------------------
    # 8. G1 & G2 TERHADAP G3
    # ------------------------------------------------------------------
    title("14. HUBUNGAN G1 DAN G2 DENGAN G3")
    say(f"Korelasi G1-G3 : {df['G1'].corr(df['G3']):.3f}")
    say(f"Korelasi G2-G3 : {df['G2'].corr(df['G3']):.3f}")
    say(f"Korelasi G1-G2 : {df['G1'].corr(df['G2']):.3f}  (G1 dan G2 saling berkaitan, risiko multikolinearitas)")
    say(f"R^2 sederhana jika G3 dijelaskan HANYA oleh G2 (= r^2): {df['G2'].corr(df['G3']) ** 2:.3f}")
    say(f"R^2 sederhana jika G3 dijelaskan HANYA oleh G1 (= r^2): {df['G1'].corr(df['G3']) ** 2:.3f}")
    nz = df[df["G3"] > 0]
    say(f"Korelasi G2-G3 jika siswa G3=0 dikeluarkan: {nz['G2'].corr(nz['G3']):.3f} (n={len(nz)})")
    say(f"Rata-rata |G3 - G2| seluruh data       : {(df['G3'] - df['G2']).abs().mean():.2f} poin")
    say(f"Rata-rata |G3 - G2| tanpa siswa G3=0   : {(nz['G3'] - nz['G2']).abs().mean():.2f} poin")
    say("(Angka di atas hanya deskriptif: 'jika G3 ditebak sama dengan G2'. Bukan hasil model.)")

    fig, axes = plt.subplots(1, 3, figsize=(17, 5))
    sns.scatterplot(data=df, x="G1", y="G3", ax=axes[0], alpha=0.6)
    axes[0].set_title(f"G1 vs G3 (r = {df['G1'].corr(df['G3']):.2f})")
    sns.scatterplot(data=df, x="G2", y="G3", ax=axes[1], alpha=0.6)
    axes[1].set_title(f"G2 vs G3 (r = {df['G2'].corr(df['G3']):.2f})")
    sns.scatterplot(data=df, x="G1", y="G2", ax=axes[2], alpha=0.6, hue=(df["G3"] == 0).map({True: "G3 = 0", False: "G3 > 0"}))
    axes[2].set_title("G1 vs G2 (warna: G3 = 0 atau tidak)")
    save_fig("08_scatter_G1_G2_G3.png", out_dir)

    # ------------------------------------------------------------------
    # 9. FITUR YANG BERHUBUNGAN DENGAN G3 TANPA G1 & G2 (Skenario B)
    # ------------------------------------------------------------------
    title("15. SKENARIO B: FITUR APA YANG BERHUBUNGAN DENGAN G3 TANPA G1 & G2?")
    say("A) Korelasi numerik terhadap G3 (tanpa G1, G2), urut menurut nilai absolut:")
    num_b = [c for c in NUMERIC_COLS if c not in ("G1", "G2", "G3")]
    cb = df[num_b + [TARGET]].corr()[TARGET].drop(TARGET)
    say(cb.reindex(cb.abs().sort_values(ascending=False).index).round(3).to_string())

    say("\nB) Mutual Information terhadap G3 (menangkap hubungan non-linear; fitur dikodekan sementara, tidak mengubah data asli):")
    Xb = pd.get_dummies(df.drop(columns=["G1", "G2", "G3"]), drop_first=False)
    mi = mutual_info_regression(Xb.astype(float), df[TARGET], random_state=RANDOM_STATE)
    mi_s = pd.Series(mi, index=Xb.columns).sort_values(ascending=False)
    say(mi_s.head(15).round(3).to_string())

    # ------------------------------------------------------------------
    # 10. RINGKASAN
    # ------------------------------------------------------------------
    title("16. RINGKASAN TEMUAN OTOMATIS")
    say(f"- Baris x kolom           : {df.shape[0]} x {df.shape[1]}")
    say(f"- Missing value total     : {int(df.isnull().sum().sum())}")
    say(f"- Baris duplikat          : {int(df.duplicated().sum())}")
    say(f"- Kolom numerik           : {len(NUMERIC_COLS)} (termasuk target G3)")
    say(f"- Kolom kategorikal       : {len(CATEGORICAL_COLS)}")
    say(f"- G3 = 0                  : {n_zero} siswa ({n_zero / len(df) * 100:.1f}%)")
    say(f"- Korelasi G2-G3 / G1-G3  : {df['G2'].corr(df['G3']):.3f} / {df['G1'].corr(df['G3']):.3f}")
    say("\nSelesai. Semua grafik ada di folder outputs/. Laporan teks: outputs/eda_report.txt")

    report_path = out_dir / "eda_report.txt"
    report_path.write_text(report.getvalue(), encoding="utf-8")
    return report_path


if __name__ == "__main__":
    main()
