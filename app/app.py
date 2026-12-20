"""
app/app.py : antarmuka Streamlit.

Pemilik file : Anggota 3 (Application & Documentation Developer).
STATUS       : BELUM DIIMPLEMENTASIKAN. Halaman ini hanya menampilkan judul dan penjelasan status,
               supaya `streamlit run app/app.py` bisa dibuka. Form prediksi, hasil, dan visualisasi
               belum ada.

Jalankan dari folder utama project:
    streamlit run app/app.py
"""

import sys
from pathlib import Path

# Streamlit hanya menambahkan folder app/ ke sys.path; tambahkan folder utama agar `import src...` bisa.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

st.set_page_config(page_title="Student Performance Prediction", layout="centered")

st.title("Student Performance Prediction")
st.write(
    "Prediksi nilai akhir siswa (G3, skala 0-20) berdasarkan faktor akademik dan sosial "
    "menggunakan dataset Student Performance (UCI)."
)
st.warning(
    "Status: antarmuka belum diimplementasikan. Form prediksi, hasil, dan visualisasi akan dibuat "
    "oleh Anggota 3 pada branch feat/streamlit-interface. Model juga belum dilatih."
)
