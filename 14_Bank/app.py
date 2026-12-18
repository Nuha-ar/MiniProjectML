
import os
import json
import joblib
import streamlit as st
import pandas as pd
import numpy as np

# ==================================================
# 1. KONFIGURASI APLIKASI
# ==================================================

st.set_page_config(
    page_title="Prediksi Langganan Deposito Berjangka",
    page_icon="🏦",
    layout="wide"
)

# Lokasi folder app.py
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


# ==================================================
# 2. MEMUAT MODEL
# ==================================================

@st.cache_resource
def muat_model():
    path_model = os.path.join(BASE_DIR, "model_terbaik.pkl")

    if not os.path.exists(path_model):
        raise FileNotFoundError(
            f"File model tidak ditemukan: {path_model}"
        )

    return joblib.load(path_model)


# ==================================================
# 3. MEMUAT INFORMASI FITUR
# ==================================================

@st.cache_data
def muat_info():
    path_info = os.path.join(BASE_DIR, "fitur_info.json")

    if not os.path.exists(path_info):
        raise FileNotFoundError(
            f"File informasi fitur tidak ditemukan: {path_info}"
        )

    with open(path_info, "r", encoding="utf-8") as f:
        return json.load(f)


# ==================================================
# 4. INISIALISASI MODEL DAN INFORMASI
# ==================================================

model = muat_model()
info = muat_info()


# ==================================================
# 5. TAMPILAN APLIKASI
# ==================================================

st.title("🏦 Prediksi Langganan Deposito Berjangka")

st.write(
    "Masukkan profil nasabah dan riwayat kontak kampanye "
    "untuk memperkirakan peluang nasabah berlangganan "
    "deposito berjangka."
)

st.caption(
    f"Model: {info['model_name']} | "
    f"F1 (kelas yes) pada data uji: {info['f1_test']}"
)


# ==================================================
# 6. FORM INPUT DATA NASABAH
# ==================================================


# ==================================================
# 6. FORM INPUT DATA NASABAH
# ==================================================

NAMA_FITUR = {
    "age": "Usia Nasabah (tahun)",
    "job": "Jenis Pekerjaan",
    "marital": "Status Pernikahan",
    "education": "Tingkat Pendidikan",
    "default": "Memiliki Kredit Bermasalah",
    "balance": "Saldo Rata-rata Rekening",
    "housing": "Memiliki Pinjaman Perumahan",
    "loan": "Memiliki Pinjaman Pribadi",
    "contact": "Jenis Komunikasi",
    "day": "Hari Kontak Terakhir",
    "month": "Bulan Kontak Terakhir",
    "campaign": "Jumlah Kontak Kampanye Saat Ini",
    "pdays": "Jarak sejak Kontak Kampanye Sebelumnya (hari)",
    "previous": "Jumlah Kontak Kampanye Sebelumnya",
    "poutcome": "Hasil Kampanye Sebelumnya"
}

nilai_input = {}

with st.form("form_prediksi"):

    st.subheader("Profil dan Riwayat Kontak Nasabah")

    kolom_kiri, kolom_kanan = st.columns(2)

    # Mengikuti urutan kolom saat training
    for i, nama in enumerate(info["urutan_kolom"]):

        wadah = kolom_kiri if i % 2 == 0 else kolom_kanan

        label = NAMA_FITUR.get(
            nama,
            nama.replace("_", " ").capitalize()
        )

        if nama in info["numerik"]:

            rng = info["numerik"][nama]

            nilai_input[nama] = wadah.number_input(
                label,
                min_value=rng["min"],
                max_value=rng["max"],
                value=rng["median"],
                step=1
            )

        else:

            nilai_input[nama] = wadah.selectbox(
                label,
                info["kategorikal"][nama]
            )

    prediksi = st.form_submit_button(
        "Prediksi",
        use_container_width=True
    )


# ==================================================
# 7. PENGATURAN AMBANG PROBABILITAS
# ==================================================

ambang = st.sidebar.slider(
    "Ambang probabilitas 'yes'",
    min_value=0.1,
    max_value=0.9,
    value=0.5,
    step=0.05,
    help=(
        "Nasabah dianggap berpotensi jika "
        "probabilitas lebih besar atau sama dengan ambang."
    )
)


# ==================================================
# 8. PROSES PREDIKSI
# ==================================================

if prediksi:

    data_baru = pd.DataFrame(
        [nilai_input],
        columns=info["urutan_kolom"]
    )

    proba = model.predict_proba(data_baru)[0]

    indeks_yes = list(model.classes_).index(1)

    p_yes = float(proba[indeks_yes])

    st.divider()
    st.subheader("Hasil Prediksi")

    st.metric(
        "Probabilitas berlangganan",
        f"{p_yes:.1%}"
    )

    st.progress(
        min(max(p_yes, 0.0), 1.0)
    )

    if p_yes >= ambang:

        st.success(
            "Nasabah BERPOTENSI berlangganan deposito berjangka."
        )

    else:

        st.info(
            "Nasabah kurang berpotensi berlangganan deposito berjangka."
        )


# ==================================================
# 9. KETERANGAN APLIKASI
# ==================================================

st.divider()

st.caption(
    "Aplikasi ini merupakan demonstrasi model untuk "
    "keperluan pembelajaran, bukan alat pengambil "
    "keputusan bisnis."
)
