import json
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="Prediksi Langganan Deposito Berjangka",
    page_icon="🏦"
)


@st.cache_resource
import os
import joblib

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

def muat_model():
    path_model = os.path.join(BASE_DIR, "model_terbaik.pkl")
    return joblib.load(path_model)


@st.cache_data
def muat_info():
    with open("fitur_info.json", encoding="utf-8") as f:
        return json.load(f)


model = muat_model()
info = muat_info()

st.title("🏦 Prediksi Langganan Deposito Berjangka")
st.write(
    "Masukkan profil nasabah dan riwayat kontak kampanye untuk "
    "memperkirakan peluang nasabah berlangganan deposito berjangka."
)
st.caption(
    f"Model: {info['model_name']} | F1 (kelas yes) pada data uji: "
    f"{info['f1_test']}"
)

nilai_input = {}

with st.form("form_prediksi"):
    kolom_kiri, kolom_kanan = st.columns(2)

    # Dibuat mengikuti urutan kolom saat training
    for i, nama in enumerate(info["urutan_kolom"]):
        wadah = kolom_kiri if i % 2 == 0 else kolom_kanan
        label = nama.replace("_", " ").capitalize()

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
                label, info["kategorikal"][nama]
            )

    prediksi = st.form_submit_button("Prediksi")

ambang = st.sidebar.slider(
    "Ambang probabilitas 'yes'", 0.1, 0.9, 0.5, 0.05,
    help="Nasabah dianggap berpotensi jika probabilitas >= ambang."
)

if prediksi:
    data_baru = pd.DataFrame([nilai_input], columns=info["urutan_kolom"])
    proba = model.predict_proba(data_baru)[0]
    p_yes = float(proba[list(model.classes_).index(1)])

    st.subheader("Hasil Prediksi")
    st.metric("Probabilitas berlangganan", f"{p_yes:.1%}")
    st.progress(min(max(p_yes, 0.0), 1.0))

    if p_yes >= ambang:
        st.success("Nasabah BERPOTENSI berlangganan deposito berjangka.")
    else:
        st.info("Nasabah kurang berpotensi berlangganan deposito berjangka.")

st.caption(
    "Aplikasi ini adalah demonstrasi model untuk keperluan pembelajaran, "
    "bukan alat pengambil keputusan bisnis."
)
