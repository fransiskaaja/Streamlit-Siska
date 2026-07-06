import os
import streamlit as st
import pandas as pd
import joblib

# Folder tempat app.py ini berada (bukan folder kerja saat Streamlit dijalankan),
# supaya file .pkl tetap ketemu walau app.py ada di dalam subfolder repo.
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(
    page_title="Skrining Risiko Insomnia (ISI)",
    page_icon="😴",
    layout="centered"
)

KOLOM_FITUR = [f"question{i}" for i in range(1, 8)]
URUTAN_LABEL = [
    "Tidak Insomnia",
    "Insomnia Ringan (Subthreshold)",
    "Insomnia Sedang",
    "Insomnia Berat",
]
LABEL_TO_ANGKA = {label: i for i, label in enumerate(URUTAN_LABEL)}
ANGKA_TO_LABEL = {i: label for label, i in LABEL_TO_ANGKA.items()}

@st.cache_resource
def load_model():
    # Model & scaler sudah dilatih sebelumnya di notebook, di sini tinggal di-load
    # (tidak training ulang), jadi file model_svm_best.pkl & scaler.pkl WAJIB ada
    # sejajar dengan app.py.
    model = joblib.load(os.path.join(BASE_DIR, "model_svm_best.pkl"))
    scaler = joblib.load(os.path.join(BASE_DIR, "scaler.pkl"))
    return model, scaler

model, scaler = load_model()

PERTANYAAN = [
    {"kode": "question1", "teks": "1. Seberapa berat kesulitan Anda untuk MEMULAI tidur?",
     "opsi": ["0 - Tidak ada", "1 - Ringan", "2 - Sedang", "3 - Berat", "4 - Sangat berat"]},
    {"kode": "question2", "teks": "2. Seberapa berat kesulitan Anda untuk MEMPERTAHANKAN tidur (sering terbangun)?",
     "opsi": ["0 - Tidak ada", "1 - Ringan", "2 - Sedang", "3 - Berat", "4 - Sangat berat"]},
    {"kode": "question3", "teks": "3. Seberapa sering Anda BANGUN TERLALU DINI dan tidak bisa tidur lagi?",
     "opsi": ["0 - Tidak ada", "1 - Ringan", "2 - Sedang", "3 - Berat", "4 - Sangat berat"]},
    {"kode": "question4", "teks": "4. Seberapa PUAS Anda dengan pola tidur Anda saat ini?",
     "opsi": ["0 - Sangat puas", "1 - Puas", "2 - Netral", "3 - Tidak puas", "4 - Sangat tidak puas"]},
    {"kode": "question5", "teks": "5. Seberapa besar masalah tidur Anda MENGGANGGU aktivitas sehari-hari?",
     "opsi": ["0 - Tidak mengganggu", "1 - Sedikit", "2 - Sedang", "3 - Banyak", "4 - Sangat mengganggu"]},
    {"kode": "question6", "teks": "6. Seberapa terlihat masalah tidur Anda oleh ORANG LAIN?",
     "opsi": ["0 - Tidak terlihat", "1 - Sedikit", "2 - Sedang", "3 - Banyak", "4 - Sangat terlihat"]},
    {"kode": "question7", "teks": "7. Seberapa besar Anda KHAWATIR/CEMAS tentang masalah tidur Anda saat ini?",
     "opsi": ["0 - Tidak khawatir", "1 - Sedikit", "2 - Sedang", "3 - Banyak", "4 - Sangat khawatir"]},
]

st.title("😴 Skrining Risiko Insomnia")
st.markdown(
    "Aplikasi ini memprediksi **tingkat risiko insomnia** berdasarkan kuesioner "
    "**Insomnia Severity Index (ISI)**, menggunakan model **SVM** dengan `class_weight='balanced'`.\n\n"
    "Jawab ketujuh pertanyaan sesuai kondisi Anda dalam **2 minggu terakhir**."
)
st.divider()

with st.form("form_isi"):
    jawaban = {}
    for p in PERTANYAAN:
        pilihan = st.radio(label=p["teks"], options=p["opsi"], key=p["kode"])
        jawaban[p["kode"]] = int(pilihan.split(" - ")[0])
        st.markdown("")
    submitted = st.form_submit_button("🔍 Lihat Hasil Skrining", use_container_width=True)

if submitted:
    X_baru = pd.DataFrame([jawaban])[KOLOM_FITUR]
    X_baru_scaled = scaler.transform(X_baru)
    pred_angka = model.predict(X_baru_scaled)[0]
    pred_label = ANGKA_TO_LABEL[pred_angka]
    proba = model.predict_proba(X_baru_scaled)[0]
    skor_total = int(X_baru.sum(axis=1).iloc[0])

    st.divider()
    st.subheader("📋 Hasil Skrining")
    warna = {"Tidak Insomnia": "green", "Insomnia Ringan (Subthreshold)": "blue",
             "Insomnia Sedang": "orange", "Insomnia Berat": "red"}
    warna_label = warna.get(pred_label, "gray")
    st.markdown(f"### Hasil: :{warna_label}[{pred_label}]")
    st.write(f"**Skor total ISI:** {skor_total} / 28")

    st.write("**Probabilitas tiap kategori:**")
    df_proba = pd.DataFrame({
        "Kategori": [ANGKA_TO_LABEL[i] for i in range(len(proba))],
        "Probabilitas": proba
    })
    df_proba["Probabilitas"] = (df_proba["Probabilitas"] * 100).round(2).astype(str) + " %"
    st.dataframe(df_proba, hide_index=True, use_container_width=True)
    st.info("⚠️ Hasil ini adalah **skrining awal**, bukan diagnosis medis. Konsultasikan ke tenaga profesional kesehatan jika gejala mengganggu.")

st.divider()
st.caption("Model: SVM (class_weight balanced). Model & scaler di-load dari file .pkl, tidak training ulang.")
