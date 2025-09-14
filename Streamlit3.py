import streamlit as st
import pandas as pd
import numpy as np
import joblib
from io import BytesIO
import plotly.express as px

# === Load Model ===
model_pkh = joblib.load('best_pkh_model.pkl')
model_bpnt = joblib.load('best_bpnt_model.pkl')

st.set_page_config(page_title="Prediksi Bantuan Sosial", layout="wide")
st.title('🎯 Prediksi Bantuan Sosial PKH & BPNT')

# === Sidebar Threshold Control ===
st.sidebar.header("⚙️ Pengaturan Threshold")
threshold_pkh = st.sidebar.slider("Threshold PKH", 0.0, 1.0, 0.5, step=0.01)
threshold_bpnt = st.sidebar.slider("Threshold BPNT", 0.0, 1.0, 0.5, step=0.01)

# === Download Template ===
def generate_template():
    data = {
        'Anak Usia Dini': [0],
        'Siswa SD': [0],
        'Siswa SMP': [0],
        'Siswa SMA': [0],
        'Lansia': [0],
        'Ketersediaan Jamban': ['Milik Sendiri'],
        'Jenis Dinding': ['Tembok Plester'],
        'Jenis Lantai': ['Keramik'],
        'Daya Listrik': [450]
    }
    df = pd.DataFrame(data)
    buffer = BytesIO()
    df.to_excel(buffer, index=False, engine='openpyxl')
    return buffer.getvalue()

st.sidebar.download_button(
    label="📥 Unduh Template Excel",
    data=generate_template(),
    file_name="template_input.xlsx",
    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
)

# === Input Metode ===
input_method = st.radio("Pilih Metode Input:", ['📂 Upload Excel', '📝 Input Manual'])

if input_method == '📂 Upload Excel':
    file = st.file_uploader("Unggah file Excel", type=["xlsx"])
    if file:
        try:
            df = pd.read_excel(file)
            st.success("✅ File berhasil dibaca")
            st.dataframe(df)
        except Exception as e:
            st.error(f"❌ Gagal membaca file: {e}")
            st.stop()
    else:
        st.info("📎 Silakan unggah file.")
        st.stop()

else:
    st.subheader("📝 Input Manual")
    with st.form("manual_form"):
        n = st.number_input("Jumlah Individu", 1, 50, 1)
        records = []
        for i in range(n):
            st.markdown(f"**Individu {i+1}**")
            col1, col2, col3 = st.columns(3)
            with col1:
                aud = st.number_input(f"Anak Usia Dini {i+1}", 0)
                sd = st.number_input(f"Siswa SD {i+1}", 0)
            with col2:
                smp = st.number_input(f"Siswa SMP {i+1}", 0)
                sma = st.number_input(f"Siswa SMA {i+1}", 0)
                lansia = st.number_input(f"Lansia {i+1}", 0)
            with col3:
                jamban = st.selectbox(f"Jamban {i+1}", ['Milik Sendiri', 'Milik Umum', 'Tidak Ada'])
                dinding = st.selectbox(f"Dinding {i+1}", ['Tembok Plester', 'Anyaman Bambu', 'Kayu', 'Lainnya'])
                lantai = st.selectbox(f"Lantai {i+1}", ['Keramik', 'Tanah', 'Semen', 'Kayu'])
                listrik = st.selectbox(f"Listrik {i+1}", [450, 900, 1300, 2200])

            records.append({
                'Anak Usia Dini': aud,
                'Siswa SD': sd,
                'Siswa SMP': smp,
                'Siswa SMA': sma,
                'Lansia': lansia,
                'Ketersediaan Jamban': jamban,
                'Jenis Dinding': dinding,
                'Jenis Lantai': lantai,
                'Daya Listrik': listrik
            })

        submit = st.form_submit_button("🔍 Prediksi")
        if submit:
            df = pd.DataFrame(records)
            st.success("✅ Data berhasil dibuat")
            st.dataframe(df)
        else:
            st.stop()

# === Preprocessing dan Prediksi ===
# Kolom kategorikal untuk One-Hot Encoding
kategorikal = ['Ketersediaan Jamban', 'Jenis Dinding', 'Jenis Lantai']
df_encoded = pd.get_dummies(df, columns=kategorikal)

# Samakan kolom input dengan fitur dari model
pipeline_steps = model_pkh.named_steps
xgb_model = pipeline_steps[list(pipeline_steps)[-1]]
model_features = xgb_model.feature_names_in_

for col in model_features:
    if col not in df_encoded:
        df_encoded[col] = 0
df_encoded = df_encoded[model_features]

# Prediksi
progress = st.progress(0, text="⏳ Melakukan prediksi...")

proba_pkh = model_pkh.predict_proba(df_encoded)[:, 1]
proba_bpnt = model_bpnt.predict_proba(df_encoded)[:, 1]

hasil = df.copy()
hasil['Probabilitas PKH'] = proba_pkh
hasil['Probabilitas BPNT'] = proba_bpnt
hasil['Menerima PKH'] = (proba_pkh >= threshold_pkh).astype(int)
hasil['Menerima BPNT'] = (proba_bpnt >= threshold_bpnt).astype(int)

progress.progress(100, text="✅ Prediksi selesai!")

# === Output ===
st.subheader("📄 Hasil Prediksi")
st.dataframe(hasil)

st.subheader("📊 Visualisasi Probabilitas")
fig_pkh = px.histogram(hasil, x="Probabilitas PKH", nbins=10, title="Distribusi Probabilitas PKH")
fig_bpnt = px.histogram(hasil, x="Probabilitas BPNT", nbins=10, title="Distribusi Probabilitas BPNT")
st.plotly_chart(fig_pkh, use_container_width=True)
st.plotly_chart(fig_bpnt, use_container_width=True)

st.success("🎉 Proses prediksi selesai.")
