# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from io import BytesIO

# =========================
# Load Pre-trained Models
# =========================
model_pkh = joblib.load('best_pkh_model.pkl')  # Pastikan sudah simpan model sebelumnya
model_bpnt = joblib.load('best_bpnt_model.pkl')

# =========================
# Helper Functions
# =========================

def preprocess_input(df):
    df['is_poor_criteria_1'] = (df['Ketersediaan Jamban'] != 'Milik Sendiri').astype(int)
    df['is_poor_criteria_2'] = (df['Jenis Dinding'] != 'Tembok Plester').astype(int)
    df['is_poor_criteria_3'] = (df['Jenis Lantai'] != 'Keramik').astype(int)
    df['is_poor_criteria_4'] = (df['Daya Listrik'] == 450).astype(int)
    df['is_poor'] = df[[f'is_poor_criteria_{i}' for i in range(1, 5)]].sum(axis=1)

    df['Ketersediaan Jamban'] = df['Ketersediaan Jamban'].map({'Milik Sendiri': 0, 'Bukan Milik Sendiri': 1})
    df['Jenis Dinding'] = df['Jenis Dinding'].map({'Tembok Plester': 0, 'Lainnya': 1})
    df['Jenis Lantai'] = df['Jenis Lantai'].map({'Keramik': 0, 'Lainnya': 1})

    return df

def predict(df, threshold_pkh, threshold_bpnt):
    features = ['Anak Usia Dini', 'Siswa SD', 'Siswa SMP', 'Siswa SMA', 'Lansia',
                'Ketersediaan Jamban', 'Jenis Dinding', 'Jenis Lantai', 'Daya Listrik', 'is_poor']
    X = df[features]

    df['Prob_PKH'] = model_pkh.predict_proba(X)[:,1]
    df['Prob_BPNT'] = model_bpnt.predict_proba(X)[:,1]
    
    df['PKH'] = (df['Prob_PKH'] >= threshold_pkh).astype(int)
    df['BPNT'] = (df['Prob_BPNT'] >= threshold_bpnt).astype(int)
    df['Tidak_Menerima'] = ((df['PKH'] == 0) & (df['BPNT'] == 0)).astype(int)

    return df

def plot_pie(df):
    counts = {
        'PKH': df['PKH'].sum(),
        'BPNT': df['BPNT'].sum(),
        'Tidak Menerima': df['Tidak_Menerima'].sum()
    }
    labels = counts.keys()
    sizes = counts.values()

    fig, ax = plt.subplots()
    ax.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90, colors=['#4CAF50', '#2196F3', '#FF5722'])
    ax.axis('equal')
    st.pyplot(fig)

def plot_confusion(y_true, y_pred, title="Confusion Matrix"):
    cm = pd.crosstab(y_true, y_pred, rownames=['Actual'], colnames=['Predicted'])
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_title(title)
    st.pyplot(fig)

def generate_template():
    template = pd.DataFrame({
        'Anak Usia Dini': [0],
        'Siswa SD': [0],
        'Siswa SMP': [0],
        'Siswa SMA': [0],
        'Lansia': [0],
        'Ketersediaan Jamban': ['Milik Sendiri'],
        'Jenis Dinding': ['Tembok Plester'],
        'Jenis Lantai': ['Keramik'],
        'Daya Listrik': [450]
    })

    output = BytesIO()
    with pd.ExcelWriter(output, engine='openpyxl') as writer:
        template.to_excel(writer, index=False)
    processed_data = output.getvalue()
    return processed_data

# =========================
# Streamlit App
# =========================

# Customizing page
st.set_page_config(page_title="Prediksi Bansos PKH & BPNT", page_icon="📈", layout="wide")

# Sidebar menu
menu = st.sidebar.radio(
    "Menu",
    ["Prediksi Bansos", "Tentang Model", "Tentang Aplikasi"]
)

if menu == "Prediksi Bansos":
    st.title("📈 Prediksi Bantuan Sosial PKH & BPNT")

    # Sidebar Options
    st.sidebar.header("Upload atau Input Data")
    uploaded_file = st.sidebar.file_uploader("Upload file Excel", type=["xlsx"])
    st.sidebar.download_button(
        label="📥 Download Template Excel",
        data=generate_template(),
        file_name='template_input.xlsx',
        mime='application/vnd.openxmlformats-officedocument.spreadsheetml.sheet'
    )
    manual_input = st.sidebar.checkbox("Input manual data")

    st.sidebar.header("Threshold Setting")
    threshold_pkh = st.sidebar.slider("Threshold PKH", 0.0, 1.0, 0.5, 0.01)
    threshold_bpnt = st.sidebar.slider("Threshold BPNT", 0.0, 1.0, 0.5, 0.01)

    # Load Data
    if uploaded_file:
        df = pd.read_excel(uploaded_file)
        st.success("File berhasil diupload!")
    elif manual_input:
        st.subheader("Masukkan Data Manual")
        anak_usia_dini = st.number_input("Anak Usia Dini", 0)
        siswa_sd = st.number_input("Siswa SD", 0)
        siswa_smp = st.number_input("Siswa SMP", 0)
        siswa_sma = st.number_input("Siswa SMA", 0)
        lansia = st.number_input("Lansia", 0)
        jamban = st.selectbox("Ketersediaan Jamban", ["Milik Sendiri", "Bukan Milik Sendiri"])
        dinding = st.selectbox("Jenis Dinding", ["Tembok Plester", "Lainnya"])
        lantai = st.selectbox("Jenis Lantai", ["Keramik", "Lainnya"])
        listrik = st.number_input("Daya Listrik", 0)

        if st.button("Prediksi Manual"):
            data = {
                'Anak Usia Dini': [anak_usia_dini],
                'Siswa SD': [siswa_sd],
                'Siswa SMP': [siswa_smp],
                'Siswa SMA': [siswa_sma],
                'Lansia': [lansia],
                'Ketersediaan Jamban': [jamban],
                'Jenis Dinding': [dinding],
                'Jenis Lantai': [lantai],
                'Daya Listrik': [listrik]
            }
            df = pd.DataFrame(data)
    else:
        st.warning("Silakan upload file atau input manual.")

    if 'df' in locals():
        df = preprocess_input(df)
        df = predict(df, threshold_pkh, threshold_bpnt)

        st.subheader("Hasil Prediksi")
        st.dataframe(df.style.applymap(
            lambda val: 'background-color: #A5D6A7' if val == 1 else '',
            subset=['PKH', 'BPNT']
        ))

        st.subheader("Distribusi Prediksi")
        plot_pie(df)

        if uploaded_file:
            st.subheader("Confusion Matrix PKH")
            plot_confusion(df['PKH'], (df['Prob_PKH'] >= threshold_pkh).astype(int), title="PKH")

            st.subheader("Confusion Matrix BPNT")
            plot_confusion(df['BPNT'], (df['Prob_BPNT'] >= threshold_bpnt).astype(int), title="BPNT")

        st.download_button(
            label="📥 Download Hasil Prediksi",
            data=df.to_csv(index=False).encode('utf-8'),
            file_name='hasil_prediksi.csv',
            mime='text/csv'
        )

elif menu == "Tentang Model":
    st.title("🧠 Tentang Model Prediksi")
    st.markdown("""
    Model ini dibangun menggunakan algoritma **XGBoost Classifier**,
    dengan proses **hyperparameter tuning**, **cross-validation**, dan **probabilitas calibrasi**.
    
    **Fitur Utama yang Digunakan:**
    - Data Demografi (Anak Usia Dini, Siswa SD/SMP/SMA, Lansia)
    - Kondisi Rumah (Jamban, Dinding, Lantai, Daya Listrik)
    - Indeks Kemiskinan Sederhana

    **Tujuan Model:**
    - Membantu proses seleksi penerima PKH dan BPNT secara lebih objektif.
    - Mempercepat pengambilan keputusan di lapangan.
    """)

elif menu == "Tentang Aplikasi":
    st.title("ℹ️ Tentang Aplikasi")
    st.markdown("""
    Aplikasi ini dikembangkan untuk membantu **Dinas Sosial** atau pihak terkait
    dalam melakukan prediksi kelayakan **Penerima Bantuan Sosial PKH dan BPNT**.

    **Pengembang:**  
    🚀 Anda sendiri bersama bantuan AI!

    **Fitur Tambahan yang Akan Datang:**
    - Prediksi lebih dari 2 program bansos
    - Sistem rekomendasi prioritas
    - Dashboard Analisis lebih detail

    """)

