# app.py
import streamlit as st
import pandas as pd
import numpy as np
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

# Load models
model_pkh = joblib.load('best_pkh_model.pkl')  # Pastikan sudah simpan model sebelumnya
model_bpnt = joblib.load('best_bpnt_model.pkl')

# ==============================
# Helper Functions
# ==============================

def preprocess_input(df):
    df['is_poor_criteria_1'] = (df['Ketersediaan Jamban'] != 'Milik Sendiri').astype(int)
    df['is_poor_criteria_2'] = (df['Jenis Dinding'] != 'Tembok Plester').astype(int)
    df['is_poor_criteria_3'] = (df['Jenis Lantai'] != 'Keramik').astype(int)
    df['is_poor_criteria_4'] = (df['Daya Listrik'] == 450).astype(int)
    df['is_poor'] = df[[f'is_poor_criteria_{i}' for i in range(1, 5)]].sum(axis=1)

    # Encoding sederhana (Pastikan label sama seperti model training)
    df['Ketersediaan Jamban'] = df['Ketersediaan Jamban'].map({'Milik Sendiri': 0, 'Bukan Milik Sendiri': 1})
    df['Jenis Dinding'] = df['Jenis Dinding'].map({'Tembok Plester': 0, 'Lainnya': 1})
    df['Jenis Lantai'] = df['Jenis Lantai'].map({'Keramik': 0, 'Lainnya': 1})

    return df

def predict(df, threshold_pkh, threshold_bpnt):
    features = ['Anak Usia Dini', 'Siswa SD', 'Siswa SMP', 'Siswa SMA', 'Lansia',
                'Ketersediaan Jamban', 'Jenis Dinding', 'Jenis Lantai', 'Daya Listrik', 'is_poor']
    
    X = df[features]

    pkh_probs = model_pkh.predict_proba(X)[:,1]
    bpnt_probs = model_bpnt.predict_proba(X)[:,1]
    
    df['Prob_PKH'] = pkh_probs
    df['Prob_BPNT'] = bpnt_probs
    df['PKH'] = (pkh_probs >= threshold_pkh).astype(int)
    df['BPNT'] = (bpnt_probs >= threshold_bpnt).astype(int)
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
    ax.pie(sizes, labels=labels, autopct='%1.1f%%', startangle=90)
    ax.axis('equal')
    st.pyplot(fig)

def plot_confusion(y_true, y_pred, title="Confusion Matrix"):
    cm = pd.crosstab(y_true, y_pred, rownames=['Actual'], colnames=['Predicted'])
    fig, ax = plt.subplots()
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
    ax.set_title(title)
    st.pyplot(fig)

# ==============================
# Streamlit App
# ==============================

st.title("📈 Prediksi Bantuan Sosial PKH & BPNT")

# Sidebar
st.sidebar.header("Upload atau Input Data")

# Upload file Excel
uploaded_file = st.sidebar.file_uploader("Upload file Excel", type=["xlsx"])

# Manual input
st.sidebar.subheader("Atau Input Manual")
manual_input = st.sidebar.checkbox("Input manual data")

# Threshold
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

    if st.button("Prediksi"):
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

# Jika sudah ada dataframe
if 'df' in locals():
    # Preprocessing
    df = preprocess_input(df)

    # Predict
    df = predict(df, threshold_pkh, threshold_bpnt)

    # Display Result
    st.subheader("Hasil Prediksi")
    st.dataframe(df[['Anak Usia Dini', 'Siswa SD', 'Siswa SMP', 'Siswa SMA', 'Lansia',
                     'Ketersediaan Jamban', 'Jenis Dinding', 'Jenis Lantai', 'Daya Listrik',
                     'Prob_PKH', 'Prob_BPNT', 'PKH', 'BPNT', 'Tidak_Menerima']])

    st.subheader("Distribusi Prediksi")
    plot_pie(df)

    if uploaded_file:
        # Hanya kalau ada data banyak, tampilkan confusion matrix
        st.subheader("Confusion Matrix PKH")
        plot_confusion(df['PKH'], (df['Prob_PKH'] >= threshold_pkh).astype(int), title="PKH")

        st.subheader("Confusion Matrix BPNT")
        plot_confusion(df['BPNT'], (df['Prob_BPNT'] >= threshold_bpnt).astype(int), title="BPNT")

    # Download hasil
    st.download_button(
        label="📥 Download Hasil Prediksi",
        data=df.to_csv(index=False).encode('utf-8'),
        file_name='hasil_prediksi.csv',
        mime='text/csv'
    )
