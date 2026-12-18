import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve,
)

# ==========================================
# KONFIGURASI HALAMAN
# ==========================================
st.set_page_config(
    page_title="WDBC - Klasifikasi Kanker Payudara",
    page_icon="🎗️",
    layout="wide",
)

# ==========================================
# LOAD DATASET (CACHED)
# ==========================================
@st.cache_data
def load_data():
    data = load_breast_cancer()
    df = pd.DataFrame(data.data, columns=data.feature_names)
    # 0 = Malignant (Ganas), 1 = Benign (Jinak)
    df["target"] = data.target
    df["diagnosis"] = df["target"].map({0: "Ganas (Malignant)", 1: "Jinak (Benign)"})
    return df, data.feature_names

df, feature_names = load_data()

# ==========================================
# SIDEBAR (IDENTITAS & NAVIGASI)
# ==========================================
st.sidebar.title("🎗️ WDBC Classifier")
st.sidebar.caption("Klasifikasi Biner Massa Sel Tumor")
st.sidebar.markdown("---")

st.sidebar.markdown("### Identitas Mahasiswa")
st.sidebar.info(
    "**Nama:** Rifky Harianto\n\n"
    "**NIM:** 241011401043\n\n"
    "**Kelas:** 05TPLE013"
)

st.sidebar.markdown("---")
menu = st.sidebar.radio(
    "Pilih Menu:",
    [
        "🏠 Beranda",
        "📊 EDA (Exploratory Data Analysis)",
        "🤖 Modeling & Evaluation Metrics",
        "🩺 Prediksi Massa Sel Tumor",
    ],
)

st.sidebar.markdown("---")
st.sidebar.markdown("### Pengaturan Model")
model_choice = st.sidebar.selectbox(
    "Pilih Algoritma:",
    ["Logistic Regression", "Random Forest", "Support Vector Machine (SVM)"],
)
test_size = st.sidebar.slider("Rasio Data Uji (Test Size)", 0.1, 0.4, 0.2, 0.05)
random_state = st.sidebar.number_input("Random State", min_value=0, max_value=100, value=42)

# ==========================================
# TRAINING MODEL (SHARED)
# ==========================================
X = df[feature_names]
y = df["target"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=test_size, random_state=random_state, stratify=y
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

if model_choice == "Logistic Regression":
    model = LogisticRegression(max_iter=1000, random_state=random_state)
elif model_choice == "Random Forest":
    model = RandomForestClassifier(n_estimators=100, random_state=random_state)
else:
    model = SVC(probability=True, random_state=random_state)

model.fit(X_train_scaled, y_train)
y_pred = model.predict(X_test_scaled)
y_proba = model.predict_proba(X_test_scaled)[:, 1]

# ==========================================
# HALAMAN 1: BERANDA
# ==========================================
if menu == "🏠 Beranda":
    st.title("🎗️ Klasifikasi Biner Kanker Payudara (Breast Cancer Wisconsin)")
    st.subheader("Implementasi Machine Learning Berbasis Web dengan Streamlit")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Sampel Data", f"{len(df)} Baris")
    col2.metric("Jumlah Fitur Numerik", f"{len(feature_names)} Fitur")
    col3.metric("Kelas Target", "2 (Jinak vs Ganas)")

    st.markdown("---")
    st.markdown(
        """
        ### 📌 Tentang Proyek
        Aplikasi ini merupakan implementasi proyek **UAS** yang memproses dataset **Wisconsin Diagnostic Breast Cancer (WDBC)** 
        untuk melakukan **klasifikasi biner** terhadap massa sel tumor:
        - **Ganas (Malignant / 0):** Sel tumor bersifat kanker dan berisiko menyebar.
        - **Jinak (Benign / 1):** Sel tumor tidak bersifat kanker.

        ### 🔄 Alur Kerja Aplikasi
        1. **EDA Standar:** Eksplorasi struktur data, *missing value*, statistik deskriptif, distribusi target, dan korelasi fitur.
        2. **Modeling & Metrics:** Pelatihan model dengan standarisasi (`StandardScaler`), evaluasi menggunakan *Accuracy, Precision, Recall, F1-Score, ROC-AUC, Confusion Matrix*, dan *Kurva ROC*.
        3. **Prediksi Interaktif:** Simulasi input parameter sel tumor untuk mendapatkan hasil prediksi secara *real-time* beserta probabilitasnya.
        """
    )

# ==========================================
# HALAMAN 2: EDA
# ==========================================
elif menu == "📊 EDA (Exploratory Data Analysis)":
    st.title("📊 Exploratory Data Analysis (EDA)")

    tab1, tab2, tab3, tab4 = st.tabs(
        ["Ringkasan Data", "Distribusi Target", "Distribusi Fitur", "Heatmap Korelasi"]
    )

    with tab1:
        st.subheader("Cuplikan Dataset (5 Baris Pertama)")
        st.dataframe(df.head(), use_container_width=True)

        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Cek Missing Value:**")
            st.write(f"Total nilai kosong (NaN): **{df.isnull().sum().sum()}**")
        with c2:
            st.markdown("**Dimensi Dataset:**")
            st.write(f"**{df.shape[0]}** baris × **{df.shape[1]}** kolom")

        st.subheader("Statistik Deskriptif")
        st.dataframe(df[feature_names].describe().T, use_container_width=True)

    with tab2:
        st.subheader("Proporsi Kelas Diagnosis")
        col1, col2 = st.columns([2, 1])
        with col1:
            fig, ax = plt.subplots(figsize=(6, 4))
            counts = df["diagnosis"].value_counts()
            colors = ["#2ecc71", "#e74c3c"]
            bars = ax.bar(counts.index, counts.values, color=colors)
            ax.set_ylabel("Jumlah Sampel")
            ax.set_title("Distribusi Kelas Tumor (Jinak vs Ganas)")
            for bar in bars:
                yval = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2,
                    yval + 5,
                    int(yval),
                    ha="center",
                    fontweight="bold",
                )
            st.pyplot(fig)
        with col2:
            st.dataframe(
                df["diagnosis"].value_counts().rename("Jumlah").to_frame(),
                use_container_width=True,
            )

    with tab3:
        st.subheader("Distribusi Fitur Berdasarkan Diagnosis")
        selected_feat = st.selectbox("Pilih fitur untuk dilihat distribusinya:", feature_names)
        fig, ax = plt.subplots(figsize=(8, 4))
        sns.histplot(
            data=df,
            x=selected_feat,
            hue="diagnosis",
            kde=True,
            element="step",
            palette={"Jinak (Benign)": "#2ecc71", "Ganas (Malignant)": "#e74c3c"},
            ax=ax,
        )
        ax.set_title(f"Distribusi {selected_feat}")
        st.pyplot(fig)

    with tab4:
        st.subheader("Heatmap Korelasi (10 Fitur Mean)")
        mean_features = list(feature_names[:10])
        fig, ax = plt.subplots(figsize=(10, 7))
        sns.heatmap(
            df[mean_features].corr(),
            annot=True,
            fmt=".2f",
            cmap="coolwarm",
            ax=ax,
        )
        ax.set_title("Matriks Korelasi 10 Fitur Utama")
        st.pyplot(fig)

# ==========================================
# HALAMAN 3: MODELING & METRICS
# ==========================================
elif menu == "🤖 Modeling & Evaluation Metrics":
    st.title("🤖 Evaluasi Model Machine Learning")
    st.caption(f"Model aktif: **{model_choice}** | Rasio Data Uji: **{int(test_size*100)}%**")

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_proba)

    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Accuracy", f"{acc:.2%}")
    m2.metric("Precision", f"{prec:.2%}")
    m3.metric("Recall", f"{rec:.2%}")
    m4.metric("F1-Score", f"{f1:.2%}")
    m5.metric("ROC-AUC", f"{roc_auc:.4f}")

    st.markdown("---")
    c1, c2 = st.columns(2)

    with c1:
        st.subheader("Confusion Matrix")
        cm = confusion_matrix(y_test, y_pred)
        fig, ax = plt.subplots(figsize=(5, 4))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            xticklabels=["Ganas (0)", "Jinak (1)"],
            yticklabels=["Ganas (0)", "Jinak (1)"],
            ax=ax,
        )
        ax.set_xlabel("Prediksi Model")
        ax.set_ylabel("Nilai Aktual")
        st.pyplot(fig)

    with c2:
        st.subheader("Kurva ROC (Receiver Operating Characteristic)")
        fpr, tpr, _ = roc_curve(y_test, y_proba)
        fig, ax = plt.subplots(figsize=(5, 4))
        ax.plot(fpr, tpr, color="#e74c3c", lw=2, label=f"ROC curve (AUC = {roc_auc:.4f})")
        ax.plot([0, 1], [0, 1], color="navy", lw=1, linestyle="--")
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate")
        ax.set_title("Kurva ROC")
        ax.legend(loc="lower right")
        st.pyplot(fig)

# ==========================================
# HALAMAN 4: PREDIKSI INTERAKTIF
# ==========================================
elif menu == "🩺 Prediksi Massa Sel Tumor":
    st.title("🩺 Prediksi Massa Sel Tumor")
    st.write(
        "Atur nilai fitur utama di bawah ini untuk memprediksi apakah massa sel tumor "
        "tergolong **Jinak (Benign)** atau **Ganas (Malignant)**. "
        "Fitur lainnya otomatis menggunakan nilai rata-rata dataset sebagai *baseline*."
    )

    # Gunakan 10 fitur 'mean' utama agar input tetap sederhana dan mudah digunakan
    input_data = df[feature_names].mean().to_dict()
    top_features = feature_names[:10]

    cols = st.columns(2)
    for idx, feat in enumerate(top_features):
        min_val = float(df[feat].min())
        max_val = float(df[feat].max())
        mean_val = float(df[feat].mean())
        with cols[idx % 2]:
            input_data[feat] = st.slider(
                feat,
                min_value=min_val,
                max_value=max_val,
                value=mean_val,
            )

    if st.button("🔍 Prediksi Diagnosis", type="primary", use_container_width=True):
        input_df = pd.DataFrame([input_data])
        input_scaled = scaler.transform(input_df)
        pred = model.predict(input_scaled)[0]
        proba = model.predict_proba(input_scaled)[0]

        st.markdown("---")
        if pred == 0:
            st.error(f"### Hasil Prediksi: **Ganas (Malignant)**")
            st.write(f"Probabilitas Ganas: **{proba[0]:.2%}** | Probabilitas Jinak: **{proba[1]:.2%}**")
        else:
            st.success(f"### Hasil Prediksi: **Jinak (Benign)**")
            st.write(f"Probabilitas Jinak: **{proba[1]:.2%}** | Probabilitas Ganas: **{proba[0]:.2%}**")
