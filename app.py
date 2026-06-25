import os
# Optimasi untuk CPU: Menyembunyikan log TensorFlow WARNING dan INFO
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import streamlit as st
import tensorflow as tf
import numpy as np
import pickle
from PIL import Image

st.set_page_config(page_title="Deteksi Penyakit Daun Jagung", page_icon="🌽", layout="centered")

IMG_SIZE = 64

@st.cache_resource
def load_corn_assets():
    # Menggunakan base path absolut agar aman mendeteksi folder di Ubuntu
    base_dir = os.path.dirname(__file__)
    
    # Cek format model (.keras atau .h5) secara dinamis sesuai hasil train.py
    cnn_keras_path = os.path.join(base_dir, "models", "cnn_corn_extractor.keras")
    cnn_h5_path = os.path.join(base_dir, "models", "cnn_corn_extractor.h5")
    
    if os.path.exists(cnn_keras_path):
        cnn = tf.keras.models.load_model(cnn_keras_path)
    elif os.path.exists(cnn_h5_path):
        cnn = tf.keras.models.load_model(cnn_h5_path)
    else:
        # Jika kedua format tidak ditemukan, lemparkan error ke blok try-except
        raise FileNotFoundError("File model CNN tidak ditemukan di folder models/")
        
    # Ambil bagian input dan output layer fitur dari model CNN
    feature_extractor = tf.keras.models.Model(inputs=cnn.inputs, outputs=cnn.get_layer('feature_layer').output)
    
    # Load PCA
    pca_path = os.path.join(base_dir, "models", "pca_corn.pkl")
    with open(pca_path, "rb") as f:
        pca = pickle.load(f)
        
    # Load SVM
    classifier_path = os.path.join(base_dir, "models", "classifier_corn.pkl")
    with open(classifier_path, "rb") as f:
        classifier = pickle.load(f)
        
    # Load Daftar Label/Nama Penyakit
    labels_path = os.path.join(base_dir, "models", "labels_corn.pkl")
    with open(labels_path, "rb") as f:
        labels = pickle.load(f)
        
    return feature_extractor, pca, classifier, labels

try:
    feature_extractor, pca, classifier, labels = load_corn_assets()
    models_ready = True
except Exception as e:
    models_ready = False
    # Menampilkan pesan error asli ke console log terminal untuk mempermudah debugging
    print(f"[DEBUG ERROR]: {str(e)}")

# UI Streamlit
st.title("🌽 Deteksi Penyakit Daun Jagung (CNN + PCA)")
st.write("Unggah foto daun jagung untuk mendiagnosis kesehatannya menggunakan kombinasi **CNN (Ekstraktor Fitur)**, **PCA (Reduksi Dimensi)**, dan **SVM (Klasifikator)**.")

if not models_ready:
    st.error("❌ Model daun jagung belum ditemukan! Jalankan `python3 train.py` di terminal VS Code Anda terlebih dahulu.")
else:
    st.success("✅ Sistem Deteksi Siap Digunakan.")
    
    uploaded_file = st.file_uploader("Unggah foto daun jagung (Format PNG/JPG/JPEG)", type=["png", "jpg", "jpeg"])
    
    if uploaded_file is not None:
        image = Image.open(uploaded_file)
        st.image(image, caption="Gambar Daun yang Diunggah", width=300)
        
        # PREPROCESSING (Konversi sesuai format training daun jagung)
        # Ubah gambar ke format RGB asli, lalu resize ke 64x64 piksel
        img_rgb = image.convert("RGB")
        img_resized = img_rgb.resize((IMG_SIZE, IMG_SIZE))
        
        # Konversi ke numpy array dan normalisasi ke rentang 0-1
        img_array = np.array(img_resized, dtype="float32") / 255.0
        img_input = np.expand_dims(img_array, axis=0) # Matriks menjadi (1, 64, 64, 3)
        
        if st.button("Mulai Diagnosis Penyakit", type="primary"):
            with st.spinner("Menganalisis karakteristik daun..."):
                # Langkah 1: Ekstraksi fitur visual daun dengan CNN
                cnn_features = feature_extractor.predict(img_input, verbose=0)
                
                # Langkah 2: Reduksi dimensi fitur dengan PCA
                pca_features = pca.transform(cnn_features)
                
                # Langkah 3: Prediksi penyakit menggunakan SVM
                pred_idx = classifier.predict(pca_features)[0]
                probabilities = classifier.predict_proba(pca_features)[0]
                
                nama_penyakit = labels[pred_idx]
            
            # Tampilkan Hasil Utama
            st.markdown(f"## 🎯 Hasil Diagnosis: **` {nama_penyakit} `**")
            
            # Grafik Probabilitas Keyakinan Sistem
            st.write("📊 **Tingkat Keyakinan Model untuk Setiap Kategori:**")
            chart_data = {labels[i]: float(probabilities[i]) for i in range(len(labels))}
            st.bar_chart(chart_data)

            st.markdown("---")
            st.write("### 🔍 Detail Alur Proses Komputasi (CNN + PCA)")
            
            # Membuat Tab untuk detail proses agar tampilan tetap rapi
            tab1, tab2, tab3 = st.tabs(["1. Ekstraksi Fitur (CNN)", "2. Reduksi Dimensi (PCA)", "3. Klasifikasi Akhir"])
            
            with tab1:
                st.write("#### Bagaimana CNN Memproses Gambar Ini?")
                st.write(
                    f"Gambar daun berukuran `{IMG_SIZE}x{IMG_SIZE}` piksel dengan 3 *channel* warna (RGB) dimasukkan ke dalam jaringan "
                    "Convolutional Neural Network. Lapisan konvolusi mendeteksi pola visual penting seperti tepi, garis, "
                    "bercak warna, dan tekstur khas dari gejala penyakit."
                )
                # Menampilkan representasi jumlah fitur numerik yang diekstrak
                st.info(f"📋 **Hasil CNN:** Gambar berhasil diterjemahkan menjadi array numerik abstrak sepanjang **{cnn_features.shape[1]} nilai** (fitur visual tinggi).")
                with st.expander("Lihat sampel 10 nilai fitur pertama dari CNN:"):
                    st.code(cnn_features[0][:10])

            with tab2:
                st.write("#### Mengapa Kita Membutuhkan PCA?")
                st.write(
                    f"Fitur sebanyak `{cnn_features.shape[1]}` nilai dari CNN sebenarnya terlalu besar dan berpotensi mengandung informasi yang berulang (*redundant*). "
                    "Di sinilah **Principal Component Analysis (PCA)** bekerja dengan mencari arah (komponen utama) yang memiliki varians terbesar dari data."
                )
                st.warning(f"📉 **Hasil PCA:** Dimensi data dipangkas secara ekstrem dari **{cnn_features.shape[1]} dimensi** menjadi hanya **{pca_features.shape[1]} komponen utama** tanpa kehilangan informasi esensialnya.")
                with st.expander("Lihat sampel 10 nilai fitur setelah direduksi PCA:"):
                    st.code(pca_features[0][:10])

            with tab3:
                st.write("#### Keputusan Akhir oleh Klasifikator")
                st.write(
                    f"Data ringkas berukuran `{pca_features.shape[1]}` komponen hasil PCA inilah yang akhirnya dikirim ke model Support Vector Machine (SVM). "
                    "SVM memetakan data tersebut ke ruang berdimensi tinggi untuk memisahkan kategori `Hawar`, `Karat`, dan `Sehat` menggunakan *hyperplane* yang optimal."
                )
                st.success(f"🏆 **Kesimpulan Akhir:** Berdasarkan pola spasial terkecil, model memutuskan bahwa gambar ini memiliki kecocokan tertinggi dengan kelas **{nama_penyakit}**.")