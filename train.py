import os
# Optimasi untuk CPU: Menyembunyikan log TensorFlow WARNING dan INFO
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import cv2
import pickle
import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

# Konfigurasi Utama di train.py
DATASET_DIR = "dataset" # Ini akan otomatis membaca folder Hawar, Karat, dan Sehat
IMG_SIZE = 64            
DIM_FITUR_CNN = 256      
KOMPONEN_PCA = 50

def load_local_dataset():
    print("====== LANGKAH 1: MEMUAT DATASET LOKAL DAUN JAGUNG ======")
    X = []
    y = []
    
    # Ambil daftar nama kelas (nama folder di dalam direktori dataset)
    try:
        class_names = sorted(os.listdir(DATASET_DIR))
    except FileNotFoundError:
        print(f"Error: Folder '{DATASET_DIR}' tidak ditemukan! Pastikan dataset sudah diekstrak.")
        return None, None, None

    for idx, label in enumerate(class_names):
        path = os.path.join(DATASET_DIR, label)
        if not os.path.isdir(path):
            continue
            
        print(f"Membaca kategori: {label}...")
        for img_name in os.listdir(path):
            img_path = os.path.join(path, img_name)
            # Membaca gambar dalam format RGB menggunakan OpenCV
            img = cv2.imread(img_path)
            if img is None:
                continue
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            img = cv2.resize(img, (IMG_SIZE, IMG_SIZE))
            
            X.append(img)
            y.append(idx)
            
    X = np.array(X, dtype="float32") / 255.0  # Normalisasi ke rentang 0-1
    y = np.array(y)
    
    return X, y, class_names

def main():
    X, y, labels = load_local_dataset()
    if X is None:
        return

    # Bagi menjadi Data Training (80%) dan Data Testing (20%)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    num_classes = len(labels)

    # 2. Membuat Arsitektur CNN untuk Gambar Berwarna (RGB)
    print("\n====== LANGKAH 2: MELATIH CNN (FEATURE EXTRACTOR) ======")
    cnn_model = models.Sequential([
        # Menggunakan Input layer yang baru untuk menghilangkan UserWarning
        layers.Input(shape=(IMG_SIZE, IMG_SIZE, 3)), 
        layers.Conv2D(32, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Conv2D(64, (3, 3), activation='relu'),
        layers.MaxPooling2D((2, 2)),
        layers.Flatten(),
        # Lapisan 'feature_layer' ini yang akan kita ambil fiturnya (256 dimensi)
        layers.Dense(DIM_FITUR_CNN, activation='relu', name='feature_layer'), 
        layers.Dense(num_classes, activation='softmax')
    ])

    cnn_model.compile(optimizer='adam', 
                      loss='sparse_categorical_crossentropy', 
                      metrics=['accuracy'])

    # Training singkat (3 epoch umumnya cukup di CPU untuk melihat performa awal)
    cnn_model.fit(X_train, y_train, epochs=3, batch_size=32, validation_split=0.1)

    # 3. Ekstraksi Fitur Gambar menggunakan CNN
    print("\n====== LANGKAH 3: EKSTRAKSI FITUR DENGAN CNN ======")
    feature_extractor = models.Model(inputs=cnn_model.inputs, 
                                 outputs=cnn_model.get_layer('feature_layer').output)
    
    features_train = feature_extractor.predict(X_train)
    features_test = feature_extractor.predict(X_test)

    # 4. Reduksi Dimensi dengan PCA
    print("\n====== LANGKAH 4: REDUKSI DIMENSI DENGAN PCA ======")
    pca = PCA(n_components=KOMPONEN_PCA)
    features_train_pca = pca.fit_transform(features_train)
    features_test_pca = pca.transform(features_test)
    print(f"Dimensi fitur berkurang dari {features_train.shape[1]} menjadi {features_train_pca.shape[1]}")

    # 5. Klasifikasi Akhir Menggunakan SVM
    print("\n====== LANGKAH 5: TRAINING SEBAGAI KLASIFIKATOR AKHIR ======")
    classifier = SVC(kernel='rbf', probability=True)
    classifier.fit(features_train_pca, y_train)

    # Evaluasi Hasil
    y_pred = classifier.predict(features_test_pca)
    acc = accuracy_score(y_test, y_pred)
    print("\n================ HASIL AKHIR ================")
    print(f"Akurasi Model pada Daun Jagung: {acc * 100:.2f}%")
    print("=============================================")

    # 6. Menyimpan Semua Model dan Label Kelas
    print("\nMenyimpan model ke dalam direktori...")
    os.makedirs("models", exist_ok=True)
    
    cnn_model.save("models/cnn_corn_extractor.h5")
    
    with open("models/pca_corn.pkl", "wb") as f:
        pickle.dump(pca, f)
        
    with open("models/classifier_corn.pkl", "wb") as f:
        pickle.dump(classifier, f)
        
    with open("models/labels_corn.pkl", "wb") as f:
        pickle.dump(labels, f)

    print("Semua aset sukses disimpan! Siap menjalankan website.")

if __name__ == "__main__":
    main()