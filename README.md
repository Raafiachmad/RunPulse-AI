

# 🏃 RunPulse AI
### Intelligent Running Performance & Endurance Analysis

**Pahami Ritme. Analisis Performa. Prediksi Kecepatan.**

RunPulse AI merupakan aplikasi Artificial Intelligence (AI) berbasis Deep Learning untuk menganalisis karakteristik aktivitas lari dan memprediksi kecepatan berdasarkan pola historis aktivitas.

Proyek ini menggunakan dua arsitektur Deep Learning, yaitu **Long Short-Term Memory (LSTM)** dan **1D Convolutional Neural Network (1D-CNN)**. Hasil analisis dan prediksi disajikan melalui dashboard interaktif berbasis Streamlit.

---

## 📌 Daftar Isi

1. [Tentang Proyek](#-tentang-proyek)
2. [Latar Belakang dan Tujuan](#-latar-belakang-dan-tujuan)
3. [Dataset](#-dataset)
4. [Metodologi dan Pengembangan Model](#-metodologi-dan-pengembangan-model)
5. [Hasil Eksperimen dan Evaluasi](#-hasil-eksperimen-dan-evaluasi)
6. [Fitur Aplikasi Web](#-fitur-aplikasi-web)
7. [Teknologi yang Digunakan](#️-teknologi-yang-digunakan)
8. [Struktur Proyek](#-struktur-proyek)
9. [Instalasi dan Cara Menjalankan](#-instalasi-dan-cara-menjalankan)
10. [Sumber Dataset dan Referensi](#-sumber-dataset-dan-referensi)
11. [Batasan Sistem](#️-batasan-sistem)
12. [Demo Aplikasi](#-demo-aplikasi)

---

## 🔍 Tentang Proyek

RunPulse AI menggabungkan pengolahan data aktivitas lari, visualisasi interaktif, analisis performa, dan prediksi kecepatan menggunakan Deep Learning.

Sistem memanfaatkan empat fitur sekuensial utama, yaitu detak jantung, kecepatan, ketinggian, dan interval waktu. Model mempelajari pola dari 30 timestep sebelumnya untuk memperkirakan kecepatan pada timestep berikutnya.

### Identitas Proyek

| Informasi | Keterangan |
|---|---|
| Nama proyek | RunPulse AI |
| Kategori | Health |
| Subtopik | Running Performance & Endurance Analysis |
| Jenis data | Data numerik dan sekuensial |
| Permasalahan | Analisis performa dan prediksi kecepatan lari |
| Pendekatan | Deep Learning |
| Model | LSTM dan 1D-CNN |
| Framework web | Streamlit |
| Bahasa pemrograman | Python |

## 🎯 Latar Belakang dan Tujuan

Aktivitas lari menghasilkan informasi seperti detak jantung, kecepatan, ketinggian, dan durasi. Informasi tersebut dapat dianalisis untuk memahami karakteristik aktivitas dan perubahan performa.

RunPulse AI dikembangkan untuk:

1. Menganalisis karakteristik data aktivitas lari.
2. Mengeksplorasi hubungan detak jantung dan kecepatan.
3. Mengamati pola performa dan indikator endurance berdasarkan data.
4. Membangun model Deep Learning untuk memprediksi kecepatan.
5. Membandingkan kinerja model LSTM dan 1D-CNN.
6. Menampilkan hasil analisis dan prediksi melalui aplikasi web interaktif.

## 📊 Dataset

### Sumber Dataset

Dataset berasal dari keluarga **Endomondo / FitRec**, yang digunakan dalam penelitian mengenai data aktivitas fisik dan detak jantung.

Sumber resmi:

- [UCSD FitRec Dataset](https://cseweb.ucsd.edu/~jmcauley/datasets.html#fitness)

Referensi penelitian:

Ni, J., Muhlstein, L., & McAuley, J. (2019). *Modeling heart rate and activity data for personalized fitness recommendation*. Proceedings of The Web Conference (WWW 2019).

### Karakteristik Dataset

Dataset hasil pemrosesan yang digunakan dalam proyek ini memiliki karakteristik berikut:

| Keterangan | Jumlah |
|---|---:|
| Training | 27.114 |
| Validation | 6.881 |
| Testing | 6.191 |
| **Total** | **40.186** |
| **Jumlah kolom** | **20** |

Seluruh data yang digunakan telah difilter untuk aktivitas olahraga lari (*run*).

### Distribusi Workout Type

| Workout Type | Training | Validation | Testing |
|---|---:|---:|---:|
| STEADY | 15.744 | 3.589 | 3.658 |
| RECOVERY | 9.946 | 2.991 | 2.158 |
| INTENSIVE | 1.424 | 301 | 375 |

### Fitur Sekuensial

| Fitur | Keterangan |
|---|---|
| Heart Rate | Detak jantung |
| Speed | Kecepatan aktivitas |
| Altitude | Ketinggian |
| Delta Seconds | Selisih waktu antarobservasi |

Target prediksi adalah nilai `Speed` pada timestep berikutnya.

**Catatan dataset:** Dataset yang telah diproses tidak disertakan dalam repository karena ukuran file yang besar dan ketentuan sumber dataset. Pengguna perlu memperoleh dan menyiapkan data sesuai ketentuan sumber aslinya.

## 🧠 Metodologi dan Pengembangan Model

### 1. Data Preparation

Tahapan pengolahan data meliputi:

- Audit struktur dan kualitas dataset.
- Pemilihan aktivitas lari.
- Pemeriksaan nilai yang tidak valid.
- Pengolahan fitur sekuensial.
- Pembagian data menjadi training, validation, dan testing.
- Normalisasi fitur berdasarkan data training.

### 2. Sequence Preparation

Data disusun menggunakan pendekatan *sliding window*.

| Parameter | Nilai |
|---|---:|
| Panjang sequence | 30 timestep |
| Jumlah fitur input | 4 |
| Target | Speed timestep berikutnya |

Dengan pendekatan ini, model menggunakan 30 pengamatan sebelumnya untuk memperkirakan kecepatan pada pengamatan selanjutnya.

### 3. LSTM

Long Short-Term Memory (LSTM) merupakan arsitektur Recurrent Neural Network yang dirancang untuk mempelajari hubungan temporal dalam data sekuensial.

Dalam RunPulse AI, LSTM digunakan untuk mempelajari pola perubahan aktivitas lari berdasarkan rangkaian pengamatan sebelumnya.

### 4. 1D-CNN

One-Dimensional Convolutional Neural Network (1D-CNN) menggunakan operasi konvolusi satu dimensi untuk mengenali pola lokal dalam data sekuensial.

Model ini digunakan sebagai pembanding terhadap LSTM dalam mempelajari pola perubahan fitur aktivitas lari.

### 5. Evaluasi Model

Kedua model dibandingkan menggunakan data testing dengan metrik:

- **MAE:** Mengukur rata-rata kesalahan absolut prediksi.
- **RMSE:** Mengukur kesalahan prediksi dengan penalti lebih besar pada kesalahan besar.
- **R²:** Mengukur kemampuan model dalam menjelaskan variasi target.

## 📈 Hasil Eksperimen dan Evaluasi

### Perbandingan Kinerja Model

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| **LSTM** | **0,063903** | **0,105116** | **0,997692** |
| 1D-CNN | 0,087773 | 0,141558 | 0,995815 |

### Analisis Hasil

Berdasarkan hasil pengujian:

1. LSTM menghasilkan MAE sebesar 0,063903, lebih rendah dibandingkan 1D-CNN sebesar 0,087773.
2. RMSE LSTM sebesar 0,105116, lebih rendah daripada 1D-CNN sebesar 0,141558.
3. R² LSTM sebesar 0,997692, sedangkan 1D-CNN memperoleh 0,995815.
4. Berdasarkan ketiga metrik tersebut, LSTM memberikan hasil prediksi terbaik pada pengujian proyek ini.

Dengan demikian, LSTM menjadi model terbaik dalam eksperimen RunPulse AI.

Hasil tersebut berlaku untuk dataset dan skenario pengujian yang digunakan. Nilai evaluasi tidak menjamin performa yang sama pada pengguna atau kondisi latihan yang berbeda.

### Visualisasi Eksperimen

**Perbandingan Kesalahan Model**

![Perbandingan kesalahan model](notebooks/results/model_error_comparison.png)

**Aktual vs Prediksi**

![Aktual dan prediksi](notebooks/results/actual_vs_predicted.png)

**Analisis Hubungan Performa**

![Korelasi performa](notebooks/results/performance_correlation.png)

## 💻 Fitur Aplikasi Web

RunPulse AI menggunakan Streamlit dengan halaman berikut:

### 1. Dashboard Utama

Menampilkan gambaran umum data aktivitas lari, jumlah workout, pengguna, detak jantung, dan kecepatan.

### 2. Analisis Performa

Menyediakan visualisasi interaktif untuk mengeksplorasi:

- Distribusi jenis latihan.
- Hubungan detak jantung dan kecepatan.
- Distribusi durasi aktivitas.
- Hubungan ketinggian dan kecepatan.
- Indikator performa dan endurance.

### 3. Prediksi Kecepatan

Menggunakan model LSTM dan 1D-CNN untuk memprediksi kecepatan berdasarkan input sekuensial.

Pengguna dapat membandingkan hasil prediksi kedua model.

### 4. Evaluasi Model

Menampilkan:

- Perbandingan MAE, RMSE, dan R².
- Grafik aktual dan prediksi.
- Distribusi kesalahan prediksi.
- Perbandingan performa kedua model.

## 🛠️ Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman |
| TensorFlow / Keras | Pengembangan Deep Learning |
| Pandas | Pengolahan data |
| NumPy | Komputasi numerik |
| Scikit-learn | Pemrosesan dan evaluasi |
| Matplotlib | Visualisasi |
| Plotly | Visualisasi interaktif |
| Streamlit | Aplikasi web |
| PyArrow | Membaca file Parquet |
| PDM | Manajemen dependensi |
| Jupyter Notebook | Eksperimen model |
| Git & GitHub | Version control |

## 📁 Struktur Proyek

```text
RunPulse-AI/
│
├── app/
│   ├── assets/
│   │   └── scaler.json
│   ├── components/
│   ├── pages/
│   │   ├── 1_Analisis_Performa.py
│   │   ├── 2_Prediksi_Kecepatan.py
│   │   └── 3_Evaluasi_Model.py
│   ├── utils/
│   │   ├── data_loader.py
│   │   └── model_loader.py
│   ├── main.py
│   └── test_model_loader.py
│
├── notebooks/
│   ├── 01_dataset_audit.ipynb
│   ├── 02_data_split.ipynb
│   ├── 03_user_group_split.ipynb
│   ├── 04_sequence_analysis.ipynb
│   ├── 05_sequence_preparation.ipynb
│   ├── 06_model_training.ipynb
│   ├── 07_model_evaluation.ipynb
│   ├── 08_performance_analysis.ipynb
│   ├── models/
│   │   ├── lstm_best.keras
│   │   └── cnn_best.keras
│   └── results/
│
├── Data/
│   └── Processed/
│       ├── train.parquet
│       ├── validation.parquet
│       └── test.parquet
│
├── .gitignore
├── pdm.lock
├── pyproject.toml
├── requirements.txt
└── README.md
```

*Catatan: Folder `Data/Processed/` merupakan struktur data lokal dan tidak disertakan dalam repository GitHub.*

## 🚀 Instalasi dan Cara Menjalankan

### Persyaratan

- Python 3.12
- PDM
- Git
- Visual Studio Code (disarankan)

### 1. Clone Repository

```bash
git clone https://github.com/Raafiachmad/RunPulse-AI.git
cd RunPulse-AI
```

### 2. Instal Dependensi

Menggunakan PDM:

```bash
pdm sync
```

Alternatif menggunakan pip:

```bash
pip install -r requirements.txt
```

### 3. Siapkan Dataset

Siapkan file dataset hasil pemrosesan pada:

```text
Data/Processed/
├── train.parquet
├── validation.parquet
└── test.parquet
```

### 4. Pastikan Model dan Scaler Tersedia

```text
notebooks/models/
├── lstm_best.keras
└── cnn_best.keras

app/assets/
└── scaler.json
```

### 5. Jalankan Aplikasi

```bash
pdm run streamlit run app/main.py
```

### 6. Akses Aplikasi

Buka browser dan akses:

```text
http://localhost:8501
```

## 📚 Sumber Dataset dan Referensi

1. Ni, J., Muhlstein, L., & McAuley, J. (2019). *Modeling heart rate and activity data for personalized fitness recommendation*. The Web Conference (WWW 2019).
2. [UCSD FitRec Dataset](https://cseweb.ucsd.edu/~jmcauley/datasets.html#fitness).
3. [Dokumentasi TensorFlow](https://www.tensorflow.org/).
4. [Dokumentasi Streamlit](https://docs.streamlit.io/).

## ⚠️ Batasan Sistem

RunPulse AI merupakan proyek analisis dan prediksi aktivitas lari, bukan perangkat medis.

- Prediksi bergantung pada kualitas dan karakteristik data masukan.
- Hasil prediksi merupakan estimasi model.
- Hasil eksperimen tidak otomatis dapat digeneralisasi kepada seluruh pelari.
- Analisis endurance merupakan eksplorasi pola performa, bukan diagnosis kondisi fisik atau medis.

## 🌐 Demo Aplikasi

**Repository GitHub:**  
https://github.com/Raafiachmad/RunPulse-AI

**Demo Online:**  
Akan diperbarui setelah deployment Streamlit Community Cloud berhasil dilakukan.

---

## 🔮 Pengembangan Selanjutnya

- Meningkatkan kemampuan generalisasi model.
- Melakukan eksperimen hyperparameter.
- Mengembangkan visualisasi riwayat performa.
- Menyempurnakan pengalaman pengguna dan responsivitas antarmuka.
- Mempublikasikan aplikasi melalui Streamlit Community Cloud.

---

<div align="center">

**RUNPULSE AI**

*Understand Your Run. Explore Your Performance.*

Dikembangkan sebagai Proyek Ujian Akhir Praktikum Pembelajaran Mesin.

**Program Studi Informatika — Universitas Muhammadiyah Malang**

2026

</div>

