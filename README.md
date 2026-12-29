# 🏃 RunPulse AI
### Intelligent Running Performance & Endurance Analysis

**Pahami Ritme. Analisis Performa. Prediksi Kecepatan.**

RunPulse AI adalah aplikasi berbasis **Artificial Intelligence (AI) dan Deep Learning** yang dikembangkan untuk membantu menganalisis karakteristik aktivitas lari serta memprediksi kecepatan berdasarkan pola data latihan sebelumnya.

Melalui pemanfaatan data detak jantung, kecepatan, ketinggian, dan interval waktu, RunPulse AI mengolah informasi aktivitas lari menjadi visualisasi analitis dan prediksi berbasis model Deep Learning.

Proyek ini mengimplementasikan dan membandingkan dua arsitektur, yaitu **Long Short-Term Memory (LSTM)** dan **1D Convolutional Neural Network (1D-CNN)**, untuk mempelajari pola temporal pada data aktivitas lari.

---

## 📌 Daftar Isi

1. [Tentang Proyek](#-tentang-proyek)
2. [Latar Belakang dan Tujuan](#-latar-belakang-dan-tujuan)
3. [Dataset](#-dataset)
4. [Metodologi dan Pengembangan Model](#-metodologi-dan-pengembangan-model)
5. [Hasil Eksperimen dan Evaluasi](#-hasil-eksperimen-dan-evaluasi)
6. [Fitur Aplikasi Web](#-fitur-aplikasi-web)
7. [Teknologi yang Digunakan](#-teknologi-yang-digunakan)
8. [Struktur Proyek](#-struktur-proyek)
9. [Instalasi dan Cara Menjalankan](#-instalasi-dan-cara-menjalankan)
10. [Sumber Dataset dan Referensi](#-sumber-dataset-dan-referensi)
11. [Batasan Sistem](#-batasan-sistem)
12. [Demo Aplikasi](#-demo-aplikasi)
13. [Pengembangan Selanjutnya](#-pengembangan-selanjutnya)

---

## 🔍 Tentang Proyek

RunPulse AI dikembangkan sebagai sistem analisis performa aktivitas lari yang menggabungkan pengolahan data, visualisasi interaktif, dan prediksi menggunakan Deep Learning.

Aplikasi ini berfokus pada pemanfaatan pola historis aktivitas lari untuk memahami hubungan antara beberapa indikator latihan dan memperkirakan nilai kecepatan pada timestep berikutnya.

RunPulse AI tidak hanya menampilkan angka prediksi, tetapi juga menyediakan informasi pendukung agar pengguna dapat mengeksplorasi karakteristik aktivitas lari melalui dashboard.

### Identitas Proyek

| Informasi | Keterangan |
|---|---|
| Nama proyek | RunPulse AI |
| Kategori | Health |
| Subtopik | Running Performance & Endurance Analysis |
| Jenis data | Tabular dan sekuensial |
| Permasalahan | Analisis performa dan prediksi kecepatan lari |
| Pendekatan | Deep Learning |
| Model | LSTM dan 1D-CNN |
| Framework web | Streamlit |
| Bahasa pemrograman | Python |

## 🎯 Latar Belakang dan Tujuan

Aktivitas lari menghasilkan berbagai informasi yang dapat digunakan untuk memahami karakteristik performa seseorang. Beberapa di antaranya adalah detak jantung, kecepatan, perubahan ketinggian, serta durasi aktivitas.

Namun, data tersebut tidak cukup hanya ditampilkan sebagai kumpulan angka. Diperlukan pengolahan dan analisis untuk menemukan pola yang dapat memberikan informasi lebih bermakna.

Oleh karena itu, RunPulse AI dikembangkan dengan tujuan:

1. Menganalisis karakteristik data aktivitas lari.
2. Mengeksplorasi hubungan antara detak jantung dan kecepatan.
3. Mengamati pola perubahan performa berdasarkan data latihan.
4. Membangun model Deep Learning untuk memprediksi kecepatan.
5. Membandingkan performa LSTM dan 1D-CNN.
6. Menyajikan hasil analisis dan prediksi melalui aplikasi web interaktif.

## 📊 Dataset

### Sumber Dataset

Dataset yang digunakan berasal dari keluarga dataset **Endomondo / FitRec**, yang dikembangkan untuk penelitian terkait data aktivitas fisik dan detak jantung.

Sumber penelitian:

- [UCSD FitRec Dataset](https://cseweb.ucsd.edu/~jmcauley/datasets.html#fitness)

Dataset tersebut menyediakan informasi aktivitas olahraga, termasuk data detak jantung dan karakteristik aktivitas.

### Karakteristik Dataset yang Digunakan

Dataset hasil pemrosesan dalam proyek ini memiliki karakteristik berikut:

| Keterangan | Jumlah |
|---|---:|
| Data training | 27.114 |
| Data validation | 6.881 |
| Data testing | 6.191 |
| **Total data** | **40.186** |
| Jumlah kolom | **20** |

Seluruh data pada ketiga split tersebut merupakan aktivitas dengan kategori olahraga `run`.

### Distribusi Data

| Workout Type | Training | Validation | Testing |
|---|---:|---:|---:|
| STEADY | 15.744 | 3.589 | 3.658 |
| RECOVERY | 9.946 | 2.991 | 2.158 |
| INTENSIVE | 1.424 | 301 | 375 |

### Variabel yang Digunakan

Dalam proses prediksi kecepatan, empat fitur sekuensial utama digunakan sebagai masukan:

| Fitur | Keterangan |
|---|---|
| Heart Rate | Detak jantung |
| Speed | Kecepatan aktivitas lari |
| Altitude | Ketinggian |
| Delta Seconds | Selisih waktu antarobservasi |

Target prediksi adalah nilai `Speed` pada timestep berikutnya.

**Catatan:** Dataset yang digunakan merupakan hasil pemrosesan dari sumber penelitian. File dataset tidak disertakan dalam repositori karena ukurannya dan ketentuan distribusi sumber dataset. Pengguna perlu memperoleh dataset sesuai ketentuan sumber aslinya.

## 🧠 Metodologi dan Pengembangan Model

RunPulse AI menggunakan pendekatan pembelajaran sekuensial untuk mempelajari hubungan antarobservasi aktivitas lari.

### 1. Data Preparation

Tahapan pengolahan data meliputi:

- Pemeriksaan struktur dan kualitas dataset.
- Pemilihan data aktivitas lari.
- Pemeriksaan nilai yang tidak valid.
- Pengolahan fitur sekuensial.
- Pembagian data menjadi training, validation, dan testing.
- Normalisasi fitur untuk kebutuhan pelatihan model.

### 2. Sequence Preparation

Data aktivitas disusun menjadi urutan pengamatan menggunakan pendekatan sliding window.

Konfigurasi input yang digunakan:

| Parameter | Nilai |
|---|---:|
| Panjang sequence | 30 timestep |
| Jumlah fitur input | 4 |
| Target | Speed timestep berikutnya |

Dengan demikian, model memanfaatkan 30 pengamatan sebelumnya untuk memperkirakan kecepatan pada pengamatan berikutnya.

### 3. Model LSTM

**Long Short-Term Memory (LSTM)** merupakan arsitektur Recurrent Neural Network yang dirancang untuk mempelajari ketergantungan informasi dalam data sekuensial.

Dalam proyek ini, LSTM digunakan untuk mempelajari perubahan pola aktivitas lari berdasarkan urutan data historis.

### 4. Model 1D-CNN

**One-Dimensional Convolutional Neural Network (1D-CNN)** menggunakan operasi konvolusi satu dimensi untuk mengenali pola lokal dalam data sekuensial.

Model ini digunakan sebagai pendekatan pembanding terhadap LSTM dalam mempelajari pola perubahan kecepatan dan fitur aktivitas lari.

### 5. Model Evaluation

Kedua model dievaluasi menggunakan data testing dan metrik:

- **MAE (Mean Absolute Error):** Mengukur rata-rata nilai absolut kesalahan prediksi.
- **RMSE (Root Mean Squared Error):** Mengukur kesalahan prediksi dengan memberikan penalti lebih besar pada kesalahan yang besar.
- **R² (Coefficient of Determination):** Mengukur kemampuan prediksi dalam menjelaskan variasi nilai aktual.

## 📈 Hasil Eksperimen dan Evaluasi

Berikut merupakan hasil evaluasi kedua model berdasarkan eksperimen yang telah dilakukan.

### Perbandingan Kinerja Model

| Model | MAE | RMSE | R² |
|---|---:|---:|---:|
| **LSTM** | **0,063903** | **0,105116** | **0,997692** |
| 1D-CNN | 0,087773 | 0,141558 | 0,995815 |

### Analisis Hasil

Berdasarkan hasil pengujian:

1. LSTM memperoleh MAE sebesar 0,063903, lebih rendah dibandingkan 1D-CNN sebesar 0,087773.
2. Nilai RMSE LSTM sebesar 0,105116 juga lebih rendah daripada 1D-CNN sebesar 0,141558.
3. LSTM menghasilkan nilai R² sebesar 0,997692, sedangkan 1D-CNN memperoleh 0,995815.
4. Berdasarkan ketiga metrik tersebut, LSTM memberikan hasil prediksi yang lebih baik pada data testing yang digunakan.

Dengan demikian, LSTM menjadi model dengan kinerja terbaik pada eksperimen RunPulse AI.

Hasil evaluasi tersebut berlaku untuk dataset dan skenario pengujian proyek ini. Nilai R² yang tinggi tidak secara otomatis menjamin performa yang sama pada pengguna atau kondisi latihan yang berbeda.

### Visualisasi Eksperimen

**Perbandingan Model**

![Perbandingan kesalahan model](notebooks/results/model_error_comparison.png)

**Aktual vs Prediksi**

![Aktual dan prediksi](notebooks/results/actual_vs_predicted.png)

**Analisis Hubungan Performa**

![Korelasi performa](notebooks/results/performance_correlation.png)

## 💻 Fitur Aplikasi Web

RunPulse AI dikembangkan menggunakan Streamlit dan memiliki beberapa halaman utama.

### 1. Dashboard Utama

Menampilkan gambaran umum dataset dan informasi aktivitas lari yang telah diproses.

### 2. Analisis Performa

Menyediakan eksplorasi karakteristik aktivitas lari melalui visualisasi, termasuk:

- Distribusi jenis latihan.
- Hubungan detak jantung dan kecepatan.
- Hubungan durasi dan kecepatan.
- Karakteristik aktivitas berdasarkan data yang tersedia.

### 3. Prediksi Kecepatan

Memungkinkan pengguna menjalankan prediksi kecepatan menggunakan model LSTM dan 1D-CNN.

Hasil prediksi kedua model ditampilkan untuk memberikan gambaran perbandingan hasil estimasi.

### 4. Evaluasi Model

Menampilkan hasil evaluasi dan perbandingan model melalui:

- Tabel metrik MAE, RMSE, dan R².
- Grafik perbandingan metrik.
- Visualisasi aktual dan prediksi.
- Distribusi kesalahan prediksi.
- Analisis hasil evaluasi.

## 🛠️ Teknologi yang Digunakan

| Teknologi | Kegunaan |
|---|---|
| Python | Bahasa pemrograman utama |
| TensorFlow / Keras | Pengembangan Deep Learning |
| Pandas | Pengolahan data |
| NumPy | Komputasi numerik |
| Scikit-learn | Pemrosesan data dan evaluasi |
| Matplotlib | Visualisasi |
| Plotly | Visualisasi interaktif |
| Streamlit | Pengembangan aplikasi web |
| PyArrow | Membaca dan mengolah Parquet |
| PDM | Manajemen dependensi Python |
| Jupyter Notebook | Eksperimen dan dokumentasi proses |
| Git & GitHub | Version control dan repositori proyek |

## 📁 Struktur Proyek

```text
RunPulse-AI/
│
├── app/
│   ├── main.py
│   ├── pages/
│   │   ├── 1_Analisis_Performa.py
│   │   ├── 2_Prediksi_Kecepatan.py
│   │   └── 3_Evaluasi_Model.py
│   ├── components/
│   └── utils/
│       ├── data_loader.py
│       └── model_loader.py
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
│
├── .gitignore
├── pdm.lock
├── pyproject.toml
└── README.md
```

## 🚀 Instalasi dan Cara Menjalankan

### Persyaratan

- Python 3.12
- PDM
- Git
- Visual Studio Code (disarankan)

### 1. Clone Repository

```bash
git clone <URL_REPOSITORY_GITHUB>
cd RunPulse-AI
```

### 2. Instal Dependensi

```bash
pdm sync
```

### 3. Siapkan Dataset dan Model

Siapkan dataset hasil pemrosesan pada direktori:

```text
Data/Processed/
├── train.parquet
├── validation.parquet
└── test.parquet
```

Pastikan model terlatih tersedia pada:

```text
notebooks/models/
├── lstm_best.keras
└── cnn_best.keras
```

### 4. Jalankan Aplikasi

```bash
pdm run streamlit run app/main.py
```

### 5. Buka Aplikasi

Akses alamat berikut melalui browser:

```text
http://localhost:8501
```

## 📚 Sumber Dataset dan Referensi

1. Ni, J., Muhlstein, L., & McAuley, J. (2019). *Modeling heart rate and activity data for personalized fitness recommendation*. Proceedings of The Web Conference (WWW 2019).
2. [UCSD FitRec Dataset – University of California San Diego](https://cseweb.ucsd.edu/~jmcauley/datasets.html#fitness)
3. Dokumentasi [TensorFlow](https://www.tensorflow.org/).
4. Dokumentasi [Streamlit](https://docs.streamlit.io/).

## ⚠️ Batasan Sistem

RunPulse AI merupakan proyek analisis data dan prediksi performa aktivitas lari, bukan perangkat medis.

Beberapa batasan sistem:

- Prediksi bergantung pada kualitas dan karakteristik data masukan.
- Hasil prediksi merupakan estimasi model, bukan nilai kecepatan yang dijamin.
- Hasil eksperimen tidak otomatis dapat digeneralisasi ke seluruh pelari.
- Analisis endurance merupakan eksplorasi pola performa berdasarkan data, bukan diagnosis kondisi fisik atau medis.

## 🌐 Demo Aplikasi

**Demo Online:** Akan ditambahkan setelah proses deployment selesai.

**Repositori GitHub:** Akan ditambahkan setelah repositori dipublikasikan.

## 🔮 Pengembangan Selanjutnya

Beberapa pengembangan yang dapat dilakukan:

- Peningkatan kemampuan generalisasi model.
- Eksperimen hyperparameter untuk memperoleh konfigurasi model yang lebih optimal.
- Pengembangan visualisasi riwayat performa aktivitas lari.
- Penyempurnaan pengalaman pengguna dan responsivitas antarmuka.
- Pengembangan deployment aplikasi agar dapat diakses secara publik.

---

<div align="center">

**RUNPULSE AI**

*Understand Your Run. Explore Your Performance.*

Dikembangkan sebagai Proyek Ujian Akhir Praktikum Pembelajaran Mesin.

**Program Studi Informatika — Universitas Muhammadiyah Malang**

2026

</div>
