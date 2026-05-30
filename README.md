# AgriScan: Deteksi Penyakit Daun Cabai

AgriScan adalah aplikasi berbasis deep learning yang dirancang untuk mendeteksi dan mengklasifikasikan penyakit pada daun cabai. Dibangun menggunakan arsitektur EfficientNet-B0, aplikasi ini menyediakan antarmuka interaktif bagi petani dan peneliti untuk mengidentifikasi 7 jenis penyakit dan kondisi daun sehat, lengkap dengan rekomendasi penanganan serta chatbot konsultasi berbasis AI.

## 🚀 Fitur Utama

- **Deteksi Penyakit:** Mengklasifikasikan daun cabai ke dalam 8 kategori (7 penyakit + sehat).
- **Akurasi Tinggi:** Menggunakan EfficientNet-B0 yang telah di-fine-tune pada dataset khusus.
- **Antarmuka Interaktif:** UI yang ramah pengguna menggunakan Gradio untuk unggah gambar dan analisis yang mudah.
- **Rekomendasi Tindakan:** Memberikan saran penanganan segera untuk setiap penyakit yang terdeteksi.
- **Asisten AI:** Chatbot terintegrasi (melalui OpenRouter API) untuk konsultasi lebih lanjut mengenai kesehatan tanaman cabai.
- **Siap Pakai di Kaggle:** Menyertakan notebook khusus untuk pelatihan menggunakan GPU Kaggle.

## 🦠 Kelas yang Didukung

1.  **Antraknosa** (`Chilli__Anthracnos`)
2.  **Rebah Kecambah / Damping Off** (`Chilli__Damping_Off`)
3.  **Virus Keriting Daun** (`Chilli__Leaf_Curl_Virus`)
4.  **Bercak Daun** (`Chilli__Leaf_Spot`)
5.  **Virus Mottle Pembuluh Daun** (`Chilli__Veinal_Mottle_Virus`)
6.  **Kutu Kebul / Whitefly** (`Chilli __Whitefly`)
7.  **Menguning / Yellowish** (`Chilli __Yellowish`)
8.  **Sehat** (`Chilli___healthy`)

## 🛠️ Stack Teknologi

- **Deep Learning:** PyTorch, Torchvision
- **Arsitektur Model:** EfficientNet-B0
- **Antarmuka Web:** Gradio
- **Model Bahasa:** OpenRouter API (untuk chatbot)
- **Lingkungan:** Python 3.9+

## 📁 Struktur Proyek

```text
├── app.py              # Aplikasi utama Gradio
├── kaggle.ipynb        # Notebook pelatihan untuk Kaggle
├── kaggle.md           # Dokumentasi pelatihan di Kaggle
├── requirements.txt    # Dependensi proyek
├── dataset/            # Dataset untuk pelatihan, validasi, dan pengujian
├── output/             # Hasil pelatihan (model, metrik, log)
├── src/                # Kode sumber untuk pelatihan dan evaluasi
│   ├── data_loader.py
│   ├── evaluation.py
│   ├── inference.py
│   ├── main.py
│   ├── models.py
│   └── train.py
└── testing/            # Sampel gambar untuk pengujian
```

## ⚙️ Instalasi

1.  **Clone repository:**
    ```bash
    git clone https://github.com/elsaelisa09/AgriScan-.git
    cd AgriScan-
    ```

2.  **Instal dependensi:**
    ```bash
    pip install -r requirements.txt
    ```

3.  **Siapkan variabel lingkungan:**
    Buat file `.env` di direktori utama:
    ```env
    OPENROUTER_API_KEY=isi_api_key_anda_di_sini
    MODEL_PATH=output/best_model.pth
    ```

## 🖥️ Penggunaan

### Menjalankan Aplikasi
Untuk memulai antarmuka Gradio:
```bash
python app.py
```
Buka URL lokal yang muncul di browser Anda.

### Melatih Model
Untuk memulai sesi pelatihan baru secara lokal:
```bash
python src/main.py
```
Atau gunakan `kaggle.ipynb` untuk melatih di Kaggle.

## 📊 Hasil Pelatihan
Model menyimpan metrik pelatihan, kurva loss, dan confusion matrix di folder `output/` setelah setiap sesi pelatihan.

## 📝 Lisensi
Proyek ini dilisensikan di bawah Lisensi MIT.
