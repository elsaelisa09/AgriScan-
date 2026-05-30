# Panduan Training di Kaggle

File `kaggle.ipynb` adalah versi notebook untuk menjalankan training EfficientNet-B0 langsung di Kaggle.

## 1. Upload Dataset

Pastikan struktur dataset di Kaggle tetap seperti ini:

```text
dataset/
  train/
    nama_label_1/
    nama_label_2/
  valid/
    nama_label_1/
    nama_label_2/
  test/
    nama_label_1/
    nama_label_2/
```

Nama folder label di `train`, `valid`, dan `test` harus sama persis.

Di Kaggle:

1. Buka halaman notebook.
2. Klik `Add Input`.
3. Tambahkan dataset kamu.
4. Pastikan dataset muncul di `/kaggle/input/...`.

Notebook akan otomatis mencari folder yang berisi `train`, `valid`, dan `test`.

## 2. Aktifkan GPU

Di panel kanan Kaggle:

1. Buka `Settings`.
2. Pada `Accelerator`, pilih `GPU T4 x2` atau GPU lain yang tersedia.
3. Jika pretrained weight belum tersedia di cache Kaggle, aktifkan `Internet`.

EfficientNet-B0 memakai weight:

```python
EfficientNet_B0_Weights.IMAGENET1K_V1
```

Jadi run pertama bisa membutuhkan internet untuk download weight pretrained.

## 3. Jalankan Notebook

Upload atau buka `kaggle.ipynb`, lalu jalankan cell dari atas sampai bawah.

Konfigurasi utama ada di cell pertama:

```python
CONFIG = {
    "batch_size": 32,
    "epochs": 24,
    "lr": 1e-4,
    "weight_decay": 1e-4,
    "early_stopping_patience": 3,
    "scheduler_factor": 0.5,
    "scheduler_patience": 2,
    "seed": 42,
    "num_workers": 2,
}
```

Untuk tes cepat, ubah `epochs` menjadi `1` atau `2` dulu.

## 4. Alur Training

Notebook memakai pembagian data seperti ini:

- `train`: untuk training classifier head.
- `valid`: untuk validasi setiap epoch dan memilih model terbaik.
- `test`: untuk evaluasi akhir setelah model terbaik dimuat kembali.

Backbone EfficientNet-B0 dibekukan:

```python
for parameter in model.parameters():
    parameter.requires_grad = False
```

Classifier head diganti dan tetap trainable:

```python
model.classifier[1] = nn.Linear(in_features, num_classes)
```

Checkpoint terbaik disimpan berdasarkan `valid_macro_f1` tertinggi.

## 5. Output

Semua hasil akan disimpan di:

```text
/kaggle/working/output
```

Isi output:

```text
best_model.pth
label_mapping.json
data_distribution.json
data_distribution.csv
training_history.json
training_history.csv
loss_curve.png
metrics_curve.png
learning_rate_curve.png
test_metrics.json
classification_report.csv
test_predictions.csv
confusion_matrix.png
confusion_matrix_normalized.png
```

Notebook juga membuat:

```text
/kaggle/working/output.zip
```

File zip ini bisa langsung di-download dari panel output Kaggle.

## 6. Catatan Error Umum

Jika muncul error tidak menemukan dataset, cek apakah folder `train`, `valid`, dan `test` benar-benar ada di dataset Kaggle.

Jika muncul error download pretrained weight, aktifkan `Internet` di Settings Kaggle.

Jika training masih lambat, pastikan device yang muncul adalah:

```text
Device: cuda
```

Kalau yang muncul `Device: cpu`, berarti GPU belum aktif.
