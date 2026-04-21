# Klasifikasi Berita Online Indonesia
**Algoritma:** Multinomial Naive Bayes + TF-IDF  
**Kategori:** Politik | Ekonomi | Teknologi  
**Sumber:** Detik | Kompas | Tempo

---

## Struktur Project

```
news_classifier/
├── main.py                          # Entry point — jalankan ini
├── config.py                        # Konfigurasi path, parameter, keyword
├── data_processing.py               # Load, cleaning, labeling, sampling
├── preprocessing.py                 # Text cleaning & stemming sederhana
├── model.py                         # TF-IDF + Multinomial Naive Bayes
├── evaluation.py                    # Metrik evaluasi model
├── visualization/
│   ├── __init__.py
│   ├── plot_label_distribution.py   # Bar chart distribusi label
│   ├── plot_source_distribution.py  # Grouped bar per sumber media
│   ├── plot_confusion_matrix.py     # Heatmap confusion matrix
│   ├── plot_metrics.py              # Horizontal bar metrik evaluasi
│   ├── plot_pie_chart.py            # Pie chart proporsi kategori
│   └── plot_stacked_bar.py          # Stacked bar per sumber media
├── data/
│   └── final_merge_dataset.csv      # Dataset (letakkan di sini)
├── outputs/                         # Hasil model & visualisasi (auto-dibuat)
└── requirements.txt
```

---

## Cara Penggunaan

### 1. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### 2. Dataset

Dataset yang digunakan dalam proyek ini berasal dari Kaggle:

🔗 https://www.kaggle.com/datasets/sh1zuka/indonesia-news-dataset-2024/data?select=final_merge_dataset.csv

### Cara Penggunaan Dataset

1. Unduh dataset dari link Kaggle di atas  
2. Letakkan file `final_merge_dataset.csv` ke dalam folder berikut:
```bash
data/final_merge_dataset.csv
```

### 3. Jalankan Project
```bash
python main.py
```

---

## Alur Pipeline

| Step | Proses                         | File                   |
|------|--------------------------------|------------------------|
| 1    | Load Dataset                   | `data_processing.py`   |
| 2    | Data Cleaning                  | `data_processing.py`   |
| 3    | Labeling (politik/ekonomi/tek) | `data_processing.py`   |
| 4    | Sampling (2000/sumber)         | `data_processing.py`   |
| 5    | Text Preprocessing             | `preprocessing.py`     |
| 6    | TF-IDF + Naive Bayes Training  | `model.py`             |
| 7    | Evaluasi Model                 | `evaluation.py`        |
| 8    | Analisis per Sumber Media      | `data_processing.py`   |
| 9    | Simpan Dataset Berlabel        | `main.py`              |
| 10   | Visualisasi (6 grafik)         | `visualization/`       |
| 11   | Prediksi Teks Baru             | `model.py`             |

---

## Output

Setelah menjalankan `main.py`, folder `outputs/` akan berisi:

| File                           | Keterangan                        |
|--------------------------------|-----------------------------------|
| `model_nb.pkl`                 | Model yang sudah dilatih          |
| `dataset_berlabel.csv`         | Dataset hasil labeling + preprocessing |
| `01_label_distribution.png`    | Bar chart distribusi label        |
| `02_source_distribution.png`   | Grouped bar per sumber media      |
| `03_confusion_matrix.png`      | Heatmap confusion matrix          |
| `04_evaluation_metrics.png`    | Bar chart metrik evaluasi         |
| `05_pie_chart.png`             | Pie chart proporsi kategori       |
| `06_stacked_bar.png`           | Stacked bar per sumber            |

---

## Konfigurasi

Semua parameter dapat diubah di `config.py`:
- `DATASET_PATH` — lokasi file dataset
- `N_PER_SRC` — jumlah sampel per sumber (default: 2000)
- `TFIDF_MAX_FEATURES` — jumlah fitur TF-IDF (default: 5000)
- `NB_ALPHA` — smoothing Naive Bayes (default: 0.5)
- `TEST_SIZE` — proporsi data uji (default: 0.2)

---
