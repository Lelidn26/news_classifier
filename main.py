# =============================================================
# main.py — Entry Point Klasifikasi Berita NLP
# Jalankan: python main.py
# =============================================================

import os
import warnings
warnings.filterwarnings("ignore")

from config import DATASET_PATH, OUTPUT_DIR, LABELED_DATA_PATH

from data_processing import (
    load_data, clean_data, label_data,
    sample_data, analyze_by_source,
)
from preprocessing import preprocess, preprocess_text
from model import train_model, save_model, predict_texts
from evaluation import evaluate_model, get_confusion_matrix

from visualization.plot_label_distribution import plot_label_distribution
from visualization.plot_source_distribution import plot_source_distribution
from visualization.plot_confusion_matrix import plot_confusion_matrix
from visualization.plot_metrics import plot_metrics
from visualization.plot_pie_chart import plot_pie_chart
from visualization.plot_stacked_bar import plot_stacked_bar


# ----------------------------------------------------------
# Pastikan folder outputs tersedia
# ----------------------------------------------------------
os.makedirs(OUTPUT_DIR, exist_ok=True)


# ----------------------------------------------------------
# STEP 1 — Load Dataset
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 1 — LOAD DATASET")
print("=" * 60)
df = load_data(DATASET_PATH)


# ----------------------------------------------------------
# STEP 2 — Data Cleaning
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 2 — DATA CLEANING")
print("=" * 60)
df = clean_data(df)


# ----------------------------------------------------------
# STEP 3 — Labeling
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 3 — LABELING")
print("=" * 60)
df = label_data(df)


# ----------------------------------------------------------
# STEP 4 — Sampling Data (2000 per sumber)
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 4 — SAMPLING DATA")
print("=" * 60)
df = sample_data(df)


# ----------------------------------------------------------
# STEP 5 — Text Preprocessing
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 5 — TEXT PREPROCESSING")
print("=" * 60)
df = preprocess(df)


# ----------------------------------------------------------
# STEP 6 — Training Model (TF-IDF + Naive Bayes)
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 6 — TRAINING MODEL (TF-IDF + NAIVE BAYES)")
print("=" * 60)
pipeline, X_test, y_test, y_pred = train_model(df)
save_model(pipeline)


# ----------------------------------------------------------
# STEP 7 — Evaluasi Model
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 7 — EVALUASI MODEL")
print("=" * 60)
metrics = evaluate_model(y_test, y_pred)


# ----------------------------------------------------------
# STEP 8 — Analisis per Sumber Media
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 8 — ANALISIS PER SUMBER MEDIA")
print("=" * 60)
pivot = analyze_by_source(df)


# ----------------------------------------------------------
# STEP 9 — Simpan Dataset Berlabel
# ----------------------------------------------------------
df.to_csv(LABELED_DATA_PATH, index=False)
print(f"\nDataset berlabel disimpan: {LABELED_DATA_PATH}")


# ----------------------------------------------------------
# STEP 10 — Visualisasi
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 10 — VISUALISASI")
print("=" * 60)

cm, cats = get_confusion_matrix(y_test, y_pred)

print("Menampilkan grafik distribusi label...")
plot_label_distribution(df, save_path=f"{OUTPUT_DIR}/01_label_distribution.png")

print("Menampilkan grafik distribusi per sumber media...")
plot_source_distribution(pivot, save_path=f"{OUTPUT_DIR}/02_source_distribution.png")

print("Menampilkan confusion matrix...")
plot_confusion_matrix(cm, cats, save_path=f"{OUTPUT_DIR}/03_confusion_matrix.png")

print("Menampilkan metrik evaluasi...")
plot_metrics(metrics, save_path=f"{OUTPUT_DIR}/04_evaluation_metrics.png")

print("Menampilkan pie chart proporsi kategori...")
plot_pie_chart(df, save_path=f"{OUTPUT_DIR}/05_pie_chart.png")

print("Menampilkan stacked bar per sumber...")
plot_stacked_bar(pivot, save_path=f"{OUTPUT_DIR}/06_stacked_bar.png")


# ----------------------------------------------------------
# STEP 11 — Prediksi Teks Baru
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("STEP 11 — PREDIKSI TEKS BARU")
print("=" * 60)

contoh_teks = [
    "Pemerintah dan DPR sepakat melanjutkan sidang paripurna untuk membahas rancangan undang-undang pemilu.",
    "Nilai tukar rupiah menguat terhadap dolar AS seiring meningkatnya investasi asing di sektor perbankan.",
    "Startup teknologi asal Indonesia mengembangkan aplikasi berbasis kecerdasan buatan untuk pertanian digital.",
    "Koalisi partai politik menyatakan siap mengusung kandidat presiden pada pemilihan umum mendatang.",
    "Bank Indonesia menurunkan suku bunga acuan untuk mendorong pertumbuhan ekonomi dan daya saing UMKM.",
    "Adopsi blockchain di sektor keuangan Indonesia meningkat pesat dengan hadirnya fintech dan platform digital.",
    "KPK menetapkan tersangka baru dalam kasus korupsi pengadaan yang merugikan negara miliaran rupiah.",
    "IHSG ditutup melemah akibat tekanan global dari kenaikan suku bunga The Fed dan kekhawatiran resesi.",
]

predict_texts(pipeline, contoh_teks, preprocess_text)


# ----------------------------------------------------------
# Selesai
# ----------------------------------------------------------
print("\n" + "=" * 60)
print("PROSES KLASIFIKASI SELESAI")
print(f"  Model      : {OUTPUT_DIR}/model_nb.pkl")
print(f"  Dataset    : {LABELED_DATA_PATH}")
print(f"  Visualisasi: {OUTPUT_DIR}/")
print("=" * 60)
