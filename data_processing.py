# =============================================================
# data_processing.py — Load, Cleaning, Sampling, Labeling
# =============================================================

import pandas as pd
from config import (
    SOURCES, N_PER_SRC, RANDOM_STATE,
    POLITIK_KEYWORDS, EKONOMI_KEYWORDS, TEKNOLOGI_KEYWORDS,
)


# ----------------------------------------------------------
# 1. Load Dataset
# ----------------------------------------------------------

def load_data(path: str) -> pd.DataFrame:
    """Membaca dataset CSV dari path yang diberikan."""
    df = pd.read_csv(path, on_bad_lines="skip")
    print(f"Dataset dimuat   : {len(df):,} baris, {len(df.columns)} kolom")
    print(f"Kolom            : {df.columns.tolist()}")
    print(f"Jumlah per source:")
    print(df["source"].value_counts().to_string())
    return df


# ----------------------------------------------------------
# 2. Data Cleaning
# ----------------------------------------------------------

def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Hapus baris null, duplikat, dan pilih kolom yang diperlukan."""
    before = len(df)

    df = df.dropna(subset=["Content", "tag1"])
    df = df.drop_duplicates()
    df = df[["Content", "tag1", "source"]].reset_index(drop=True)

    print(f"Sebelum cleaning : {before:,} baris")
    print(f"Setelah cleaning : {len(df):,} baris")
    print(f"Dihapus          : {before - len(df):,} baris")
    return df


# ----------------------------------------------------------
# 3. Labeling
# ----------------------------------------------------------

def _label_tag(tag: str):
    """Memberi label berdasarkan keyword pada kolom tag1."""
    if pd.isna(tag):
        return None
    t = str(tag).lower().strip()

    for kw in POLITIK_KEYWORDS:
        if kw in t:
            return "politik"
    for kw in EKONOMI_KEYWORDS:
        if kw in t:
            return "ekonomi"
    for kw in TEKNOLOGI_KEYWORDS:
        if kw in t:
            return "teknologi"
    return None


def label_data(df: pd.DataFrame) -> pd.DataFrame:
    """Menambahkan kolom 'label' dan membuang baris yang tidak dikenali."""
    before = len(df)
    df = df.copy()
    df["label"] = df["tag1"].apply(_label_tag)
    df = df[df["label"].notna()].reset_index(drop=True)

    print(f"Data berhasil dilabeli : {len(df):,} baris")
    print(f"Data tidak dikenali    : {before - len(df):,} baris")
    print("\nDistribusi label:")
    for lbl, cnt in df["label"].value_counts().items():
        print(f"  {lbl:<12}: {cnt:>5}  ({cnt / len(df) * 100:.1f}%)")
    return df


# ----------------------------------------------------------
# 4. Sampling Data
# ----------------------------------------------------------

def sample_data(df: pd.DataFrame) -> pd.DataFrame:
    """Mengambil N_PER_SRC sampel dari setiap sumber berita."""
    frames = []
    for src in SOURCES:
        sub = df[df["source"] == src]
        n   = min(len(sub), N_PER_SRC)
        frames.append(sub.sample(n, random_state=RANDOM_STATE))
        print(f"  {src:<8}: {len(sub):,} tersedia  ->  diambil {n:,}")

    df_sampled = pd.concat(frames).reset_index(drop=True)

    print(f"\nTotal setelah sampling : {len(df_sampled):,} baris")
    print("\nDistribusi source:")
    print(df_sampled["source"].value_counts().to_string())
    print("\nDistribusi label:")
    for lbl, cnt in df_sampled["label"].value_counts().items():
        print(f"  {lbl:<12}: {cnt:>5}  ({cnt / len(df_sampled) * 100:.1f}%)")
    return df_sampled


# ----------------------------------------------------------
# 5. Analisis Distribusi per Sumber
# ----------------------------------------------------------

def analyze_by_source(df: pd.DataFrame) -> pd.DataFrame:
    """Menampilkan pivot tabel distribusi label per sumber media."""
    pivot = df.groupby(["source", "label"]).size().unstack(fill_value=0)
    pivot["Total"] = pivot.sum(axis=1)
    print("\nDistribusi label per sumber media:")
    print(pivot.to_string())
    return pivot
