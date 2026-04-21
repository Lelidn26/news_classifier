# =============================================================
# preprocessing.py — Text Cleaning & Preprocessing
# =============================================================

import re
import pandas as pd
from config import STOPWORDS_ID


# ----------------------------------------------------------
# Simple Rule-based Stemmer (Bahasa Indonesia)
# ----------------------------------------------------------

def _stem_simple(word: str) -> str:
    """
    Stemmer sederhana berbasis aturan untuk Bahasa Indonesia.
    Menghapus sufiks dan prefiks umum.
    """
    SUFFIXES  = ["kan", "an", "i", "nya", "lah", "kah"]
    PREFIXES  = ["meng", "men", "mem", "meny", "me",
                 "ber", "per", "ter", "di", "ke", "se",
                 "peng", "pen", "pem", "pe"]

    for s in SUFFIXES:
        if word.endswith(s) and len(word) > len(s) + 3:
            word = word[: -len(s)]
            break

    for p in PREFIXES:
        if word.startswith(p) and len(word) > len(p) + 3:
            word = word[len(p):]
            break

    return word


# ----------------------------------------------------------
# Fungsi Preprocessing Utama
# ----------------------------------------------------------

def preprocess_text(text: str) -> str:
    """
    Melakukan preprocessing teks:
    1. Lowercase
    2. Hapus URL
    3. Hapus karakter non-alfabet
    4. Tokenisasi
    5. Hapus stopwords
    6. Stemming sederhana
    7. Hapus token pendek (< 3 karakter)
    """
    text = str(text).lower()
    text = re.sub(r"http\S+|www\S+", "", text)        # hapus URL
    text = re.sub(r"[^a-z\s]", " ", text)             # hapus non-alfabet
    text = re.sub(r"\s+", " ", text).strip()           # normalisasi spasi

    tokens = [
        _stem_simple(t)
        for t in text.split()
        if t not in STOPWORDS_ID and len(t) > 2
    ]
    return " ".join(tokens)


def preprocess(df: pd.DataFrame) -> pd.DataFrame:
    """Menerapkan preprocessing pada kolom 'Content' -> 'content_clean'."""
    df = df.copy()
    df["content_clean"] = df["Content"].apply(preprocess_text)

    print(f"Preprocessing selesai : {len(df):,} teks")
    print(f"\nContoh hasil preprocessing:")
    print(f"  ASLI  : {str(df['Content'].iloc[0])[:80]}...")
    print(f"  BERSIH: {str(df['content_clean'].iloc[0])[:80]}...")
    return df
