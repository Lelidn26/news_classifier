# =============================================================
# model.py — TF-IDF + Multinomial Naive Bayes
# =============================================================

import pickle
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from config import (
    TFIDF_MAX_FEATURES, TFIDF_NGRAM_RANGE, TFIDF_MIN_DF,
    NB_ALPHA, TEST_SIZE, RANDOM_STATE, MODEL_PATH,
)


# ----------------------------------------------------------
# Melatih Model
# ----------------------------------------------------------

def train_model(df: pd.DataFrame):
    """
    Melatih pipeline TF-IDF + MultinomialNB.

    Returns
    -------
    pipeline : sklearn.pipeline.Pipeline
        Model yang sudah dilatih.
    X_test, y_test, y_pred : array-like
        Data uji dan hasil prediksi (untuk evaluasi).
    """
    X = df["content_clean"]
    y = df["label"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=TEST_SIZE, random_state=RANDOM_STATE, stratify=y
    )
    print(f"Split data  : Train = {len(X_train):,}  |  Test = {len(X_test):,}  (80:20)")

    pipeline = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=TFIDF_MAX_FEATURES,
            ngram_range=TFIDF_NGRAM_RANGE,
            sublinear_tf=True,
            min_df=TFIDF_MIN_DF,
        )),
        ("nb", MultinomialNB(alpha=NB_ALPHA)),
    ])

    pipeline.fit(X_train, y_train)

    n_fitur = len(pipeline.named_steps["tfidf"].vocabulary_)
    print(f"Model selesai dilatih | Jumlah fitur TF-IDF: {n_fitur:,}")

    y_pred = pipeline.predict(X_test)

    return pipeline, X_test, y_test, y_pred


# ----------------------------------------------------------
# Simpan & Muat Model
# ----------------------------------------------------------

def save_model(pipeline, path: str = MODEL_PATH) -> None:
    """Menyimpan model ke file .pkl."""
    with open(path, "wb") as f:
        pickle.dump(pipeline, f)
    print(f"Model disimpan: {path}")


def load_model(path: str = MODEL_PATH):
    """Memuat model dari file .pkl."""
    with open(path, "rb") as f:
        pipeline = pickle.load(f)
    print(f"Model dimuat dari: {path}")
    return pipeline


# ----------------------------------------------------------
# Prediksi Teks Baru
# ----------------------------------------------------------

def predict_texts(pipeline, texts: list, preprocess_fn) -> None:
    """
    Melakukan prediksi pada daftar teks baru dan mencetak hasilnya.

    Parameters
    ----------
    pipeline      : sklearn.pipeline.Pipeline
    texts         : list of str — teks mentah yang ingin diprediksi
    preprocess_fn : callable — fungsi preprocessing teks
    """
    print(f"\n{'No':<4} {'Teks (55 karakter pertama)':<57} {'Prediksi'}")
    print("-" * 75)
    for i, teks in enumerate(texts, 1):
        label = pipeline.predict([preprocess_fn(teks)])[0]
        print(f"{i:<4} {teks[:55] + '...':<59} {label.upper()}")
