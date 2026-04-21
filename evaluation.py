# =============================================================
# evaluation.py — Evaluasi Model Klasifikasi
# =============================================================

import pandas as pd
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, classification_report, confusion_matrix,
)
from config import CATEGORIES


def evaluate_model(y_test, y_pred) -> dict:
    """
    Menghitung dan mencetak metrik evaluasi model.

    Returns
    -------
    metrics : dict
        Dictionary berisi nilai accuracy, precision, recall, f1.
    """
    acc  = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, average="weighted")
    rec  = recall_score(y_test, y_pred, average="weighted")
    f1   = f1_score(y_test, y_pred, average="weighted")

    print(f"Accuracy  : {acc:.4f}  ({acc * 100:.2f}%)")
    print(f"Precision : {prec:.4f}")
    print(f"Recall    : {rec:.4f}")
    print(f"F1-Score  : {f1:.4f}")

    cats = sorted(set(y_test.unique().tolist()))
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=cats))

    return {"accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def get_confusion_matrix(y_test, y_pred):
    """
    Mengembalikan confusion matrix dan daftar label kategori.

    Returns
    -------
    cm   : np.ndarray
    cats : list of str
    """
    cats = sorted(set(y_test.unique().tolist()))
    cm   = confusion_matrix(y_test, y_pred, labels=cats)
    return cm, cats
