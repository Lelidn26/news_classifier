# =============================================================
# visualization/plot_confusion_matrix.py
# Heatmap confusion matrix hasil evaluasi model
# =============================================================

import matplotlib.pyplot as plt
import seaborn as sns


def plot_confusion_matrix(cm, cats: list, save_path: str = None) -> None:
    """
    Menampilkan heatmap confusion matrix.

    Parameters
    ----------
    cm        : np.ndarray — hasil sklearn.metrics.confusion_matrix
    cats      : list of str — daftar label kategori (urut)
    save_path : str, optional
    """
    fig, ax = plt.subplots(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[c.capitalize() for c in cats],
        yticklabels=[c.capitalize() for c in cats],
        ax=ax,
        linewidths=0.5,
        annot_kws={"size": 12},
    )

    ax.set_title("Confusion Matrix", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Prediksi", fontsize=11)
    ax.set_ylabel("Aktual", fontsize=11)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Grafik disimpan: {save_path}")

    plt.show()
