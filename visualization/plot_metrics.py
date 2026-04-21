# =============================================================
# visualization/plot_metrics.py
# Horizontal bar chart metrik evaluasi model
# =============================================================

import matplotlib.pyplot as plt
import seaborn as sns


def plot_metrics(metrics: dict, save_path: str = None) -> None:
    """
    Menampilkan horizontal bar chart untuk metrik evaluasi model.

    Parameters
    ----------
    metrics   : dict — {'accuracy': float, 'precision': float,
                        'recall': float, 'f1': float}
    save_path : str, optional
    """
    labels = ["Accuracy", "Precision", "Recall", "F1-Score"]
    values = [
        metrics["accuracy"],
        metrics["precision"],
        metrics["recall"],
        metrics["f1"],
    ]
    colors = ["steelblue", "mediumseagreen", "sandybrown", "mediumpurple"]

    fig, ax = plt.subplots(figsize=(7, 4))

    hbars = ax.barh(labels, values, color=colors, edgecolor="white", height=0.45)

    for bar, val in zip(hbars, values):
        ax.text(
            val + 0.005,
            bar.get_y() + bar.get_height() / 2,
            f"{val:.4f}",
            va="center", fontsize=11, fontweight="bold",
        )

    ax.set_xlim(0, 1.15)
    ax.set_title("Metrik Evaluasi Model", fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Nilai")
    ax.invert_yaxis()
    sns.despine()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Grafik disimpan: {save_path}")

    plt.show()
