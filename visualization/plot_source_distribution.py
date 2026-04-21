# =============================================================
# visualization/plot_source_distribution.py
# Grouped bar chart distribusi kategori per sumber media
# =============================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from config import PALETTE, SOURCES


def plot_source_distribution(pivot, save_path: str = None) -> None:
    """
    Menampilkan grouped bar chart distribusi kategori per sumber media.

    Parameters
    ----------
    pivot     : pd.DataFrame — hasil groupby source x label (tanpa kolom Total)
    save_path : str, optional
    """
    cats = [c for c in pivot.columns if c != "Total"]
    srcs = SOURCES

    fig, ax = plt.subplots(figsize=(8, 5))
    x = np.arange(len(srcs))
    w = 0.25

    for i, col in enumerate(cats):
        vals = [pivot.loc[s, col] if (s in pivot.index and col in pivot.columns) else 0
                for s in srcs]
        ax.bar(x + i * w, vals, width=w,
               label=col.capitalize(),
               color=PALETTE.get(col, "gray"),
               edgecolor="white")

    ax.set_title("Distribusi Kategori per Sumber Media", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticks(x + w)
    ax.set_xticklabels([s.capitalize() for s in srcs], fontsize=11)
    ax.set_ylabel("Jumlah Berita")
    ax.legend(fontsize=10)
    sns.despine()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Grafik disimpan: {save_path}")

    plt.show()
