# =============================================================
# visualization/plot_stacked_bar.py
# Stacked bar chart total berita per sumber media
# =============================================================

import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from config import PALETTE, SOURCES


def plot_stacked_bar(pivot, save_path: str = None) -> None:
    """
    Menampilkan stacked bar chart total berita per sumber media.

    Parameters
    ----------
    pivot     : pd.DataFrame — hasil groupby source x label (tanpa kolom Total)
    save_path : str, optional
    """
    cats   = [c for c in pivot.columns if c != "Total"]
    srcs   = SOURCES
    bottom = np.zeros(len(srcs))

    fig, ax = plt.subplots(figsize=(7, 5))

    for col in cats:
        vals = np.array(
            [pivot.loc[s, col] if (s in pivot.index and col in pivot.columns) else 0
             for s in srcs],
            dtype=float,
        )
        ax.bar(
            srcs, vals, bottom=bottom,
            color=PALETTE.get(col, "gray"),
            label=col.capitalize(),
            edgecolor="white",
        )
        bottom += vals

    for i, src in enumerate(srcs):
        ax.text(i, bottom[i] + 5, str(int(bottom[i])),
                ha="center", fontsize=11, fontweight="bold")

    ax.set_title("Total Berita per Sumber (Stacked)", fontsize=13, fontweight="bold", pad=12)
    ax.set_xticklabels([s.capitalize() for s in srcs], fontsize=11)
    ax.set_ylabel("Jumlah Berita")
    ax.set_ylim(0, bottom.max() * 1.12)
    ax.legend(fontsize=10)
    sns.despine()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Grafik disimpan: {save_path}")

    plt.show()
