# =============================================================
# visualization/plot_label_distribution.py
# Bar chart distribusi label kategori
# =============================================================

import matplotlib.pyplot as plt
import seaborn as sns

from config import PALETTE, CATEGORIES


def plot_label_distribution(df, save_path: str = None) -> None:
    """
    Menampilkan bar chart jumlah berita per kategori label.

    Parameters
    ----------
    df        : pd.DataFrame — dataset yang sudah diberi label
    save_path : str, optional — path untuk menyimpan gambar (misal 'outputs/label_dist.png')
    """
    cats   = sorted(df["label"].unique())
    counts = df["label"].value_counts().reindex(cats)
    colors = [PALETTE.get(c, "steelblue") for c in cats]

    fig, ax = plt.subplots(figsize=(7, 5))

    bars = ax.bar(counts.index, counts.values, color=colors, edgecolor="white", width=0.5)

    for bar, val in zip(bars, counts.values):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 10,
            str(val),
            ha="center", fontsize=11, fontweight="bold",
        )

    ax.set_title("Distribusi Label Kategori", fontsize=13, fontweight="bold", pad=12)
    ax.set_ylabel("Jumlah Berita")
    ax.set_ylim(0, counts.max() * 1.15)
    ax.set_xticklabels([c.capitalize() for c in counts.index], fontsize=11)
    sns.despine()
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Grafik disimpan: {save_path}")

    plt.show()
