# =============================================================
# visualization/plot_pie_chart.py
# Pie chart proporsi kategori berita
# =============================================================

import matplotlib.pyplot as plt
from config import PALETTE


def plot_pie_chart(df, save_path: str = None) -> None:
    """
    Menampilkan pie chart proporsi kategori berita.

    Parameters
    ----------
    df        : pd.DataFrame — dataset yang sudah diberi label
    save_path : str, optional
    """
    cats   = sorted(df["label"].unique())
    counts = df["label"].value_counts().reindex(cats)
    colors = [PALETTE.get(c, "gray") for c in cats]

    fig, ax = plt.subplots(figsize=(6, 6))

    ax.pie(
        counts.values,
        labels=[c.capitalize() for c in cats],
        colors=colors,
        autopct="%1.1f%%",
        startangle=140,
        explode=[0.03] * len(cats),
        wedgeprops={"edgecolor": "white", "linewidth": 2},
        textprops={"fontsize": 11},
    )

    ax.set_title("Proporsi Kategori Berita", fontsize=13, fontweight="bold", pad=12)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=150)
        print(f"Grafik disimpan: {save_path}")

    plt.show()
