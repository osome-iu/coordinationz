"""Figure: bipartite network -> counts -> TF-IDF -> cosine similarity (worked example)."""
import numpy as np
from figstyle import *
import toy

W, H = FULL, 2.55
ROWS = [1.72, 1.32, 0.92, 0.52]


def matrix(ax, x0, values, fmt, shade=None, col_dx=0.31, title_cols=True):
    """Draw a 4x4 table with account icons as row heads and hashtags as column heads."""
    xs = [x0 + 0.33 + col_dx * j for j in range(4)]
    for i, y in enumerate(ROWS):
        account(ax, i, x0, y, h=0.2)
        for j, x in enumerate(xs):
            v = values[i, j]
            if shade is not None:
                a = 0.12 + 0.75 * v / shade
                ax.add_patch(plt.Rectangle((x - col_dx / 2 + 0.012, y - 0.2 + 0.012), col_dx - 0.024, 0.4 - 0.024,
                                           facecolor=GREEN if v > 0 else PANEL_GRAY, alpha=a if v > 0 else 1,
                                           edgecolor="none", zorder=1))
            else:
                ax.add_patch(plt.Rectangle((x - col_dx / 2 + 0.012, y - 0.2 + 0.012), col_dx - 0.024, 0.4 - 0.024,
                                           facecolor=PANEL_GRAY, edgecolor="none", zorder=1))
            dark = shade is not None and v / shade > 0.55
            label(ax, x, y, fmt(v), size=7.5, color="white" if dark else (INK if v > 0 else LIGHT))
    if title_cols:
        for j, x in enumerate(xs):
            glyph(ax, x, ROWS[0] + 0.36, "#", ITEMS[j], size=11)
    return xs


def build():
    fig, ax = canvas(W, H)
    top = H - 0.17

    # ---- a: bipartite multigraph
    panel_letter(ax, 0.05, top, "a", size=8.5)
    label(ax, 0.28, top, "Account–item bipartite", size=7.5, weight="bold", ha="left", va="baseline")
    label(ax, 0.28, top - 0.15, "network", size=7.5, weight="bold", ha="left", va="baseline")
    xa, xi = 0.32, 1.22
    for (a, j), c in zip(*np.unique(np.array(toy.EDGES), axis=0, return_counts=True)):
        link(ax, (xa, ROWS[a]), (xi, ROWS[j]), lw={1: 0.6, 2: 1.7, 3: 3.0}[int(c)], shrink=(0.19, 0.15))
    for i, y in enumerate(ROWS):
        account(ax, i, xa, y, h=0.33)
        glyph(ax, xi, y, "#", ITEMS[i], size=15)
    label(ax, xa, 0.17, "accounts", size=7, color=GRAY)
    label(ax, xi, 0.17, "items", size=7, color=GRAY)
    chevron(ax, 1.56, 1.12, h=0.62)

    # ---- b: counts and IDF
    x0 = 1.9
    panel_letter(ax, x0 - 0.12, top, "b", "Counts")
    xs = matrix(ax, x0, toy.COUNTS, lambda v: f"{v:d}")
    label(ax, x0 + 0.14, 0.215, "accounts\nusing item", size=5.5, color=GRAY, ha="right", linespacing=0.95)
    label(ax, x0 + 0.14, 0.02, "IDF", size=6.5, color=GREEN, ha="right", weight="bold", va="bottom")
    for j, x in enumerate(xs):
        label(ax, x, 0.215, f"{toy.DF[j]:d}", size=7, color=GRAY)
        label(ax, x, 0.02, f"{toy.IDF[j]:.2f}", size=7, color=GREEN, weight="bold", va="bottom")
    chevron(ax, 3.47, 1.12, h=0.62)
    label(ax, 3.47, 0.66, "× IDF", size=7, color=GREEN, weight="bold")

    # ---- c: TF-IDF vectors
    x0 = 3.82
    panel_letter(ax, x0 - 0.12, top, "c", "TF-IDF vectors")
    matrix(ax, x0, toy.TFIDF, lambda v: f"{v:.1f}" if v > 0 else "0", shade=toy.TFIDF.max())
    chevron(ax, 5.39, 1.12, h=0.62)
    label(ax, 5.39, 0.66, "cosine\nsimilarity", size=7, color=GREEN, weight="bold")

    # ---- d: similarity network
    x0 = 5.72
    panel_letter(ax, x0 - 0.06, top, "d", "Similarity network")
    pos = {0: (x0 + 0.18, 1.72), 1: (x0 + 1.0, 1.72), 2: (x0 + 0.18, 0.68), 3: (x0 + 1.0, 0.68)}
    for (a, b) in toy.PAIRS:
        s = toy.SIM[a, b]
        if s <= 0:
            continue
        strong = s > 0.9
        link(ax, pos[a], pos[b], lw=0.5 + 3.6 * s**2, color=GREEN if strong else EDGE, shrink=(0.21, 0.21))
        mx, my = (np.array(pos[a]) + np.array(pos[b])) / 2
        off = {(0, 1): (0, 0.13), (0, 2): (-0.17, 0), (1, 2): (0.16, 0.0), (2, 3): (0, -0.12)}[(a, b)]
        label(ax, mx + off[0], my + off[1], f"{s:.2f}", size=7, color=GREEN if strong else GRAY,
              weight="bold" if strong else "normal")
    for i, (x, y) in pos.items():
        account(ax, i, x, y, h=0.34)
    return fig


if __name__ == "__main__":
    save(build(), "fig3_similarity")
