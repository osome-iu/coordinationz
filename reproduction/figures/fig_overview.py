"""Figure: overview of the pipeline in six steps."""
import numpy as np
from matplotlib.path import Path as MPath
from figstyle import *
import toy

W, H = FULL, 1.72
STEPS = [("Posts and items", "three behavioral indicators"),
         ("Bipartite network", "who used what, how often"),
         ("Similarity", "TF-IDF vectors, cosine"),
         ("Null model", "shuffle, then $p$-value"),
         ("Pair evidence", "combine the indicators"),
         ("Account score", "combine partners, rank")]


def build():
    fig, ax = canvas(W, H)
    n = len(STEPS)
    bw, gap = 0.98, 0.21
    x0 = (W - n * bw - (n - 1) * gap) / 2
    by, bh = 0.36, 1.05
    IC = INDICATOR_COLORS
    for k, (title, sub) in enumerate(STEPS):
        x = x0 + k * (bw + gap)
        cx, cy = x + bw / 2, by + bh / 2
        panel(ax, x, by, bw, bh, PANEL_NULL if k == 3 else ("#EFECEE" if k >= 4 else PANEL_GRAY), r=0.08)
        label(ax, x, by + bh + 0.14, f"({chr(97 + k)}) {title}", size=7.0, weight="bold", ha="left")
        if k < n - 1:
            chevron(ax, x + bw + gap / 2 - 0.012, cy, h=0.36)
        if k == 0:
            account(ax, 2, cx - 0.3, cy + 0.27, h=0.24)
            panel(ax, cx - 0.12, cy + 0.12, 0.52, 0.3, "white", r=0.04, edge=LIGHT, lw=0.5)
            for j, w in enumerate((0.38, 0.26)):
                link(ax, (cx - 0.05, cy + 0.33 - 0.11 * j), (cx - 0.05 + w, cy + 0.33 - 0.11 * j), lw=1.6, color=LIGHT)
            for j, (ind, g) in enumerate((("coretweet", "RT"), ("cohashtag", "#"), ("courl", "www"))):
                gx = cx - 0.28 + 0.28 * j
                panel(ax, gx - 0.1, cy - 0.34, 0.2, 0.17, IC[ind], r=0.035)
                label(ax, gx, cy - 0.257, g, size=5.6 if g != "www" else 4.6, color="white", weight="bold", va="center_baseline")
            arrow(ax, (cx + 0.02, cy + 0.08), (cx + 0.02, cy - 0.12), color=GRAY, lw=0.7, head=4.5)
        elif k == 1:
            ys = [cy + 0.33 - 0.22 * i for i in range(4)]
            pairs, counts = np.unique(np.array(toy.EDGES), axis=0, return_counts=True)
            for (a, j), c in zip(pairs, counts):
                link(ax, (cx - 0.24, ys[a]), (cx + 0.24, ys[j]), lw=0.4 + 0.6 * (c - 1), shrink=(0.09, 0.08))
            for i, y in enumerate(ys):
                account(ax, i, cx - 0.31, y, h=0.17)
                glyph(ax, cx + 0.31, y, "#", ITEMS[i], size=9)
        elif k == 2:
            pos = {0: (cx - 0.27, cy + 0.26), 1: (cx + 0.27, cy + 0.26), 2: (cx - 0.27, cy - 0.28), 3: (cx + 0.27, cy - 0.28)}
            for a, b in toy.PAIRS:
                s = toy.SIM[a, b]
                if s > 0:
                    link(ax, pos[a], pos[b], lw=0.4 + 2.6 * s**2, color=GREEN if s > 0.9 else EDGE, shrink=(0.13, 0.13))
            for i, (px, py_) in pos.items():
                account(ax, i, px, py_, h=0.21)
        elif k == 3:
            xs = np.linspace(0, 1, 120)
            dens = np.exp(-0.5 * ((xs - 0.38) / 0.15) ** 2)
            gx0, gw, gy0, gh = cx - 0.38, 0.76, cy - 0.36, 0.5
            X, Y = gx0 + gw * xs, gy0 + gh * dens
            ax.fill_between(X, gy0, Y, color="#B8C7C5", lw=0, zorder=2)
            label(ax, gx0 + 0.1, gy0 + 0.1, "Null model\ndistribution", size=5.5, color=INK, ha="left", weight="bold")
            obs = 0.72
            m = xs >= obs
            ax.fill_between(X[m], gy0, Y[m], color=WINE, lw=0, zorder=3)
            link(ax, (gx0, gy0), (gx0 + gw, gy0), lw=0.7, color=GRAY)
            link(ax, (gx0 + gw * obs, gy0), (gx0 + gw * obs, gy0 + 0.52), lw=1.0, color=WINE)
            label(ax, gx0 + gw * obs, gy0 + 0.6, "observed", size=6, color=WINE, weight="bold")
        elif k == 4:
            xl, xr = cx - 0.3, cx + 0.3
            for off, ind in zip((0.3, 0.0, -0.3), ("coretweet", "cohashtag", "courl")):
                verts = [(xl + 0.1, cy + 0.2 + off * 0.2), (xl + 0.25, cy + 0.2 + off), (xr - 0.25, cy + 0.2 + off),
                         (xr - 0.1, cy + 0.2 + off * 0.2)]
                ax.add_patch(PathPatch(MPath(verts, [MPath.MOVETO] + [MPath.CURVE4] * 3), facecolor="none",
                                       edgecolor=IC[ind], lw=1.0, zorder=2))
            account(ax, 0, xl, cy + 0.2, h=0.21); account(ax, 1, xr, cy + 0.2, h=0.21)
            arrow(ax, (cx, cy - 0.08), (cx, cy - 0.2), color=GRAY, lw=0.7, head=4.5)
            link(ax, (xl + 0.12, cy - 0.32), (xr - 0.12, cy - 0.32), lw=2.4, color=EDGE)
            account(ax, 0, xl, cy - 0.32, h=0.17); account(ax, 1, xr, cy - 0.32, h=0.17)
        else:
            for i, (acc, wbar) in enumerate(((0, 0.5), (1, 0.42), (3, 0.14), (2, 0.06))):
                y = cy + 0.33 - 0.22 * i
                account(ax, acc, cx - 0.33, y, h=0.17)
                ax.add_patch(plt.Rectangle((cx - 0.2, y - 0.05), wbar, 0.1, facecolor=ACCOUNTS[acc], edgecolor="none", zorder=3))
    # brackets
    xa = x0 + 1 * (bw + gap); xb = x0 + 3 * (bw + gap) + bw
    yb = by - 0.13
    for (a, b, text) in ((xa, xb, "Repeated for retweets, hashtags and URLs"),
                         (x0 + 4 * (bw + gap), x0 + 5 * (bw + gap) + bw, "Different approaches for aggregation and scoring")):
        ax.plot([a, a, b, b], [yb + 0.06, yb, yb, yb + 0.06], color=LIGHT, lw=0.8, solid_capstyle="round")
        label(ax, (a + b) / 2, yb - 0.14, text, size=6.0, color=GRAY)
    return fig


if __name__ == "__main__":
    save(build(), "fig1_overview")
