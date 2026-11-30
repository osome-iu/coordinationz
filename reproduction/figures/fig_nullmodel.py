"""Figure: the null model.  Top: shuffling mechanism and p-value (worked example).
Bottom: what the null changes in a real indicator (Cuba, co-hashtag)."""
import json
import numpy as np
from matplotlib.colors import LogNorm, LinearSegmentedColormap
from figstyle import *
import toy

W, H = FULL, 5.2
PAIR = (0, 1)           # purple-teal pair followed through the example


def inch_axes(fig, x, y, w, h):
    return fig.add_axes([x / W, y / H, w / W, h / H])


def edge_list(ax, x, y0, edges, dy=0.158, changed=None):
    for k, (a, j) in enumerate(edges):
        y = y0 - dy * k
        account(ax, a, x - 0.1, y, h=0.135)
        glyph(ax, x + 0.1, y, "#", ITEMS[j], size=8.5)
        if changed is not None and changed[k]:
            ax.add_patch(plt.Rectangle((x + 0.02, y - 0.07), 0.16, 0.14, facecolor="none",
                                       edgecolor=SHUFFLE_RED, lw=0.5, zorder=6))


def mini_bipartite(ax, cx, ytop, edges, color=EDGE, shuffled=False, dy=0.185):
    ys = [ytop - dy * i for i in range(4)]
    pairs, counts = np.unique(np.array(edges), axis=0, return_counts=True)
    for (a, j), c in zip(pairs, counts):
        link(ax, (cx - 0.2, ys[a]), (cx + 0.2, ys[j]), lw=(0.45 if shuffled else 0.4) + 0.55 * (c - 1),
             color=color, shrink=(0.085, 0.075))
    for i, y in enumerate(ys):
        account(ax, i, cx - 0.26, y, h=0.15)
        glyph(ax, cx + 0.26, y, "#", ITEMS[i], size=8)


def pair_similarity(ax, cx, y, s, color=EDGE):
    account(ax, PAIR[0], cx - 0.2, y, h=0.18)
    account(ax, PAIR[1], cx + 0.2, y, h=0.18)
    if s > 0:
        link(ax, (cx - 0.1, y), (cx + 0.1, y), lw=0.5 + 3.2 * s, color=color, solid_capstyle="butt")
    label(ax, cx, y - 0.17, f"{s:.2f}", size=6.5, color=color, weight="bold")


def toy_cosine(edges, idf):
    c = np.zeros((4, 4))
    for a, j in edges:
        c[a, j] += 1
    x = c * idf
    n = np.linalg.norm(x, axis=1)
    return float(x[PAIR[0]] @ x[PAIR[1]] / (n[PAIR[0]] * n[PAIR[1]])) if n[PAIR[0]] * n[PAIR[1]] > 0 else 0.0


def build():
    fig, ax = canvas(W, H)
    rng = np.random.default_rng(4)
    shuffles = [toy.shuffled_edges(rng) for _ in range(3)]
    idf_null = np.mean([np.log(1 + 4 / np.maximum((np.array(
        [[sum(1 for a, j in toy.shuffled_edges(rng) if a == i and j == k) for k in range(4)] for i in range(4)]) > 0).sum(0), 1))
        for _ in range(100)], axis=0)

    # ------------------------------------------------------------ a: shuffle the edge list
    top = H - 0.17
    panel_letter(ax, 0.05, top, "a", "Shuffle the item endpoints")
    y0 = top - 0.62
    xo, xs = 0.42, 1.52
    label(ax, xo, y0 + 0.22, "original", size=7.5, color=TITLE_OBS, weight="bold")
    label(ax, xs, y0 + 0.22, "shuffled", size=7.5, color=TITLE_NULL, weight="bold")
    edge_list(ax, xo, y0, toy.EDGES, dy=0.175)
    changed = [e[1] != s[1] for e, s in zip(toy.EDGES, shuffles[0])]
    edge_list(ax, xs, y0, shuffles[0], dy=0.175)
    chevron(ax, (xo + xs) / 2, y0 - 0.175 * 5.5, h=0.62)

    # ------------------------------------------------------------ b: null distribution and p-value
    xb = 2.3
    panel_letter(ax, xb, top, "b", "Shuffled networks give the null distribution")
    py, ph = top - 1.72, 1.5
    panel(ax, xb, py, 3.05, ph, PANEL_NULL)
    panel(ax, xb + 3.2, py, 1.45, ph, PANEL_OBS)
    label(ax, xb + 1.52, py + ph - 0.13, "Shuffled networks", size=7.5, color=TITLE_NULL, weight="bold")
    label(ax, xb + 3.2 + 0.725, py + ph - 0.13, "Original network", size=7.5, color=TITLE_OBS, weight="bold")
    centres = [xb + 0.55, xb + 1.45, xb + 2.35]
    for cx, sh in zip(centres, shuffles):
        mini_bipartite(ax, cx, py + ph - 0.37, sh, color=SHUFFLE_RED, shuffled=True)
        pair_similarity(ax, cx, py + 0.27, toy_cosine(sh, idf_null), color=GRAY)
    for k in range(3):
        ax.add_patch(Circle((xb + 2.8 + 0.07 * k, py + 0.72), 0.018, color=LIGHT, zorder=5))
    cx = xb + 3.2 + 0.725
    mini_bipartite(ax, cx, py + ph - 0.37, toy.EDGES)
    obs = toy.SIM[PAIR]
    pair_similarity(ax, cx, py + 0.27, obs, color=WINE)

    # schematic null distribution: a smooth bell curve, the observed value in its upper tail
    ax_x0, ax_w = xb + 0.45, 3.2
    hx = inch_axes(fig, ax_x0, py - 0.83, ax_w, 0.58)
    xs = np.linspace(0, 1, 400)
    dens = np.exp(-0.5 * ((xs - 0.44) / 0.15) ** 2)
    x_rel = 0.77                                  # position of the observed value on the sketch
    hx.fill_between(xs, 0, dens, color="#C9D6D4", lw=0)
    hx.plot(xs, dens, color=TITLE_NULL, lw=1.3)
    m = xs >= x_rel
    hx.fill_between(xs[m], 0, dens[m], color=WINE, lw=0)
    hx.plot([x_rel, x_rel], [0, 0.74], color=WINE, lw=1.3, solid_capstyle="butt")
    hx.set_xlim(0, 1); hx.set_ylim(0, 1.12)
    hx.set_xticks([]); hx.set_yticks([])
    hx.set_xlabel("similarity", labelpad=3, fontsize=7.5)
    hx.set_ylabel("density", labelpad=3, fontsize=7.5)
    hx.patch.set_alpha(0)
    hx.text(0.08, 0.90, "Null model\ndistribution", fontsize=7, color=TITLE_NULL, fontweight="bold")
    # arrows from the panels to the axes
    arrow(ax, (xb + 1.52, py - 0.03), (xb + 1.52, py - 0.36), color=TITLE_NULL, lw=0.9, head=6)
    x_obs = ax_x0 + ax_w * x_rel
    arrow(ax, (cx, py - 0.03), (cx, py - 0.2), color=WINE, lw=0.9, head=0.01, style="-")
    arrow(ax, (cx, py - 0.2), (x_obs, py - 0.2), color=WINE, lw=0.9, head=0.01, style="-")
    arrow(ax, (x_obs, py - 0.2), (x_obs, py - 0.37), color=WINE, lw=0.9, head=6)
    label(ax, x_obs - 0.03, py - 0.14, "observed", size=6.8, color=WINE, weight="bold", ha="right")
    label(ax, x_obs + 0.14, py - 0.66, "$p$-value", size=7.5, color=WINE, weight="bold", ha="left")

    # ------------------------------------------------------------ c-e: real indicator
    D = json.loads((RESULTS / "figdata/null_examples.json").read_text())
    ybase, hh = 0.42, 1.5
    ytitle = ybase + hh + 0.2
    # c: same cosine, different activity
    panel_letter(ax, 0.05, ytitle, "c", "Same similarity, different $p$")
    gap = 0.13
    hc = (hh - gap) / 2
    for k, (ex, col) in enumerate(zip(D["examples"], (PURPLE, TEAL))):
        a = inch_axes(fig, 0.3, ybase + (1 - k) * (hc + gap), 1.85, hc)
        e = np.array(ex["bin_edges"]); hist = np.array(ex["hist"]) / ex["draws"]
        cen = (e[:-1] + e[1:]) / 2
        a.bar(cen, hist, width=e[1] - e[0], color="#B8C7C5", edgecolor="none")
        tailm = e[:-1] >= ex["similarity"]
        a.bar(cen[tailm], hist[tailm], width=e[1] - e[0], color=WINE, edgecolor="none")
        a.axvline(ex["similarity"], color=WINE, lw=1.1)
        a.set_xlim(0, 1); a.set_yticks([]); a.spines["left"].set_visible(False)
        a.set_ylim(0, hist.max() * 1.75)
        a.set_xticks([0, 0.5, 1]); a.set_xticklabels(["0", "0.5", "1"] if k else [])
        p = ex["pvalue_pipeline"]
        a.text(0.02, 0.84, f"activities {ex['activity_a']} and {ex['activity_b']}", transform=a.transAxes,
               fontsize=6.5, color=INK, ha="left", fontweight="bold")
        ptxt = f"$p$ = {p:.3f}" if p < 0.1 else f"$p$ = {p:.2f}"
        if k == 0:
            a.text(ex["similarity"] + 0.02, hist.max() * 1.05, "observed", fontsize=6.3, color=WINE, ha="left")
            a.text(ex["similarity"] + 0.02, hist.max() * 0.55, ptxt, fontsize=6.8, color=WINE, ha="left", fontweight="bold")
        else:
            a.text(0.02, 0.60, ptxt, transform=a.transAxes, fontsize=6.8, color=WINE, ha="left", fontweight="bold")
            a.set_xlabel("cosine similarity", labelpad=1.5, fontsize=7.5)

    # d: null similarity grows with activity
    panel_letter(ax, 2.5, ytitle, "d", "Null similarity rises with activity")
    a = inch_axes(fig, 2.88, ybase, 1.75, hh)
    c = D["null_by_activity"]
    k = np.array([r["activity"] for r in c])
    a.fill_between(k, [r["q05"] for r in c], [r["q95"] for r in c], color=PANEL_NULL, lw=0)
    a.plot(k, [r["median"] for r in c], color=TITLE_NULL, lw=1.4)
    for ex, col, off in zip(D["examples"], (PURPLE, TEAL), ((-6, 5), (8, -14))):
        kk = np.sqrt(ex["activity_a"] * ex["activity_b"])
        a.plot([kk], [ex["similarity"]], "o", ms=4.5, mfc=WINE, mec="white", mew=0.6, zorder=5)
        a.annotate(f"$p$ = {ex['pvalue_pipeline']:.3f}" if ex["pvalue_pipeline"] < 0.1 else f"$p$ = {ex['pvalue_pipeline']:.2f}",
                   (kk, ex["similarity"]), xytext=off, textcoords="offset points", fontsize=6.5, color=WINE,
                   ha="right" if off[0] < 0 else "left", fontweight="bold")
    a.set_xscale("log"); a.set_xlim(10, 5000); a.set_ylim(0, 1.02)
    a.set_xlabel("activity (item occurrences)", labelpad=1.5); a.set_ylabel("cosine similarity", labelpad=2)
    a.set_yticks([0, 0.5, 1]); a.set_yticklabels(["0", "0.5", "1"])
    a.text(0.06, 0.42, "null", transform=a.transAxes, fontsize=6.8, color=TITLE_NULL, ha="left", va="bottom",
           fontweight="bold")

    # e: similarity vs p-value over all pairs
    panel_letter(ax, 4.95, ytitle, "e", "High similarity, large $p$")
    a = inch_axes(fig, 5.32, ybase, 1.2, hh)
    Z = np.load(RESULTS / "figdata/similarity_pvalue_hist_cuba_082020_tweets.npz")
    hist = Z["cohashtag"].sum(0)
    cmap = LinearSegmentedColormap.from_list("null", ["#EEF3F2", "#9CC2BB", TEAL, "#1F4E48"])
    m = a.pcolormesh(Z["sim_edges"], Z["lp_edges"], np.where(hist.T > 0, hist.T, np.nan), cmap=cmap,
                     norm=LogNorm(1, hist.max()), linewidth=0, rasterized=False, edgecolors="none")
    a.set_xlabel("cosine similarity", labelpad=1.5); a.set_ylabel(r"surprise, $-\log_{10} p$", labelpad=2)
    a.set_xticks([0, 0.5, 1]); a.set_xticklabels(["0", "0.5", "1"]); a.set_yticks([0, 1, 2, 3, 4, 5])
    a.axhline(2, color=WINE, lw=0.6, ls=(0, (3, 2)))
    cb = inch_axes(fig, 6.58, ybase, 0.06, hh)
    vector_colorbar(fig, m, cb, "account pairs")
    return fig


if __name__ == "__main__":
    save(build(), "fig4_null_model")
