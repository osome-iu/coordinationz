"""Mean performance and dataset ROC AUC distributions for eight variants."""
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from figstyle import *
from naming import PAIR_NAMES, ACCOUNT_NAMES, RULE_ORDER, ACCOUNT_ORDER, MAIN_THRESHOLDS, DATASETS, PAPER_INDICATOR_SET, PAPER_POPULATION, variant_code

COLS = [(method, "direct" if method in RULE_ORDER else MAIN_THRESHOLDS[0]) for method in ACCOUNT_ORDER]
METRICS = [("auc", "ROC AUC", 0.0, 1.0), ("ap", "Average precision", 0.0, 1.0),
           ("p_at_100", "Precision in top 100", 0.0, 1.0)]
CW, CH, GG = 0.61, 0.26, 0.055
CMAP = LinearSegmentedColormap.from_list("performance", ["#F0F3F5", "#BCCCD7", "#7E9DB4", "#426F91", "#183D5A"])
EDGE_COLORS = {"MIN": "#426F91", "PRODUCT": "#C87835"}
CAPTION = (
    "Performance of the eight variants. In (a)–(c), rows are MIN and PRODUCT "
    "indicator aggregations and columns are the four account methods, MIN, "
    "PRODUCT, DEGREE, and EIGENVECTOR. DEGREE and EIGENVECTOR use α = 0.05. "
    "All variants use co-retweet, co-hashtag, and co-URL and are evaluated on "
    "accounts passing the filters of at least one of these indicators. "
    "(a) Mean ROC AUC. (b) Mean average precision. (c) Mean precision among "
    "the top 100 accounts. Values are means over nine datasets; darker shading "
    "indicates higher scores on a shared 0–1 scale, and the outlined cell is "
    "the best for each measure. (d) ROC AUC across the same nine datasets, "
    "grouped by account method, with MIN (blue) and PRODUCT (orange) indicator "
    "aggregation shown side by side. Boxes show the median and interquartile "
    "range; whiskers extend to the furthest values within 1.5 interquartile "
    "ranges of the box. All dataset values are shown as points with horizontal jitter."
)


def col_x(j):
    return j * (CW + GG)


def values(S, metric, population=PAPER_POPULATION):
    s = S[(S.population == population) & (S.indicators == PAPER_INDICATOR_SET)].set_index("variant")
    out = np.empty((len(RULE_ORDER), len(COLS)))
    for i, e in enumerate(RULE_ORDER):
        for j, (method, threshold) in enumerate(COLS):
            code = variant_code(e, method, threshold)
            out[i, j] = s.loc[code, metric + "_mean"]
    return out


def heat(ax, x, y, vals, vmin, vmax, mark_best=True):
    best = np.unravel_index(np.argmax(vals), vals.shape)
    for i in range(vals.shape[0]):
        for j in range(vals.shape[1]):
            v = vals[i, j]
            c = CMAP(np.clip((v - vmin) / (vmax - vmin), 0, 1))
            cx, cy = x + col_x(j), y + (len(RULE_ORDER) - 1 - i) * CH
            ax.add_patch(plt.Rectangle((cx + 0.008, cy + 0.008), CW - 0.016, CH - 0.016, facecolor=c, edgecolor="none", zorder=2))
            lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
            label(ax, cx + CW / 2, cy + CH / 2 - 0.004, f"{v:.2f}"[1:] if v < 1 else "1.0", size=6.5,
                  color="white" if lum < 0.6 else INK, weight="bold" if (i, j) == best else "normal")
    if mark_best:
        i, j = best
        ax.add_patch(plt.Rectangle((x + col_x(j) + 0.008, y + (len(RULE_ORDER) - 1 - i) * CH + 0.008), CW - 0.016, CH - 0.016,
                                   facecolor="none", edgecolor=INK, lw=1.0, zorder=4))


def headers(ax, x, y):
    for j, (method, _) in enumerate(COLS):
        cx = x + col_x(j)
        label(ax, cx + CW / 2, y + 0.12, ACCOUNT_NAMES[method], size=6.0, weight="bold", color=INK, va="bottom")
        link(ax, (cx + 0.02, y + 0.07), (cx + CW - 0.02, y + 0.07), lw=0.8, color=LIGHT)


def auc_samples(population=PAPER_POPULATION):
    """Nine saved dataset AUCs for each edge/account combination."""
    M = pd.read_csv(RESULTS / "null_aggregation_metrics.csv")
    M = M[(M.population == population) & (M.indicators == PAPER_INDICATOR_SET)]
    samples = {}
    for method, threshold in COLS:
        for edge in RULE_ORDER:
            rows = M[M.variant == variant_code(edge, method, threshold)].set_index("dataset")
            assert rows.index.is_unique and set(rows.index) == set(DATASETS)
            data = rows.reindex(sorted(DATASETS))["auc"].to_numpy(float)
            assert np.isfinite(data).all()
            samples[(edge, method)] = data
    return samples


def draw_auc_box(a, data, center, color, rng, width=0.26, jitter=0.08, point_size=10):
    """Draw all dataset points once, including those outside the whiskers."""
    a.boxplot([data], positions=[center], widths=width, patch_artist=True,
              manage_ticks=False, showfliers=False, whis=1.5,
              boxprops=dict(facecolor=matplotlib.colors.to_rgba(color, 0.16),
                            edgecolor=color, linewidth=0.8),
              whiskerprops=dict(color=color, linewidth=0.7),
              capprops=dict(color=color, linewidth=0.7),
              medianprops=dict(color=INK, linewidth=1.0))
    offsets = rng.uniform(-jitter, jitter, len(data))
    a.scatter(center + offsets, data, s=point_size, facecolor=color,
              edgecolor="white", linewidth=0.25, alpha=0.9, zorder=5)


def style_auc_axis(a):
    """Keep the y scale and place group text below an otherwise open plot."""
    a.set_ylim(-0.03, 1.03)
    a.set_yticks([0, 0.25, 0.5, 0.75, 1])
    a.set_yticklabels(["0", ".25", ".50", ".75", "1"])
    a.tick_params(axis="y", labelsize=6.0, pad=2)
    a.set_ylabel("ROC AUC", fontsize=7.0, labelpad=2)
    a.set_xticks([])
    a.xaxis.set_visible(False)
    a.spines["bottom"].set_visible(False)
    a.spines["left"].set_position(("outward", 4))
    a.spines["left"].set_bounds(0, 1)
    a.grid(False, axis="both")


def edge_legend(ax, y=0.10):
    label(ax, 0.45, y, "Edge aggregation", size=6, color=GRAY, ha="left")
    for lx, edge in ((1.43, "MIN"), (2.16, "PRODUCT")):
        ax.add_patch(Circle((lx, y), 0.024, facecolor=EDGE_COLORS[edge], edgecolor="none"))
        label(ax, lx + 0.065, y, PAIR_NAMES[edge], size=6, ha="left")


def auc_boxes(fig, x, bottom, width, height, population):
    a = fig.add_axes([x / COL, bottom / fig.get_figheight(), width / COL, height / fig.get_figheight()])
    samples = auc_samples(population)
    rng = np.random.default_rng(601)
    for j, (method, _) in enumerate(COLS):
        for k, edge in enumerate(RULE_ORDER):
            center = j + 1 + (-0.17 if k == 0 else 0.17)
            color = EDGE_COLORS[edge]
            data = samples[(edge, method)]
            draw_auc_box(a, data, center, color, rng)
    a.set_xlim(0.5, len(COLS) + 0.5)
    style_auc_axis(a)
    for j, (method, _) in enumerate(COLS):
        a.text(j + 1, -0.065, ACCOUNT_NAMES[method], transform=a.get_xaxis_transform(),
               fontsize=6.0, ha="center", va="top", color=INK)
    return a


def build(population=PAPER_POPULATION):
    S = pd.read_csv(RESULTS / "null_aggregation_summary.csv")
    x = 0.62
    block = len(RULE_ORDER) * CH
    H = 5.0
    fig, ax = canvas(COL, H)
    y = H - 0.60 - block
    for m, (metric, title, vmin, vmax) in enumerate(METRICS):
        if m == 0:
            headers(ax, x, y + block)
        panel_letter(ax, 0.03, y + block + (0.43 if m == 0 else 0.13), "abc"[m], title, size=8.5)
        for i, rule in enumerate(RULE_ORDER):
            label(ax, x - 0.08, y + (len(RULE_ORDER) - 1 - i) * CH + CH / 2, PAIR_NAMES[rule], size=6.0, ha="right")
        heat(ax, x, y, values(S, metric, population), vmin, vmax)
        y -= block + 0.26
    title_y = y + block + 0.05
    panel_letter(ax, 0.03, title_y, "d", "ROC AUC across datasets", size=8.5)
    bottom = 0.40
    width = col_x(len(COLS) - 1) + CW
    auc_boxes(fig, x, bottom, width, title_y - 0.20 - bottom, population)
    edge_legend(ax)
    return fig


if __name__ == "__main__":
    save(build(), "fig6_variants")
    (FIGDIR / "fig6_variants_caption.txt").write_text(CAPTION + "\n")
