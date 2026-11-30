"""Separate ROC AUC box plots for the 12 DEGREE/EIGENVECTOR cutoff settings."""
import numpy as np
import pandas as pd
from figstyle import *
from fig_variants import draw_auc_box, style_auc_axis
from naming import (ACCOUNT_NAMES, DATASETS, NETWORK_ORDER, PAPER_INDICATOR_SET,
                    PAPER_POPULATION, RULE_ORDER, THRESHOLDS, variant_code)

NAME = "fig_auc_thresholds"
W, H = COL, 2.5
THRESHOLD_COLORS = {"0.05": "#426F91", "0.01": "#C87835", "0.001": PURPLE}
CAPTION = (
    "ROC AUC across datasets at three edge-value cutoffs. "
    "The four groups are ordered by account method, DEGREE then EIGENVECTOR, "
    "each with MIN then PRODUCT indicator aggregation. "
    "Within each group, the three slim boxes show α = 0.05 (blue), "
    "0.01 (orange), and 0.001 (purple) from left to right. "
    "Boxes show the median and interquartile range; whiskers extend to the "
    "furthest values within 1.5 interquartile ranges of the box. "
    "All nine dataset values are shown as points with horizontal jitter. "
    "All variants use co-retweet, co-hashtag, and co-URL and are evaluated on "
    "accounts passing the filters of at least one of these indicators."
)


def auc_samples(population=PAPER_POPULATION):
    """Use the same nine saved dataset evaluations as the main comparison."""
    M = pd.read_csv(RESULTS / "null_aggregation_metrics.csv")
    M = M[(M.population == population) & (M.indicators == PAPER_INDICATOR_SET)]
    samples = {}
    for threshold in THRESHOLDS:
        for method in NETWORK_ORDER:
            for edge in RULE_ORDER:
                code = variant_code(edge, method, threshold)
                rows = M[M.variant == code].set_index("dataset")
                assert rows.index.is_unique and set(rows.index) == set(DATASETS)
                data = rows.reindex(sorted(DATASETS))["auc"].to_numpy(float)
                assert np.isfinite(data).all()
                samples[(threshold, method, edge)] = data
    return samples


def build(population=PAPER_POPULATION):
    fig, ax = canvas(W, H)
    samples = auc_samples(population)
    rng = np.random.default_rng(603)
    label(ax, 0.03, H - 0.17, "ROC AUC across thresholds", size=7.5,
          weight="bold", ha="left", va="baseline")
    a = fig.add_axes([0.62 / W, 0.57 / H, 2.605 / W, 1.51 / H])
    for j, method in enumerate(NETWORK_ORDER):
        for k, edge in enumerate(RULE_ORDER):
            group = j * len(RULE_ORDER) + k + 1
            for t, threshold in enumerate(THRESHOLDS):
                center = group + (t - 1) * 0.21
                color = THRESHOLD_COLORS[threshold]
                data = samples[(threshold, method, edge)]
                draw_auc_box(a, data, center, color, rng, width=0.16,
                             jitter=0.045, point_size=7)
            a.text(group, -0.065, edge, transform=a.get_xaxis_transform(),
                   fontsize=6.0, ha="center", va="top", color=INK)
        a.text(j * len(RULE_ORDER) + 1.5, -0.145, ACCOUNT_NAMES[method],
               transform=a.get_xaxis_transform(), fontsize=6.0,
               ha="center", va="top", color=INK, fontweight="bold")
    a.set_xlim(0.5, len(NETWORK_ORDER) * len(RULE_ORDER) + 0.5)
    style_auc_axis(a)
    label(ax, 0.45, 0.10, "Threshold", size=6, color=GRAY, ha="left")
    for lx, threshold in zip((1.18, 1.89, 2.55), THRESHOLDS):
        ax.add_patch(Circle((lx, 0.10), 0.024, facecolor=THRESHOLD_COLORS[threshold],
                            edgecolor="none"))
        label(ax, lx + 0.065, 0.10, threshold, size=6, ha="left")
    return fig


if __name__ == "__main__":
    save(build(), NAME)
    (FIGDIR / f"{NAME}_caption.txt").write_text(CAPTION + "\n")
