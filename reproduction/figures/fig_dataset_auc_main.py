"""Annotated dataset ROC AUCs for the eight main-text variants."""
import numpy as np
import pandas as pd
from figstyle import *
from fig_variants import CMAP
from naming import (ACCOUNT_NAMES, ACCOUNT_ORDER, DATASETS, MAIN_THRESHOLDS,
                    PAIR_NAMES, PAPER_INDICATOR_SET, PAPER_POPULATION, RULE_ORDER,
                    variant_code)

NAME = "fig_datasets_auc_main"
COLS = [(edge, method, "direct" if method in RULE_ORDER else MAIN_THRESHOLDS[0])
        for method in ACCOUNT_ORDER for edge in RULE_ORDER]
W, H = COL, 2.90


def auc_matrix():
    """Keep the original dataset order and saved, unrounded ROC AUCs."""
    metrics = pd.read_csv(RESULTS / "null_aggregation_metrics.csv")
    metrics = metrics[(metrics.population == PAPER_POPULATION)
                      & (metrics.indicators == PAPER_INDICATOR_SET)]
    baseline = metrics[metrics.variant == variant_code("PRODUCT", "PRODUCT")]
    baseline = baseline.set_index("dataset")["auc"].dropna()
    assert baseline.index.is_unique and set(baseline.index) == set(DATASETS)
    order = baseline.sort_values(ascending=False).index.tolist()
    codes = [variant_code(edge, method, threshold) for edge, method, threshold in COLS]
    matrix = metrics.pivot(index="dataset", columns="variant", values="auc")
    matrix = matrix.reindex(index=order, columns=codes)
    values = matrix.to_numpy(float)
    assert values.shape == (9, 8) and np.isfinite(values).all()
    assert ((values >= 0) & (values <= 1)).all()
    return matrix


def format_auc(value):
    text = f"{value:.2f}"
    return "1.0" if text == "1.00" else text.removeprefix("0")


def build():
    matrix = auc_matrix()
    values = matrix.to_numpy(float)
    fig = plt.figure(figsize=(W, H))
    a = fig.add_axes([0.64 / W, 0.20 / H, 2.67 / W, 2.35 / H])
    norm = plt.Normalize(0, 1)
    a.pcolormesh(np.arange(len(COLS) + 1), np.arange(len(matrix) + 1),
                values, cmap=CMAP, norm=norm, edgecolors="white", linewidth=1.1)
    a.set_yticks(np.arange(len(matrix)) + 0.5)
    a.set_yticklabels([DATASETS[dataset] for dataset in matrix.index], fontsize=7.2)
    a.tick_params(length=0)
    for spine in a.spines.values():
        spine.set_visible(False)
    a.set_xticks([])
    a.set_ylim(len(matrix), 0)
    for boundary in (2, 4, 6):
        a.axvline(boundary, color="white", linewidth=1.9)
    for row in range(len(matrix)):
        for col in range(len(COLS)):
            color = CMAP(norm(values[row, col]))
            luminance = np.dot(color[:3], [0.299, 0.587, 0.114])
            a.text(col + 0.5, row + 0.5, format_auc(values[row, col]),
                   fontsize=7.0, ha="center", va="center",
                   color="white" if luminance < 0.6 else INK)
    transform = a.get_xaxis_transform()
    for col, (edge, _, _) in enumerate(COLS):
        a.text(col + 0.5, 1.012, PAIR_NAMES[edge], fontsize=5.6,
               ha="center", va="bottom", color=INK, transform=transform)
    for start in range(0, len(COLS), 2):
        method = COLS[start][1]
        a.text(start + 1, 1.075, ACCOUNT_NAMES[method], fontsize=6.5,
               fontweight="bold", ha="center", va="bottom", color=INK,
               transform=transform)
        a.plot([start + 0.2, start + 1.8], [1.06, 1.06], color=LIGHT,
               linewidth=0.6, clip_on=False, transform=transform)
    a.text(-0.012, 1.075, "account level", fontsize=6.2, color=GRAY,
           style="italic", ha="right", va="bottom", transform=a.transAxes)
    a.text(-0.012, 1.02, "edge level", fontsize=6.2, color=GRAY,
           style="italic", ha="right", va="bottom", transform=a.transAxes)
    return fig


if __name__ == "__main__":
    save(build(), NAME)
