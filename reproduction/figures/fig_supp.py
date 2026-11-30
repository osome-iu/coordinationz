"""Supplementary per-dataset comparisons for the 16 retained variants."""
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from figstyle import *
from naming import DATASETS, PAIR_NAMES, ACCOUNT_NAMES, RULE_ORDER, ACCOUNT_ORDER, NETWORK_ORDER, THRESHOLDS, PAPER_INDICATOR_SET, PAPER_POPULATION, variant_code

COLS = [(edge, method, "direct" if method in RULE_ORDER else THRESHOLDS[0])
        for method in ACCOUNT_ORDER for edge in RULE_ORDER] + \
       [(edge, method, threshold) for threshold in THRESHOLDS[1:]
        for method in NETWORK_ORDER for edge in RULE_ORDER]
PANELS = [(0, 8, "a"), (8, 4, "b"), (12, 4, "c")]


def per_dataset(metric="auc", name="figS3_datasets_auc", label_text="ROC AUC", vmin=0.0, vmax=1.0):
    M = pd.read_csv(RESULTS / "null_aggregation_metrics.csv")
    M = M[(M.population == PAPER_POPULATION) & (M.indicators == PAPER_INDICATOR_SET)]
    cols = COLS
    codes = [variant_code(e, n, t) for e, n, t in cols]
    base = M[M.variant == "pvalue_ePRODUCT_nPRODUCT"].set_index("dataset")["auc"].dropna()
    order = base.sort_values(ascending=False).index.tolist()
    Wf, Hf = FULL, 3.45
    fig = plt.figure(figsize=(Wf, Hf))
    # Scores have an ordered magnitude, not two directions around a center.
    cmap = LinearSegmentedColormap.from_list("performance", ["#F0F3F5", "#BCCCD7", "#7E9DB4", "#426F91", "#183D5A"])
    norm = plt.Normalize(vmin, vmax)
    ah = 2.55 / Hf
    for group in (PAPER_INDICATOR_SET,):
        a = fig.add_axes([1.25 / Wf, 0.3 / Hf, 5.2 / Wf, ah])
        m = M[M.indicators == group].pivot(index="dataset", columns="variant", values=metric).reindex(index=order, columns=codes)
        im = a.pcolormesh(np.arange(len(cols) + 1), np.arange(len(order) + 1), m.to_numpy(), cmap=cmap, norm=norm, edgecolors="white", linewidth=0.4)
        a.set_yticks(np.arange(len(order)) + 0.5)
        a.set_yticklabels([DATASETS[d] for d in order], fontsize=6.5)
        a.tick_params(length=0)
        for sp in a.spines.values():
            sp.set_visible(False)
        a.set_xticks([])
        for boundary in (8, 12):
            a.axvline(boundary, color="white", lw=3)
        for boundary in (2, 4, 6, 10, 14):
            a.axvline(boundary, color="white", lw=1.2)
        a.set_ylim(len(order), 0)
        tr = a.get_xaxis_transform()
        for jx, (e, n, t) in enumerate(cols):
            a.text(jx + 0.5, 1.012, PAIR_NAMES[e], fontsize=5.2, ha="center",
                   va="bottom", color=INK, transform=tr)
        for start in range(0, len(cols), 2):
            method = cols[start][1]
            a.text(start + 1, 1.075, ACCOUNT_NAMES[method], fontsize=6.0, fontweight="bold",
                   ha="center", va="bottom", color=INK, transform=tr)
            a.plot([start + 0.2, start + 1.8], [1.06, 1.06], color=LIGHT, lw=0.6, clip_on=False, transform=tr)
        for start, _, letter in PANELS:
            fig.text((1.25 + start * 5.2 / len(cols) + 0.03) / Wf, 3.24 / Hf, f"({letter}) {label_text}",
                     fontsize=8, fontweight="bold", color=INK)
        a.text(-0.012, 1.075, "account level", fontsize=5.8, color=GRAY, style="italic", ha="right", va="bottom", transform=a.transAxes)
        a.text(-0.012, 1.02, "edge level", fontsize=5.8, color=GRAY, style="italic", ha="right", va="bottom",
               transform=a.transAxes)
    cb = fig.add_axes([6.58 / Wf, 0.3 / Hf, 0.07 / Wf, 2.55 / Hf])
    vector_colorbar(fig, im, cb, label_text)
    save(fig, name)


if __name__ == "__main__":
    per_dataset()
    per_dataset("ap", "figS4_datasets_ap", "Average precision", vmin=0, vmax=1)
