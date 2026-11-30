"""Figure: data, indicators and filters."""
import numpy as np
import pandas as pd
from matplotlib.ticker import FixedLocator, LogFormatterMathtext, LogLocator, NullFormatter
from figstyle import *
from naming import DATASETS, INDICATORS, PAPER_POPULATION

W, H = FULL, 3.6


def build():
    fig, ax = canvas(W, H)
    fig.canvas.draw()
    top = H - 0.17
    IC = INDICATOR_COLORS

    # ------------------------------------------------------------ a: one post, three kinds of items
    panel_letter(ax, 0.05, top, "a", "One post, three kinds of items")
    px, py, pw, ph = 0.12, top - 0.98, 3.35, 0.72
    panel(ax, px, py, pw, ph, PANEL_GRAY, r=0.07)
    account(ax, 2, px + 0.34, py + ph / 2, h=0.42)
    tx = px + 0.88
    label(ax, tx, py + ph - 0.17, "RT @newsdesk:", size=8, color=IC["coretweet"], weight="bold", ha="left")
    y1, y2 = py + ph - 0.37, py + 0.13
    sp1 = flow_text(ax, tx, y1, [("Crowds gather downtown", dict(color=INK))], size=8)
    flow_text(ax, tx, y2, [("#election #vote", dict(color=IC["cohashtag"], fontweight="bold")),
                                         ("  ", {}), ("example.org/a1", dict(color=IC["courl"], fontweight="bold"))], size=7.5)
    rows = [("coretweet", "the retweeted post"), ("cohashtag", "each hashtag"), ("courl", "each URL")]
    ry = py - 0.4
    label(ax, 1.15, ry + 0.2, "indicator", size=6.3, color=GRAY, ha="left", style="italic")
    label(ax, 2.0, ry + 0.2, "item", size=6.3, color=GRAY, ha="left", style="italic")
    for k, (ind, item) in enumerate(rows):
        y = ry - 0.25 * k
        panel(ax, 0.45, y - 0.085, 0.42, 0.17, IC[ind], r=0.04)
        g = INDICATORS[ind]["glyph"]
        label(ax, 0.66, y - 0.004, g, size=7 if g != "www" else 6.3, color="white", weight="bold", va="center_baseline")
        label(ax, 1.15, y, INDICATORS[ind]["name"], size=7.5, weight="bold", color=IC[ind], ha="left")
        label(ax, 2.0, y, item, size=7.2, color=INK, ha="left")

    # ------------------------------------------------------------ b: filters
    yb = ry - 0.25 * (len(rows) - 1) - 0.43
    panel_letter(ax, 0.05, yb, "b", "Filters applied to each indicator")
    steps = [("Active accounts", "at least 10 qualifying posts"),
             ("Shared items", "used by at least 10 accounts"),
             ("Diverse accounts", "at least 10 distinct items")]
    for k, (name, rule) in enumerate(steps):
        x = 1.93 if k == 2 else 0.22
        y = yb - (0.68 if k == 1 else 0.29)
        if k == 1:
            glyph(ax, x, y, "#", BROWN, size=11)
        else:
            account(ax, k, x, y, h=0.24)
        label(ax, x + 0.21, y + 0.065, name, size=7.5, weight="bold", ha="left")
        label(ax, x + 0.21, y - 0.075, rule, size=6.4, color=GRAY, ha="left")

    # ------------------------------------------------------------ c: raw and filtered account counts
    P = pd.read_csv(RESULTS / "dataset_populations.csv").pivot(index="dataset", columns="population")
    order = P[("accounts", "all_raw")].sort_values().index.tolist()
    n = len(order)
    yy = np.arange(n)
    panel_letter(ax, 4.35, top, "c", "Accounts before and after filtering", size=8.5)
    a = fig.add_axes([4.35 / W, 0.57 / H, 2.53 / W, (top - 0.82) / H])
    a.set_ylim(-0.7, n - 0.3)
    a.tick_params(axis="y", length=0)
    a.spines["left"].set_visible(False)
    for y in yy[::2]:
        a.axhspan(y - 0.5, y + 0.5, color="#F5F6F7", lw=0, zorder=0)
    a.set_xscale("log"); a.set_xlim(5, 160000)
    a.xaxis.set_major_locator(FixedLocator([10, 100, 1000, 10000, 100000]))
    a.xaxis.set_major_formatter(LogFormatterMathtext(base=10))
    a.xaxis.set_minor_locator(LogLocator(base=10, subs=[2, 5]))
    a.xaxis.set_minor_formatter(NullFormatter())
    a.tick_params(axis="x", which="minor", length=1.5)
    a.tick_params(axis="x", which="major", labelsize=6.6)
    # Each class has one connected pair: filled = filtered, open = raw.
    for cls, color in (("io", IO), ("control", CONTROL)):
        raw = P[(cls, "all_raw")].reindex(order).to_numpy(float)
        filtered = P[(cls, PAPER_POPULATION)].reindex(order).to_numpy(float)
        offset = 0.17 if cls == "io" else -0.17
        for y, kept, original in zip(yy + offset, filtered, raw):
            a.plot([kept, original], [y, y], color=color, lw=0.9, alpha=0.65, zorder=1)
            fraction = 100 * kept / original
            # Two significant digits: integer percentages above 10, one decimal below.
            percentage = f"{fraction:.0f}" if fraction >= 10 else f"{fraction:.1f}"
            a.annotate(f"{kept:,.0f} ({percentage}%)", (kept, y), xytext=(-5, 0),
                       textcoords="offset points", ha="right", va="center", fontsize=5.8,
                       color=color, zorder=5, annotation_clip=False)
            a.annotate(f"{original:,.0f}", (original, y), xytext=(5, 0),
                       textcoords="offset points", ha="left", va="center", fontsize=5.8,
                       color=color, zorder=5, annotation_clip=False)
        a.plot(raw, yy + offset, "o", ms=5.0, mfc="white", mec=color, mew=1.0, zorder=3)
        a.plot(filtered, yy + offset, "o", ms=4.5, color=color, mec="white", mew=0.4, zorder=4)
    a.set_xlabel("accounts", labelpad=1.5)
    a.set_yticks(yy)
    a.set_yticklabels([DATASETS[d] for d in order], fontsize=6.6)
    # Class colors and marker fill have separate meanings.
    for x, color, text in ((4.4, IO, "IO"), (4.91, CONTROL, "control")):
        ax.add_patch(Circle((x, 0.13), 0.032, color=color, zorder=5))
        label(ax, x + 0.07, 0.13, text, size=6.5, ha="left")
    for x, filled, text in ((5.65, True, "filtered"), (6.45, False, "raw")):
        ax.add_patch(Circle((x, 0.13), 0.032, facecolor=INK if filled else "white",
                            edgecolor=INK, lw=0.8, zorder=5))
        label(ax, x + 0.07, 0.13, text, size=6.5, ha="left")
    return fig


if __name__ == "__main__":
    save(build(), "fig2_data")
