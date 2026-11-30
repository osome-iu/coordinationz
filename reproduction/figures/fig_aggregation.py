"""Figure: from per-indicator p-values to one coordination score per account."""
import numpy as np
from matplotlib.path import Path as MPath
from figstyle import *
from naming import PAIR_NAMES, ACCOUNT_NAMES, RULE_ORDER, ACCOUNT_ORDER, variant_name

W, H = FULL, 4.4
METHOD_TINT = "#EAF0F5"
METHOD_COLOR = "#426F91"
EXTRA = ["#5B8FB9", "#8C6D4F", "#9AA76B"]     # further accounts in the network sketch


def sci(v):
    if v >= 0.001:
        return f"{v:.3f}".rstrip("0") if v < 0.1 else f"{v:.2f}".rstrip("0").rstrip(".")
    e = int(np.floor(np.log10(v))); m = v / 10**e
    return (f"{m:.1f}" + "×10$^{" + f"{e}" + "}$") if abs(m - 1) > 0.05 else "10$^{" + f"{e}" + "}$"


def card(ax, x, y, w, h, name, value, tint, accent):
    panel(ax, x, y, w, h, tint, r=0.05)
    label(ax, x + w / 2, y + h - 0.13, name, size=7.2, weight="bold", color=accent)
    label(ax, x + w / 2, y + 0.13, value, size=7.5, color=INK, weight="bold")


def white_tag(ax, x, y, text, size=6.5, color=INK, weight="normal"):
    return ax.text(x, y, text, fontsize=size, color=color, fontweight=weight, ha="center", va="center", zorder=7,
                   bbox=dict(boxstyle="round,pad=0.18", facecolor="white", edgecolor="none"))


def lw_of(p):
    return 0.5 + 0.75 * min(-np.log10(p), 4.2)


def build():
    fig, ax = canvas(W, H)
    top = H - 0.17
    yc = top - 1.0          # centre of the pictures in the top row
    ycard = top - 2.58      # bottom of the cards
    ch, cw = 0.43, 1.03

    # ---------------------------------------------------------- a: pair level
    panel_letter(ax, 0.05, top, "a", "Edge level: across indicators")
    xl, xr = 0.3, 2.0
    ps = [("RT", 0.20), ("#", 0.003), ("www", 1.0)]
    offs = [0.62, 0.0, -0.62]
    for (g, p), off in zip(ps, offs):
        verts = [(xl + 0.2, yc + off * 0.2), (xl + 0.5, yc + off), (xr - 0.5, yc + off), (xr - 0.2, yc + off * 0.2)]
        absent = p >= 1
        ax.add_patch(PathPatch(MPath(verts, [MPath.MOVETO, MPath.CURVE4, MPath.CURVE4, MPath.CURVE4]), facecolor="none",
                               edgecolor=LIGHT if absent else EDGE, lw=0.6 if absent else lw_of(p),
                               ls=(0, (2, 2)) if absent else "-", zorder=2, capstyle="round"))
        white_tag(ax, (xl + xr) / 2 - 0.3, yc + off * 0.8, g, size=7.5 if g != "www" else 6.5,
                  weight="bold", color=INK)
        white_tag(ax, (xl + xr) / 2 + 0.17, yc + off * 0.8, "$p$ = 1" if absent else f"$p$ = {sci(p)}",
                  size=6.8, color=GRAY if absent else INK)
    account(ax, 0, xl, yc, h=0.4); account(ax, 1, xr, yc, h=0.4)
    chevron(ax, (xl + xr) / 2, ycard + ch + 0.15, h=0.3, angle=-90)
    vals = [p for _, p in ps]
    res = {"MIN": min(vals), "PRODUCT": np.prod(vals)}
    x0 = 0.03
    for k, r in enumerate(RULE_ORDER):
        card(ax, x0 + k * (cw + 0.05), ycard, cw, ch, PAIR_NAMES[r], f"$p$ = {sci(res[r])}", METHOD_TINT, METHOD_COLOR)

    # ---------------------------------------------------------- b: MIN and PRODUCT account values
    xb = 2.42
    panel_letter(ax, xb, top, "b", "Account level: across partners")
    xf, xp = xb + 0.32, xb + 1.85
    partners = [(1, 1e-4, 0.5), (2, 0.01, 0.0), (3, 0.5, -0.5)]
    for i, P, off in partners:
        link(ax, (xf, yc), (xp, yc + off), lw=lw_of(P), shrink=(0.24, 0.2))
        white_tag(ax, xf + 0.62 * (xp - xf), yc + 0.62 * off, f"$p$ = {sci(P)}", size=6.8)
        account(ax, i, xp, yc + off, h=0.32)
    account(ax, 0, xf, yc, h=0.4)
    label(ax, xf, yc - 0.33, "account", size=6.2, color=GRAY)
    label(ax, xp, yc - 0.82, "partners", size=6.2, color=GRAY)
    chevron(ax, xb + 1.12, ycard + ch + 0.15, h=0.3, angle=-90)
    Ps = [P for _, P, _ in partners]
    res = {"MIN": min(Ps), "PRODUCT": np.prod(Ps)}
    for k, r in enumerate(RULE_ORDER):
        card(ax, xb + k * (cw + 0.05), ycard, cw, ch, ACCOUNT_NAMES[r], f"$P$ = {sci(res[r])}", METHOD_TINT, METHOD_COLOR)

    # ---------------------------------------------------------- c: DEGREE and EIGENVECTOR account scores
    xc = 4.84
    panel_letter(ax, xc, top, "c", "Account level: retained links")
    nodes = {0: (xc + 0.95, yc + 0.02), 1: (xc + 1.75, yc + 0.5), 2: (xc + 1.85, yc - 0.3), 3: (xc + 0.3, yc - 0.52),
             4: (xc + 0.2, yc + 0.48), 5: (xc + 1.05, yc - 0.62), 6: (xc + 1.0, yc + 0.62)}
    colors = {0: ACCOUNTS[0], 1: ACCOUNTS[1], 2: ACCOUNTS[2], 3: ACCOUNTS[3], 4: EXTRA[0], 5: EXTRA[1], 6: EXTRA[2]}
    kinds = {0: "a", 1: "b", 2: "b", 3: "a", 4: "a", 5: "b", 6: "a"}
    kept = [(0, 1), (0, 2), (0, 6), (1, 2), (1, 6), (3, 5)]
    dropped = [(0, 3), (0, 4), (4, 6), (2, 5), (0, 5), (3, 4)]
    for a, b in dropped:
        link(ax, nodes[a], nodes[b], lw=0.5, color=LIGHT, shrink=(0.17, 0.17), ls=(0, (2, 2)))
    for a, b in kept:
        link(ax, nodes[a], nodes[b], lw=1.5, color=EDGE, shrink=(0.17, 0.17))
    for i, (x, y) in nodes.items():
        person(ax, x, y, h=0.36 if i == 0 else 0.27, color=colors[i], kind=kinds[i])
    link(ax, (xc + 0.05, yc - 0.9), (xc + 0.3, yc - 0.9), lw=1.5, color=EDGE)
    label(ax, xc + 0.35, yc - 0.9, "kept", size=6.2, color=GRAY, ha="left")
    link(ax, (xc + 1.1, yc - 0.9), (xc + 1.35, yc - 0.9), lw=0.5, color=LIGHT, ls=(0, (2, 2)))
    label(ax, xc + 1.4, yc - 0.9, "removed", size=6.2, color=GRAY, ha="left")
    chevron(ax, xc + 1.06, ycard + ch + 0.15, h=0.3, angle=-90)
    # eigenvector centrality of the purple account in the kept network
    A = np.zeros((7, 7))
    for a, b in kept:
        A[a, b] = A[b, a] = 1
    w, v = np.linalg.eigh(A)
    c = np.abs(v[:, -1]); c /= c.max()
    cw2 = 1.035
    card(ax, xc, ycard, cw2, ch, ACCOUNT_NAMES["DEGREE"], f"$S$ = {int(A[0].sum())}", METHOD_TINT, METHOD_COLOR)
    card(ax, xc + cw2 + 0.05, ycard, cw2, ch, ACCOUNT_NAMES["CENTRALITY"], f"$S$ = {c[0]:.2f}", METHOD_TINT, METHOD_COLOR)

    # ---------------------------------------------------------- d: the eight main variants
    yt = ycard - 0.36
    panel_letter(ax, 0.05, yt, "d", "Strategies for aggregation and account scoring")
    gx, gy = 0.78, 0.1
    chei, gap, cwid = 0.30, 0.06, 1.4
    ghead = gy + len(RULE_ORDER) * (chei + gap) + 0.16
    for j, method in enumerate(ACCOUNT_ORDER):
        cx = gx + j * (cwid + 0.10)
        label(ax, cx + cwid / 2, ghead, ACCOUNT_NAMES[method], size=7, weight="bold", color=METHOD_COLOR)
        link(ax, (cx, ghead - 0.1), (cx + cwid, ghead - 0.1), lw=0.8, color=METHOD_COLOR)
        for i, r in enumerate(RULE_ORDER):
            cy = gy + (len(RULE_ORDER) - 1 - i) * (chei + gap)
            panel(ax, cx, cy, cwid, chei, METHOD_TINT, r=0.04)
            label(ax, cx + cwid / 2, cy + chei / 2, variant_name(r, method), size=5.8, color=METHOD_COLOR)
    for i, r in enumerate(RULE_ORDER):
        cy = gy + (len(RULE_ORDER) - 1 - i) * (chei + gap)
        label(ax, gx - 0.1, cy + chei / 2, PAIR_NAMES[r], size=7, weight="bold", color=METHOD_COLOR, ha="right")
    return fig


if __name__ == "__main__":
    save(build(), "fig5_aggregation")
