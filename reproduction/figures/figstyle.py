"""Shared style, icons and exporters for all paper figures.

Use sequential light-to-dark colormaps for magnitudes (AUC, AP, counts, p-values).
Reserve diverging colormaps for signed differences around a meaningful reference.
Method and class colors are categorical encodings, not diverging scales.

Every figure is exported as
  figures/<name>.pdf            vector, fonts embedded (used by LaTeX)
  figures/<name>.svg            vector, live text in Arial (edit in Illustrator)
  figures/outlined/<name>.pdf   vector, text converted to curves (opens anywhere)
  figures/preview/<name>.png    raster preview only
"""
from pathlib import Path
import os
import shutil
import re
import subprocess

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.path import Path as MPath
from matplotlib.patches import PathPatch, FancyBboxPatch, Circle, Polygon, FancyArrowPatch
from matplotlib.transforms import Affine2D

REPRODUCTION = Path(__file__).resolve().parents[1]
FIGDIR = Path(os.environ.get("COORDINATIONZ_FIGURE_DIR", REPRODUCTION / "rendered"))
RESULTS = Path(os.environ.get("COORDINATIONZ_FIGURE_INPUTS", REPRODUCTION / "inputs"))

# ---------------------------------------------------------------- palette
INK = "#3F454D"        # main text
GRAY = "#6B727B"       # secondary text
LIGHT = "#A9AFB6"      # axes, light strokes
GRID = "#E6E8EB"
EDGE = "#555657"       # network edges (slides)
# accounts (slides)
PURPLE = "#7B5EA7"
TEAL = "#47968C"
AMBER = "#F1AF5D"
CORAL = "#D86247"
ACCOUNTS = [PURPLE, TEAL, AMBER, CORAL]
# items (slides)
BROWN = "#4E2A13"
INDIGO = "#555283"
ROSE = "#D08C8C"
SAGE = "#A9D08E"
ITEMS = [BROWN, INDIGO, ROSE, SAGE]
# accents
CHEVRON = "#EFA35F"
CHEVRON_SHADOW = "#F6DDB8"
GREEN = "#3B7A45"      # similarity (slides)
GREEN_LIGHT = "#B9D7A8"
WINE = "#7A2E45"       # observed value / p-value marker (slides)
SHUFFLE_RED = "#D8343A"
PANEL_NULL = "#E4EDEC"   # "Shuffled networks" panel
PANEL_OBS = "#EFECE2"    # "Original network" panel
PANEL_GRAY = "#F3F4F6"
TITLE_NULL = "#2F6B4F"
TITLE_OBS = "#7A4B2A"
# classes (network slides)
IO = "#F07F1B"
CONTROL = "#2F7FC1"
# indicators
INDICATOR_COLORS = {"coretweet": "#555283", "cohashtag": "#8A5A2B", "courl": "#B5566B", "coword": "#5E8C4A"}
# indicator sets
FOUR = PURPLE
THREE = TEAL

FONT = "Liberation Sans"   # metric-compatible with Arial; SVG text is tagged Arial

plt.rcParams.update({
    "font.family": FONT, "font.size": 7.5,
    "svg.fonttype": "none", "pdf.fonttype": 42,
    "mathtext.fontset": "custom", "mathtext.rm": FONT,
    "mathtext.it": FONT + ":italic", "mathtext.bf": FONT + ":bold",
    "mathtext.cal": FONT + ":italic", "mathtext.sf": FONT, "mathtext.tt": "Liberation Mono",
    "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": LIGHT,
    "xtick.color": GRAY, "ytick.color": GRAY, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.labelsize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "legend.frameon": False,
    "lines.linewidth": 1.2, "patch.linewidth": 0.6,
    "figure.dpi": 150, "savefig.dpi": 300,
    "path.simplify": False, "svg.hashsalt": "coordination",
})

FULL = 7.0     # full text width (in)
COL = 3.36     # column width (in)

# ---------------------------------------------------------------- icon paths
_PERSON_A = "M 1238.441406 516.257812 C 1243.296875 505.984375 1273.402344 492.28125 1286.191406 486.6875 C 1291.300781 484.453125 1296.007812 482.125 1299.839844 479.707031 L 1299.839844 476.558594 C 1299.839844 474.25 1301.726562 472.359375 1304.035156 472.359375 L 1308.070312 472.359375 C 1308.898438 471.027344 1309.367188 469.675781 1309.367188 468.308594 C 1309.367188 461.714844 1299.558594 453.570312 1297.382812 449.125 C 1295.878906 446.0625 1293.324219 440.476562 1291.03125 434.753906 C 1287.703125 433.183594 1284.683594 429.785156 1283.097656 425.277344 C 1281.210938 419.902344 1281.898438 414.484375 1284.453125 411.175781 C 1285.296875 402.351562 1288.527344 391.527344 1289.527344 388.90625 C 1290.988281 385.078125 1295.710938 380.730469 1298.574219 378.339844 C 1301.648438 375.777344 1309.496094 375.753906 1313.539062 375.753906 C 1315.804688 375.753906 1320.253906 372.398438 1326.128906 372.398438 C 1330.808594 372.398438 1335.710938 371.417969 1340.472656 374.078125 C 1346.746094 377.585938 1349.082031 375.429688 1353.625 379.824219 C 1355.988281 382.113281 1358.085938 388.515625 1358.90625 392.050781 C 1359.058594 392.691406 1363.71875 401.253906 1363.75 401.855469 C 1363.839844 403.640625 1363.890625 407.6875 1363.394531 411.683594 C 1365.652344 415.023438 1366.210938 420.160156 1364.410156 425.277344 C 1362.824219 429.785156 1359.804688 433.183594 1356.476562 434.753906 C 1354.183594 440.476562 1351.628906 446.0625 1350.128906 449.125 C 1347.949219 453.570312 1338.140625 461.714844 1338.140625 468.308594 C 1338.140625 469.675781 1338.609375 471.027344 1339.433594 472.359375 L 1343.472656 472.359375 C 1345.777344 472.359375 1347.667969 474.25 1347.667969 476.558594 L 1347.667969 479.707031 C 1351.5 482.125 1356.210938 484.453125 1361.316406 486.6875 C 1374.101562 492.28125 1404.210938 505.984375 1409.066406 516.257812 C 1410.707031 519.730469 1414.863281 537.835938 1414.863281 537.835938 L 1232.644531 537.835938 C 1232.644531 537.835938 1236.800781 519.730469 1238.441406 516.257812 Z"
_PERSON_B = "M 564.558594 517.460938 C 569.414062 507.183594 594.226562 493.484375 607.011719 487.890625 C 612.117188 485.65625 616.828125 483.324219 620.660156 480.910156 L 620.660156 477.28125 C 620.660156 474.972656 622.550781 473.082031 624.859375 473.082031 L 629.1875 473.082031 C 629.835938 471.90625 630.191406 470.714844 630.191406 469.507812 C 630.191406 462.917969 620.382812 454.769531 618.199219 450.328125 C 617.6875 449.277344 617.042969 447.914062 616.332031 446.367188 C 616.207031 449.335938 616.382812 452.257812 616.945312 454.691406 C 618.050781 459.480469 623.476562 461.832031 623.476562 461.832031 C 623.476562 461.832031 617.128906 461.230469 614.140625 456.273438 C 611.707031 452.242188 610.0625 449.644531 608.96875 447.191406 C 608.566406 451.40625 608.699219 455.726562 609.480469 459.1875 C 610.703125 464.578125 614.671875 469.550781 614.671875 469.550781 C 614.671875 469.550781 609.683594 466.546875 606.378906 460.964844 C 599.132812 448.71875 598.167969 448.226562 598.664062 430.871094 C 599.316406 407.828125 612.964844 377.617188 623.101562 373.519531 C 632.722656 369.628906 643.421875 370.960938 651.46875 372.949219 C 656.539062 372.621094 661.9375 373.046875 667.011719 375.058594 C 676.203125 378.707031 688.582031 405.601562 689.175781 426.113281 C 689.621094 441.5625 688.75 442.003906 682.175781 452.90625 C 679.179688 457.875 674.65625 460.550781 674.65625 460.550781 C 674.65625 460.550781 678.257812 456.121094 679.363281 451.324219 C 679.628906 450.175781 679.78125 448.898438 679.890625 447.578125 C 679.085938 448.96875 678.082031 450.597656 676.824219 452.679688 C 673.828125 457.648438 667.558594 459.683594 667.558594 459.683594 C 667.558594 459.683594 672.113281 455.945312 673.21875 451.148438 C 673.714844 448.992188 673.863281 446.632812 673.773438 444.257812 C 672.683594 446.699219 671.6875 448.824219 670.949219 450.328125 C 668.769531 454.769531 658.960938 462.917969 658.960938 469.507812 C 658.960938 470.714844 659.316406 471.90625 659.960938 473.082031 L 664.292969 473.082031 C 666.601562 473.082031 668.488281 474.972656 668.488281 477.28125 L 668.488281 480.910156 C 672.320312 483.324219 677.03125 485.65625 682.136719 487.890625 C 694.925781 493.484375 719.738281 507.183594 724.59375 517.460938 C 726.234375 520.933594 730.386719 539.039062 730.386719 539.039062 L 558.761719 539.039062 C 558.761719 539.039062 562.914062 520.933594 564.558594 517.460938 Z"


def _parse(d):
    """Absolute M/L/C/Z SVG path -> unit-height matplotlib Path centred on x, base at y=0."""
    tok = re.findall(r"[MLCZ]|-?\d+\.?\d*", d)
    verts, codes, i = [], [], 0
    while i < len(tok):
        t = tok[i]
        if t == "M":
            verts.append((float(tok[i+1]), float(tok[i+2]))); codes.append(MPath.MOVETO); i += 3
        elif t == "L":
            verts.append((float(tok[i+1]), float(tok[i+2]))); codes.append(MPath.LINETO); i += 3
        elif t == "C":
            for k in range(3):
                verts.append((float(tok[i+1+2*k]), float(tok[i+2+2*k]))); codes.append(MPath.CURVE4)
            i += 7
        elif t == "Z":
            verts.append(verts[0]); codes.append(MPath.CLOSEPOLY); i += 1
        else:  # implicit repeat of previous command (not present in our paths)
            raise ValueError(t)
    v = np.array(verts)
    x0, x1, y0, y1 = v[:, 0].min(), v[:, 0].max(), v[:, 1].min(), v[:, 1].max()
    h = y1 - y0
    v = np.c_[(v[:, 0] - (x0 + x1) / 2) / h, (y1 - v[:, 1]) / h]   # flip y, base at 0
    return MPath(v, codes)


PERSON = {"a": _parse(_PERSON_A), "b": _parse(_PERSON_B)}
PERSON_KIND = ["a", "b", "b", "a"]      # purple, teal, amber, coral as in the slides


# ---------------------------------------------------------------- canvas
def canvas(width, height):
    """Figure with one axes whose data units are inches (origin bottom-left)."""
    fig = plt.figure(figsize=(width, height))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, width); ax.set_ylim(0, height)
    ax.set_aspect("equal"); ax.axis("off")
    return fig, ax


def person(ax, x, y, h=0.36, color=PURPLE, kind="a", z=5, alpha=1.0, gid=None):
    """Silhouette centred at (x, y); h is its height in data units."""
    tr = Affine2D().scale(h).translate(x, y - h / 2) + ax.transData
    p = PathPatch(PERSON[kind], facecolor=color, edgecolor="none", transform=tr, zorder=z, alpha=alpha)
    if gid:
        p.set_gid(gid)
    ax.add_patch(p)
    return p


def account(ax, i, x, y, h=0.36, **kw):
    """One of the four example accounts (0 purple, 1 teal, 2 amber, 3 coral)."""
    return person(ax, x, y, h, ACCOUNTS[i], PERSON_KIND[i], **kw)


def glyph(ax, x, y, text="#", color=BROWN, size=13, z=5, **kw):
    """Item symbol (#, RT, www, Aa) drawn as bold text."""
    return ax.text(x, y, text, color=color, fontsize=size, fontweight="bold",
                   ha="center", va="center_baseline", zorder=z, **kw)


def link(ax, p, q, lw=0.8, color=EDGE, z=2, shrink=(0, 0), **kw):
    """Straight line between points, optionally shortened (data units) at each end."""
    p, q = np.asarray(p, float), np.asarray(q, float)
    d = q - p; n = np.hypot(*d)
    if n > 0:
        u = d / n; p = p + u * shrink[0]; q = q - u * shrink[1]
    kw.setdefault("solid_capstyle", "round")
    return ax.plot([p[0], q[0]], [p[1], q[1]], color=color, lw=lw, zorder=z, **kw)[0]


def chevron(ax, x, y, h=0.5, color=CHEVRON, shadow=CHEVRON_SHADOW, z=4, angle=0):
    """Slide-style '>' transition marker centred at (x, y)."""
    w, t = 0.30 * h, 0.07 * h
    def poly(dx):
        pts = np.array([(-w/2, h/2), (-w/2 + t, h/2), (w/2, 0), (-w/2 + t, -h/2), (-w/2, -h/2), (w/2 - t, 0)])
        pts[:, 0] += dx
        return pts
    out = []
    for dx, c, zz in ((t * 0.95, shadow, z - 0.1), (0, color, z)):
        pts = poly(dx)
        if angle:
            a = np.deg2rad(angle); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
            pts = pts @ R.T
        pg = Polygon(pts + [x, y], closed=True, facecolor=c, edgecolor="none", zorder=zz)
        ax.add_patch(pg); out.append(pg)
    return out


def panel(ax, x, y, w, h, color=PANEL_GRAY, r=0.09, z=0, edge="none", lw=0.6):
    p = FancyBboxPatch((x + r, y + r), w - 2 * r, h - 2 * r, boxstyle=f"round,pad={r},rounding_size={r}",
                       facecolor=color, edgecolor=edge, linewidth=lw, zorder=z)
    ax.add_patch(p)
    return p


def badge(ax, x, y, text, color=INK, r=0.085, size=7, z=8):
    ax.add_patch(Circle((x, y), r, facecolor=color, edgecolor="none", zorder=z))
    ax.text(x, y, str(text), color="white", fontsize=size, fontweight="bold",
            ha="center", va="center_baseline", zorder=z + 1)


def arrow(ax, p, q, color=GRAY, lw=0.8, head=5, z=3, style="-|>", rad=0.0, **kw):
    a = FancyArrowPatch(p, q, arrowstyle=style, mutation_scale=head, color=color, lw=lw, zorder=z,
                        shrinkA=0, shrinkB=0, connectionstyle=f"arc3,rad={rad}", **kw)
    ax.add_patch(a)
    return a


def label(ax, x, y, text, size=7.5, color=INK, weight="normal", ha="center", va="center", z=9, **kw):
    return ax.text(x, y, text, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, zorder=z, **kw)


def panel_letter(ax_or_fig, x, y, letter, title=None, size=9):
    """Parenthesized lower-case panel letter with optional title (figure or axes coords in inches for canvas)."""
    t = ax_or_fig.text(x, y, f"({letter})", fontsize=size, fontweight="bold", color=INK, ha="left", va="baseline", zorder=10)
    if title:
        ax_or_fig.text(x + 0.23, y, title, fontsize=size - 1, fontweight="bold", color=INK,
                       ha="left", va="baseline", zorder=10)
    return t


def axes_letter(ax, letter, title=None, dx=-0.02, dy=1.06, size=9):
    """Panel letter for a data axes, in axes coordinates."""
    ax.text(dx, dy, f"({letter})", transform=ax.transAxes, fontsize=size, fontweight="bold", color=INK,
            ha="right", va="baseline")
    if title:
        ax.text(dx + 0.03, dy, title, transform=ax.transAxes, fontsize=size - 1, fontweight="bold",
                color=INK, ha="left", va="baseline")


# ---------------------------------------------------------------- export
def _illustrator_svg(path):
    """Make matplotlib SVG friendlier to Illustrator.

    Text is tagged Arial (Liberation Sans has the same metrics), XML comments
    are dropped, and the CSS rule that sets default line joins is replaced by
    plain attributes on the top group, which every editor understands.
    """
    s = path.read_text()
    s = s.replace("'Liberation Sans'", "Arial").replace("Liberation Sans", "Arial")
    s = s.replace("'Liberation Mono'", "Courier").replace("'DejaVu Sans'", "Arial")
    s = re.sub(r"<!--.*?-->\n?", "", s, flags=re.S)
    s = s.replace("font-weight: 700", "font-weight: bold")
    s = re.sub(r"\s*<style type=\"text/css\">.*?</style>\n?", "\n", s, flags=re.S)
    s = s.replace('<g id="figure_1">', '<g id="figure_1" stroke-linejoin="round" stroke-linecap="butt">', 1)
    path.write_text(s)


def _editable(fig):
    """Remove clipping, so that vector editors do not wrap every element in a
    clipping group.  Figure scripts keep all marks inside their axes."""
    for artist in fig.findobj():
        if hasattr(artist, "set_clip_on"):
            artist.set_clip_on(False)


def save(fig, name, preview_dpi=200):
    FIGDIR.mkdir(parents=True, exist_ok=True)
    (FIGDIR / "preview").mkdir(exist_ok=True)
    _editable(fig)
    pdf, svg = FIGDIR / f"{name}.pdf", FIGDIR / f"{name}.svg"
    meta = {"Creator": "coordinationz paper figures", "CreationDate": None, "ModDate": None}
    fig.savefig(FIGDIR / "preview" / f"{name}.png", dpi=preview_dpi, facecolor="white")
    fig.savefig(pdf, metadata=meta, transparent=True)
    fig.savefig(svg, metadata={"Date": None}, transparent=True)
    _illustrator_svg(svg)
    if ghostscript := shutil.which("gs"):
        (FIGDIR / "outlined").mkdir(exist_ok=True)
        subprocess.run([ghostscript, "-q", "-o", str(FIGDIR / "outlined" / f"{name}.pdf"),
                        "-dNoOutputFonts", "-sDEVICE=pdfwrite", str(pdf)], check=True)
    plt.close(fig)
    print("saved", name)


def flow_text(ax, x, y, pieces, size=7.5, **kw):
    """Place text pieces left to right; each piece is (text, dict of text kwargs). Returns extents."""
    fig = ax.figure
    r = fig.canvas.get_renderer()
    spans = []
    for text, style in pieces:
        t = ax.text(x, y, text, **{**dict(fontsize=size, ha="left", va="baseline", zorder=9), **kw, **style})
        w = t.get_window_extent(r).width / fig.dpi
        spans.append((x, x + w))
        x += w
    return spans


def vector_colorbar(fig, mappable, cax, label_text, **kw):
    """Colour bar drawn as vector patches (matplotlib rasterises it by default)."""
    bar = fig.colorbar(mappable, cax=cax, **kw)
    bar.solids.set_rasterized(False)
    bar.solids.set_edgecolor("face")
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=1.5, labelsize=6, pad=1.5)
    bar.set_label(label_text, fontsize=6.5, labelpad=1)
    return bar
