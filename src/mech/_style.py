"""ACL-style small figures: little plots, big text, few elements."""
from __future__ import annotations

import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# colourblind-safe
C = ["#0173B2", "#DE8F05", "#029E73", "#CC78BC", "#949494", "#D55E00"]

# shared, capitalized panel labels for the two token phases every trace splits on
PHASE_LABEL = {"prompt": "Prompt tokens", "gen": "Generated tokens"}

DISP = {"LAS": "CAA"}


def disp(key):
    return DISP.get(key, key)


METHOD_SYMBOL = {"Prompted": r"\pi", "Instructed": r"\pi", "CAA": r"\gamma", "CLAS": r"\nu(x)"}


def _symbol_tex(label):
    tex = METHOD_SYMBOL.get(label)
    return None if tex is None else f"$\\mathbf{{{tex}}}$"


SMALL = (2.6, 2.4)


def setup():
    plt.rcParams.update({
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.labelsize": 10,
        "xtick.labelsize": 9,
        "ytick.labelsize": 9,
        "legend.fontsize": 9,
        # full box border (all four spines) rather than the open ACL look
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.spines.left": True,
        "axes.spines.bottom": True,
        "axes.linewidth": 0.8,
        "lines.linewidth": 2.4,
        "legend.frameon": False,
        "figure.constrained_layout.use": True,
        "pdf.fonttype": 42,
        "savefig.bbox": "tight",
        "savefig.pad_inches": 0.02,
    })


def standalone_legend(path, handles, labels, ncol=None):
    """A tiny standalone figure holding only a legend, one row."""
    if not any(_symbol_tex(l) for l in labels):
        fig = plt.figure(figsize=(0.1, 0.1))
        fig.legend(handles, labels, loc="center", ncol=ncol or len(labels), frameon=False)
        save(fig, path)
        return

    from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea
    from matplotlib.lines import Line2D

    entries = []
    for h, lbl in zip(handles, labels):
        col = h.get_color() if hasattr(h, "get_color") else "black"
        ls = h.get_linestyle() if hasattr(h, "get_linestyle") else "-"
        swatch = DrawingArea(16, 8, 0, 4)
        swatch.add_artist(Line2D([0, 16], [4, 4], color=col, lw=1.8, linestyle=ls))
        sym = _symbol_tex(lbl)
        name = TextArea(f"{lbl} " if sym else lbl, textprops=dict(color="black", fontsize=9))
        parts = [swatch, name] + ([TextArea(sym, textprops=dict(color=col, fontsize=9))] if sym else [])
        entries.append(HPacker(children=parts, align="baseline", pad=0, sep=3))
    row = HPacker(children=entries, align="center", pad=0, sep=10)

    fig = plt.figure(figsize=(0.1, 0.1))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    box = AnchoredOffsetbox(loc="center", child=row, frameon=False, pad=0, borderpad=0,
                            bbox_to_anchor=(0.5, 0.5), bbox_transform=ax.transAxes)
    ax.add_artist(box)
    save(fig, path)


def standalone_legend_rows(path, rows, fontsize=8):
    """A tiny standalone figure holding a legend laid out as explicit rows."""
    from matplotlib.offsetbox import AnchoredOffsetbox, DrawingArea, HPacker, TextArea, VPacker
    from matplotlib.lines import Line2D

    row_boxes = []
    for row in rows:
        entries = []
        for color, ls, label in row:
            swatch = DrawingArea(16, 8, 0, 4)
            swatch.add_artist(Line2D([0, 16], [4, 4], color=color, lw=1.8, linestyle=ls))
            text = TextArea(label, textprops=dict(fontsize=fontsize))
            entries.append(HPacker(children=[swatch, text], align="center", pad=0, sep=3))
        row_boxes.append(HPacker(children=entries, align="center", pad=0, sep=10))
    col = VPacker(children=row_boxes, align="center", pad=2, sep=4)

    fig = plt.figure(figsize=(0.1, 0.1))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.axis("off")
    box = AnchoredOffsetbox(loc="center", child=col, frameon=False, pad=0, borderpad=0,
                            bbox_to_anchor=(0.5, 0.5), bbox_transform=ax.transAxes)
    ax.add_artist(box)
    save(fig, path)


def outpath(run_dir, exp, name):
    """runs/<model>/mech/<exp>/<name>.pdf -- one subfolder per experiment."""
    return f"{run_dir}/mech/{exp}/{name}.pdf"


def save(fig, path):
    """Write the figure as PDF."""
    path = path.rsplit(".", 1)[0] + ".pdf"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    prev = os.environ.get("MECH_PREVIEW_DIR")
    if prev:
        Path(prev).mkdir(parents=True, exist_ok=True)
        fig.savefig(f"{prev}/{Path(path).stem}.png", dpi=200)
    print("wrote", path)
