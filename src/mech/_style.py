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

# Display-only rename: LAS is called CAA in the paper. Internal keys, dict/JSON
# schema, filenames, and Python identifiers everywhere else stay "LAS" -- this
# touches only what actually gets rendered as text (legend/axis labels, LaTeX
# table headers/captions).
DISP = {"LAS": "CAA"}


def disp(key):
    return DISP.get(key, key)


# Same per-method math symbol as the paper's tables (tables/make_tables.py's
# METHOD_SYMBOL) -- just the bare TeX here, no \boldsymbol/\textcolor wrapper,
# since standalone_legend applies its own bold + the line's own colour
# instead. "Instructed" is bounds.py's own name for the same condition the
# rest of the paper calls "Prompted" (just asking, no steering), so it gets
# the same pi symbol. Baseline isn't a steering method, so it gets none.
METHOD_SYMBOL = {"Prompted": r"\pi", "Instructed": r"\pi", "CAA": r"\gamma", "CLAS": r"\nu(x)"}


def _symbol_tex(label):
    tex = METHOD_SYMBOL.get(label)
    return None if tex is None else f"$\\mathbf{{{tex}}}$"


# Figures are laid out side by side in a paper figure, so they're kept small
# and title-less by convention: the figure's place in that layout (and its
# filename, when a multi-panel plot is split into one file per panel) carries
# what a title would have said.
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
    """A tiny standalone figure holding only a legend, one row -- its own
    file rather than stacked below (or overlapping) a plot, so it can be
    placed anywhere independently in a LaTeX layout. `handles`/`labels`:
    typically `ax.get_legend_handles_labels()` from a plot that has the
    right lines/colours but never called `ax.legend()` itself.

    Any label that names a steering method (Prompted/CAA/CLAS, see
    METHOD_SYMBOL above) gets that method's math symbol appended in the
    line's own colour, matching the paper's tables (name in black, symbol
    coloured) -- mathtext has no \\color command, so this builds the row
    from offsetbox parts (like standalone_legend_rows below) rather than
    matplotlib's own fig.legend() whenever at least one entry needs it."""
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
        # "baseline" (not "center") -- centering by bounding-box would shift
        # the line swatch up/down per entry depending on whether that
        # entry's symbol has a descender (nu(x) vs. pi), since align="center"
        # centers on the tallest sibling's full box, not the shared text
        # baseline every entry actually sits on.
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
    """A tiny standalone figure holding a legend laid out as explicit rows --
    e.g. row 1 = every language, row 2 = every behaviour -- rather than
    matplotlib's own multi-column legend, which flows entries into a
    rectangular grid and can't respect a semantic row boundary between two
    groups of different size (9 languages vs. 14 behaviours). Each row wraps
    to its own line only if it doesn't fit in one; entries within a row keep
    their group together.

    rows: list of rows, each row a list of (color, linestyle, label) --
    line-style swatches (not filled boxes), to match a line-plot legend."""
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
    """Write the figure as PDF. If MECH_PREVIEW_DIR is set, also drop a PNG copy
    there (for eyeballing only -- the deliverables stay PDF-only)."""
    path = path.rsplit(".", 1)[0] + ".pdf"
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    prev = os.environ.get("MECH_PREVIEW_DIR")
    if prev:
        Path(prev).mkdir(parents=True, exist_ok=True)
        fig.savefig(f"{prev}/{Path(path).stem}.png", dpi=200)
    print("wrote", path)
