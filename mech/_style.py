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
    right lines/colours but never called `ax.legend()` itself."""
    fig = plt.figure(figsize=(0.1, 0.1))
    fig.legend(handles, labels, loc="center", ncol=ncol or len(labels), frameon=False)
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
