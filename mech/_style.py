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


def setup():
    plt.rcParams.update({
        "font.size": 13,
        "axes.titlesize": 14,
        "axes.labelsize": 13,
        "xtick.labelsize": 11,
        "ytick.labelsize": 11,
        "legend.fontsize": 11,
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
