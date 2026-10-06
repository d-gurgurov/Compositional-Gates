"""Experiment 2 analysis: how does the learned coefficient adapt?

Consumes the alpha tensors dumped by `evaluate.py --record_alphas`. Each recorded
chunk with T>1 comes from the prompt forward pass; chunks with T==1 are single
generated tokens, so the two phases can be separated by shape.

Figure defaults target ACL camera-ready: Times-like serif, 8-9pt type, single
column (3.15in) or double (6.3in), vector PDF with embedded fonts.
"""
from __future__ import annotations

import argparse
import csv
import pathlib

import numpy as np
import torch

# ACL column widths in inches
WIDTHS = {"single": 3.15, "double": 6.3}

RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman No9 L", "Liberation Serif", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.titlesize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
    "axes.linewidth": 0.6,
    "lines.linewidth": 1.2,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.linewidth": 0.4,
    "grid.alpha": 0.25,
    "legend.frameon": False,
    "legend.handlelength": 1.5,
    "legend.columnspacing": 1.2,
    "legend.borderaxespad": 0.2,
    "savefig.bbox": "tight",
    "savefig.pad_inches": 0.01,
    "pdf.fonttype": 42,  # embed as TrueType, not Type-3 (ACL requirement)
    "ps.fonttype": 42,
}
# colourblind-safe, and distinguishable in greyscale via the dash patterns
COLORS = ["#0173B2", "#DE8F05", "#029E73", "#CC78BC", "#949494"]
DASHES = [(None, None), (4, 1.5), (1.5, 1.5), (5, 1.5, 1, 1.5), (3, 1, 1, 1)]
PHASE_LABEL = {"prompt": "prompt tokens", "gen": "generated tokens"}


def _alpha(chunk):
    """Records used to be bare alpha tensors; they are now dicts."""
    return chunk["alpha"] if isinstance(chunk, dict) else chunk


def load_alphas(path):
    raw = torch.load(path)
    out = {}
    for layer, chunks in raw.items():
        chunks = [_alpha(c) for c in chunks]
        prompt = [c.flatten() for c in chunks if c.shape[-1] > 1]
        gen = [c.flatten() for c in chunks if c.shape[-1] == 1]
        out[int(layer)] = {
            "prompt": torch.cat(prompt).numpy() if prompt else np.array([]),
            "gen": torch.cat(gen).numpy() if gen else np.array([]),
        }
    return dict(sorted(out.items()))


def summarize(alphas):
    rows = []
    for layer, d in alphas.items():
        row = {"layer": layer}
        for phase, v in d.items():
            if len(v) == 0:
                continue
            row |= {
                f"{phase}_mean": float(v.mean()),
                f"{phase}_std": float(v.std()),
                f"{phase}_p05": float(np.percentile(v, 5)),
                f"{phase}_p50": float(np.percentile(v, 50)),
                f"{phase}_p95": float(np.percentile(v, 95)),
                f"{phase}_frac_neg": float((v < 0).mean()),
            }
        rows.append(row)
    return rows


def _band(alphas, phase):
    layers = list(alphas)
    stat = lambda f: [f(alphas[l][phase]) if len(alphas[l][phase]) else np.nan for l in layers]
    return (layers, stat(np.mean), stat(lambda v: np.percentile(v, 5)),
            stat(lambda v: np.percentile(v, 95)))


def plot(runs, out_path, phases=("prompt", "gen"), width="single", panel_height=1.55):
    import matplotlib as mpl
    import matplotlib.pyplot as plt

    mpl.rcParams.update(RC)
    w = WIDTHS.get(width, None) or float(width)
    stacked = w < WIDTHS["double"] and len(phases) > 1  # too narrow for side-by-side

    if stacked:
        fig, axes = plt.subplots(len(phases), 1, figsize=(w, panel_height * len(phases)),
                                 sharex=True, sharey=True)
    else:
        fig, axes = plt.subplots(1, len(phases), figsize=(w, panel_height + 0.35),
                                 sharey=True)
    axes = np.atleast_1d(axes)

    for ax, phase in zip(axes, phases):
        ax.axhline(0, color="0.6", lw=0.5, zorder=1)
        for i, (name, alphas) in enumerate(runs.items()):
            layers, mean, lo, hi = _band(alphas, phase)
            c, dash = COLORS[i % len(COLORS)], DASHES[i % len(DASHES)]
            ax.plot(layers, mean, color=c, dashes=dash, label=name, zorder=3)
            ax.fill_between(layers, lo, hi, color=c, alpha=0.13, lw=0, zorder=2)
        ax.set_title(PHASE_LABEL.get(phase, phase), pad=3)
        ax.margins(x=0.01)

    ylab = r"$\alpha_{\ell,t}$"
    if stacked:
        axes[-1].set_xlabel("layer")
        fig.supylabel(ylab, fontsize=9, x=0.005)
    else:
        for ax in axes:
            ax.set_xlabel("layer")
        axes[0].set_ylabel(ylab)

    if len(runs) > 1:
        axes[0].legend(loc="best", ncol=min(len(runs), 2), handletextpad=0.5)
    fig.tight_layout(pad=0.25, h_pad=0.6, w_pad=0.6)
    fig.savefig(out_path)
    plt.close(fig)
    print("wrote", out_path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+", help="name=path/to/alphas.pt")
    p.add_argument("--csv", default="runs/figures/alpha_stats.csv")
    p.add_argument("--fig", default="runs/figures/alpha_by_layer.pdf",
                   help="suffix sets the format")
    p.add_argument("--exclude", default="las",
                   help="comma-separated run names (exact) to keep out of the figure; "
                        "constant-alpha LAS is a flat line that squashes the CLAS range. "
                        "Excluded runs still appear in the CSV.")
    p.add_argument("--phase", default="both", choices=["prompt", "gen", "both"])
    p.add_argument("--width", default="single",
                   help="single (3.15in), double (6.3in), or a number of inches")
    p.add_argument("--panel_height", type=float, default=1.55)
    a = p.parse_args()

    runs, rows = {}, []
    for spec in a.runs:
        name, path = spec.split("=", 1) if "=" in spec else (spec, spec)
        runs[name] = load_alphas(path)
        rows += [{"run": name, **r} for r in summarize(runs[name])]

    pathlib.Path(a.csv).parent.mkdir(parents=True, exist_ok=True)
    pathlib.Path(a.fig).parent.mkdir(parents=True, exist_ok=True)
    with open(a.csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=sorted({k for r in rows for k in r}))
        w.writeheader()
        w.writerows(rows)
    print("wrote", a.csv)

    # exact names, not substrings: "las" is a substring of "clas_en"
    drop = {s for s in a.exclude.split(",") if s}
    shown = {k: v for k, v in runs.items() if k not in drop}
    if not shown:
        print("nothing left to plot after --exclude")
        return
    phases = ("prompt", "gen") if a.phase == "both" else (a.phase,)
    plot(shown, a.fig, phases, a.width, a.panel_height)


if __name__ == "__main__":
    main()