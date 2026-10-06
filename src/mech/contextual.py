"""Constant or contextual? Per attribute: CLAS's gate a_l (gen bold, prompt
dotted, band = p5-p95) vs. LAS's fixed alpha by layer.

    python src/mech/contextual.py --attrs de,cot:present,humor:funny
"""
from __future__ import annotations

import argparse
import sys

import numpy as np

sys.path.insert(0, "src")
from analyze import load_alphas  # noqa: E402
from attributes import parse_attrs  # noqa: E402
from mech._style import C, SMALL, disp, outpath, save, setup  # noqa: E402


def alpha_paths(run_dir, at):
    s = at.slug
    if at.kind == "lang":
        return f"{run_dir}/single/alphas/{s}/clas.pt", f"{run_dir}/single/alphas/{s}/las.pt"
    return f"{run_dir}/single/alphas/{s}/clas/{s}.pt", f"{run_dir}/single/alphas/{s}/las/{s}.pt"


def phase_mean(path, phase):
    al = load_alphas(path)
    ls = sorted(al)
    m = lambda f: [f(al[l][phase]) if len(al[l][phase]) else np.nan for l in ls]
    return ls, m(np.mean), m(lambda v: np.percentile(v, 5)), m(lambda v: np.percentile(v, 95))


def run_attr(run_dir, at, out):
    cp, lp = alpha_paths(run_dir, at)
    ls, gmean, glo, ghi = phase_mean(cp, "gen")
    _, pmean, _, _ = phase_mean(cp, "prompt")
    lg = load_alphas(lp)
    las_c = float(np.nanmean([lg[l]["gen"].mean() for l in lg if len(lg[l]["gen"])]))

    setup()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=SMALL)
    ax.fill_between(ls, glo, ghi, color=C[0], alpha=0.15, lw=0)
    ax.plot(ls, gmean, color=C[0], lw=2.4, label="CLAS gate (gen)")
    ax.plot(ls, pmean, color=C[0], lw=1.3, ls=":", label="CLAS gate (prompt)")
    ax.axhline(las_c, color=C[1], lw=2, ls="--", label=f"{disp('LAS')} $\\alpha$")
    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("Layer"); ax.set_ylabel("Gate coefficient")
    ax.legend(loc="best")
    save(fig, out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attrs", default="de,cot:present,humor:funny")
    p.add_argument("--run_dir", default="runs/llama-3.1-8b-instruct")
    a = p.parse_args()
    for at in parse_attrs(a.attrs):
        try:
            run_attr(a.run_dir, at, outpath(a.run_dir, "contextual", f"contextual_{at.slug}"))
        except (FileNotFoundError, SystemExit, KeyError) as e:
            print(f"skip {at.key}: {e}")


if __name__ == "__main__":
    main()
