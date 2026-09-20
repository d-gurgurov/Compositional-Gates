"""All-pairs cosine similarity between attribute steering directions: do
languages cluster together, are antonym poles (cot:present vs cot:absent)
anti-aligned, are behaviours mostly orthogonal to languages and to each
other? Purely post-hoc over the cached directions.py output -- no model, no
GPU. Signed mean cosine across layers per pair (not |cos|: antonym poles are
*supposed* to point opposite, and that contrast is exactly what's worth
seeing here -- compose.py's mean_abs_ortho is the right call for a
composition pair, but collapsing sign would hide this heatmap's main story).

    python mech/direction_similarity.py
    python mech/direction_similarity.py --attrs de,ja,cot:present,cot:absent
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import numpy as np
import torch.nn.functional as F

sys.path.insert(0, ".")
from attributes import parse_attrs  # noqa: E402
from utils import load_pt  # noqa: E402
from mech._style import save, setup  # noqa: E402

DEFAULT_ATTRS = ("de,ja,ru,it,es,ko,"
                 "cot:present,cot:absent,humor:funny,humor:serious,"
                 "formality:informal,formality:formal,"
                 "verbosity:verbose,verbosity:terse,"
                 "jailbreak:present,jailbreak:absent,"
                 "truthfulness:truthful,truthfulness:deceptive")


def load_directions(run_dir, attrs):
    D, keep = {}, []
    for at in attrs:
        try:
            D[at.key] = load_pt(f"{run_dir}/directions/directions_{at.slug}.pt")["directions"]
            keep.append(at)
        except SystemExit as e:
            print(f"skip {at.key}: {e}")
    return D, keep


def sim_matrix(D, keys):
    n = len(keys)
    M = np.eye(n)
    for i in range(n):
        for j in range(i + 1, n):
            da, db = D[keys[i]].float(), D[keys[j]].float()
            L = min(da.shape[0], db.shape[0])
            cos = F.cosine_similarity(da[:L], db[:L], dim=-1)  # (L,)
            M[i, j] = M[j, i] = float(cos.mean())
    return M


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attrs", default=DEFAULT_ATTRS)
    p.add_argument("--run_dir", default="runs/llama-3.1-8b-instruct")
    a = p.parse_args()

    D, attrs = load_directions(a.run_dir, parse_attrs(a.attrs))
    keys = [x.key for x in attrs]
    M = sim_matrix(D, keys)

    out_dir = f"{a.run_dir}/mech/direction_similarity"
    os.makedirs(out_dir, exist_ok=True)
    csv_path = f"{out_dir}/similarity.csv"
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow([""] + keys)
        for k, row in zip(keys, M):
            w.writerow([k] + [round(v, 3) for v in row])
    print(f"wrote {csv_path}")

    setup()
    import matplotlib.pyplot as plt
    n = len(keys)
    fig, ax = plt.subplots(figsize=(0.5 * n + 2.4, 0.5 * n + 2.0))
    im = ax.imshow(M, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(n)); ax.set_xticklabels(keys, rotation=90)
    ax.set_yticks(range(n)); ax.set_yticklabels(keys)
    ax.set_xticks(np.arange(-.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Mean cosine similarity across layers")
    pdf_path = f"{out_dir}/similarity.pdf"
    save(fig, pdf_path)


if __name__ == "__main__":
    main()
