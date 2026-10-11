"""All-pairs cosine similarity between attribute steering directions: do
languages cluster together, are antonym poles (cot:present vs cot:absent)
anti-aligned, are behaviours mostly orthogonal to languages and to each
other? Purely post-hoc over the cached directions.py output -- no model, no
GPU. Signed mean cosine across layers per pair (not |cos|: antonym poles are
*supposed* to point opposite, and that contrast is exactly what's worth
seeing here -- compose.py's mean_abs_ortho is the right call for a
composition pair, but collapsing sign would hide this heatmap's main story).

    python src/mech/direction_similarity.py
    python src/mech/direction_similarity.py --attrs de,ja,cot:present,cot:absent
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

import numpy as np
import torch.nn.functional as F

sys.path.insert(0, "src")
from attributes import parse_attrs  # noqa: E402
from utils import load_pt  # noqa: E402
from mech._style import C, SMALL, save, setup  # noqa: E402

# The full set used everywhere else in the campaign (run-single.sh's LANGS/BEHAVIOURS,
# mech/run-single.sh's ATTRS) -- was previously a smaller ad hoc subset here
# (missing pl/en and several behaviour poles), which made this the one script
# in the pipeline quietly summarizing a different attribute set than the rest.
DEFAULT_ATTRS = ("de,es,it,ja,ko,ru,ar,pl,en,"
                 "cot:present,cot:absent,formality:informal,formality:formal,"
                 "humor:funny,humor:serious,jailbreak:present,jailbreak:absent,"
                 "truthfulness:truthful,truthfulness:deceptive,"
                 "bias:unbiased,bias:biased,toxicity:nontoxic,toxicity:toxic")

# The two behaviour groups crossed in the triple-composition campaign
# (run-double.sh's style pole x safety pole combos): style is "how", safety is
# "what" -- the same split used to choose cot/humor/formality vs
# jailbreak/truthfulness/bias/toxicity as the triples' two non-language legs.
STYLE_KINDS = {"cot", "formality", "humor"}
SAFETY_KINDS = {"jailbreak", "truthfulness", "bias", "toxicity"}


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


def layer_profile(D, attrs):
    """Per-layer mean (and std) signed cosine similarity over every
    (language, behaviour) cross pair -- not language-language or
    behaviour-behaviour -- so the heatmap's single across-layer number
    becomes a curve by depth: do language and behaviour directions become
    more or less aligned deeper into the network? Same signed convention as
    sim_matrix (see module docstring). The std is across pairs at that
    layer, not across layers."""
    langs = [a for a in attrs if a.kind == "lang" and a.key in D]
    behavs = [a for a in attrs if a.kind != "lang" and a.key in D]
    if not langs or not behavs:
        return None, None, None
    n_layers = min(D[a.key].shape[0] for a in langs + behavs)
    layers = list(range(n_layers))
    mean, std = [], []
    for l in layers:
        vals = [float(F.cosine_similarity(D[la.key][l].float().unsqueeze(0),
                                          D[be.key][l].float().unsqueeze(0)).item())
               for la in langs for be in behavs]
        mean.append(float(np.mean(vals)))
        std.append(float(np.std(vals)))
    return layers, mean, std


def group_profile(D, attrs, kinds_a, kinds_b):
    """Same shape as layer_profile, but the two groups crossed per layer are
    given by kind membership (kinds_a x kinds_b) instead of lang vs
    non-lang -- here, style behaviours vs safety behaviours."""
    group_a = [a for a in attrs if a.kind in kinds_a and a.key in D]
    group_b = [a for a in attrs if a.kind in kinds_b and a.key in D]
    if not group_a or not group_b:
        return None, None, None
    n_layers = min(D[a.key].shape[0] for a in group_a + group_b)
    layers = list(range(n_layers))
    mean, std = [], []
    for l in layers:
        vals = [float(F.cosine_similarity(D[ga.key][l].float().unsqueeze(0),
                                          D[gb.key][l].float().unsqueeze(0)).item())
               for ga in group_a for gb in group_b]
        mean.append(float(np.mean(vals)))
        std.append(float(np.std(vals)))
    return layers, mean, std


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
    ax.set_xticks(range(n)); ax.set_xticklabels(keys, rotation=90, fontsize=12)
    ax.set_yticks(range(n)); ax.set_yticklabels(keys, fontsize=12)
    ax.set_xticks(np.arange(-.5, n, 1), minor=True)
    ax.set_yticks(np.arange(-.5, n, 1), minor=True)
    ax.grid(which="minor", color="white", linewidth=1.2)
    ax.tick_params(which="minor", length=0)
    cbar = fig.colorbar(im, ax=ax, shrink=0.85)
    cbar.set_label("Mean cosine similarity across layers", fontsize=12)
    cbar.ax.tick_params(labelsize=11)
    pdf_path = f"{out_dir}/similarity.pdf"
    save(fig, pdf_path)

    narrow = (SMALL[0] / 1.5, SMALL[1] - 0.8)

    layers, mean, std = layer_profile(D, attrs)
    if layers is not None:
        mean_a, std_a = np.array(mean), np.array(std)
        fig, ax = plt.subplots(figsize=narrow)
        ax.fill_between(layers, mean_a - std_a, mean_a + std_a, color=C[0], alpha=0.15, lw=0)
        ax.plot(layers, mean, color=C[0], lw=2.0)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylim(-0.1, 1.0)
        ax.set_xlabel("Layer"); ax.set_ylabel("Cos. (lang., attr.)")
        save(fig, f"{out_dir}/lang_vs_attribute_by_layer.pdf")
        with open(f"{out_dir}/lang_vs_attribute_by_layer.json", "w") as f:
            json.dump({"layers": layers, "mean_cos": mean, "std_cos": std}, f, indent=1)
    else:
        print("skip lang_vs_attribute_by_layer: need at least one language and one non-language attribute")

    layers, mean, std = group_profile(D, attrs, STYLE_KINDS, SAFETY_KINDS)
    if layers is not None:
        mean_a, std_a = np.array(mean), np.array(std)
        fig, ax = plt.subplots(figsize=narrow)
        ax.fill_between(layers, mean_a - std_a, mean_a + std_a, color=C[0], alpha=0.15, lw=0)
        ax.plot(layers, mean, color=C[0], lw=2.0)
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylim(-0.1, 1.0)
        ax.set_xlabel("Layer"); ax.set_ylabel("Cos. (sty., saf.)")
        save(fig, f"{out_dir}/style_vs_safety_by_layer.pdf")
        with open(f"{out_dir}/style_vs_safety_by_layer.json", "w") as f:
            json.dump({"layers": layers, "mean_cos": mean, "std_cos": std}, f, indent=1)
    else:
        print("skip style_vs_safety_by_layer: need at least one style and one safety attribute")


if __name__ == "__main__":
    main()
