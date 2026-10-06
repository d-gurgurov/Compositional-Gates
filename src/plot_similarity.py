"""Per-layer cosine similarity between steering directions of different attributes.

Answers: do the language directions and the other attribute's direction point
anywhere near each other, layer by layer? Near-orthogonality is what lets two
attributes be steered independently and composed additively; strong overlap at a
layer means the two behaviours share representational machinery there.

    python src/plot_similarity.py --langs de,ja,ru,ko,es --formats case:upper \
        --dirs runs/directions --out runs/figures/dir_similarity.pdf
    python src/plot_similarity.py --langs de,ja --formats cot:present,humor:funny ...

Reads only directions_<slug>.pt (no model). Plots one line per language x
attribute pair, labelled by the attribute's full "kind:value" key -- not just
the bare value, which collides across kinds (emoji:present vs cot:present are
both "present"). The grey band is the language-language similarity for
reference, so a lang-attribute curve sitting inside the band is "no more
aligned than two languages are with each other".
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import torch

from attributes import parse_attrs
from utils import parse_layers


def load_dir(dir_dir, spec):
    """-> (label, unit-normed directions (n_layers, k)).

    Non-language attributes are labelled by their full "kind:value" key, not
    the bare value -- several kinds share value names (emoji:present vs
    cot:present, formality:formal reads oddly as just "formal"), so the bare
    value alone is ambiguous once more than one non-language attribute is in
    the plot.
    """
    attr = parse_attrs(spec)[0]
    d = torch.load(f"{dir_dir}/directions_{attr.slug}.pt")["directions"].float()
    d = d / d.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    label = attr.value.upper() if attr.kind == "lang" else attr.key
    return label, d


def cos_by_layer(a, b, layers):
    return [float(torch.dot(a[l], b[l])) for l in layers]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--langs", default="de,ja,ru,ko,es")
    p.add_argument("--formats", default="case:upper",
                   help="comma list of non-language attributes, e.g. case:upper,cot:present")
    p.add_argument("--dirs", default="runs/directions")
    p.add_argument("--layers", default="all")
    p.add_argument("--out", default="runs/figures/dir_similarity.pdf")
    p.add_argument("--csv", default="", help="default: <out>.csv")
    p.add_argument("--no_ref", action="store_true", help="hide the lang-lang reference band")
    a = p.parse_args()

    langs = [load_dir(a.dirs, s) for s in a.langs.split(",") if s.strip()]
    fmts = [load_dir(a.dirs, s) for s in a.formats.split(",") if s.strip()]
    n_layers = langs[0][1].shape[0]
    layers = parse_layers(a.layers, n_layers)

    rows = []  # tidy long form for the csv
    for ln, ld in langs:
        for fn, fd in fmts:
            for l, c in zip(layers, cos_by_layer(ld, fd, layers)):
                rows.append({"layer": l, "a": ln, "b": fn, "group": "lang-attr", "cos": c})
    # lang-lang reference
    for i, (an, ad) in enumerate(langs):
        for bn, bd in langs[i + 1:]:
            for l, c in zip(layers, cos_by_layer(ad, bd, layers)):
                rows.append({"layer": l, "a": an, "b": bn, "group": "lang-lang", "cos": c})

    csv_path = a.csv or (a.out.rsplit(".", 1)[0] + ".csv")
    Path(csv_path).parent.mkdir(parents=True, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["layer", "a", "b", "group", "cos"])
        w.writeheader(); w.writerows(rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.2, 3.6))

    if not a.no_ref and len(langs) > 1:  # lang-lang envelope
        ll = torch.tensor([[torch.dot(langs[i][1][l], langs[j][1][l])
                            for l in layers]
                           for i in range(len(langs)) for j in range(i + 1, len(langs))])
        mean, std = ll.mean(0), ll.std(0)
        ax.fill_between(layers, (mean - std).tolist(), (mean + std).tolist(),
                        color="0.8", alpha=0.6, lw=0, label="lang-lang (mean +/- sd)")
        ax.plot(layers, mean.tolist(), color="0.55", lw=1, ls="--")

    cmap = plt.get_cmap("tab10")
    for k, (ln, ld) in enumerate(langs):
        for j, (fn, fd) in enumerate(fmts):
            ls = ["-", ":", "--"][j % 3]
            ax.plot(layers, cos_by_layer(ld, fd, layers),
                    color=cmap(k % 10), ls=ls, lw=1.6, label=f"{ln} · {fn}")

    ax.axhline(0, color="k", lw=0.6)
    ax.set_xlabel("layer"); ax.set_ylabel("cosine similarity")
    ax.set_title("direction alignment: languages vs attributes")
    ax.set_ylim(-1.02, 1.02)
    ax.legend(fontsize=7, ncol=2, frameon=False, loc="upper right")
    fig.tight_layout()
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out)
    fig.savefig(a.out.rsplit(".", 1)[0] + ".png", dpi=150)
    print(f"wrote {a.out} and {csv_path}")


if __name__ == "__main__":
    main()