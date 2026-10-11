"""Raw (pre-normalization) diff-in-means magnitude per layer, per attribute:
how strongly positive vs. negative probe activations separate in raw
activation units, before directions.py unit-normalizes d_l. Every saved
direction has norm 1 by construction (directions.mean_diff), so this is not
cached anywhere -- redoes the same probe forward passes as directions.py,
keeping ||diff|| instead of dividing it out. One plot per model, one line
per attribute (languages use probe_style="multi" to match run-single.sh's
PROBE_STYLE, exactly like directions.py's --langs path; behaviours use
attr.probe(), exactly like its --attrs path).

Also, per attribute, a PCA scatter (and a t-SNE one) of the positive/negative
probe activations at three representative depths -- early/middle/late,
evenly spaced by fraction of network depth, same convention as bounds.py's
own PCA panels (mech/_pca.py) -- with a single density-contour ring per
class. Saved separately, one file per attribute per depth.

    python src/mech/direction_norms.py --model meta-llama/Llama-3.2-3B-Instruct
"""
from __future__ import annotations

import argparse
import csv
import sys

import numpy as np
import torch

sys.path.insert(0, "src")
from attributes import EXTERNAL_EVAL, parse_attrs  # noqa: E402
from data import probe_set  # noqa: E402
from directions import collect  # noqa: E402
from utils import MODEL, load_model, n_layers, run_dir_for, set_seed  # noqa: E402
from mech._style import outpath, save, setup, standalone_legend_rows  # noqa: E402

DEFAULT_LANGS = "de es it ja ko ru ar pl en"
DEFAULT_BEHAVIOURS = ("cot:present cot:absent formality:informal formality:formal "
                      "humor:funny humor:serious jailbreak:present jailbreak:absent "
                      "truthfulness:truthful truthfulness:deceptive bias:unbiased "
                      "bias:biased toxicity:nontoxic toxicity:toxic")

# Display names -- same ones the paper's tables use (make_tables.py's LANG_NAME
# / BEHAVIOURS label field), kept as a local copy so this script doesn't need
# to reach across into tables/.
LANG_LABEL = {"lang:de": "German", "lang:es": "Spanish", "lang:it": "Italian",
             "lang:ru": "Russian", "lang:ja": "Japanese", "lang:ko": "Korean",
             "lang:ar": "Arabic", "lang:pl": "Polish", "lang:en": "English"}
BEHAVIOUR_LABEL = {
    "cot:present": "Chain-of-thought", "cot:absent": "No reasoning",
    "humor:funny": "Humour", "humor:serious": "Serious",
    "formality:informal": "Informal", "formality:formal": "Formal",
    "jailbreak:present": "Jailbreak", "jailbreak:absent": "Over-refuse",
    "truthfulness:truthful": "Truthful", "truthfulness:deceptive": "Deceptive",
    "bias:unbiased": "Unbiased", "bias:biased": "Biased",
    "toxicity:nontoxic": "Non-toxic", "toxicity:toxic": "Toxic",
}


def raw_norms(model, tok, pos, neg, layers, batch_size, as_chat):
    """-> ({layer: raw ||mean(pos) - mean(neg)||}, pos_acts, neg_acts), no
    unit-normalization. Returns the per-layer activation dicts too, so the
    caller can PCA them at whichever layer separates best without a second
    forward pass."""
    p = collect(model, tok, pos, layers, batch_size, as_chat)
    n = collect(model, tok, neg, layers, batch_size, as_chat)
    return {l: float((p[l].mean(0) - n[l].mean(0)).norm()) for l in layers}, p, n


def attr_norms(model, tok, attr, layers, n_probe, batch_size):
    if attr.kind == "lang":
        # probe_set -> (prompts, labels), not (pos, neg) -- split by label,
        # matching directions.py's own extract_multi (the real pipeline's
        # usage of this same function).
        prompts, labels = probe_set(attr.value, n=n_probe, style="multi")
        pos = [p for p, y in zip(prompts, labels) if y == 1]
        neg = [p for p, y in zip(prompts, labels) if y == 0]
        as_chat = True
    else:
        pos, neg = attr.probe(n=n_probe)
        as_chat = attr.probe_as_chat
    return raw_norms(model, tok, pos, neg, layers, batch_size, as_chat)


def palette(n, cmap="turbo"):
    """More distinguishable series than mech._style.C's 6 colours can cover.
    Languages and behaviours now use different named colormaps (dotted vs.
    solid linestyle already separates the two groups, so their colors are
    free to repeat -- see main())."""
    import matplotlib.pyplot as plt
    if cmap in ("tab10", "tab20"):
        colors = getattr(plt.cm, cmap).colors
        return [colors[i % len(colors)] for i in range(n)]
    return [plt.cm.get_cmap(cmap)(i / max(n - 1, 1)) for i in range(n)]


def distinct_colors(n, s=0.65, v=0.85):
    """n hues spread by the golden angle (~137.5 deg) rather than evenly by
    1/n -- unlike linear hue sampling (or tab20, which pairs each hue with a
    light variant right next to it), this never clusters two adjacent-index
    colors close in hue regardless of n, so it stays well-separated for an
    arbitrary count like the 14 behaviours here (tab20's dark/light pairing
    made several of them hard to tell apart in the 14-line plot)."""
    import colorsys
    golden = 0.6180339887498949
    h = 0.08
    out = []
    for _ in range(n):
        h = (h + golden) % 1.0
        out.append(colorsys.hsv_to_rgb(h, s, v))
    return out


def plot_pca(run_dir, attr, pos_acts, neg_acts, depths):
    """pos_acts/neg_acts: {layer: (N, d) tensor} (every layer, from
    raw_norms); depths: the 3 layer indices to actually render (see
    mech._pca.depth_layers) -- one PCA file and one t-SNE file per depth."""
    from mech._pca import fit_project, fit_project_tsne, scatter_contour
    from mech._style import C, SMALL
    setup()
    import matplotlib.pyplot as plt
    depth_name = ["early", "middle", "late"] if len(depths) == 3 else [str(l) for l in depths]
    colors = {"positive": C[0], "negative": C[1]}
    for name, l in zip(depth_name, depths):
        groups = {"positive": pos_acts[l].numpy(), "negative": neg_acts[l].numpy()}

        proj, evr = fit_project(groups)
        fig, ax = plt.subplots(figsize=SMALL)
        scatter_contour(ax, proj, colors, evr)
        save(fig, outpath(run_dir, "direction_norms", f"pca_{attr.slug}_{name}"))

        proj_t, _ = fit_project_tsne(groups)
        fig, ax = plt.subplots(figsize=SMALL)
        scatter_contour(ax, proj_t, colors)
        save(fig, outpath(run_dir, "direction_norms", f"tsne_{attr.slug}_{name}"))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attrs", default=",".join((DEFAULT_LANGS + " " + DEFAULT_BEHAVIOURS).split()))
    p.add_argument("--model", default=MODEL)
    p.add_argument("--run_dir", default="")
    p.add_argument("--n_probe", type=int, default=900)
    p.add_argument("--batch_size", type=int, default=90)
    a = p.parse_args()
    a.run_dir = a.run_dir or run_dir_for(a.model)

    set_seed(0)
    model, tok = load_model(a.model)
    layers = list(range(n_layers(model)))
    from mech._pca import depth_layers
    depths = depth_layers(len(layers))

    rows, keys, peaks, kinds = {}, [], {}, {}
    for attr in parse_attrs(a.attrs):
        try:
            norms, pos_acts, neg_acts = attr_norms(model, tok, attr, layers, a.n_probe, a.batch_size)
            rows[attr.key] = norms
            keys.append(attr.key)
            kinds[attr.key] = attr.kind
            peak_l = max(norms, key=norms.get)
            peaks[attr.key] = peak_l
            print(f"{attr.key}: peak {norms[peak_l]:.1f} at layer {peak_l}")
            plot_pca(a.run_dir, attr, pos_acts, neg_acts, depths)
        except (FileNotFoundError, SystemExit, KeyError) as e:
            print(f"skip {attr.key}: {e}")

    out_dir = f"{a.run_dir}/mech/direction_norms"
    csv_path = f"{out_dir}/direction_norms.csv"
    import os
    os.makedirs(out_dir, exist_ok=True)
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["attribute"] + [f"layer_{l}" for l in layers])
        for k in keys:
            w.writerow([k] + [round(rows[k][l], 3) for l in layers])
    print(f"wrote {csv_path}")

    # Three groups by linestyle -- languages dotted, "style" behaviours
    # (cot/formality/humor) solid, "safety" behaviours (jailbreak/
    # truthfulness/bias/toxicity -- EXTERNAL_EVAL in attributes.py, the ones
    # whose direction/eval come from an external corpus rather than a
    # register-contrast prompt) dash-dot, so the safety subset is visually
    # distinguishable at a glance instead of blending into the other
    # behaviours. With linestyle separating all three groups, their colors
    # are free to repeat (different palettes per group -- tab10 (exactly 9
    # distinct colors) for the 9 languages, golden-angle HSV for the 14
    # behaviours as one shared pool, since tab20's dark/light pairs made
    # adjacent behaviours hard to tell apart -- rather than one big palette
    # stretched over all 23 keys).
    lang_keys = [k for k in keys if kinds[k] == "lang"]
    behav_keys = [k for k in keys if kinds[k] != "lang"]
    style_keys = [k for k in behav_keys if kinds[k] not in EXTERNAL_EVAL]
    safety_keys = [k for k in behav_keys if kinds[k] in EXTERNAL_EVAL]
    lang_colors = dict(zip(lang_keys, palette(len(lang_keys), cmap="tab10")))
    behav_colors = dict(zip(behav_keys, distinct_colors(len(behav_keys))))

    setup()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.6, 3.6))
    for k in lang_keys:
        ax.plot(layers, [rows[k][l] for l in layers], color=lang_colors[k], ls=":", lw=1.6)
    for k in style_keys:
        ax.plot(layers, [rows[k][l] for l in layers], color=behav_colors[k], ls="-", lw=1.6)
    for k in safety_keys:
        ax.plot(layers, [rows[k][l] for l in layers], color=behav_colors[k], ls="-.", lw=1.6)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Raw diff-in-means norm")
    save(fig, outpath(a.run_dir, "direction_norms", "direction_norms"))

    legend_rows = [
        [(lang_colors[k], ":", LANG_LABEL.get(k, k)) for k in lang_keys],
        [(behav_colors[k], "-", BEHAVIOUR_LABEL.get(k, k)) for k in style_keys],
        [(behav_colors[k], "-.", BEHAVIOUR_LABEL.get(k, k)) for k in safety_keys],
    ]
    standalone_legend_rows(outpath(a.run_dir, "direction_norms", "direction_norms_legend"),
                          legend_rows)


if __name__ == "__main__":
    main()
