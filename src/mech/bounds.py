"""What happens after steering? h.d_l and ||h_l|| per layer, over prompt tokens
and generated tokens, against the model's own natural / instructed range --
saved as two separate figures (projection, residual norm). A third figure
tracks the shift in projection relative to baseline for LAS / CLAS / prompted
(moved here from the retired layers.py; the single-block-injection comparison
that used to accompany it is dropped).

Also, at *every* layer (one capture pass per condition covers them all --
capture=True alongside the steering fn, on the same BlockIntervention hook
already used for tracing, so no extra forward pass per layer): the final
generated-token representation (the last decode-step's residual) under
baseline/instructed/LAS/CLAS, PCA'd onto a shared PC1/PC2 basis per layer
with a density contour per condition (mech/_pca.py), plus the 1D Wasserstein
(Earth Mover's) distance from instructed (just asking, the same anchor
table_bounds itself uses) to LAS/CLAS on each PC -- i.e. does steering end up
somewhere representationally different from plain prompting, not just from
doing nothing. The EMD reported (and what mech/tables.py's `emd` table
aggregates) is the *mean over every layer*, not one snapshot -- but only
three representative depths (early/middle/late, evenly spaced by fraction of
network depth) get an actual rendered PCA panel, in one figure per attribute.

    python src/mech/bounds.py --attrs de,ru,cot:present
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np
import torch

sys.path.insert(0, "src")
from attributes import instruction, parse_attrs  # noqa: E402
from steering import CLAS, LAS, BlockIntervention  # noqa: E402
from utils import MODEL, run_dir_for, chat, load_model, load_pt, n_layers, set_seed  # noqa: E402
from mech._probes import base_prompts  # noqa: E402
from mech._pca import depth_layers, fit_project, scatter_contour  # noqa: E402
from mech._style import C, SMALL, disp, outpath, save, setup, standalone_legend  # noqa: E402
from mech._trace import rec_fn, trace, zero_probe  # noqa: E402

# "instructed" is the same condition the rest of the paper calls "Prompted"
# (just asking, no steering), but it keeps its own colourblind-safe C[2]
# here rather than Prompted's promptcolor (#466EB4) -- that blue sits too
# close to CLAS's C[0] (#0173B2) to tell the two lines apart on this plot.
_ST = {"baseline": (C[4], "--"), "instructed": (C[2], "--"), "LAS": (C[1], "-"), "CLAS": (C[0], "-")}
_COND_LABEL = {"baseline": "Baseline", "instructed": "Instructed", "LAS": disp("LAS"), "CLAS": "CLAS",
              "prompted": "Prompted"}


def best_alpha(run_dir, slug):
    return json.load(open(f"{run_dir}/single/sweeps/las_sweep_{slug}.json"))["best"]["alpha"]


def series(ph, key):
    return lambda t, L: [None if t[ph][l] is None else t[ph][l][key] for l in L]


def dump(path, obj):
    with open(path.rsplit(".", 1)[0] + ".json", "w") as f:
        json.dump(obj, f, indent=1)


def _phase_path(out, ph):
    """out.pdf -> out_prompt.pdf / out_gen.pdf -- the filename carries which
    phase it is, since the plot itself carries no title."""
    stem = out.rsplit(".", 1)[0]
    return f"{stem}_{ph}.pdf"


def plot_raw(attr, T, L, key, ylabel, out):
    """One separate figure per phase (prompt, gen) -- no title, no legend on
    the plot itself; the filename (see _phase_path) says which phase, and
    the legend is its own standalone file (legend_raw.pdf next to these),
    since it's the same 4 conditions/colours for every attribute here."""
    setup()
    import matplotlib.pyplot as plt
    for ph in ("prompt", "gen"):
        fig, ax = plt.subplots(figsize=SMALL)
        for k, t in T.items():
            col, ls = _ST[k]
            ax.plot(L, series(ph, key)(t, L), color=col, ls=ls, label=_COND_LABEL[k])
            if key == "proj" and k in ("baseline", "instructed"):
                ax.fill_between(L, series(ph, "proj_p5")(t, L), series(ph, "proj_p95")(t, L),
                                color=col, alpha=0.13, lw=0)
        if key == "proj":
            ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel("Layer"); ax.set_ylabel(ylabel)
        h, l = ax.get_legend_handles_labels()
        save(fig, _phase_path(out, ph))
    import os
    standalone_legend(f"{os.path.dirname(out)}/legend_raw.pdf", h, l)
    dump(out, {k: {ph: [t[ph][l] for l in L] for ph in ("prompt", "gen")} for k, t in T.items()})


def plot_delta(attr, T, L, out):
    """Shift in projection vs. baseline, for the conditions that matter for the
    "does the coefficient need to be contextual" question -- CAA, CLAS, prompted.
    One separate figure per phase, no title, no legend on the plot itself
    (see plot_raw) -- legend_delta.pdf is its own standalone file."""
    def d(cond):
        return {ph: [None if T[cond][ph][l] is None or T["baseline"][ph][l] is None
                     else T[cond][ph][l]["proj"] - T["baseline"][ph][l]["proj"] for l in L]
                for ph in ("prompt", "gen")}
    deltas = {"prompted": d("instructed"), "LAS": d("LAS"), "CLAS": d("CLAS")}
    dst = {"prompted": ("k", (0, (4, 2)), 1.6), "LAS": (C[1], "-", 2.2), "CLAS": (C[0], "-", 2.2)}
    lbl = {"prompted": "Prompted", "LAS": disp("LAS"), "CLAS": "CLAS"}

    setup()
    import matplotlib.pyplot as plt
    for ph in ("prompt", "gen"):
        fig, ax = plt.subplots(figsize=SMALL)
        for k, v in deltas.items():
            col, ls, lw = dst[k]
            ax.plot(L, v[ph], color=col, ls=ls, lw=lw, label=lbl[k])
        ax.axhline(0, color="k", lw=0.6)
        ax.set_xlabel("Layer"); ax.set_ylabel("Shift in projection vs. baseline")
        h, l = ax.get_legend_handles_labels()
        save(fig, _phase_path(out, ph))
    import os
    standalone_legend(f"{os.path.dirname(out)}/legend_delta.pdf", h, l)
    dump(out, deltas)


@torch.no_grad()
def capture_last(model, tok, prompts, layers, fn, mnt, bs):
    """Final generated-token residual at every layer in `layers`, one (N, d)
    array per layer -- one generate() pass captures all of them together.

    Inlines gen_fixed's own batching loop rather than calling it: gen_fixed
    opens its own BlockIntervention(fn=fn) internally, so wrapping it in a
    second one here (to add capture=True) would register two hooks on the
    same block and apply the steering delta twice. capture=True records
    h[:, -1] on every forward call (prefill, then each decode step); the
    last entry per batch is the residual right after the final generated
    token. fn=None for a plain (unsteered) pass."""
    out = {l: [] for l in layers}
    for i in range(0, len(prompts), bs):
        text = [chat(tok, p) for p in prompts[i:i + bs]]
        enc = tok(text, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with BlockIntervention(model, layers, fn=fn, capture=True) as bi:
            model.generate(**enc, max_new_tokens=mnt, min_new_tokens=mnt,
                           do_sample=False, pad_token_id=tok.pad_token_id)
        # bi.cache[l] is the raw per-forward-call list, (batch, d) each; stacked()
        # would instead torch.cat them all into one (n_calls*batch, d) blob, losing the
        # per-call boundary -- the last LIST ENTRY is the final decode step's batch.
        for l in layers:
            out[l].append(bi.cache[l][-1].numpy())
    return {l: np.concatenate(v, axis=0) for l, v in out.items()}


def pca_emd(model, tok, attr, fn_las, fn_clas, base_p, instr_p, mnt, bs, all_layers, plot_layers,
           out_pca, out_emd):
    """PCA + EMD-vs-instructed at *every* layer in all_layers (one capture pass per
    condition covers all of them); the EMD reported in the table is the mean over
    every layer, not just one -- but only plot_layers (early/mid/late) get a
    rendered PCA panel, one figure with one panel per depth.

    Anchor is "instructed" (just asking), not baseline: the question is
    whether LAS/CLAS's representation ends up somewhere different from what
    plain prompting already gets you, matching table_bounds's own choice of
    anchor (see mech/tables.py's bounds_table).

    fn_las/fn_clas: BlockIntervention-compatible steering fns for the two
    conditions -- rec_fn(LAS(D, alpha)) / rec_fn(clas) for a single attribute
    (the original use), or a steering.Compose(...) of several attributes'
    modules for a composed pair (see mech/compose.py's pca_emd_pair caller),
    so this one function covers both without duplicating the PCA/EMD code."""
    from scipy.stats import wasserstein_distance

    conds = {
        "baseline": capture_last(model, tok, base_p, all_layers, None, mnt, bs),
        "instructed": capture_last(model, tok, instr_p, all_layers, None, mnt, bs),
        "LAS": capture_last(model, tok, base_p, all_layers, fn_las, mnt, bs),
        "CLAS": capture_last(model, tok, base_p, all_layers, fn_clas, mnt, bs),
    }

    per_layer_emd = {l: {} for l in all_layers}
    per_layer_proj = {}
    for l in all_layers:
        reps = {k: v[l] for k, v in conds.items()}
        proj, evr = fit_project(reps)
        per_layer_proj[l] = (proj, evr)
        # "baseline" here is baseline vs. instructed -- the natural, no-steering
        # gap between doing nothing and just asking, kept as a reference scale
        # for how far LAS/CLAS's OWN distance from instructed is by comparison.
        for cond in ("baseline", "LAS", "CLAS"):
            per_layer_emd[l][cond] = {f"pc{i + 1}": float(wasserstein_distance(proj["instructed"][:, i], proj[cond][:, i]))
                                       for i in range(2)}

    emd_mean = {cond: {pc: float(np.mean([per_layer_emd[l][cond][pc] for l in all_layers]))
                       for pc in ("pc1", "pc2")}
               for cond in ("baseline", "LAS", "CLAS")}

    setup()
    import matplotlib.pyplot as plt
    depth_name = ["early", "middle", "late"] if len(plot_layers) == 3 else [str(l) for l in plot_layers]
    stem = out_pca.rsplit(".", 1)[0]
    for name, l in zip(depth_name, plot_layers):
        proj, evr = per_layer_proj[l]
        fig, ax = plt.subplots(figsize=SMALL)
        scatter_contour(ax, proj, {"baseline": C[4], "instructed": C[2], "LAS": C[1], "CLAS": C[0]}, evr,
                        labels={"LAS": disp("LAS")}, legend=False)
        save(fig, f"{stem}_{name}.pdf")

    with open(out_emd.rsplit(".", 1)[0] + ".json", "w") as f:
        json.dump({"layers": all_layers, "plot_layers": plot_layers,
                   "emd_vs_instructed_mean": emd_mean,
                   "emd_vs_instructed_per_layer": {str(l): per_layer_emd[l] for l in all_layers}}, f, indent=1)


def run_attr(model, tok, attr, alpha, run_dir, limit, mnt, bs, out_proj, out_norm, out_delta,
            do_pca=False, out_pca=None, out_emd=None):
    L = list(range(n_layers(model)))
    D = load_pt(f"{run_dir}/directions/directions_{attr.slug}.pt")["directions"].to(model.device)
    clas = CLAS(D, L).to(model.device)
    clas.load_state_dict(load_pt(f"{run_dir}/sensing/sensing_{attr.slug}.pt")["state_dict"])
    base_p = base_prompts([attr], limit)
    instr_p = [f"{p}\n\n{instruction([attr])}" for p in base_p]

    T = {
        "baseline": trace(model, tok, base_p, L, zero_probe(D, model.device), set(), mnt, bs),
        "instructed": trace(model, tok, instr_p, L, zero_probe(D, model.device), set(), mnt, bs),
        "LAS": trace(model, tok, base_p, L, LAS(D, alpha), None, mnt, bs),
        "CLAS": trace(model, tok, base_p, L, clas, None, mnt, bs),
    }
    for k, t in T.items():
        print(f"  {attr.key:>18} {k:>10}: last-layer  h.d prompt={t['prompt'][L[-1]]['proj']:+.1f} "
              f"gen={t['gen'][L[-1]]['proj']:+.1f}  ||h|| gen={t['gen'][L[-1]]['norm']:.1f}")

    plot_raw(attr, T, L, "proj", "Projection onto direction", out_proj)
    plot_raw(attr, T, L, "norm", "Residual norm", out_norm)
    plot_delta(attr, T, L, out_delta)

    if do_pca:
        pca_emd(model, tok, attr, rec_fn(LAS(D, alpha)), rec_fn(clas), base_p, instr_p, mnt, bs, L,
               depth_layers(len(L)), out_pca, out_emd)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attrs", default="de,cot:present")
    p.add_argument("--alpha", type=float, default=0.0, help="0 = per-attribute swept LAS alpha")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--run_dir", default="", help="default: runs/<slug of --model>")
    p.add_argument("--limit", type=int, default=48)
    p.add_argument("--max_new_tokens", type=int, default=32)
    p.add_argument("--batch_size", type=int, default=48)
    p.add_argument("--no_pca", action="store_true",
                   help="skip the PCA/EMD capture (4 extra generate() passes per attribute)")
    a = p.parse_args()
    a.run_dir = a.run_dir or run_dir_for(a.model)

    set_seed(0)
    model, tok = load_model(a.model)
    for attr in parse_attrs(a.attrs):
        try:
            alpha = a.alpha or best_alpha(a.run_dir, attr.slug)
            run_attr(model, tok, attr, alpha, a.run_dir, a.limit, a.max_new_tokens, a.batch_size,
                     outpath(a.run_dir, "bounds", f"bounds_{attr.slug}_proj"),
                     outpath(a.run_dir, "bounds", f"bounds_{attr.slug}_norm"),
                     outpath(a.run_dir, "bounds", f"bounds_{attr.slug}_delta"),
                     not a.no_pca, outpath(a.run_dir, "bounds", f"bounds_{attr.slug}_pca"),
                     outpath(a.run_dir, "bounds", f"bounds_{attr.slug}_emd"))
        except (FileNotFoundError, SystemExit, KeyError) as e:
            print(f"skip {attr.key}: {e}")


if __name__ == "__main__":
    main()
