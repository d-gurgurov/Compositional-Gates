"""What happens after steering? h.d_l and ||h_l|| per layer, over prompt tokens
and generated tokens, against the model's own natural / instructed range --
saved as two separate figures (projection, residual norm). A third figure
tracks the shift in projection relative to baseline for LAS / CLAS / prompted
(moved here from the retired layers.py; the single-block-injection comparison
that used to accompany it is dropped).

    python mech/bounds.py --attrs de,ru,cot:present
"""
from __future__ import annotations

import argparse
import json
import sys

sys.path.insert(0, ".")
from attributes import instruction, parse_attrs  # noqa: E402
from steering import CLAS, LAS  # noqa: E402
from utils import MODEL, run_dir_for, load_model, load_pt, n_layers, set_seed  # noqa: E402
from mech._probes import base_prompts  # noqa: E402
from mech._style import C, PHASE_LABEL, outpath, save, setup  # noqa: E402
from mech._trace import trace, zero_probe  # noqa: E402

_ST = {"baseline": (C[4], "--"), "instructed": (C[2], "--"), "LAS": (C[1], "-"), "CLAS": (C[0], "-")}
_COND_LABEL = {"baseline": "Baseline", "instructed": "Instructed", "LAS": "LAS", "CLAS": "CLAS",
              "prompted": "Prompted"}


def best_alpha(run_dir, slug):
    return json.load(open(f"{run_dir}/single/sweeps/las_sweep_{slug}.json"))["best"]["alpha"]


def series(ph, key):
    return lambda t, L: [None if t[ph][l] is None else t[ph][l][key] for l in L]


def dump(path, obj):
    with open(path.rsplit(".", 1)[0] + ".json", "w") as f:
        json.dump(obj, f, indent=1)


def plot_raw(attr, T, L, key, ylabel, out):
    setup()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.2), sharey=True)
    for j, ph in enumerate(("prompt", "gen")):
        for k, t in T.items():
            col, ls = _ST[k]
            ax[j].plot(L, series(ph, key)(t, L), color=col, ls=ls, label=_COND_LABEL[k] if j == 0 else None)
            if key == "proj" and k in ("baseline", "instructed"):
                ax[j].fill_between(L, series(ph, "proj_p5")(t, L), series(ph, "proj_p95")(t, L),
                                   color=col, alpha=0.13, lw=0)
        if key == "proj":
            ax[j].axhline(0, color="k", lw=0.6)
        ax[j].set_xlabel("Layer"); ax[j].set_title(PHASE_LABEL[ph])
    ax[0].set_ylabel(ylabel)
    ax[0].legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, out)
    dump(out, {k: {ph: [t[ph][l] for l in L] for ph in ("prompt", "gen")} for k, t in T.items()})


def plot_delta(attr, T, L, out):
    """Shift in projection vs. baseline, for the conditions that matter for the
    "does the coefficient need to be contextual" question -- LAS, CLAS, prompted."""
    def d(cond):
        return {ph: [None if T[cond][ph][l] is None or T["baseline"][ph][l] is None
                     else T[cond][ph][l]["proj"] - T["baseline"][ph][l]["proj"] for l in L]
                for ph in ("prompt", "gen")}
    deltas = {"prompted": d("instructed"), "LAS": d("LAS"), "CLAS": d("CLAS")}
    dst = {"prompted": ("k", (0, (4, 2)), 1.6), "LAS": (C[1], "-", 2.2), "CLAS": (C[0], "-", 2.2)}

    setup()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 3.0), sharey=True)
    for j, ph in enumerate(("prompt", "gen")):
        for k, v in deltas.items():
            col, ls, lw = dst[k]
            ax[j].plot(L, v[ph], color=col, ls=ls, lw=lw, label=_COND_LABEL[k] if j == 0 else None)
        ax[j].axhline(0, color="k", lw=0.6)
        ax[j].set_xlabel("Layer"); ax[j].set_title(PHASE_LABEL[ph])
    ax[0].set_ylabel("Shift in projection vs. baseline")
    ax[0].legend(loc="upper left", fontsize=9, frameon=False)
    save(fig, out)
    dump(out, deltas)


def run_attr(model, tok, attr, alpha, run_dir, limit, mnt, bs, out_proj, out_norm, out_delta):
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attrs", default="de,cot:present")
    p.add_argument("--alpha", type=float, default=0.0, help="0 = per-attribute swept LAS alpha")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--run_dir", default="", help="default: runs/<slug of --model>")
    p.add_argument("--limit", type=int, default=48)
    p.add_argument("--max_new_tokens", type=int, default=32)
    p.add_argument("--batch_size", type=int, default=48)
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
                     outpath(a.run_dir, "bounds", f"bounds_{attr.slug}_delta"))
        except (FileNotFoundError, SystemExit, KeyError) as e:
            print(f"skip {attr.key}: {e}")


if __name__ == "__main__":
    main()
