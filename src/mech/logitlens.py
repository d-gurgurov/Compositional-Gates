"""Logit lens under steering: decode h_l through the final norm + unembedding at
every layer and watch the next-token distribution.

  - KL(cond || prompted)     (does steering converge toward the prompted model?)

Entropy and KL(.||baseline) are still computed and kept in the JSON, but the
figure shows only the question that matters here -- convergence to the
genuinely-instructed model.

    python src/mech/logitlens.py --attrs de,cot:present
"""
from __future__ import annotations

import argparse
import json
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, "src")
from attributes import instruction, parse_attrs  # noqa: E402
from directions import collect  # noqa: E402
from steering import CLAS, LAS  # noqa: E402
from utils import MODEL, run_dir_for, load_model, load_pt, n_layers, set_seed  # noqa: E402
from mech._probes import base_prompts  # noqa: E402
from mech._style import C, SMALL, disp, outpath, save, setup  # noqa: E402
from mech._trace import rec_fn  # noqa: E402


def best_alpha(run_dir, slug):
    return json.load(open(f"{run_dir}/single/sweeps/las_sweep_{slug}.json"))["best"]["alpha"]


@torch.no_grad()
def lens(model, H, L):
    """H: {layer: (N, k)} last-token residuals -> (N, L, V) log-probs per layer."""
    dev = model.lm_head.weight.device
    cap = getattr(model.config, "final_logit_softcapping", None)  # Gemma-2: tanh-capped logits
    out = []
    for l in L:
        h = H[l].to(dev, model.lm_head.weight.dtype)
        logits = model.lm_head(model.model.norm(h)).float()
        if cap:
            logits = cap * torch.tanh(logits / cap)
        out.append(F.log_softmax(logits, dim=-1))
    return torch.stack(out, 1)  # (N, L, V)


def run_attr(model, tok, run_dir, attr, alpha, limit, bs, out):
    L = list(range(n_layers(model)))
    D = load_pt(f"{run_dir}/directions/directions_{attr.slug}.pt")["directions"].to(model.device)
    clas = CLAS(D, L).to(model.device)
    clas.load_state_dict(load_pt(f"{run_dir}/sensing/sensing_{attr.slug}.pt")["state_dict"])
    base_p = base_prompts([attr], limit)
    instr_p = [f"{p}\n\n{instruction([attr])}" for p in base_p]

    LP = {
        "baseline": lens(model, collect(model, tok, base_p, L, bs), L),
        "prompted": lens(model, collect(model, tok, instr_p, L, bs), L),
        "LAS": lens(model, collect(model, tok, base_p, L, bs, fn=rec_fn(LAS(D, alpha))), L),
        "CLAS": lens(model, collect(model, tok, base_p, L, bs, fn=rec_fn(clas)), L),
    }
    ent = {k: (-(v.exp() * v).sum(-1)).mean(0) for k, v in LP.items()}          # (L,)
    kl_b = {k: (LP[k].exp() * (LP[k] - LP["baseline"])).sum(-1).mean(0) for k in ("LAS", "CLAS", "prompted")}
    kl_p = {k: (LP[k].exp() * (LP[k] - LP["prompted"])).sum(-1).mean(0) for k in ("baseline", "LAS", "CLAS")}
    print(f"  {attr.key}: last-layer entropy base={ent['baseline'][-1]:.2f} LAS={ent['LAS'][-1]:.2f} "
          f"CLAS={ent['CLAS'][-1]:.2f}   KL(LAS||prompted)_last={kl_p['LAS'][-1]:.2f} vs KL(base||prompted)={kl_p['baseline'][-1]:.2f}")

    setup()
    import matplotlib.pyplot as plt
    st = {"baseline": (C[4], "--"), "prompted": (C[2], "--"), "LAS": (C[1], "-"), "CLAS": (C[0], "-")}
    fig, ax = plt.subplots(figsize=SMALL)
    lbl = {"baseline": "Baseline", "LAS": disp("LAS"), "CLAS": "CLAS"}
    for k, v in kl_p.items():
        ax.plot(L, v.cpu(), color=st[k][0], ls=st[k][1], lw=2.4, label=lbl.get(k, k))
    ax.set_xlabel("Layer"); ax.set_ylabel("KL from prompted (nats)")
    # no legend here -- this plot sits next to the bounds plot in the paper
    # figure, which already carries the baseline/CAA/CLAS legend
    save(fig, out)
    with open(out.rsplit(".", 1)[0] + ".json", "w") as f:
        json.dump({"entropy": {k: v.cpu().tolist() for k, v in ent.items()},
                   "kl_baseline": {k: v.cpu().tolist() for k, v in kl_b.items()},
                   "kl_prompted": {k: v.cpu().tolist() for k, v in kl_p.items()}}, f, indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attrs", default="de,cot:present")
    p.add_argument("--alpha", type=float, default=0.0)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--run_dir", default="", help="default: runs/<slug of --model>")
    p.add_argument("--limit", type=int, default=24)
    p.add_argument("--batch_size", type=int, default=24)
    a = p.parse_args()
    a.run_dir = a.run_dir or run_dir_for(a.model)
    set_seed(0)
    model, tok = load_model(a.model)
    for attr in parse_attrs(a.attrs):
        try:
            run_attr(model, tok, a.run_dir, attr, a.alpha or best_alpha(a.run_dir, attr.slug),
                     a.limit, a.batch_size, outpath(a.run_dir, "logitlens", f"logitlens_{attr.slug}"))
        except (FileNotFoundError, SystemExit, KeyError) as e:
            print(f"skip {attr.key}: {e}")


if __name__ == "__main__":
    main()
