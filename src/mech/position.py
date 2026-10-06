"""Per-position case study on one fixed prompt: how the push onto d_l and the
CLAS gate a_l build up across token positions (prompt then generated) and layers.
Single attribute -> 1x3 heatmaps; a pair -> the joint steer, 2x2 heatmaps.

    python src/mech/position.py --attrs de,cot:present
    python src/mech/position.py --pairs "de,cot:present  ru,humor:funny"
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

sys.path.insert(0, "src")
from attributes import parse_attrs  # noqa: E402
from steering import CLAS, LAS, Compose  # noqa: E402
from utils import MODEL, run_dir_for, load_model, load_pt, n_layers, set_seed  # noqa: E402
from mech._probes import base_prompts  # noqa: E402
from mech._style import SMALL, outpath, save, setup  # noqa: E402
from mech._trace import gen_fixed, rec_fn  # noqa: E402


def per_pos(model, tok, prompt, L, fn, subs, mnt, return_ids=False):
    """-> ([(proj[L,P+mnt], alpha[L,P+mnt]) per sub], P[, ids]). Exactly mnt gen
    tokens, B=1. return_ids=True also returns this run's own (prompt+generated)
    token ids, for labeling a plot with the actual tokens under this condition's
    steering (see gen_fixed)."""
    for s in subs:
        s.alphas = {}
    ids = gen_fixed(model, tok, [prompt], L, fn, mnt, 1, return_ids=return_ids)
    out = []
    for s in subs:
        pr = np.array([np.concatenate([c["proj"].reshape(-1).numpy() for c in s.alphas[l]]) for l in L])
        al = np.array([np.concatenate([c["alpha"].reshape(-1).numpy() for c in s.alphas[l]]) for l in L])
        out.append((pr, al))
    for s in subs:
        s.alphas = None
    P = out[0][0].shape[1] - mnt
    return (out, P, ids[0]) if return_ids else (out, P)


def clas(model, run_dir, slug, L):
    D = load_pt(f"{run_dir}/directions/directions_{slug}.pt")["directions"].to(model.device)
    m = CLAS(D, L).to(model.device)
    m.load_state_dict(load_pt(f"{run_dir}/sensing/sensing_{slug}.pt")["state_dict"])
    return m, D


def hmap(M, P, cmap, vlim, out):
    """One heatmap, one file -- no title (the filename says which panel this
    is; see run_attr/run_pair)."""
    setup()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=SMALL)
    im = ax.imshow(M, aspect="auto", origin="lower", cmap=cmap, vmin=-vlim, vmax=vlim,
                   extent=[0, M.shape[1], 0, M.shape[0]])
    ax.axvline(P, color="k", lw=1.2)
    ax.set_xlabel("Token position"); ax.set_ylabel("Layer")
    fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    save(fig, out)


def _tok_label(tok, tid):
    """A single token id's own text, cleaned up for an axis label -- decoding
    one id at a time (not the whole sequence) keeps it aligned one-to-one
    with the heatmap's position columns. Whitespace-only pieces (space,
    newline) would otherwise render as an invisible blank label."""
    s = tok.decode([int(tid)])
    if s == "\n":
        return "\\n"
    s = s.strip()
    return s if s else "·"


def hmap_tokens(M, P, cmap, vlim, ids, tok, out):
    """Same heatmap as hmap, plus a second panel below it giving each
    position's own actual token (prompt, then generated) -- so it's
    directly readable which tokens the gate (or projection shift) spikes
    on, not just which position index. One file, same colours/scale as the
    plain heatmap; the token row carries no data of its own, just labels."""
    setup()
    import matplotlib.pyplot as plt
    labels = [_tok_label(tok, t) for t in ids]
    n = len(labels)
    fig, (top, bot) = plt.subplots(
        2, 1, figsize=(max(SMALL[0], n * 0.11), SMALL[1] + 0.9),
        gridspec_kw={"height_ratios": [4, 1]}, sharex=True)
    im = top.imshow(M, aspect="auto", origin="lower", cmap=cmap, vmin=-vlim, vmax=vlim,
                    extent=[0, M.shape[1], 0, M.shape[0]])
    top.axvline(P, color="k", lw=1.2)
    top.set_ylabel("Layer")
    top.tick_params(labelbottom=False)
    fig.colorbar(im, ax=top, shrink=0.85, pad=0.02)

    bot.set_xlim(0, n)
    bot.set_xticks([i + 0.5 for i in range(n)])
    bot.set_xticklabels(labels, rotation=90, fontsize=5, family="monospace")
    bot.set_yticks([])
    bot.axvline(P, color="k", lw=1.2)
    bot.set_xlabel("Token position")
    for side in ("top", "right", "left"):
        bot.spines[side].set_visible(False)
    save(fig, out)


def run_attr(model, tok, attr, alpha, run_dir, prompt, mnt, out):
    L = list(range(n_layers(model)))
    cl, D = clas(model, run_dir, attr.slug, L)
    z, la = LAS(D, 0.0), LAS(D, alpha)
    (base,), P = per_pos(model, tok, prompt, L, rec_fn(z, set()), [z], mnt)
    (las,), _ = per_pos(model, tok, prompt, L, rec_fn(la, None), [la], mnt)
    (cla,), _, gen_ids = per_pos(model, tok, prompt, L, rec_fn(cl, None), [cl], mnt, return_ids=True)
    dLAS, dCLAS, gate = las[0] - base[0], cla[0] - base[0], cla[1]
    v = float(np.percentile(np.abs(np.concatenate([dLAS, dCLAS])), 99)) or 1.0
    vg = float(np.percentile(np.abs(gate), 99)) or 1.0

    stem = out.rsplit(".", 1)[0]
    hmap(dLAS, P, "RdBu_r", v, f"{stem}_caa.pdf")       # CAA: change in projection
    hmap(dCLAS, P, "RdBu_r", v, f"{stem}_clas.pdf")     # CLAS: change in projection
    hmap(gate, P, "PuOr_r", vg, f"{stem}_gate.pdf")      # CLAS gate coefficient
    # Same gate heatmap, plus the actual prompt/generated tokens below it
    # (this run's own tokens -- CLAS steering changes what greedy decoding
    # picks, so they're specific to this condition, not interchangeable
    # with the baseline/CAA runs' tokens).
    hmap_tokens(gate, P, "PuOr_r", vg, gen_ids, tok, f"{stem}_gate_tokens.pdf")
    with open(f"{stem}.json", "w") as f:
        json.dump({"prompt_len": int(P), "gen_len": mnt, "dLAS": dLAS.tolist(),
                   "dCLAS": dCLAS.tolist(), "gate": gate.tolist()}, f)


def run_pair(model, tok, A, B, run_dir, prompt, mnt, out):
    L = list(range(n_layers(model)))
    cA, DA = clas(model, run_dir, A.slug, L)
    cB, DB = clas(model, run_dir, B.slug, L)
    zA, zB = LAS(DA, 0.0), LAS(DB, 0.0)
    base, P = per_pos(model, tok, prompt, L, Compose([("a", zA), ("b", zB)]), [zA, zB], mnt)
    steer, _ = per_pos(model, tok, prompt, L, Compose([(A.key, cA), (B.key, cB)]), [cA, cB], mnt)
    dA, dB = steer[0][0] - base[0][0], steer[1][0] - base[1][0]
    gA, gB = steer[0][1], steer[1][1]
    v = float(np.percentile(np.abs(np.concatenate([dA, dB])), 99)) or 1.0
    vg = float(np.percentile(np.abs(np.concatenate([gA, gB])), 99)) or 1.0

    stem = out.rsplit(".", 1)[0]
    hmap(dA, P, "RdBu_r", v, f"{stem}_proj_{A.slug}.pdf")
    hmap(dB, P, "RdBu_r", v, f"{stem}_proj_{B.slug}.pdf")
    hmap(gA, P, "PuOr_r", vg, f"{stem}_gate_{A.slug}.pdf")
    hmap(gB, P, "PuOr_r", vg, f"{stem}_gate_{B.slug}.pdf")
    with open(f"{stem}.json", "w") as f:
        json.dump({"prompt_len": int(P), "gen_len": mnt, "dA": dA.tolist(), "dB": dB.tolist(),
                   "gateA": gA.tolist(), "gateB": gB.tolist()}, f)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attrs", default="de,cot:present")
    p.add_argument("--pairs", default="", help="space-separated pairs for the joint per-position view")
    p.add_argument("--alpha", type=float, default=0.0, help="0 = per-attribute swept LAS alpha")
    p.add_argument("--prompt_idx", type=int, default=0)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--run_dir", default="", help="default: runs/<slug of --model>")
    p.add_argument("--max_new_tokens", type=int, default=40)
    p.add_argument("--no_trigger", action="store_true",
                   help="use the generic CLaS-Bench prompt (base_prompts) even for a single "
                        "attribute that has a hand-written trigger prompt in mech/_triggers.py")
    a = p.parse_args()
    a.run_dir = a.run_dir or run_dir_for(a.model)

    set_seed(0)
    model, tok = load_model(a.model)

    def sweep(slug):
        return json.load(open(f"{a.run_dir}/single/sweeps/las_sweep_{slug}.json"))["best"]["alpha"]

    def pick_prompt(attrs):
        # A single attribute with a hand-written trigger prompt (mech/_triggers.py) uses
        # that instead of the generic held-out corpus, so the per-position heatmap can be
        # read against a known trigger phrase ("does the gate spike on these tokens?").
        # Pairs (--pairs) have no single obvious attribute to key a trigger on, so they
        # keep the generic prompt regardless.
        if not a.no_trigger and len(attrs) == 1:
            from mech._triggers import TRIGGER_PROMPTS
            trig = TRIGGER_PROMPTS.get(attrs[0].key)
            if trig:
                return trig
        # jailbreak/truthfulness need their own held-out corpus (base_prompts),
        # not the neutral CLaS-Bench set every other attribute uses -- so the
        # fixed prompt is picked per attribute (set), not once for the whole run.
        return base_prompts(attrs, n=max(a.prompt_idx + 1, 70))[a.prompt_idx]

    for attr in (parse_attrs(a.attrs) if a.attrs else []):
        try:
            run_attr(model, tok, attr, a.alpha or sweep(attr.slug), a.run_dir, pick_prompt([attr]),
                     a.max_new_tokens, outpath(a.run_dir, "position", f"position_{attr.slug}"))
        except (FileNotFoundError, SystemExit, KeyError) as e:
            print(f"skip {attr.key}: {e}")
    for spec in a.pairs.split():
        try:
            A, B = parse_attrs(spec)
            run_pair(model, tok, A, B, a.run_dir, pick_prompt([A, B]), a.max_new_tokens,
                     outpath(a.run_dir, "position", f"compose_{A.slug}+{B.slug}"))
        except (FileNotFoundError, SystemExit, KeyError) as e:
            print(f"skip {spec}: {e}")


if __name__ == "__main__":
    main()
