"""Manifold view of compositional steering: when we steer toward A and B jointly,
where does the last-token activation land relative to where genuinely *prompted*
A / B / A+B text lives?

Per layer, last-token activations over the probe prompts:
  natural:  base | promptA | promptB | promptAB   (question + instruction(...))
  steered:  steerA | steerB | steerAB (Compose)   (plain question + CLAS)

Curves over layers (distances as a fraction of ||promptAB - base||):
  to_genuine = ||steerAB - promptAB||               reaches the real joint rep?
  to_vecsum  = ||steerAB - (steerA + steerB - base)||   ...or the linear-sum guess?
  knn_ratio  = mean kNN distance of steered points to the natural cloud, over the
               natural cloud's own kNN distance -- >1 => a sparser, off-manifold region
  a, b       = coords of (steerAB - base) in span{promptA-base, promptB-base}
  resid      = out-of-plane fraction of (steerAB - base)

Plus a PCA scatter (natural clusters + steered centroids) at four depths.

    python src/mech/manifold.py --pairs "de,cot:present  ru,humor:funny"
"""
from __future__ import annotations

import argparse
import json
import sys

import numpy as np

sys.path.insert(0, "src")
from attributes import instruction, parse_attrs  # noqa: E402
from directions import collect  # noqa: E402
from steering import CLAS, Compose  # noqa: E402
from utils import MODEL, run_dir_for, load_model, load_pt, n_layers, set_seed  # noqa: E402
from mech._probes import base_prompts  # noqa: E402
from mech._style import C, outpath, save, setup  # noqa: E402


def knn_mean(q, ref, k=5, self_ref=False):
    """mean distance from each row of q to its k nearest rows of ref."""
    d = np.linalg.norm(q[:, None, :] - ref[None, :, :], axis=-1)
    if self_ref:
        np.fill_diagonal(d, np.inf)
    d.sort(axis=1)
    return float(d[:, :k].mean())


def load_clas(run_dir, slug, L, dev):
    D = load_pt(f"{run_dir}/directions/directions_{slug}.pt")["directions"].to(dev)
    m = CLAS(D, L).to(dev)
    m.load_state_dict(load_pt(f"{run_dir}/sensing/sensing_{slug}.pt")["state_dict"])
    return m


def run_pair(model, tok, A, B, run_dir, limit, bs, out):
    L = list(range(n_layers(model)))
    dev = model.device
    cA, cB = load_clas(run_dir, A.slug, L, dev), load_clas(run_dir, B.slug, L, dev)

    q = base_prompts([A, B], limit)
    natural = {
        "base": q,
        "promptA": [f"{p}\n\n{instruction([A])}" for p in q],
        "promptB": [f"{p}\n\n{instruction([B])}" for p in q],
        "promptAB": [f"{p}\n\n{instruction([A, B])}" for p in q],
    }
    caps = {k: collect(model, tok, v, L, bs) for k, v in natural.items()}
    caps["steerA"] = collect(model, tok, q, L, bs, fn=cA)
    caps["steerB"] = collect(model, tok, q, L, bs, fn=cB)
    caps["steerAB"] = collect(model, tok, q, L, bs,
                              fn=Compose([(A.key, cA), (B.key, cB)]))

    nat_keys = ["base", "promptA", "promptB", "promptAB"]
    cur = {k: [] for k in ("to_genuine", "to_vecsum", "knn_ratio", "a", "b", "resid")}
    for l in L:
        X = {k: caps[k][l].numpy() for k in caps}
        cen = {k: X[k].mean(0) for k in X}
        scale = np.linalg.norm(cen["promptAB"] - cen["base"]) + 1e-9
        cur["to_genuine"].append(np.linalg.norm(cen["steerAB"] - cen["promptAB"]) / scale)
        vsum = X["steerA"] + X["steerB"] - X["base"]
        cur["to_vecsum"].append(np.linalg.norm(cen["steerAB"] - vsum.mean(0)) / scale)

        nat = np.concatenate([X[k] for k in nat_keys], 0)
        cur["knn_ratio"].append(knn_mean(X["steerAB"], nat) /
                                (knn_mean(nat, nat, self_ref=True) + 1e-9))

        va, vb = cen["promptA"] - cen["base"], cen["promptB"] - cen["base"]
        u = cen["steerAB"] - cen["base"]
        coef, *_ = np.linalg.lstsq(np.stack([va, vb], 1), u, rcond=None)
        cur["a"].append(float(coef[0])); cur["b"].append(float(coef[1]))
        cur["resid"].append(float(np.linalg.norm(u - coef[0] * va - coef[1] * vb) /
                                  (np.linalg.norm(u) + 1e-9)))
    cur = {k: np.array(v) for k, v in cur.items()}
    print(f"  {A.key} + {B.key}: last-layer to_genuine={cur['to_genuine'][-1]:.2f} "
          f"to_vecsum={cur['to_vecsum'][-1]:.2f} knn_ratio={cur['knn_ratio'][-1]:.2f} "
          f"(a,b)=({cur['a'][-1]:.2f},{cur['b'][-1]:.2f}) resid={cur['resid'][-1]:.2f}")

    setup()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 4, figsize=(14.5, 6.6))
    sc = {"base": C[4], "promptA": C[0], "promptB": C[1], "promptAB": C[2]}
    st = {"steerA": C[0], "steerB": C[1], "steerAB": C[3]}
    depths = [round(f * L[-1]) for f in (0.25, 0.5, 0.75, 0.95)]
    for j, l in enumerate(depths):
        X = {k: caps[k][l].numpy() for k in caps}
        nat = np.concatenate([X[k] for k in sc], 0)
        mu = nat.mean(0)
        _, _, Vt = np.linalg.svd(nat - mu, full_matrices=False)
        W = Vt[:2].T
        a = ax[0, j]
        for k, col in sc.items():
            P = (X[k] - mu) @ W
            a.scatter(P[:, 0], P[:, 1], s=9, color=col, alpha=0.5, lw=0, label=k if j == 0 else None)
        for k, col in st.items():
            P = (X[k] - mu) @ W
            a.scatter(*P.mean(0), s=140, color=col, marker="*", edgecolor="k", lw=0.6,
                      label=k if j == 0 else None, zorder=5)
        a.set_title(f"Layer {l}"); a.set_xticks([]); a.set_yticks([])
    ax[0, 0].legend(fontsize=7, loc="best", ncol=2)

    ax[1, 0].plot(L, cur["to_genuine"], color=C[2], label="To genuine A+B")
    ax[1, 0].plot(L, cur["to_vecsum"], color=C[3], label="To vector-sum")
    ax[1, 0].set_title("Distance to genuine joint vs. vector-sum")
    ax[1, 0].legend(fontsize=8)
    ax[1, 1].plot(L, cur["knn_ratio"], color=C[5]); ax[1, 1].axhline(1, color="k", lw=0.6)
    ax[1, 1].set_title("Nearest-neighbor distance ratio")
    ax[1, 2].plot(L, cur["a"], color=C[0], label=f"a ({A.slug})")
    ax[1, 2].plot(L, cur["b"], color=C[1], label=f"b ({B.slug})")
    ax[1, 2].axhline(1, color="k", lw=0.5, ls=":"); ax[1, 2].axhline(0, color="k", lw=0.6)
    ax[1, 2].set_title("Composition coordinates"); ax[1, 2].legend(fontsize=8)
    ax[1, 3].plot(L, cur["resid"], color=C[4]); ax[1, 3].set_ylim(0, 1)
    ax[1, 3].set_title("Out-of-plane fraction")
    for a in ax[1]:
        a.set_xlabel("Layer")
    save(fig, out)
    with open(out.rsplit(".", 1)[0] + ".json", "w") as f:
        json.dump({k: v.tolist() for k, v in cur.items()} | {"depths": depths}, f, indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", default="de,cot:present")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--run_dir", default="", help="default: runs/<slug of --model>")
    p.add_argument("--limit", type=int, default=64)
    p.add_argument("--batch_size", type=int, default=64)
    a = p.parse_args()
    a.run_dir = a.run_dir or run_dir_for(a.model)

    set_seed(0)
    model, tok = load_model(a.model)
    for spec in a.pairs.split():
        try:
            A, B = parse_attrs(spec)
            run_pair(model, tok, A, B, a.run_dir, a.limit, a.batch_size,
                     outpath(a.run_dir, "manifold", f"manifold_{A.slug}+{B.slug}"))
        except (FileNotFoundError, SystemExit, KeyError) as e:
            print(f"skip {spec}: {e}")


if __name__ == "__main__":
    main()
