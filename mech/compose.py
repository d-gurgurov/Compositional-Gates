"""What happens in the composition? Direction orthogonality, and each attribute's
gate a_l -- in the joint steer (independent gates composed) vs. with the
jointly-trained gates -- over prompt tokens and generated tokens. Also a
second-orthogonal-probe subspace geometry (Marks & Tegmark-style "geometry of
truth", adapted to composition -- see subspace_geometry): does B stay
separable once A's steering direction is projected out?

    python mech/compose.py --pairs "de,cot:present  ru,humor:funny"
"""
from __future__ import annotations

import argparse
import json
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from attributes import parse_attrs  # noqa: E402
from directions import auc, collect, mean_diff  # noqa: E402
from steering import CLAS, Compose  # noqa: E402
from utils import MODEL, run_dir_for, load_model, load_pt, n_layers, set_seed  # noqa: E402
from mech._probes import base_prompts  # noqa: E402
from mech._style import C, PHASE_LABEL, outpath, save, setup  # noqa: E402
from mech._trace import trace_joint, trace_ksteer  # noqa: E402


def gate(t, ph, L):
    return [None if t[ph][l] is None else t[ph][l]["alpha"] for l in L]


def orthogonalize(h, d):
    """h: (N,k) activations, d: (k,) unit vector -> h with the d-component
    removed, row-wise (project out d, like the paper's theta-constrained probe)."""
    return h - (h @ d).unsqueeze(-1) * d


def subspace_geometry(model, tok, A, B, dA, layers, n_probe, bs, out, ortho=None):
    """Marks & Tegmark-style "second probe orthogonal to the first", adapted
    from a single concept's truth subspace to a *composed pair*: theta_A is
    A's own steering direction (already extracted, the actual vector Compose
    adds -- not a freshly re-probed one, so this reflects the geometry
    composition really experiences); theta_B' is the direction that best
    separates B's own probe contrast (Attribute.probe) *after projecting out
    theta_A* at each layer -- exactly the paper's "train a second linear probe
    with a constraint of theta' perp theta" move, but theta is fixed to A's
    real direction instead of a second probe for the same concept.

    If A and B are cleanly disentangled, B should stay just as separable along
    theta_B' as along its own unconstrained direction theta_B (diff-in-means
    on the raw activations); a drop in AUC is direct quantitative evidence
    that A's representation eats into B's -- the failure mode a linear-sum
    Compose can't fix. The scatter panels visualize B's probe activations
    projected onto (theta_A, theta_B') at four depths, mirroring the paper's
    Figure 2(B) (overlap there = entanglement here too).
    """
    pos, neg = B.probe(n=n_probe)
    prompts = pos + neg
    labels = torch.tensor([1] * len(pos) + [0] * len(neg))
    acts = collect(model, tok, prompts, layers, bs, as_chat=B.probe_as_chat)

    auc_raw, auc_orth, rot, dA_unit, dBp = [], [], [], {}, {}
    for l in layers:
        h = acts[l].float()
        d_a = dA[l].float()
        d_a = d_a / d_a.norm()
        d_b_raw = mean_diff(h, labels)
        d_b_prime = mean_diff(orthogonalize(h, d_a), labels)
        auc_raw.append(auc(h @ d_b_raw, labels))
        auc_orth.append(auc(orthogonalize(h, d_a) @ d_b_prime, labels))
        rot.append(float(F.cosine_similarity(d_b_raw, d_b_prime, dim=0)))
        dA_unit[l], dBp[l] = d_a, d_b_prime

    mean_drop = sum(r - o for r, o in zip(auc_raw, auc_orth)) / len(layers)
    print(f"  {A.key} -| {B.key}: AUC({B.slug}) raw={sum(auc_raw)/len(layers):.3f} "
          f"perp-{A.slug}={sum(auc_orth)/len(layers):.3f}  mean drop={mean_drop:+.3f}")

    setup()
    import matplotlib.pyplot as plt
    depths = [round(f * layers[-1]) for f in (0.25, 0.5, 0.75, 0.95)]
    fig, ax = plt.subplots(2, 4, figsize=(14.5, 6.6))
    y = labels.numpy()
    for j, l in enumerate(depths):
        h = acts[l].float()
        P = torch.stack([h @ dA_unit[l], h @ dBp[l]], -1).numpy()
        a = ax[0, j]
        for lab, col, name in ((1, C[0], f"{B.slug}+"), (0, C[1], f"{B.slug}-")):
            m = y == lab
            a.scatter(P[m, 0], P[m, 1], s=10, color=col, alpha=0.55, lw=0,
                     label=name if j == 0 else None)
        a.axhline(0, color="0.6", lw=0.4); a.axvline(0, color="0.6", lw=0.4)
        a.set_title(f"Layer {l}"); a.set_xticks([]); a.set_yticks([])
        if j == 0:
            a.set_xlabel(f"$\\theta_{{{A.slug}}}$"); a.set_ylabel(f"$\\theta_{{{B.slug}}}'$ ($\\perp$)")
    ax[0, 0].legend(fontsize=7, loc="best")

    ax[1, 0].plot(layers, auc_raw, color=C[1], label=f"{B.slug} raw")
    ax[1, 0].plot(layers, auc_orth, color=C[3], ls="--", label=f"perp {A.slug}")
    ax[1, 0].axhline(0.5, color="k", lw=0.5, ls=":")
    ax[1, 0].set_ylim(0.45, 1.02); ax[1, 0].set_title(f"Separability of {B.slug}")
    ax[1, 0].legend(fontsize=8)
    ax[1, 1].plot(layers, [r - o for r, o in zip(auc_raw, auc_orth)], color=C[4])
    ax[1, 1].axhline(0, color="k", lw=0.6)
    ax[1, 1].set_title("AUC drop (entanglement w/ A)")
    ax[1, 2].plot(layers, rot, color=C[2]); ax[1, 2].set_ylim(-1, 1)
    ax[1, 2].axhline(0, color="k", lw=0.6)
    ax[1, 2].set_title(f"cos($\\theta_{{{B.slug}}}$, $\\theta_{{{B.slug}}}'$)")
    if ortho is not None:
        ax[1, 3].plot(layers, ortho, color=C[3]); ax[1, 3].set_ylim(-1, 1)
        ax[1, 3].axhline(0, color="k", lw=0.6)
        ax[1, 3].set_title(f"cos($\\theta_{{{A.slug}}}$, $\\theta_{{{B.slug}}}$)")
    else:
        ax[1, 3].axis("off")
    for a in ax[1]:
        a.set_xlabel("Layer")
    save(fig, out)
    with open(out.rsplit(".", 1)[0] + ".json", "w") as f:
        json.dump({"auc_raw": auc_raw, "auc_orth": auc_orth, "rotation": rot,
                   "mean_auc_drop": mean_drop, "depths": depths}, f, indent=1)


def run_pair(model, tok, A, B, run_dir, limit, mnt, bs, out, n_probe=150, subspace_out=None):
    L = list(range(n_layers(model)))

    def clas(slug, blob=None):
        D = load_pt(f"{run_dir}/directions/directions_{slug}.pt")["directions"]
        m = CLAS(D.to(model.device), L).to(model.device)
        m.load_state_dict((blob or load_pt(f"{run_dir}/sensing/sensing_{slug}.pt"))["state_dict"])
        return m

    cA, cB = clas(A.slug), clas(B.slug)
    dA, dB = cA.d.float().cpu(), cB.d.float().cpu()
    ortho = [float(F.cosine_similarity(dA[l], dB[l], dim=0)) for l in L]

    if subspace_out:
        subspace_geometry(model, tok, A, B, dA, L, n_probe, bs, subspace_out, ortho=ortho)

    prompts = base_prompts([A, B], limit)
    jA, jB = trace_joint(model, tok, prompts, L, Compose([(A.key, cA), (B.key, cB)]), [cA, cB], mnt, bs)

    # jointly-trained gates for this exact (language, behaviour) pairing, if present
    jc = f"{run_dir}/compose/{B.slug}/sensing/joint_{A.slug}.pt"
    jcA = jcB = None
    try:
        blob = load_pt(jc)
        kA, kB = clas(A.slug, blob[A.key]), clas(B.slug, blob[B.key])
        jcA, jcB = trace_joint(model, tok, prompts, L, Compose([(A.key, kA), (B.key, kB)]), [kA, kB], mnt, bs)
    except (FileNotFoundError, SystemExit, KeyError):
        print(f"  (no jointclas gates at {jc})")

    # K-Steer: one joint gradient-step intervention (its own classifier, not a
    # composed/reused CLAS gate), traced via projection onto each attribute's
    # own direction -- see mech._trace.trace_ksteer for why that's the
    # comparable quantity to a_l here. Reuses the alpha sweep_ksteer.py already
    # picked for this exact pair; skipped if that sweep hasn't run yet.
    ksw = f"{run_dir}/compose/{B.slug}/sweeps/ksteer_{A.slug}.json"
    ksA = ksB = None
    try:
        from k_steer import KSteer, train_classifier
        best_alpha = json.load(open(ksw))["best"]["alpha"]
        clf, _ = train_classifier(model, tok, [A, B], n_layers(model) // 2, batch_size=bs)
        ks = KSteer(clf, [0, 1], [best_alpha, best_alpha], [], [])
        ksA, ksB = trace_ksteer(model, tok, prompts, L, ks, {A.key: dA, B.key: dB}, mnt, bs)
    except (FileNotFoundError, SystemExit, KeyError) as e:
        print(f"  (no k-steer sweep at {ksw}: {e})")
    print(f"  {A.key} + {B.key}: mean|cos(d_A,d_B)| = {sum(map(abs, ortho)) / len(ortho):.3f}")

    setup()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(10.8, 3.0))
    ax[0].plot(L, ortho, color=C[3], lw=2.4); ax[0].axhline(0, color="k", lw=0.6)
    ax[0].set_ylim(-1, 1); ax[0].set_title("Direction orthogonality (cosine)")
    for j, ph in enumerate(("prompt", "gen")):
        a = ax[j + 1]
        for tr, ls, lw, tag in ((jA, "-", 2.2, "joint"), (jcA, ":", 2.2, "jointclas"),
                                (ksA, "--", 1.8, "k-steer")):
            if tr is not None:
                a.plot(L, gate(tr, ph, L), color=C[0], ls=ls, lw=lw, label=f"{A.slug} {tag}")
        for tr, ls, lw, tag in ((jB, "-", 2.2, "joint"), (jcB, ":", 2.2, "jointclas"),
                                (ksB, "--", 1.8, "k-steer")):
            if tr is not None:
                a.plot(L, gate(tr, ph, L), color=C[1], ls=ls, lw=lw, label=f"{B.slug} {tag}")
        a.axhline(0, color="k", lw=0.6)
        a.set_title(f"Gate coefficient ({PHASE_LABEL[ph].lower()})")
    ax[1].legend(fontsize=8.5, loc="upper left", ncol=1, frameon=False)
    for a in ax:
        a.set_xlabel("Layer")
    save(fig, out)
    js = {"ortho": ortho, "gate": {}}
    for ph in ("prompt", "gen"):
        js["gate"][ph] = {"A_joint": gate(jA, ph, L), "B_joint": gate(jB, ph, L)}
        if jcA is not None:
            js["gate"][ph]["A_jointclas"] = gate(jcA, ph, L)
            js["gate"][ph]["B_jointclas"] = gate(jcB, ph, L)
        if ksA is not None:
            js["gate"][ph]["A_ksteer"] = gate(ksA, ph, L)
            js["gate"][ph]["B_ksteer"] = gate(ksB, ph, L)
    with open(out.rsplit(".", 1)[0] + ".json", "w") as f:
        json.dump(js, f, indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", default="de,cot:present",
                   help="space-separated pairs; each pair is two comma-separated attrs")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--run_dir", default="", help="default: runs/<slug of --model>")
    p.add_argument("--limit", type=int, default=48)
    p.add_argument("--max_new_tokens", type=int, default=32)
    p.add_argument("--batch_size", type=int, default=48)
    p.add_argument("--n_probe", type=int, default=150,
                   help="probe prompts per class for subspace_geometry's second-orthogonal-probe AUC")
    a = p.parse_args()
    a.run_dir = a.run_dir or run_dir_for(a.model)

    set_seed(0)
    model, tok = load_model(a.model)
    for spec in a.pairs.split():
        try:
            A, B = parse_attrs(spec)
            run_pair(model, tok, A, B, a.run_dir, a.limit, a.max_new_tokens, a.batch_size,
                     outpath(a.run_dir, "compose", f"compose_{A.slug}+{B.slug}"),
                     n_probe=a.n_probe,
                     subspace_out=outpath(a.run_dir, "compose", f"compose_subspace_{A.slug}+{B.slug}"))
        except (FileNotFoundError, SystemExit, KeyError) as e:
            print(f"skip {spec}: {e}")


if __name__ == "__main__":
    main()
