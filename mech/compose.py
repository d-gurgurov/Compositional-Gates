"""What happens in the composition? Direction orthogonality, and each attribute's
gate a_l -- independently-trained gates simply composed/added together (joint)
vs. gates trained together from the start (jointclas) -- over prompt tokens and
generated tokens. Beyond the signed gate value, three more readings of the
same trace: gate_abs (unsigned |a_l|, separate vs. joint -- "how hard is it
firing" regardless of push/pull direction), gate_joint_spread (the jointclas
gate's own mean +/- example-to-example p5-p95 band per layer, from already-
computed stats, no re-tracing), and gate_ratio (|joint|/|separate| per layer
-- where joint training amplifies or dampens a gate the most). Also a
second-orthogonal-probe subspace geometry (Marks & Tegmark-style "geometry of
truth", adapted to composition -- see subspace_geometry): does B stay
separable once A's steering direction is projected out? Plus a gate
coactivation plot (see plot_coactivation): the product of A's and B's mean
gate coefficient per layer, for the untrained composition (joint) vs. the
jointly-trained one (jointclas) -- does training the gates together change
whether/how much they fire at the same time, compared to just summing two
independently-tuned gates?

    python mech/compose.py --pairs de,cot:present ru,humor:funny
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, ".")
from attributes import parse_attrs  # noqa: E402
from directions import auc, collect, mean_diff  # noqa: E402
from steering import CLAS, Compose  # noqa: E402
from utils import MODEL, run_dir_for, load_model, load_pt, n_layers, set_seed  # noqa: E402
from mech._probes import base_prompts  # noqa: E402
from mech._style import C, SMALL, outpath, save, setup, standalone_legend  # noqa: E402
from mech._trace import trace_joint  # noqa: E402


def gate(t, ph, L):
    return [None if t[ph][l] is None else t[ph][l]["alpha"] for l in L]


def gate_abs(t, ph, L):
    """Mean |gate coefficient| per layer -- how hard a gate fires regardless
    of push/pull direction (the signed mean in gate() can hide this: a gate
    that's +1 half the time and -1 half the time averages to 0 but is firing
    hard throughout)."""
    return [None if t[ph][l] is None else abs(t[ph][l]["alpha"]) for l in L]


def gate_band(t, ph, L):
    """(p5, p95) of the gate coefficient per layer -- example-to-example
    spread, already computed by mech._trace._summ (no re-tracing needed)."""
    lo = [None if t[ph][l] is None else t[ph][l]["alpha_p5"] for l in L]
    hi = [None if t[ph][l] is None else t[ph][l]["alpha_p95"] for l in L]
    return lo, hi


def coactivate(gA, gB):
    """Per layer, the product of the two attributes' mean gate coefficients --
    large positive = both gates pushing hard at once in the same sense, near
    zero = at most one is active there, negative = pulling in opposite
    senses. This is at the per-layer MEAN-gate resolution already traced
    here (mech._trace.trace_joint's own _summ already collapses over
    tokens), not a token-level correlation -- that would need raw per-token
    alpha, which isn't retained by the current capture."""
    return [None if a is None or b is None else a * b for a, b in zip(gA, gB)]


def plot_coactivation(jA, jB, jcA, jcB, L, stem):
    if jcA is None:
        print("  (no jointclas gates -- skipping coactivation plot)")
        return
    setup()
    import matplotlib.pyplot as plt
    for ph in ("prompt", "gen"):
        coact_joint = coactivate(gate(jA, ph, L), gate(jB, ph, L))
        coact_jointclas = coactivate(gate(jcA, ph, L), gate(jcB, ph, L))
        fig, a = plt.subplots(figsize=SMALL)
        a.plot(L, coact_joint, color=C[4], lw=2.2, label="Composed (untrained)")
        a.plot(L, coact_jointclas, color=C[0], lw=2.2, label="Jointly trained")
        a.axhline(0, color="k", lw=0.6)
        a.set_xlabel("Layer"); a.set_ylabel("Gate coactivation (A × B)")
        a.legend(loc="best")
        save(fig, f"{stem}_coactivation_{ph}.pdf")
    return {ph: {"joint": coactivate(gate(jA, ph, L), gate(jB, ph, L)),
                "jointclas": coactivate(gate(jcA, ph, L), gate(jcB, ph, L))}
           for ph in ("prompt", "gen")}


def combined_magnitude(gA, gB, cos):
    """||delta_A + delta_B|| per layer, exactly -- delta_x = alpha_x * d_x with
    d_x a fixed *unit* direction (mean_diff always normalizes), so this is the
    law of cosines on the two (signed) gate coefficients and cos(d_A, d_B):
    ||delta_A+delta_B|| = sqrt(a^2 + b^2 + 2ab*cos). No raw vectors needed."""
    return [None if a is None or b is None or c is None else
            (a * a + b * b + 2 * a * b * c) ** 0.5
            for a, b, c in zip(gA, gB, cos)]


def plot_interference(jA, jB, jcA, jcB, ortho, L, stem):
    """Do the two gates coexist, or cancel each other out? Plots the actual
    combined injected vector's magnitude, ||delta_A+delta_B|| (exact, see
    combined_magnitude), against the naive no-interference bound |a_A|+|a_B|
    -- separate (independently-trained gates simply composed) vs. joint
    (trained together), when available. By the triangle inequality the ratio
    is always in [0,1]: near 1 means the two barely interfere; well below 1
    means they're pulling against each other and losing effective steering
    strength -- this is the plot to check "do the gates learn to coexist
    without canceling out"."""
    setup()
    import matplotlib.pyplot as plt

    def ratio(gA, gB):
        naive = [None if a is None or b is None else abs(a) + abs(b) for a, b in zip(gA, gB)]
        comb = combined_magnitude(gA, gB, ortho)
        return [None if c is None or n is None or n < 1e-6 else c / n for c, n in zip(comb, naive)]

    out = {}
    for ph in ("prompt", "gen"):
        r_sep = ratio(gate(jA, ph, L), gate(jB, ph, L))
        out[ph] = {"separate": r_sep}
        fig, a = plt.subplots(figsize=SMALL)
        a.plot(L, r_sep, color=C[4], lw=2.2, label="Separate")
        if jcA is not None:
            r_joint = ratio(gate(jcA, ph, L), gate(jcB, ph, L))
            out[ph]["joint"] = r_joint
            a.plot(L, r_joint, color=C[0], lw=2.2, label="Joint")
        a.axhline(1, color="k", lw=0.5, ls=":")
        a.set_ylim(0, 1.05); a.set_xlabel("Layer"); a.set_ylabel("Combined / naive-sum magnitude")
        a.legend(loc="best", fontsize=6.5, frameon=False)
        save(fig, f"{stem}_interference_{ph}.pdf")
    return out


def plot_gate_scatter(jA, jB, jcA, jcB, L, stem):
    """Each layer as one point (a_A, a_B) -- the two gates' actual coefficients
    plotted against each other. Same-sign quadrants (both push, or both pull)
    mean the gates are pulling in compatible senses along their own axes;
    opposite-sign quadrants mean they're actively fighting -- a more visual,
    per-layer companion to the interference-ratio summary above. Separate vs.
    joint, when available."""
    setup()
    import matplotlib.pyplot as plt
    for ph in ("prompt", "gen"):
        aS, bS = gate(jA, ph, L), gate(jB, ph, L)
        fig, a = plt.subplots(figsize=SMALL)
        a.plot(aS, bS, "o-", color=C[4], ms=3.5, lw=0.8, alpha=0.85, label="Separate")
        if jcA is not None:
            aJ, bJ = gate(jcA, ph, L), gate(jcB, ph, L)
            a.plot(aJ, bJ, "o-", color=C[0], ms=3.5, lw=0.8, alpha=0.85, label="Joint")
        a.axhline(0, color="0.6", lw=0.5); a.axvline(0, color="0.6", lw=0.5)
        a.set_xlabel("A's gate"); a.set_ylabel("B's gate")
        a.legend(loc="best", fontsize=6.5, frameon=False)
        save(fig, f"{stem}_gate_scatter_{ph}.pdf")


def sign_agreement(gA, gB):
    """Fraction of layers where the two gates aren't actively opposing each
    other (a_A * a_B >= 0 -- same sign, or one of them off). 1.0 = never
    fighting, 0.0 = opposite signs at every layer."""
    pairs = [(a, b) for a, b in zip(gA, gB) if a is not None and b is not None]
    if not pairs:
        return None
    return sum(1 for a, b in pairs if a * b >= 0) / len(pairs)


def plot_sign_agreement(jA, jB, jcA, jcB, L, stem):
    """Bar chart: fraction of layers where the two gates don't oppose each
    other, separate vs. joint (when available) -- a blunter (sign-only,
    magnitude-blind) but very legible companion to the interference ratio."""
    setup()
    import matplotlib.pyplot as plt
    out = {}
    for ph in ("prompt", "gen"):
        sep = sign_agreement(gate(jA, ph, L), gate(jB, ph, L))
        out[ph] = {"separate": sep}
        bars, vals, cols = ["Separate"], [sep], [C[4]]
        if jcA is not None:
            joint = sign_agreement(gate(jcA, ph, L), gate(jcB, ph, L))
            out[ph]["joint"] = joint
            bars.append("Joint"); vals.append(joint); cols.append(C[0])
        fig, a = plt.subplots(figsize=SMALL)
        a.bar(bars, vals, color=cols, width=0.55)
        a.set_ylim(0, 1.05); a.set_ylabel("Sign agreement rate")
        save(fig, f"{stem}_gate_signagree_{ph}.pdf")
    return out


def orthogonalize(h, d):
    """h: (N,k) activations, d: (k,) unit vector -> h with the d-component
    removed, row-wise (project out d, like the paper's theta-constrained probe)."""
    return h - (h @ d).unsqueeze(-1) * d


def margin(scores, labels):
    """Standardized class separation (Cohen's d / d-prime) of a 1D probe score:
    (mean_pos - mean_neg) / pooled within-class std. Unlike AUC, this has no
    ceiling -- once B is confidently linearly separable, AUC pins at 1.000 for
    both the raw and A-orthogonalized probe and can't show a further effect;
    margin keeps growing/shrinking with how far apart and how tight the two
    score distributions are, so it stays informative in exactly the regime
    where AUC saturates."""
    pos, neg = scores[labels == 1], scores[labels == 0]
    pooled_std = torch.sqrt((pos.var(unbiased=True) + neg.var(unbiased=True)) / 2)
    return float((pos.mean() - neg.mean()) / (pooled_std + 1e-8))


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

    # Held-out split, stratified by class and fixed at 600/class train, 300/class
    # test (falls back to the same 2:1 ratio, using everything available, for an
    # attribute with fewer than 900/class probe prompts, e.g. jailbreak caps at
    # 260/class). Stratifying (splitting each class separately, not the pooled
    # pos+neg list) keeps both halves exactly class-balanced regardless of
    # count; fitting d_b_raw/d_b_prime on train and scoring on a disjoint test
    # half avoids the in-sample overfitting that saturates AUC near 1.0 for
    # both curves regardless of true separability -- the "raw and perp. look
    # identical" symptom this split fixes.
    g = torch.Generator().manual_seed(0)
    n_pos = len(pos)

    def _split(idx, n_train_want=600):
        n_tr = min(n_train_want, round(len(idx) * 2 / 3))
        return idx[:n_tr], idx[n_tr:]

    pos_tr, pos_te = _split(torch.randperm(n_pos, generator=g))
    neg_tr, neg_te = _split(n_pos + torch.randperm(len(neg), generator=g))
    tr, te = torch.cat([pos_tr, neg_tr]), torch.cat([pos_te, neg_te])
    labels_tr, labels_te = labels[tr], labels[te]

    def _bootstrap_std(scores, labs, n_boot=200, seed=0):
        """Bootstrap std (stratified resampling of the held-out test set) of
        AUC and margin for one score vector -- how much finite-test-sample
        noise alone could move these statistics, for a std band around the
        raw/orth curves."""
        gb = torch.Generator().manual_seed(seed)
        pi, ni = (labs == 1).nonzero(as_tuple=True)[0], (labs == 0).nonzero(as_tuple=True)[0]
        aucs, mars = [], []
        for _ in range(n_boot):
            idx = torch.cat([pi[torch.randint(len(pi), (len(pi),), generator=gb)],
                             ni[torch.randint(len(ni), (len(ni),), generator=gb)]])
            aucs.append(auc(scores[idx], labs[idx]))
            mars.append(margin(scores[idx], labs[idx]))
        return float(torch.tensor(aucs).std()), float(torch.tensor(mars).std())

    (auc_raw, auc_orth, mar_raw, mar_orth, rot, dA_unit, dBp,
     auc_raw_sd, auc_orth_sd, mar_raw_sd, mar_orth_sd) = [], [], [], [], [], {}, {}, [], [], [], []
    for l in layers:
        h = acts[l].float()
        h_tr, h_te = h[tr], h[te]
        d_a = dA[l].float()
        d_a = d_a / d_a.norm()
        d_b_raw = mean_diff(h_tr, labels_tr)
        d_b_prime = mean_diff(orthogonalize(h_tr, d_a), labels_tr)
        s_raw, s_orth = h_te @ d_b_raw, orthogonalize(h_te, d_a) @ d_b_prime
        auc_raw.append(auc(s_raw, labels_te))
        auc_orth.append(auc(s_orth, labels_te))
        mar_raw.append(margin(s_raw, labels_te))
        mar_orth.append(margin(s_orth, labels_te))
        a_sd, m_sd = _bootstrap_std(s_raw, labels_te)
        auc_raw_sd.append(a_sd); mar_raw_sd.append(m_sd)
        a_sd, m_sd = _bootstrap_std(s_orth, labels_te)
        auc_orth_sd.append(a_sd); mar_orth_sd.append(m_sd)
        rot.append(float(F.cosine_similarity(d_b_raw, d_b_prime, dim=0)))
        dA_unit[l], dBp[l] = d_a, d_b_prime

    mean_drop = sum(r - o for r, o in zip(auc_raw, auc_orth)) / len(layers)
    mean_mdrop = sum(r - o for r, o in zip(mar_raw, mar_orth)) / len(layers)
    print(f"  {A.key} -| {B.key}: AUC({B.slug}) raw={sum(auc_raw)/len(layers):.3f} "
          f"perp-{A.slug}={sum(auc_orth)/len(layers):.3f}  mean drop={mean_drop:+.3f}  |  "
          f"margin raw={sum(mar_raw)/len(layers):.3f} perp={sum(mar_orth)/len(layers):.3f} "
          f"mean drop={mean_mdrop:+.3f}")

    setup()
    import matplotlib.pyplot as plt
    depths = [round(f * layers[-1]) for f in (0.25, 0.5, 0.75, 0.95)]
    stem = out.rsplit(".", 1)[0]
    y = labels.numpy()

    # 4 scatter panels (one per depth), one file each -- no title, the depth
    # is in the filename; legend (B+/B-) is the same for all 4, so it's one
    # standalone file (scatter_legend.pdf) rather than repeated on each panel.
    scatter_hl = None
    for l in depths:
        h = acts[l].float()
        P = torch.stack([h @ dA_unit[l], h @ dBp[l]], -1).numpy()
        fig, a = plt.subplots(figsize=SMALL)
        for lab, col, name in ((1, C[0], f"{B.slug}+"), (0, C[1], f"{B.slug}-")):
            m = y == lab
            a.scatter(P[m, 0], P[m, 1], s=10, color=col, alpha=0.55, lw=0, label=name)
        a.axhline(0, color="0.6", lw=0.4); a.axvline(0, color="0.6", lw=0.4)
        a.set_xticks([]); a.set_yticks([])
        a.set_xlabel("Projection onto A"); a.set_ylabel("Projection onto B (⊥ A)")
        scatter_hl = a.get_legend_handles_labels()
        save(fig, f"{stem}_scatter_L{l}.pdf")
    standalone_legend(f"{stem}_scatter_legend.pdf", *scatter_hl)

    def _band(a, mean, sd, color):
        lo = [m - s for m, s in zip(mean, sd)]
        hi = [m + s for m, s in zip(mean, sd)]
        a.fill_between(layers, lo, hi, color=color, alpha=0.18, lw=0)

    # 4 summary line panels, one file each -- no title, ylabel says what it is.
    # AUC keeps its legend inline (Raw/Perp.) rather than as a standalone file --
    # short enough and specific to reading this one plot correctly. Shaded band
    # is a bootstrap std of the statistic over the held-out test set (sampling
    # noise, not a claim about layer-to-layer variability).
    fig, a = plt.subplots(figsize=SMALL)
    _band(a, auc_raw, auc_raw_sd, C[1]); _band(a, auc_orth, auc_orth_sd, C[3])
    a.plot(layers, auc_raw, color=C[1], label="Full signal")
    a.plot(layers, auc_orth, color=C[3], ls="--", label="A removed")
    a.axhline(0.5, color="k", lw=0.5, ls=":")
    a.set_ylim(0.45, 1.02); a.set_xlabel("Layer"); a.set_ylabel("Separability (AUC)")
    a.legend(loc="best")
    save(fig, f"{stem}_auc.pdf")

    fig, a = plt.subplots(figsize=SMALL)
    a.plot(layers, [r - o for r, o in zip(auc_raw, auc_orth)], color=C[4])
    a.axhline(0, color="k", lw=0.6)
    a.set_xlabel("Layer"); a.set_ylabel("Separability drop")
    save(fig, f"{stem}_aucdrop.pdf")

    # Margin (Cohen's d of the probe score) -- AUC's ceiling-free companion.
    # Once B is confidently separable, AUC pins at 1.000 for both curves and a
    # real entanglement effect becomes invisible to it; margin keeps moving.
    fig, a = plt.subplots(figsize=SMALL)
    _band(a, mar_raw, mar_raw_sd, C[1]); _band(a, mar_orth, mar_orth_sd, C[3])
    a.plot(layers, mar_raw, color=C[1], label="Full signal")
    a.plot(layers, mar_orth, color=C[3], ls="--", label="A removed")
    a.axhline(0, color="k", lw=0.5, ls=":")
    a.set_xlabel("Layer"); a.set_ylabel("Separability (margin)")
    a.legend(loc="best")
    save(fig, f"{stem}_margin.pdf")

    fig, a = plt.subplots(figsize=SMALL)
    a.plot(layers, [r - o for r, o in zip(mar_raw, mar_orth)], color=C[4])
    a.axhline(0, color="k", lw=0.6)
    a.set_xlabel("Layer"); a.set_ylabel("Margin drop")
    save(fig, f"{stem}_margindrop.pdf")

    fig, a = plt.subplots(figsize=SMALL)
    a.plot(layers, rot, color=C[2]); a.set_ylim(-1, 1)
    a.axhline(0, color="k", lw=0.6)
    a.set_xlabel("Layer"); a.set_ylabel("Direction rotation")
    save(fig, f"{stem}_rotation.pdf")

    if ortho is not None:
        fig, a = plt.subplots(figsize=SMALL)
        a.plot(layers, ortho, color=C[3]); a.set_ylim(-1, 1)
        a.axhline(0, color="k", lw=0.6)
        a.set_xlabel("Layer"); a.set_ylabel("Orthogonality")
        save(fig, f"{stem}_orthogonality.pdf")
    with open(out.rsplit(".", 1)[0] + ".json", "w") as f:
        json.dump({"auc_raw": auc_raw, "auc_orth": auc_orth, "rotation": rot,
                   "auc_raw_std": auc_raw_sd, "auc_orth_std": auc_orth_sd,
                   "mean_auc_drop": mean_drop, "margin_raw": mar_raw, "margin_orth": mar_orth,
                   "margin_raw_std": mar_raw_sd, "margin_orth_std": mar_orth_sd,
                   "mean_margin_drop": mean_mdrop, "depths": depths}, f, indent=1)


def run_pair(model, tok, A, B, run_dir, limit, mnt, bs, out, n_probe=900, subspace_out=None):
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

    print(f"  {A.key} + {B.key}: mean|cos(d_A,d_B)| = {sum(map(abs, ortho)) / len(ortho):.3f}")

    setup()
    import matplotlib.pyplot as plt
    stem = out.rsplit(".", 1)[0]

    fig, a = plt.subplots(figsize=SMALL)
    a.plot(L, ortho, color=C[3], lw=2.4); a.axhline(0, color="k", lw=0.6)
    a.set_ylim(-1, 1); a.set_xlabel("Layer"); a.set_ylabel("Orthogonality")
    save(fig, f"{stem}_orthogonality.pdf")

    for ph in ("prompt", "gen"):
        fig, a = plt.subplots(figsize=SMALL)
        # gate plots show: separate (independently-trained CLAS gates, simply
        # composed/added together at inference, dotted) vs. joint (trained
        # together from the start, solid), if present, generically labeled A/B
        # (color) so this reads the same regardless of which pair it's for.
        # k-steer and a solo/alone trace are left out -- this plot is
        # specifically about the separate-vs-co-trained axis.
        for tr, ls, lw, tag in ((jA, ":", 2.2, "separate"), (jcA, "-", 2.2, "joint")):
            if tr is not None:
                a.plot(L, gate(tr, ph, L), color=C[0], ls=ls, lw=lw, label=f"A ({tag})")
        for tr, ls, lw, tag in ((jB, ":", 2.2, "separate"), (jcB, "-", 2.2, "joint")):
            if tr is not None:
                a.plot(L, gate(tr, ph, L), color=C[1], ls=ls, lw=lw, label=f"B ({tag})")
        a.axhline(0, color="k", lw=0.6)
        a.set_xlabel("Layer"); a.set_ylabel("Gate coefficient")
        a.legend(loc="best", fontsize=6.5, frameon=False)
        save(fig, f"{stem}_gate_{ph}.pdf")

        # Magnitude: |gate|, separate vs. joint. The signed plot above can
        # hide a gate that's firing hard but flipping sign across examples/
        # tokens (mean near 0 looks "off" when it isn't) -- this is the
        # unsigned reading, "how hard is it firing" regardless of direction.
        fig, a = plt.subplots(figsize=SMALL)
        for tr, ls, lw, tag in ((jA, ":", 2.2, "separate"), (jcA, "-", 2.2, "joint")):
            if tr is not None:
                a.plot(L, gate_abs(tr, ph, L), color=C[0], ls=ls, lw=lw, label=f"A ({tag})")
        for tr, ls, lw, tag in ((jB, ":", 2.2, "separate"), (jcB, "-", 2.2, "joint")):
            if tr is not None:
                a.plot(L, gate_abs(tr, ph, L), color=C[1], ls=ls, lw=lw, label=f"B ({tag})")
        a.set_ylim(bottom=0); a.set_xlabel("Layer"); a.set_ylabel("Gate magnitude |a|")
        a.legend(loc="best", fontsize=6.5, frameon=False)
        save(fig, f"{stem}_gate_magnitude_{ph}.pdf")

        if jcA is not None:
            # Joint gate specifically: mean +/- example-to-example spread
            # (p5-p95, already computed per layer) -- how consistent vs. how
            # adaptive the trained-together gate is, layer by layer.
            fig, a = plt.subplots(figsize=SMALL)
            for tr, col, name in ((jcA, C[0], "A"), (jcB, C[1], "B")):
                lo, hi = gate_band(tr, ph, L)
                a.fill_between(L, lo, hi, color=col, alpha=0.18, lw=0)
                a.plot(L, gate(tr, ph, L), color=col, lw=2.2, label=f"{name} (joint)")
            a.axhline(0, color="k", lw=0.6)
            a.set_xlabel("Layer"); a.set_ylabel("Gate coefficient")
            a.legend(loc="best", fontsize=6.5, frameon=False)
            save(fig, f"{stem}_gate_joint_spread_{ph}.pdf")

            # log2(|joint| / |separate|) per layer -- where does joint training
            # amplify or dampen a gate relative to just composing the
            # independently-trained ones. A plain ratio of two independently
            # noisy per-layer values swings wildly (this data: 0.01x-25x) and
            # a couple of spikes dominate a linear axis; the log ratio makes a
            # 25x rise and a 0.04x drop equally visible (symmetric around the
            # 0 reference line = "no change") instead of one drowning out the
            # rest -- the standard fix for a ratio-of-point-estimates plot.
            fig, a = plt.subplots(figsize=SMALL)
            for gA_t, gJ_t, col, name in ((jA, jcA, C[0], "A"), (jB, jcB, C[1], "B")):
                sep, joi = gate_abs(gA_t, ph, L), gate_abs(gJ_t, ph, L)
                ratio = [None if s is None or j is None else math.log2((j + 1e-6) / (s + 1e-6))
                        for s, j in zip(sep, joi)]
                a.plot(L, ratio, color=col, lw=2.2, label=name)
            a.axhline(0, color="k", lw=0.6, ls=":")
            a.set_xlabel("Layer"); a.set_ylabel("log2(|Joint| / |Separate|)")
            a.legend(loc="best", fontsize=6.5, frameon=False)
            save(fig, f"{stem}_gate_ratio_{ph}.pdf")

    coact = plot_coactivation(jA, jB, jcA, jcB, L, stem)
    interference = plot_interference(jA, jB, jcA, jcB, ortho, L, stem)
    plot_gate_scatter(jA, jB, jcA, jcB, L, stem)
    sign_agree = plot_sign_agreement(jA, jB, jcA, jcB, L, stem)

    js = {"ortho": ortho, "gate": {}, "interference": interference, "sign_agreement": sign_agree}
    for ph in ("prompt", "gen"):
        js["gate"][ph] = {"A_joint": gate(jA, ph, L), "B_joint": gate(jB, ph, L),
                          "A_joint_abs": gate_abs(jA, ph, L), "B_joint_abs": gate_abs(jB, ph, L)}
        if jcA is not None:
            js["gate"][ph]["A_jointclas"] = gate(jcA, ph, L)
            js["gate"][ph]["B_jointclas"] = gate(jcB, ph, L)
            js["gate"][ph]["A_jointclas_abs"] = gate_abs(jcA, ph, L)
            js["gate"][ph]["B_jointclas_abs"] = gate_abs(jcB, ph, L)
            js["gate"][ph]["A_jointclas_p5"], js["gate"][ph]["A_jointclas_p95"] = gate_band(jcA, ph, L)
            js["gate"][ph]["B_jointclas_p5"], js["gate"][ph]["B_jointclas_p95"] = gate_band(jcB, ph, L)
    if coact is not None:
        js["coactivation"] = coact
    with open(out.rsplit(".", 1)[0] + ".json", "w") as f:
        json.dump(js, f, indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--pairs", nargs="+", default=["de,cot:present"],
                   help="one or more pairs, each pair two comma-separated attrs, e.g. "
                        "--pairs de,cot:present ru,humor:funny (separate shell words, not one "
                        "quoted string -- sbatch-job.sh's own single-quote wrapping breaks on "
                        "a single string containing spaces, silently dropping later flags)")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--run_dir", default="", help="default: runs/<slug of --model>")
    p.add_argument("--limit", type=int, default=48)
    p.add_argument("--max_new_tokens", type=int, default=32)
    p.add_argument("--batch_size", type=int, default=48)
    p.add_argument("--n_probe", type=int, default=900,
                   help="probe prompts per class for subspace_geometry's second-orthogonal-probe "
                        "AUC (held-out train/test split, so this is per class before the 50/50 "
                        "split -- matches the n_probe used elsewhere for fitting steering directions)")
    a = p.parse_args()
    a.run_dir = a.run_dir or run_dir_for(a.model)

    set_seed(0)
    model, tok = load_model(a.model)
    for spec in a.pairs:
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
