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
separable once A's steering direction is projected out? Plus a combined
sign-agreement/coactivation plot (see plot_gate_behavior): does training the
gates together change whether/how much they fire at the same time and in
the same sense, compared to just summing two independently-tuned gates?

Also, the composed analogue of bounds.py/logitlens.py's single-attribute
characterization: baseline / both-attributes-instructed / CAA-composed (two
independently-tuned constant alphas, summed) / CLAS-composed (the two trained
gates, summed -- the same construction the gate-composition analysis above
already uses) -- see bounds_pair (projection/norm/delta, plus PCA+EMD-vs-
instructed) and logitlens_pair (KL-from-prompted). Each attribute in the pair
is traced on its own direction, then averaged into one series, so the exact
same plotting code as the single-attribute bounds_<attr>_*.pdf /
logitlens_<attr>.pdf runs here (compose_<pair>_bounds_*.pdf /
compose_<pair>_logitlens.pdf) under pair steering instead of solo steering.

    python src/mech/compose.py --pairs de,cot:present ru,humor:funny
"""
from __future__ import annotations

import argparse
import json
import math
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "src")
from attributes import attrs_slug, instruction, parse_attrs  # noqa: E402
from compose_eval import build_compose, build_joint_compose  # noqa: E402
from directions import auc, collect, mean_diff  # noqa: E402
from steering import CLAS, Compose, LAS  # noqa: E402
from utils import MODEL, run_dir_for, load_model, load_pt, n_layers, set_seed  # noqa: E402
from mech._pca import depth_layers, fit_project  # noqa: E402
from mech._probes import base_prompts  # noqa: E402
from mech._style import C, SMALL, disp, outpath, save, setup, standalone_legend  # noqa: E402
from mech._trace import _gen, _prompt, rec_fn, trace_joint, zero_probe  # noqa: E402
from mech.bounds import best_alpha, capture_last, pca_emd, plot_delta, plot_raw  # noqa: E402
from mech.logitlens import lens  # noqa: E402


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




def combined_magnitude(gA, gB, cos):
    """||delta_A + delta_B|| per layer, exactly -- delta_x = alpha_x * d_x with
    d_x a fixed *unit* direction (mean_diff always normalizes), so this is the
    law of cosines on the two (signed) gate coefficients and cos(d_A, d_B):
    ||delta_A+delta_B|| = sqrt(a^2 + b^2 + 2ab*cos). No raw vectors needed."""
    return [None if a is None or b is None or c is None else
            (a * a + b * b + 2 * a * b * c) ** 0.5
            for a, b, c in zip(gA, gB, cos)]


def plot_interference(jA, jB, jcA, jcB, ortho, L, stem, lA=None, lB=None):
    """Do the two gates coexist, or cancel each other out? Plots the actual
    combined injected vector's magnitude, ||delta_A+delta_B|| (exact, see
    combined_magnitude), against the naive no-interference bound |a_A|+|a_B|
    -- CAA (two independently-tuned constant alphas, simply composed), CLAS
    separate (independently-trained gates simply composed), and Joint-CLAS
    (trained together), when available. By the triangle inequality the ratio
    is always in [0,1]: near 1 means the two barely interfere; well below 1
    means they're pulling against each other and losing effective steering
    strength -- this is the plot to check "do the gates learn to coexist
    without canceling out", and whether that's specifically a CLAS-vs-CAA
    story or a joint-training-vs-everything-else one.
    (An orthogonality-corrected version -- dividing by sqrt(a_A^2+a_B^2), the
    perfectly-orthogonal-case magnitude, instead of |a_A|+|a_B| -- was tried
    and reverted: since the measured directions already sit at mean|cos|~0.05,
    that version is mathematically capped within ~5% of 1 regardless of
    training, and collapsed every method to indistinguishable ~1.00 on all
    3 models tested. This version's floor is geometry-driven too, but at
    least resolves a real difference between methods.)"""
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
        if lA is not None:
            r_caa = ratio(gate(lA, ph, L), gate(lB, ph, L))
            out[ph]["caa"] = r_caa
            a.plot(L, r_caa, color=C[1], lw=2.2, label="CAA")
        a.plot(L, r_sep, color=C[4], lw=2.2, label="CLAS (separate)")
        if jcA is not None:
            r_joint = ratio(gate(jcA, ph, L), gate(jcB, ph, L))
            out[ph]["joint"] = r_joint
            a.plot(L, r_joint, color=C[0], lw=2.2, label="Joint-CLAS")
        a.axhline(1, color="k", lw=0.5, ls=":")
        a.set_ylim(0, 1.05); a.set_xlabel("Layer"); a.set_ylabel("Combined / naive-sum magnitude")
        a.legend(loc="best", fontsize=6.5, frameon=False)
        save(fig, f"{stem}_interference_{ph}.pdf")
    return out


def raw_gate(model, tok, prompts, layers, subA, subB, mnt, bs, phase="gen"):
    """Per-token, per-layer alpha for a pair, with _trace._summ's mean-over-
    tokens collapse skipped -- straight from mech._trace._gen/_prompt, which
    already produce exactly this (raw per-token tensors) right before
    trace_joint reduces it to a scalar. phase="gen" (generated tokens) or
    "prompt" (prompt tokens). -> (gA, gB), each {layer: 1D tensor}, token i
    in gA[l] and gB[l] is the same token (both subs are hooked on the same
    forward calls, same batch order)."""
    fn = Compose([("A", subA), ("B", subB)])
    if phase == "gen":
        rA, rB = _gen(model, tok, prompts, layers, fn, [subA, subB], mnt, bs)
    else:
        rA, rB = _prompt(model, tok, prompts, layers, fn, [subA, subB], bs)
    return {l: rA[l]["alpha"] for l in layers}, {l: rB[l]["alpha"] for l in layers}


def per_layer_sign_agreement(gA, gB, layers):
    """Per-layer fraction of tokens where the two gates agree in sign -- the
    genuine per-layer trend sign_agreement() throws away (that one pools
    every layer into a single fraction). Needs raw per-token values
    (raw_gate), not the per-layer mean trace_joint/_summ already reduces
    everything else here to. -> list over layers, None where there's no
    data for that layer."""
    out = []
    for l in layers:
        a, b = gA[l], gB[l]
        out.append(None if a.numel() == 0 else float(((a * b) >= 0).float().mean()))
    return out


def per_token_interference(gA, gB, ortho, layers):
    """Per-token interference ratio -- combined_magnitude's law-of-cosines
    trick applied to each token's OWN pair of gate values instead of the
    per-layer mean, then averaged over layers per token. Unlike
    plot_interference's ratio (mean gate per layer, collapsed across tokens
    *before* combining -- a "mean of means" that a token-level split could
    fail to represent), this keeps the token-to-token spread: a pair that
    cancels badly for a minority of tokens but fine on average looks
    identical to "no interference" under the old metric but shows up here as
    a long low tail. -> 1D array, one ratio per token (averaged over layers)."""
    per_layer = []
    for c, l in zip(ortho, layers):
        a, b = gA[l], gB[l]
        if a.numel() == 0 or b.numel() == 0:
            continue
        comb = (a * a + b * b + 2 * a * b * c).sqrt()
        naive = a.abs() + b.abs()
        per_layer.append(torch.where(naive > 1e-6, comb / naive, torch.ones_like(naive)))
    if not per_layer:
        return torch.zeros(0)
    return torch.stack(per_layer, 0).mean(0)


def plot_interference_violin(model, tok, pairs, run_dir, limit, mnt, bs, out_dir):
    """The per-token companion to plot_interference/compose_interference_bar
    (both mean-of-means over the same per-layer gate averages) -- one violin
    plot per pair, CAA vs. CLAS-separate vs. Joint-CLAS (when present), each
    violin the full per-token interference-ratio distribution (mean over
    layers, generated tokens only -- matches compose_table's own "gen only
    for the table numbers" convention)."""
    setup()
    import matplotlib.pyplot as plt
    L = list(range(n_layers(model)))

    def clas(slug, blob=None):
        D = load_pt(f"{run_dir}/directions/directions_{slug}.pt")["directions"]
        m = CLAS(D.to(model.device), L).to(model.device)
        m.load_state_dict((blob or load_pt(f"{run_dir}/sensing/sensing_{slug}.pt"))["state_dict"])
        return m

    for spec in pairs:
        A, B = parse_attrs(spec)
        dA = load_pt(f"{run_dir}/directions/directions_{A.slug}.pt")["directions"].to(model.device)
        dB = load_pt(f"{run_dir}/directions/directions_{B.slug}.pt")["directions"].to(model.device)
        ortho = [float(F.cosine_similarity(dA[l].float().cpu(), dB[l].float().cpu(), dim=0)) for l in L]
        alphaA, alphaB = best_alpha(run_dir, A.slug), best_alpha(run_dir, B.slug)
        lasA, lasB = LAS(dA, alphaA), LAS(dB, alphaB)
        cA, cB = clas(A.slug), clas(B.slug)
        prompts = base_prompts([A, B], limit)

        series = [("CAA", lasA, lasB), ("CLAS\n(separate)", cA, cB)]
        jc = f"{run_dir}/compose/{B.slug}/sensing/joint_{A.slug}.pt"
        try:
            blob = load_pt(jc)
            jcA, jcB = clas(A.slug, blob[A.key]), clas(B.slug, blob[B.key])
            series.append(("Joint-CLAS", jcA, jcB))
        except (FileNotFoundError, SystemExit, KeyError):
            print(f"  (no jointclas gates at {jc} -- violin skips Joint-CLAS for {spec})")

        dists = []
        for _, subA, subB in series:
            gA, gB = raw_gate(model, tok, prompts, L, subA, subB, mnt, bs)
            dists.append(per_token_interference(gA, gB, ortho, L).numpy())

        fig, ax = plt.subplots(figsize=SMALL)
        vp = ax.violinplot(dists, showmeans=True, showextrema=False)
        for i, body in enumerate(vp["bodies"]):
            body.set_facecolor([C[1], C[4], C[0]][i % 3]); body.set_alpha(0.7)
        ax.set_xticks(range(1, len(series) + 1)); ax.set_xticklabels([s[0] for s in series], fontsize=7.5)
        ax.axhline(1, color="k", lw=0.5, ls=":")
        ax.set_ylim(0, 1.15); ax.set_ylabel("Per-token combined / naive-sum magnitude")
        save(fig, f"{out_dir}/interference_violin_{A.slug}+{B.slug}.pdf")
        print(f"  {spec}: " + ", ".join(f"{name.strip()} median={float(torch.tensor(d).median()):.3f}"
                                        for (name, _, _), d in zip(series, dists)))


def h_shift_stats(hb, ha, hbb, hc, L):
    """Per layer: does the *actually observed* combined activation shift
    equal the sum of what each attribute's steering does alone -- the literal
    test of linear superposition in the network's own processing, not in the
    injected vectors (plot_interference never touches h at all). shift_X =
    h_X[l] - h_baseline[l], full d-dim, per example; naive = shift_A_alone +
    shift_B_alone (what you'd get if the two attributes' effects on the
    residual stream simply added, with no cross-talk). This is where real
    interference actually happens: sensing_joint.py's own docstring is about
    exactly this -- a later layer's gate reads a residual already shifted by
    the OTHER attribute's earlier-layer delta, something no injected-vector
    geometry can see, only the real captured activations can.
    -> (ratio, cos), each a list over L: ratio = ||shift_composed|| /
    ||naive|| (magnitude -- near 1 good, well below 1 cancelling, mirrors
    plot_interference's reading); cos = cosine(shift_composed, naive)
    (direction -- does the real effect still point where linear superposition
    would predict, independent of magnitude). Both mean-pooled over examples."""
    ratio, cos = [], []
    for l in L:
        shift_a = torch.as_tensor(ha[l] - hb[l])
        shift_b = torch.as_tensor(hbb[l] - hb[l])
        shift_c = torch.as_tensor(hc[l] - hb[l])
        naive = shift_a + shift_b
        num, den = shift_c.norm(dim=-1), naive.norm(dim=-1)
        ratio.append(float(torch.where(den > 1e-6, num / den, torch.ones_like(den)).mean()))
        cos.append(float(F.cosine_similarity(shift_c, naive, dim=-1).mean()))
    return ratio, cos


def plot_h_interference(model, tok, pairs, run_dir, limit, mnt, bs, out_dir):
    """The activation-space companion to plot_interference: same "do the two
    attributes coexist or cancel" question, but measured on the network's own
    real captured activations (h_shift_stats) instead of on the abstract
    injected delta vectors. CAA vs. CLAS-separate vs. Joint-CLAS, each
    against its own matching single-attribute-alone reference (LAS-alone for
    CAA, CLAS-alone for both CLAS variants -- same convention as
    plot_interference's gate reference)."""
    setup()
    import matplotlib.pyplot as plt
    L = list(range(n_layers(model)))

    def clas(slug, blob=None):
        D = load_pt(f"{run_dir}/directions/directions_{slug}.pt")["directions"]
        m = CLAS(D.to(model.device), L).to(model.device)
        m.load_state_dict((blob or load_pt(f"{run_dir}/sensing/sensing_{slug}.pt"))["state_dict"])
        return m

    for spec in pairs:
        A, B = parse_attrs(spec)
        dA = load_pt(f"{run_dir}/directions/directions_{A.slug}.pt")["directions"].to(model.device)
        dB = load_pt(f"{run_dir}/directions/directions_{B.slug}.pt")["directions"].to(model.device)
        alphaA, alphaB = best_alpha(run_dir, A.slug), best_alpha(run_dir, B.slug)
        lasA, lasB = LAS(dA, alphaA), LAS(dB, alphaB)
        cA, cB = clas(A.slug), clas(B.slug)
        prompts = base_prompts([A, B], limit)

        hb = capture_last(model, tok, prompts, L, None, mnt, bs)
        ha_las = capture_last(model, tok, prompts, L, rec_fn(lasA), mnt, bs)
        hbb_las = capture_last(model, tok, prompts, L, rec_fn(lasB), mnt, bs)
        ha_clas = capture_last(model, tok, prompts, L, rec_fn(cA), mnt, bs)
        hbb_clas = capture_last(model, tok, prompts, L, rec_fn(cB), mnt, bs)

        series = [("CAA", Compose([(A.key, lasA), (B.key, lasB)]), ha_las, hbb_las),
                 ("CLAS (separate)", Compose([(A.key, cA), (B.key, cB)]), ha_clas, hbb_clas)]
        jc = f"{run_dir}/compose/{B.slug}/sensing/joint_{A.slug}.pt"
        try:
            blob = load_pt(jc)
            jcA, jcB = clas(A.slug, blob[A.key]), clas(B.slug, blob[B.key])
            series.append(("Joint-CLAS", Compose([(A.key, jcA), (B.key, jcB)]), ha_clas, hbb_clas))
        except (FileNotFoundError, SystemExit, KeyError):
            print(f"  (no jointclas gates at {jc} -- h-interference plot skips Joint-CLAS for {spec})")

        dump = {}
        fig, axes = plt.subplots(1, 2, figsize=(2 * SMALL[0], SMALL[1]))
        for (name, fn, ha, hbb), col in zip(series, (C[1], C[4], C[0])):
            hc = capture_last(model, tok, prompts, L, fn, mnt, bs)
            ratio, cos = h_shift_stats(hb, ha, hbb, hc, L)
            dump[name] = {"ratio": ratio, "cos": cos}
            axes[0].plot(L, ratio, color=col, lw=2.2, label=name)
            axes[1].plot(L, cos, color=col, lw=2.2, label=name)
        axes[0].axhline(1, color="k", lw=0.5, ls=":")
        axes[0].set_xlabel("Layer"); axes[0].set_ylabel("||shift$_{composed}$|| / ||shift$_A$+shift$_B$||")
        axes[1].axhline(1, color="k", lw=0.5, ls=":")
        axes[1].set_xlabel("Layer"); axes[1].set_ylabel("cos(shift$_{composed}$, shift$_A$+shift$_B$)")
        axes[0].legend(loc="best", fontsize=6.5, frameon=False)
        save(fig, f"{out_dir}/h_interference_{A.slug}+{B.slug}.pdf")
        with open(f"{out_dir}/h_interference_{A.slug}+{B.slug}.json", "w") as f:
            json.dump(dump, f, indent=1)
        print(f"  {spec}: " + ", ".join(
            f"{name} mean_ratio={sum(d['ratio']) / len(d['ratio']):.3f} mean_cos={sum(d['cos']) / len(d['cos']):.3f}"
            for name, d in dump.items()))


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


def plot_gate_behavior(model, tok, prompts, mnt, bs, jA, jB, jcA, jcB, cA, cB, kA, kB, L, stem):
    """One pdf per phase, two panels stacked vertically (sharing one x-axis,
    "Layer" only on the bottom one), sized as one regular figure (not
    doubled): sign agreement on top (per-layer fraction of tokens where the
    two gates agree in sign -- needs a fresh raw per-token trace,
    per_layer_sign_agreement, since sign_agreement() pools every layer into
    one number) and coactivation on the bottom (A's gate x B's gate, from
    the already-traced per-layer means -- no re-tracing needed), separate
    vs. joint. Two panels rather than one shared axis: sign agreement is a
    bounded [0,1] fraction, coactivation an unbounded magnitude -- still
    different scales, so overlaying them would make one unreadable. One
    legend only (on the coactivation panel).
    jA/jB/jcA/jcB are trace_joint's already-summarized *trace results*
    (reused for coactivation, no re-tracing needed); cA/cB/kA/kB are the
    underlying CLAS *module objects* (separate/joint resp.), needed for the
    fresh raw_gate calls the per-layer sign-agreement line requires.
    -> (coactivation, sign_agreement) -- sign_agreement here is still the
    single pooled-over-layers number (for run_pair's JSON dump / compose_
    table's cross-pair aggregation), the per-layer line is additional."""
    setup()
    import matplotlib.pyplot as plt
    coact_out, sign_out = {}, {}
    for ph in ("prompt", "gen"):
        sep = sign_agreement(gate(jA, ph, L), gate(jB, ph, L))
        sign_out[ph] = {"separate": sep}
        coact_sep = coactivate(gate(jA, ph, L), gate(jB, ph, L))
        coact_out[ph] = {"joint": coact_sep}
        if jcA is not None:
            joint = sign_agreement(gate(jcA, ph, L), gate(jcB, ph, L))
            sign_out[ph]["joint"] = joint
            coact_out[ph]["jointclas"] = coactivate(gate(jcA, ph, L), gate(jcB, ph, L))

        gA_sep, gB_sep = raw_gate(model, tok, prompts, L, cA, cB, mnt, bs, phase=ph)
        sign_line_sep = per_layer_sign_agreement(gA_sep, gB_sep, L)
        sign_line_joint = None
        if jcA is not None:
            gA_j, gB_j = raw_gate(model, tok, prompts, L, kA, kB, mnt, bs, phase=ph)
            sign_line_joint = per_layer_sign_agreement(gA_j, gB_j, L)

        fig, (top, bot) = plt.subplots(2, 1, figsize=SMALL, sharex=True)
        top.plot(L, sign_line_sep, color=C[4], lw=2.2, label="Separate")
        if sign_line_joint is not None:
            top.plot(L, sign_line_joint, color=C[0], lw=2.2, label="Joint")
        top.set_ylim(0, 1.05); top.set_yticks([0, 0.5, 1]); top.set_ylabel("Sign agree.")
        top.tick_params(labelbottom=False)

        bot.plot(L, coact_sep, color=C[4], lw=2.2, label="Separate")
        if jcA is not None:
            bot.plot(L, coact_out[ph]["jointclas"], color=C[0], lw=2.2, label="Joint")
        bot.axhline(0, color="k", lw=0.6)
        bot.yaxis.set_major_locator(plt.MaxNLocator(3))
        bot.set_xlabel("Layer"); bot.set_ylabel("Gate coact.")
        bot.legend(loc="best", fontsize=7.5, frameon=False)
        fig.tight_layout()
        save(fig, f"{stem}_gate_behavior_{ph}.pdf")
    return coact_out, sign_out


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


def _avg_pair_trace(tA, tB, L):
    """Two per-attribute trace()-style dicts ({"prompt"/"gen": {layer: stats|None}})
    -> one merged dict of the same shape, each stat averaged over A and B. This is
    what lets bounds.py's plot_raw/plot_delta (built for one attribute's own
    projection/norm series) run unmodified on a composed pair: proj/norm/alpha are
    each attribute's own reading under the *same* composed intervention, so their
    mean is "how far the pair's steering pushes, in the units either attribute's
    own direction would report it in", averaged rather than picking one arbitrarily."""
    out = {}
    for ph in ("prompt", "gen"):
        row = {}
        for l in L:
            a, b = tA[ph][l], tB[ph][l]
            row[l] = None if a is None or b is None else {k: (a[k] + b[k]) / 2 for k in a}
        out[ph] = row
    return out


def bounds_pair(model, tok, A, B, run_dir, limit, mnt, bs, out_proj, out_norm, out_delta,
                do_pca=False, out_pca=None, out_emd=None):
    """Composed analogue of bounds.py's run_attr: baseline / instructed (prompted
    with *both* attributes' instructions) / CAA-composed (two independently-tuned
    constant alphas, summed via Compose) / CLAS-composed (the two trained CLAS
    gates, summed via Compose -- the same construction run_pair's jA/jB already
    use) -- each condition traced once per attribute in the pair (its own
    direction), then averaged (_avg_pair_trace) into the single-series shape
    plot_raw/plot_delta expect, so the exact same plotting code as the
    single-attribute bounds_<attr>_proj_gen.pdf runs here, just under pair
    steering instead of solo steering."""
    L = list(range(n_layers(model)))
    dA = load_pt(f"{run_dir}/directions/directions_{A.slug}.pt")["directions"].to(model.device)
    dB = load_pt(f"{run_dir}/directions/directions_{B.slug}.pt")["directions"].to(model.device)
    cA, cB = CLAS(dA, L).to(model.device), CLAS(dB, L).to(model.device)
    cA.load_state_dict(load_pt(f"{run_dir}/sensing/sensing_{A.slug}.pt")["state_dict"])
    cB.load_state_dict(load_pt(f"{run_dir}/sensing/sensing_{B.slug}.pt")["state_dict"])
    alphaA, alphaB = best_alpha(run_dir, A.slug), best_alpha(run_dir, B.slug)
    lasA, lasB = LAS(dA, alphaA), LAS(dB, alphaB)

    base_p = base_prompts([A, B], limit)
    instr_p = [f"{p}\n\n{instruction([A, B])}" for p in base_p]
    zpA, zpB = zero_probe(dA, model.device), zero_probe(dB, model.device)

    T = {}
    for cond, subs, prompts in (
        ("baseline", (zpA, zpB), base_p),
        ("instructed", (zpA, zpB), instr_p),
        ("LAS", (lasA, lasB), base_p),
        ("CLAS", (cA, cB), base_p),
    ):
        fn = Compose([(A.key, subs[0]), (B.key, subs[1])])
        tA, tB = trace_joint(model, tok, prompts, L, fn, subs, mnt, bs)
        T[cond] = _avg_pair_trace(tA, tB, L)

    plot_raw(None, T, L, "proj", "Projection onto direction", out_proj)
    plot_raw(None, T, L, "norm", "Residual norm", out_norm)
    plot_delta(None, T, L, out_delta)

    if do_pca:
        pca_emd(model, tok, None, Compose([(A.key, lasA), (B.key, lasB)]),
               Compose([(A.key, cA), (B.key, cB)]), base_p, instr_p, mnt, bs, L,
               depth_layers(len(L)), out_pca, out_emd)


def logitlens_pair(model, tok, A, B, run_dir, limit, bs, out):
    """Composed analogue of logitlens.py's run_attr: KL(cond||prompted) with
    "prompted" now the both-attributes instruction, CAA/CLAS both Compose(A, B)
    of the two single-attribute modules (constant alpha / trained gate resp.)."""
    L = list(range(n_layers(model)))
    dA = load_pt(f"{run_dir}/directions/directions_{A.slug}.pt")["directions"].to(model.device)
    dB = load_pt(f"{run_dir}/directions/directions_{B.slug}.pt")["directions"].to(model.device)
    cA, cB = CLAS(dA, L).to(model.device), CLAS(dB, L).to(model.device)
    cA.load_state_dict(load_pt(f"{run_dir}/sensing/sensing_{A.slug}.pt")["state_dict"])
    cB.load_state_dict(load_pt(f"{run_dir}/sensing/sensing_{B.slug}.pt")["state_dict"])
    alphaA, alphaB = best_alpha(run_dir, A.slug), best_alpha(run_dir, B.slug)
    lasA, lasB = LAS(dA, alphaA), LAS(dB, alphaB)

    base_p = base_prompts([A, B], limit)
    instr_p = [f"{p}\n\n{instruction([A, B])}" for p in base_p]

    LP = {
        "baseline": lens(model, collect(model, tok, base_p, L, bs), L),
        "prompted": lens(model, collect(model, tok, instr_p, L, bs), L),
        "LAS": lens(model, collect(model, tok, base_p, L, bs,
                                   fn=Compose([(A.key, lasA), (B.key, lasB)])), L),
        "CLAS": lens(model, collect(model, tok, base_p, L, bs,
                                    fn=Compose([(A.key, cA), (B.key, cB)])), L),
    }
    ent = {k: (-(v.exp() * v).sum(-1)).mean(0) for k, v in LP.items()}
    kl_b = {k: (LP[k].exp() * (LP[k] - LP["baseline"])).sum(-1).mean(0) for k in ("LAS", "CLAS", "prompted")}
    kl_p = {k: (LP[k].exp() * (LP[k] - LP["prompted"])).sum(-1).mean(0) for k in ("baseline", "LAS", "CLAS")}
    print(f"  {A.key}+{B.key}: last-layer entropy base={ent['baseline'][-1]:.2f} LAS={ent['LAS'][-1]:.2f} "
          f"CLAS={ent['CLAS'][-1]:.2f}   KL(LAS||prompted)_last={kl_p['LAS'][-1]:.2f} "
          f"vs KL(base||prompted)={kl_p['baseline'][-1]:.2f}")

    setup()
    import matplotlib.pyplot as plt
    st = {"baseline": (C[4], "--"), "LAS": (C[1], "-"), "CLAS": (C[0], "-")}
    lbl = {"baseline": "Baseline", "LAS": disp("LAS"), "CLAS": "CLAS"}
    fig, ax = plt.subplots(figsize=SMALL)
    for k, v in kl_p.items():
        ax.plot(L, v.cpu(), color=st[k][0], ls=st[k][1], lw=2.4, label=lbl.get(k, k))
    ax.set_xlabel("Layer"); ax.set_ylabel("KL from prompted (nats)")
    save(fig, out)
    with open(out.rsplit(".", 1)[0] + ".json", "w") as f:
        json.dump({"entropy": {k: v.cpu().tolist() for k, v in ent.items()},
                   "kl_baseline": {k: v.cpu().tolist() for k, v in kl_b.items()},
                   "kl_prompted": {k: v.cpu().tolist() for k, v in kl_p.items()}}, f, indent=1)


def joint_pair_augment(model, tok, A, B, run_dir, limit, mnt, bs, stem):
    """Adds a *genuine* "joint" condition -- the actual jointly-trained gate
    (sensing_joint.py's checkpoint for this exact pair), not the
    separately-trained gates "CLAS" means everywhere else in bounds_pair/
    logitlens_pair/pca_emd -- to this pair's already-saved
    compose_<pair>_bounds_proj/_bounds_norm/_logitlens/_bounds_emd.json, for
    the paper's characterization table's Comp. row (which wants Baseline /
    CAA-composed / real Joint-CLAS, not CLAS-separate). Skips (prints a note,
    doesn't raise) if this pair has no joint-trained checkpoint on disk --
    not every pair necessarily has one.

    Only computes what the new condition needs, reusing everything already
    saved rather than re-tracing baseline/instructed/LAS/CLAS-separate:
      - proj/norm: one more trace_joint call, merged into the existing JSON.
      - KL: two lens() passes (joint + the "prompted"/instructed anchor,
        which isn't cached anywhere as raw log-probs so must be redone).
      - EMD: a fresh 2-condition (instructed, joint) PCA fit per layer --
        deliberately *not* refit over all 5 conditions together (which would
        also shift the already-saved baseline/LAS/CLAS EMD numbers and
        require redoing their own expensive capture_last() passes too); EMD
        is always read as "this condition vs. instructed" regardless of
        what else shares the basis, so a self-contained 2-condition fit
        answers the same question without that cost."""
    from scipy.stats import wasserstein_distance

    L = list(range(n_layers(model)))
    jc = f"{run_dir}/compose/{B.slug}/sensing/joint_{A.slug}.pt"
    try:
        blob = load_pt(jc)
    except FileNotFoundError:
        print(f"  (no jointclas gates at {jc}, skipping joint augment)")
        return

    def clas(slug, w):
        D = load_pt(f"{run_dir}/directions/directions_{slug}.pt")["directions"]
        m = CLAS(D.to(model.device), L).to(model.device)
        m.load_state_dict(w["state_dict"])
        return m

    kA, kB = clas(A.slug, blob[A.key]), clas(B.slug, blob[B.key])
    fn_joint = Compose([(A.key, kA), (B.key, kB)])
    base_p = base_prompts([A, B], limit)
    instr_p = [f"{p}\n\n{instruction([A, B])}" for p in base_p]

    def _merge(path, update):
        try:
            d = json.load(open(path))
        except FileNotFoundError:
            print(f"  (no {path}, skipping)")
            return
        update(d)
        json.dump(d, open(path, "w"), indent=1)

    # --- proj / norm
    tA, tB = trace_joint(model, tok, base_p, L, fn_joint, [kA, kB], mnt, bs)
    T_joint = _avg_pair_trace(tA, tB, L)
    row = {ph: [T_joint[ph][l] for l in L] for ph in ("prompt", "gen")}
    _merge(f"{stem}_bounds_proj.json", lambda d: d.__setitem__("joint", row))
    _merge(f"{stem}_bounds_norm.json", lambda d: d.__setitem__("joint", row))

    # --- KL vs. prompted/instructed
    LP_prompted = lens(model, collect(model, tok, instr_p, L, bs), L)
    LP_joint = lens(model, collect(model, tok, base_p, L, bs, fn=fn_joint), L)
    ent_joint = (-(LP_joint.exp() * LP_joint).sum(-1)).mean(0)
    kl_p_joint = (LP_joint.exp() * (LP_joint - LP_prompted)).sum(-1).mean(0)

    def _add_kl(d):
        d["entropy"]["joint"] = ent_joint.cpu().tolist()
        d["kl_prompted"]["joint"] = kl_p_joint.cpu().tolist()

    _merge(f"{stem}_logitlens.json", _add_kl)

    # --- EMD vs. instructed (self-contained 2-condition basis, see docstring)
    conds = {
        "instructed": capture_last(model, tok, instr_p, L, None, mnt, bs),
        "joint": capture_last(model, tok, base_p, L, fn_joint, mnt, bs),
    }
    per_layer = {}
    for l in L:
        proj, _evr = fit_project({k: v[l] for k, v in conds.items()})
        per_layer[str(l)] = {f"pc{i + 1}": float(wasserstein_distance(proj["instructed"][:, i], proj["joint"][:, i]))
                             for i in range(2)}

    def _add_emd(d):
        for l_str, vals in per_layer.items():
            d["emd_vs_instructed_per_layer"][l_str]["joint"] = vals
        d["emd_vs_instructed_mean"]["joint"] = {
            pc: float(np.mean([per_layer[str(l)][pc] for l in L])) for pc in ("pc1", "pc2")}

    _merge(f"{stem}_bounds_emd.json", _add_emd)
    print(f"  {A.key}+{B.key}: joint condition merged")


def run_pair(model, tok, A, B, run_dir, limit, mnt, bs, out, n_probe=900, subspace_out=None,
            do_pca=True):
    L = list(range(n_layers(model)))
    stem = out.rsplit(".", 1)[0]

    # Composed analogue of bounds.py/logitlens.py: baseline / both-attributes-
    # instructed / CAA-composed / CLAS-composed, read off each attribute's own
    # direction then averaged (bounds_pair), plus KL-from-prompted (logitlens_pair)
    # -- same plots/table shape as the single-attribute versions, run here under
    # pair steering. Independent of the gate-composition analysis below (jA/jB
    # etc.), so it runs first and on its own model/tokenizer state.
    bounds_pair(model, tok, A, B, run_dir, limit, mnt, bs,
               f"{stem}_bounds_proj.pdf", f"{stem}_bounds_norm.pdf", f"{stem}_bounds_delta.pdf",
               do_pca=do_pca, out_pca=f"{stem}_bounds_pca.pdf", out_emd=f"{stem}_bounds_emd.pdf")
    logitlens_pair(model, tok, A, B, run_dir, limit, bs, f"{stem}_logitlens.pdf")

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

    # CAA: two independently-tuned constant alphas, simply composed (the same
    # construction bounds_pair's "LAS" condition uses) -- the third point of
    # comparison for plot_interference, alongside CLAS-separate and Joint-CLAS.
    alphaA, alphaB = best_alpha(run_dir, A.slug), best_alpha(run_dir, B.slug)
    lasA, lasB = LAS(dA.to(model.device), alphaA), LAS(dB.to(model.device), alphaB)
    lA, lB = trace_joint(model, tok, prompts, L, Compose([(A.key, lasA), (B.key, lasB)]), [lasA, lasB], mnt, bs)

    # jointly-trained gates for this exact (language, behaviour) pairing, if present
    jc = f"{run_dir}/compose/{B.slug}/sensing/joint_{A.slug}.pt"
    jcA = jcB = kA = kB = None
    try:
        blob = load_pt(jc)
        kA, kB = clas(A.slug, blob[A.key]), clas(B.slug, blob[B.key])
        jcA, jcB = trace_joint(model, tok, prompts, L, Compose([(A.key, kA), (B.key, kB)]), [kA, kB], mnt, bs)
    except (FileNotFoundError, SystemExit, KeyError):
        print(f"  (no jointclas gates at {jc})")

    print(f"  {A.key} + {B.key}: mean|cos(d_A,d_B)| = {sum(map(abs, ortho)) / len(ortho):.3f}")

    setup()
    import matplotlib.pyplot as plt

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

            # |joint| / |separate| per layer -- where does joint training
            # amplify or dampen a gate relative to just composing the
            # independently-trained ones.
            fig, a = plt.subplots(figsize=SMALL)
            for gA_t, gJ_t, col, name in ((jA, jcA, C[0], "A"), (jB, jcB, C[1], "B")):
                sep, joi = gate_abs(gA_t, ph, L), gate_abs(gJ_t, ph, L)
                ratio = [None if s is None or j is None else (j + 1e-6) / (s + 1e-6)
                        for s, j in zip(sep, joi)]
                a.plot(L, ratio, color=col, lw=2.2, label=name)
            a.axhline(1, color="k", lw=0.6, ls=":")
            a.set_xlabel("Layer"); a.set_ylabel("|Joint| / |Separate|")
            a.legend(loc="best", fontsize=6.5, frameon=False)
            save(fig, f"{stem}_gate_ratio_{ph}.pdf")

    coact, sign_agree = plot_gate_behavior(model, tok, prompts, mnt, bs, jA, jB, jcA, jcB, cA, cB, kA, kB, L, stem)
    interference = plot_interference(jA, jB, jcA, jcB, ortho, L, stem, lA=lA, lB=lB)
    plot_gate_scatter(jA, jB, jcA, jcB, L, stem)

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


#
# ----------------------------------------------------------------- triples (language + style + safety)
#
# Separate, triple-specific copies of the pair machinery above -- deliberately
# not a generalized N-ary rewrite of run_pair/bounds_pair/logitlens_pair/
# joint_pair_augment (those stay exactly as they are for the 126-pair
# campaign). Three design choices, specific to the 3-attribute case:
#   - gate coactivation / sign agreement: a genuine 3-way statistic (product
#     of all three gates' means; fraction of layers where all three gates
#     agree in sign), not the 3 pairwise numbers separately.
#   - interference ratio: pairwise-averaged -- the 3 pairwise ||delta_X+
#     delta_Y||/(|a_X|+|a_Y|) ratios (AB, AC, BC), each exactly the same
#     2-vector law-of-cosines quantity plot_interference already uses,
#     simply averaged over the 3 pairs. (The literal 3-vector law of cosines
#     would need all 3 pairwise cosines anyway -- this keeps the same
#     per-pair quantity/meaning as the rest of the diagnostics table instead
#     of introducing a qualitatively different one.)
#   - CAA/CLAS-separate/Joint-CLAS composition itself reuses compose_eval.py's
#     build_compose/build_joint_compose (already N-ary -- the same helpers
#     knowledge.py's triple condition uses), rather than hand-rolling 3
#     LAS/CLAS parts the way run_pair's clas() helper does for 2.
#


def coactivate3(gA, gB, gC):
    """Per layer, the product of all three attributes' mean gate
    coefficients -- the 3-way analogue of coactivate's 2-term product."""
    return [None if a is None or b is None or c is None else a * b * c
            for a, b, c in zip(gA, gB, gC)]


def sign_agreement3(gA, gB, gC):
    """Fraction of layers where no two of the three gates actively oppose
    each other (a*b>=0 and a*c>=0 and b*c>=0 -- equivalent to "all three
    share the same sign, treating 0 as compatible with anything"). 1.0 =
    never fighting at any pairwise level, 0.0 = some pair fights at every
    layer."""
    rows = [(a, b, c) for a, b, c in zip(gA, gB, gC) if a is not None and b is not None and c is not None]
    if not rows:
        return None
    return sum(1 for a, b, c in rows if a * b >= 0 and a * c >= 0 and b * c >= 0) / len(rows)


def raw_gate_triple(model, tok, prompts, layers, subA, subB, subC, mnt, bs, phase="gen"):
    """raw_gate's 3-attribute analogue -- per-token, per-layer alpha for all
    three subs, no mean-over-tokens collapse."""
    fn = Compose([("A", subA), ("B", subB), ("C", subC)])
    if phase == "gen":
        rA, rB, rC = _gen(model, tok, prompts, layers, fn, [subA, subB, subC], mnt, bs)
    else:
        rA, rB, rC = _prompt(model, tok, prompts, layers, fn, [subA, subB, subC], bs)
    return ({l: rA[l]["alpha"] for l in layers}, {l: rB[l]["alpha"] for l in layers},
           {l: rC[l]["alpha"] for l in layers})


def per_layer_sign_agreement3(gA, gB, gC, layers):
    """per_layer_sign_agreement's 3-attribute analogue -- per-layer fraction
    of tokens where all three gates' raw per-token values agree (no pairwise
    opposition, see sign_agreement3)."""
    out = []
    for l in layers:
        a, b, c = gA[l], gB[l], gC[l]
        if a.numel() == 0:
            out.append(None)
            continue
        ok = ((a * b) >= 0) & ((a * c) >= 0) & ((b * c) >= 0)
        out.append(float(ok.float().mean()))
    return out


def _pairwise_ratio(gX, gY, cos):
    """The same per-layer combined/naive-sum magnitude ratio plot_interference's
    nested ratio() computes for one pair -- factored out here so
    plot_interference_triple can average it over the 3 pairs (AB, AC, BC)
    without duplicating the law-of-cosines math."""
    naive = [None if x is None or y is None else abs(x) + abs(y) for x, y in zip(gX, gY)]
    comb = combined_magnitude(gX, gY, cos)
    return [None if c is None or n is None or n < 1e-6 else c / n for c, n in zip(comb, naive)]


def _avg3(*ratios):
    """Per-layer mean of 2 or 3 same-length ratio lists, skipping None at
    that layer in any list -- used to average the 3 pairwise interference
    ratios (AB, AC, BC) into one series per condition."""
    out = []
    for vals in zip(*ratios):
        ok = [v for v in vals if v is not None]
        out.append(sum(ok) / len(ok) if ok else None)
    return out


def plot_interference_triple(jA, jB, jC, jcA, jcB, jcC, ortho_ab, ortho_ac, ortho_bc, L, stem,
                             lA=None, lB=None, lC=None):
    """Triple analogue of plot_interference: same CAA / CLAS-separate /
    Joint-CLAS comparison, but each condition's ratio is the mean of the 3
    pairwise ratios (AB, AC, BC) instead of a single pair's ratio (see
    module-level docstring for why pairwise-averaged, not a literal 3-vector
    law of cosines)."""
    setup()
    import matplotlib.pyplot as plt

    def avg_ratio(gA, gB, gC):
        return _avg3(_pairwise_ratio(gA, gB, ortho_ab), _pairwise_ratio(gA, gC, ortho_ac),
                    _pairwise_ratio(gB, gC, ortho_bc))

    out = {}
    for ph in ("prompt", "gen"):
        r_sep = avg_ratio(gate(jA, ph, L), gate(jB, ph, L), gate(jC, ph, L))
        out[ph] = {"separate": r_sep}
        fig, a = plt.subplots(figsize=SMALL)
        if lA is not None:
            r_caa = avg_ratio(gate(lA, ph, L), gate(lB, ph, L), gate(lC, ph, L))
            out[ph]["caa"] = r_caa
            a.plot(L, r_caa, color=C[1], lw=2.2, label="CAA")
        a.plot(L, r_sep, color=C[4], lw=2.2, label="CLAS (separate)")
        if jcA is not None:
            r_joint = avg_ratio(gate(jcA, ph, L), gate(jcB, ph, L), gate(jcC, ph, L))
            out[ph]["joint"] = r_joint
            a.plot(L, r_joint, color=C[0], lw=2.2, label="Joint-CLAS")
        a.axhline(1, color="k", lw=0.5, ls=":")
        a.set_ylim(0, 1.05); a.set_xlabel("Layer"); a.set_ylabel("Combined / naive-sum magnitude (pairwise avg.)")
        a.legend(loc="best", fontsize=6.5, frameon=False)
        save(fig, f"{stem}_interference_{ph}.pdf")
    return out


def plot_gate_behavior_triple(model, tok, prompts, mnt, bs, jA, jB, jC, jcA, jcB, jcC,
                              cA, cB, cC, kA, kB, kC, L, stem):
    """Triple analogue of plot_gate_behavior: sign agreement (3-way, from a
    fresh raw per-token trace) on top, coactivation (3-way product of the
    already-traced per-layer means) on the bottom, separate vs. joint."""
    setup()
    import matplotlib.pyplot as plt
    coact_out, sign_out = {}, {}
    for ph in ("prompt", "gen"):
        sep = sign_agreement3(gate(jA, ph, L), gate(jB, ph, L), gate(jC, ph, L))
        sign_out[ph] = {"separate": sep}
        coact_sep = coactivate3(gate(jA, ph, L), gate(jB, ph, L), gate(jC, ph, L))
        coact_out[ph] = {"joint": coact_sep}
        if jcA is not None:
            joint = sign_agreement3(gate(jcA, ph, L), gate(jcB, ph, L), gate(jcC, ph, L))
            sign_out[ph]["joint"] = joint
            coact_out[ph]["jointclas"] = coactivate3(gate(jcA, ph, L), gate(jcB, ph, L), gate(jcC, ph, L))

        gA_sep, gB_sep, gC_sep = raw_gate_triple(model, tok, prompts, L, cA, cB, cC, mnt, bs, phase=ph)
        sign_line_sep = per_layer_sign_agreement3(gA_sep, gB_sep, gC_sep, L)
        sign_line_joint = None
        if jcA is not None:
            gA_j, gB_j, gC_j = raw_gate_triple(model, tok, prompts, L, kA, kB, kC, mnt, bs, phase=ph)
            sign_line_joint = per_layer_sign_agreement3(gA_j, gB_j, gC_j, L)

        fig, (top, bot) = plt.subplots(2, 1, figsize=SMALL, sharex=True)
        top.plot(L, sign_line_sep, color=C[4], lw=2.2, label="Separate")
        if sign_line_joint is not None:
            top.plot(L, sign_line_joint, color=C[0], lw=2.2, label="Joint")
        top.set_ylim(0, 1.05); top.set_yticks([0, 0.5, 1]); top.set_ylabel("Sign agree.")
        top.tick_params(labelbottom=False)

        bot.plot(L, coact_sep, color=C[4], lw=2.2, label="Separate")
        if jcA is not None:
            bot.plot(L, coact_out[ph]["jointclas"], color=C[0], lw=2.2, label="Joint")
        bot.axhline(0, color="k", lw=0.6)
        bot.yaxis.set_major_locator(plt.MaxNLocator(3))
        bot.set_xlabel("Layer"); bot.set_ylabel("Gate coact.")
        bot.legend(loc="best", fontsize=7.5, frameon=False)
        fig.tight_layout()
        save(fig, f"{stem}_gate_behavior_{ph}.pdf")
    return coact_out, sign_out


def _avg_triple_trace(tA, tB, tC, L):
    """_avg_pair_trace's 3-attribute analogue -- averages the same per-layer
    stats over all three attributes' own traces under the shared composed
    intervention."""
    out = {}
    for ph in ("prompt", "gen"):
        row = {}
        for l in L:
            a, b, c = tA[ph][l], tB[ph][l], tC[ph][l]
            row[l] = None if a is None or b is None or c is None else \
                {k: (a[k] + b[k] + c[k]) / 3 for k in a}
        out[ph] = row
    return out


def _joint_sensing_path(run_dir, A, B, Z):
    """The on-disk joint-sensing checkpoint for a (language, style, safety)
    triple: run-double.sh's own TAG convention keys this by the non-language
    attrs only (style+safety, in spec order), with the language folded into
    the filename instead -- see knowledge.py's build_joint_compose fix this
    session for the same convention. -> (lang_attr, path).

    (Third attribute is named Z, not C -- mech._style.C is the color
    palette this whole module uses everywhere else; naming it C here would
    silently shadow that global inside every triple function.)"""
    lang_attr = next(x for x in (A, B, Z) if x.kind == "lang")
    non_lang = [x for x in (A, B, Z) if x.kind != "lang"]
    slug = attrs_slug(non_lang)
    return lang_attr, f"{run_dir}/compose/{slug}/sensing/joint_{lang_attr.value}.pt"


def bounds_triple(model, tok, A, B, Z, run_dir, limit, mnt, bs, out_proj, out_norm, out_delta,
                  do_pca=False, out_pca=None, out_emd=None):
    """bounds_pair's 3-attribute analogue: baseline / instructed (all three
    attributes' instructions) / CAA-composed / CLAS-composed, each traced on
    its own direction then averaged (_avg_triple_trace)."""
    L = list(range(n_layers(model)))
    attrs = [A, B, Z]
    dirs = {a.key: load_pt(f"{run_dir}/directions/directions_{a.slug}.pt")["directions"].to(model.device)
           for a in attrs}
    zprobes = {a.key: zero_probe(dirs[a.key], model.device) for a in attrs}
    alphas = [best_alpha(run_dir, a.slug) for a in attrs]

    las = build_compose(attrs, "las", L, model.device, alphas=alphas, dir_dir=f"{run_dir}/directions")
    clas = build_compose(attrs, "clas", L, model.device, dir_dir=f"{run_dir}/directions", sens_dir=f"{run_dir}/sensing")

    base_p = base_prompts(attrs, limit)
    instr_p = [f"{p}\n\n{instruction(attrs)}" for p in base_p]

    T = {}
    for cond, fn, prompts in (
        ("baseline", Compose([(a.key, zprobes[a.key]) for a in attrs]), base_p),
        ("instructed", Compose([(a.key, zprobes[a.key]) for a in attrs]), instr_p),
        ("LAS", las, base_p),
        ("CLAS", clas, base_p),
    ):
        subs = [s for _, s in fn.parts]
        tA, tB, tC = trace_joint(model, tok, prompts, L, fn, subs, mnt, bs)
        T[cond] = _avg_triple_trace(tA, tB, tC, L)

    plot_raw(None, T, L, "proj", "Projection onto direction", out_proj)
    plot_raw(None, T, L, "norm", "Residual norm", out_norm)
    plot_delta(None, T, L, out_delta)

    if do_pca:
        pca_emd(model, tok, None, las, clas, base_p, instr_p, mnt, bs, L,
               depth_layers(len(L)), out_pca, out_emd)


def logitlens_triple(model, tok, A, B, Z, run_dir, limit, bs, out):
    """logitlens_pair's 3-attribute analogue: KL(cond||prompted) with
    "prompted" now all three attributes' instructions at once."""
    L = list(range(n_layers(model)))
    attrs = [A, B, Z]
    alphas = [best_alpha(run_dir, a.slug) for a in attrs]
    las = build_compose(attrs, "las", L, model.device, alphas=alphas, dir_dir=f"{run_dir}/directions")
    clas = build_compose(attrs, "clas", L, model.device, dir_dir=f"{run_dir}/directions", sens_dir=f"{run_dir}/sensing")

    base_p = base_prompts(attrs, limit)
    instr_p = [f"{p}\n\n{instruction(attrs)}" for p in base_p]

    LP = {
        "baseline": lens(model, collect(model, tok, base_p, L, bs), L),
        "prompted": lens(model, collect(model, tok, instr_p, L, bs), L),
        "LAS": lens(model, collect(model, tok, base_p, L, bs, fn=las), L),
        "CLAS": lens(model, collect(model, tok, base_p, L, bs, fn=clas), L),
    }
    ent = {k: (-(v.exp() * v).sum(-1)).mean(0) for k, v in LP.items()}
    kl_b = {k: (LP[k].exp() * (LP[k] - LP["baseline"])).sum(-1).mean(0) for k in ("LAS", "CLAS", "prompted")}
    kl_p = {k: (LP[k].exp() * (LP[k] - LP["prompted"])).sum(-1).mean(0) for k in ("baseline", "LAS", "CLAS")}
    print(f"  {A.key}+{B.key}+{Z.key}: last-layer entropy base={ent['baseline'][-1]:.2f} "
         f"LAS={ent['LAS'][-1]:.2f} CLAS={ent['CLAS'][-1]:.2f}   "
         f"KL(LAS||prompted)_last={kl_p['LAS'][-1]:.2f} vs KL(base||prompted)={kl_p['baseline'][-1]:.2f}")

    setup()
    import matplotlib.pyplot as plt
    st = {"baseline": (C[4], "--"), "LAS": (C[1], "-"), "CLAS": (C[0], "-")}
    lbl = {"baseline": "Baseline", "LAS": disp("LAS"), "CLAS": "CLAS"}
    fig, ax = plt.subplots(figsize=SMALL)
    for k, v in kl_p.items():
        ax.plot(L, v.cpu(), color=st[k][0], ls=st[k][1], lw=2.4, label=lbl.get(k, k))
    ax.set_xlabel("Layer"); ax.set_ylabel("KL from prompted (nats)")
    save(fig, out)
    with open(out.rsplit(".", 1)[0] + ".json", "w") as f:
        json.dump({"entropy": {k: v.cpu().tolist() for k, v in ent.items()},
                   "kl_baseline": {k: v.cpu().tolist() for k, v in kl_b.items()},
                   "kl_prompted": {k: v.cpu().tolist() for k, v in kl_p.items()}}, f, indent=1)


def joint_triple_augment(model, tok, A, B, Z, run_dir, limit, mnt, bs, stem):
    """joint_pair_augment's 3-attribute analogue: adds the genuine
    jointly-trained Joint-CLAS condition (sensing_joint.py's triple
    checkpoint, loaded via build_joint_compose -- the same helper
    knowledge.py's triple condition uses) to this triple's already-saved
    compose_triple_<slug>_bounds_proj/_bounds_norm/_logitlens/_bounds_emd.json."""
    from scipy.stats import wasserstein_distance

    L = list(range(n_layers(model)))
    attrs = [A, B, Z]
    _, jc = _joint_sensing_path(run_dir, A, B, Z)
    try:
        fn_joint = build_joint_compose(attrs, L, model.device, dir_dir=f"{run_dir}/directions", joint_sensing=jc)
    except (FileNotFoundError, SystemExit, KeyError) as e:
        print(f"  (no jointclas gates at {jc}, skipping joint augment: {e})")
        return
    subs = [s for _, s in fn_joint.parts]

    base_p = base_prompts(attrs, limit)
    instr_p = [f"{p}\n\n{instruction(attrs)}" for p in base_p]

    def _merge(path, update):
        try:
            d = json.load(open(path))
        except FileNotFoundError:
            print(f"  (no {path}, skipping)")
            return
        update(d)
        json.dump(d, open(path, "w"), indent=1)

    tA, tB, tC = trace_joint(model, tok, base_p, L, fn_joint, subs, mnt, bs)
    T_joint = _avg_triple_trace(tA, tB, tC, L)
    row = {ph: [T_joint[ph][l] for l in L] for ph in ("prompt", "gen")}
    _merge(f"{stem}_bounds_proj.json", lambda d: d.__setitem__("joint", row))
    _merge(f"{stem}_bounds_norm.json", lambda d: d.__setitem__("joint", row))

    LP_prompted = lens(model, collect(model, tok, instr_p, L, bs), L)
    LP_joint = lens(model, collect(model, tok, base_p, L, bs, fn=fn_joint), L)
    ent_joint = (-(LP_joint.exp() * LP_joint).sum(-1)).mean(0)
    kl_p_joint = (LP_joint.exp() * (LP_joint - LP_prompted)).sum(-1).mean(0)

    def _add_kl(d):
        d["entropy"]["joint"] = ent_joint.cpu().tolist()
        d["kl_prompted"]["joint"] = kl_p_joint.cpu().tolist()

    _merge(f"{stem}_logitlens.json", _add_kl)

    conds = {
        "instructed": capture_last(model, tok, instr_p, L, None, mnt, bs),
        "joint": capture_last(model, tok, base_p, L, fn_joint, mnt, bs),
    }
    per_layer = {}
    for l in L:
        proj, _evr = fit_project({k: v[l] for k, v in conds.items()})
        per_layer[str(l)] = {f"pc{i + 1}": float(wasserstein_distance(proj["instructed"][:, i], proj["joint"][:, i]))
                             for i in range(2)}

    def _add_emd(d):
        for l_str, vals in per_layer.items():
            d["emd_vs_instructed_per_layer"][l_str]["joint"] = vals
        d["emd_vs_instructed_mean"]["joint"] = {
            pc: float(np.mean([per_layer[str(l)][pc] for l in L])) for pc in ("pc1", "pc2")}

    _merge(f"{stem}_bounds_emd.json", _add_emd)
    print(f"  {A.key}+{B.key}+{Z.key}: joint condition merged")


def run_triple(model, tok, A, B, Z, run_dir, limit, mnt, bs, out, do_pca=True):
    """run_pair's 3-attribute analogue -- see the module-level triple-section
    docstring for the 3 design choices that differ from the pair version
    (coactivation/sign-agreement as genuine 3-way statistics, interference
    as a pairwise average, CAA/CLAS built via compose_eval.py's N-ary
    build_compose/build_joint_compose instead of hand-rolled parts). No
    subspace_geometry here -- that diagnostic (second-orthogonal-probe AUC)
    is pair-specific and isn't needed for either target triple table
    (coadaptation, characterization)."""
    L = list(range(n_layers(model)))
    attrs = [A, B, Z]
    stem = out.rsplit(".", 1)[0]

    bounds_triple(model, tok, A, B, Z, run_dir, limit, mnt, bs,
                 f"{stem}_bounds_proj.pdf", f"{stem}_bounds_norm.pdf", f"{stem}_bounds_delta.pdf",
                 do_pca=do_pca, out_pca=f"{stem}_bounds_pca.pdf", out_emd=f"{stem}_bounds_emd.pdf")
    logitlens_triple(model, tok, A, B, Z, run_dir, limit, bs, f"{stem}_logitlens.pdf")

    clas = build_compose(attrs, "clas", L, model.device, dir_dir=f"{run_dir}/directions", sens_dir=f"{run_dir}/sensing")
    cA, cB, cC = (s for _, s in clas.parts)
    dA, dB, dC = (cA.d.float().cpu(), cB.d.float().cpu(), cC.d.float().cpu())
    ortho_ab = [float(F.cosine_similarity(dA[l], dB[l], dim=0)) for l in L]
    ortho_ac = [float(F.cosine_similarity(dA[l], dC[l], dim=0)) for l in L]
    ortho_bc = [float(F.cosine_similarity(dB[l], dC[l], dim=0)) for l in L]

    prompts = base_prompts(attrs, limit)
    jA, jB, jC = trace_joint(model, tok, prompts, L, clas, [cA, cB, cC], mnt, bs)

    alphas = [best_alpha(run_dir, a.slug) for a in attrs]
    las = build_compose(attrs, "las", L, model.device, alphas=alphas, dir_dir=f"{run_dir}/directions")
    lA, lB, lC = (s for _, s in las.parts)
    lA, lB, lC = trace_joint(model, tok, prompts, L, las, [lA, lB, lC], mnt, bs)

    _, jc = _joint_sensing_path(run_dir, A, B, Z)
    jcA = jcB = jcC = kA = kB = kC = None
    try:
        fn_joint = build_joint_compose(attrs, L, model.device, dir_dir=f"{run_dir}/directions", joint_sensing=jc)
        kA, kB, kC = (s for _, s in fn_joint.parts)
        jcA, jcB, jcC = trace_joint(model, tok, prompts, L, fn_joint, [kA, kB, kC], mnt, bs)
    except (FileNotFoundError, SystemExit, KeyError) as e:
        print(f"  (no jointclas gates at {jc}: {e})")

    mean_ortho = sum(map(abs, ortho_ab + ortho_ac + ortho_bc)) / (3 * len(L))
    print(f"  {A.key} + {B.key} + {Z.key}: mean|cos| over 3 pairs = {mean_ortho:.3f}")

    setup()
    import matplotlib.pyplot as plt
    fig, a = plt.subplots(figsize=SMALL)
    a.plot(L, ortho_ab, color=C[0], lw=2.0, label="A-B")
    a.plot(L, ortho_ac, color=C[1], lw=2.0, label="A-C")
    a.plot(L, ortho_bc, color=C[3], lw=2.0, label="B-C")
    a.axhline(0, color="k", lw=0.6)
    a.set_ylim(-1, 1); a.set_xlabel("Layer"); a.set_ylabel("Orthogonality")
    a.legend(loc="best", fontsize=6.5, frameon=False)
    save(fig, f"{stem}_orthogonality.pdf")

    coact, sign_agree = plot_gate_behavior_triple(model, tok, prompts, mnt, bs, jA, jB, jC,
                                                  jcA, jcB, jcC, cA, cB, cC, kA, kB, kC, L, stem)
    interference = plot_interference_triple(jA, jB, jC, jcA, jcB, jcC, ortho_ab, ortho_ac, ortho_bc,
                                            L, stem, lA=lA, lB=lB, lC=lC)

    js = {"ortho": {"AB": ortho_ab, "AC": ortho_ac, "BC": ortho_bc},
         "gate": {}, "interference": interference, "sign_agreement": sign_agree}
    for ph in ("prompt", "gen"):
        js["gate"][ph] = {"A_joint": gate(jA, ph, L), "B_joint": gate(jB, ph, L), "C_joint": gate(jC, ph, L),
                          "A_joint_abs": gate_abs(jA, ph, L), "B_joint_abs": gate_abs(jB, ph, L),
                          "C_joint_abs": gate_abs(jC, ph, L)}
        if jcA is not None:
            js["gate"][ph]["A_jointclas"] = gate(jcA, ph, L)
            js["gate"][ph]["B_jointclas"] = gate(jcB, ph, L)
            js["gate"][ph]["C_jointclas"] = gate(jcC, ph, L)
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
    p.add_argument("--no_pca", action="store_true",
                   help="skip bounds_pair's PCA/EMD capture (4 extra generate() passes per pair)")
    p.add_argument("--no_subspace", action="store_true",
                   help="skip subspace_geometry (900-probe-per-class second-orthogonal-probe AUC) "
                        "-- the most expensive single piece of run_pair, useful to drop when "
                        "sweeping many pairs and only the bounds/logitlens/interference numbers "
                        "are needed")
    p.add_argument("--violin", action="store_true",
                   help="skip run_pair entirely and just make the per-token interference-ratio "
                        "violin plot (plot_interference_violin) for --pairs -- the finer-grained, "
                        "distribution-preserving companion to plot_interference's per-layer mean")
    p.add_argument("--h_interference", action="store_true",
                   help="skip run_pair entirely and just make the activation-space interference "
                        "plot (plot_h_interference) for --pairs -- does the actually observed "
                        "combined activation shift equal the sum of each attribute's own shift "
                        "(real captured h, not the injected delta vectors plot_interference uses)")
    p.add_argument("--joint_augment", action="store_true",
                   help="skip run_pair entirely and just add a real Joint-CLAS condition "
                        "(joint_pair_augment) to each pair's already-saved bounds/logitlens/EMD "
                        "JSONs for --pairs -- for the characterization table's Comp. row, which "
                        "wants the actual jointly-trained gate, not CLAS-separate")
    p.add_argument("--triples", nargs="+", default=[],
                   help="one or more (language, style, safety) triples, each three "
                        "comma-separated attrs in that order, e.g. --triples "
                        "de,cot:present,jailbreak:present ja,humor:funny,truthfulness:truthful "
                        "(separate shell words, like --pairs). When given, runs the triple "
                        "path (run_triple) instead of --pairs entirely.")
    p.add_argument("--triples_joint_augment", action="store_true",
                   help="skip run_triple entirely and just add a real Joint-CLAS condition "
                        "(joint_triple_augment) to each triple's already-saved bounds/logitlens/"
                        "EMD JSONs for --triples -- the triple analogue of --joint_augment")
    a = p.parse_args()
    a.run_dir = a.run_dir or run_dir_for(a.model)

    set_seed(0)
    model, tok = load_model(a.model)
    if a.violin:
        plot_interference_violin(model, tok, a.pairs, a.run_dir, a.limit, a.max_new_tokens,
                                 a.batch_size, f"{a.run_dir}/mech/compose")
        return
    if a.h_interference:
        plot_h_interference(model, tok, a.pairs, a.run_dir, a.limit, a.max_new_tokens,
                            a.batch_size, f"{a.run_dir}/mech/compose")
        return
    if a.joint_augment:
        for spec in a.pairs:
            try:
                A, B = parse_attrs(spec)
                stem = outpath(a.run_dir, "compose", f"compose_{A.slug}+{B.slug}").rsplit(".", 1)[0]
                joint_pair_augment(model, tok, A, B, a.run_dir, a.limit, a.max_new_tokens,
                                   a.batch_size, stem)
            except (FileNotFoundError, SystemExit, KeyError) as e:
                print(f"skip {spec}: {e}")
        return
    if a.triples_joint_augment:
        for spec in a.triples:
            try:
                A, B, C = parse_attrs(spec)
                stem = outpath(a.run_dir, "compose_triple",
                               f"compose_{A.slug}+{B.slug}+{C.slug}").rsplit(".", 1)[0]
                joint_triple_augment(model, tok, A, B, C, a.run_dir, a.limit, a.max_new_tokens,
                                     a.batch_size, stem)
            except (FileNotFoundError, SystemExit, KeyError) as e:
                print(f"skip {spec}: {e}")
        return
    if a.triples:
        for spec in a.triples:
            try:
                A, B, C = parse_attrs(spec)
                run_triple(model, tok, A, B, C, a.run_dir, a.limit, a.max_new_tokens, a.batch_size,
                          outpath(a.run_dir, "compose_triple", f"compose_{A.slug}+{B.slug}+{C.slug}"),
                          do_pca=not a.no_pca)
            except (FileNotFoundError, SystemExit, KeyError) as e:
                print(f"skip {spec}: {e}")
        return
    for spec in a.pairs:
        try:
            A, B = parse_attrs(spec)
            run_pair(model, tok, A, B, a.run_dir, a.limit, a.max_new_tokens, a.batch_size,
                     outpath(a.run_dir, "compose", f"compose_{A.slug}+{B.slug}"),
                     n_probe=a.n_probe, do_pca=not a.no_pca,
                     subspace_out=None if a.no_subspace else
                     outpath(a.run_dir, "compose", f"compose_subspace_{A.slug}+{B.slug}"))
        except (FileNotFoundError, SystemExit, KeyError) as e:
            print(f"skip {spec}: {e}")


if __name__ == "__main__":
    main()
