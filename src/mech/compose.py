"""Composition analysis: direction geometry, gate behaviour and characterization for pairs and
triples.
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
    """Mean |gate coefficient| per layer."""
    return [None if t[ph][l] is None else abs(t[ph][l]["alpha"]) for l in L]


def gate_band(t, ph, L):
    """(p5, p95) of the gate coefficient per layer."""
    lo = [None if t[ph][l] is None else t[ph][l]["alpha_p5"] for l in L]
    hi = [None if t[ph][l] is None else t[ph][l]["alpha_p95"] for l in L]
    return lo, hi


def coactivate(gA, gB):
    """Per layer, the product of the two attributes' mean gate coefficients."""
    return [None if a is None or b is None else a * b for a, b in zip(gA, gB)]


def combined_magnitude(gA, gB, cos):
    """||delta_A + delta_B|| per layer, exactly."""
    return [None if a is None or b is None or c is None else
            (a * a + b * b + 2 * a * b * c) ** 0.5
            for a, b, c in zip(gA, gB, cos)]


def plot_interference(jA, jB, jcA, jcB, ortho, L, stem, lA=None, lB=None):
    """Do the two gates coexist, or cancel each other out?"""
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
    """Per-token, per-layer alpha for a pair, with _trace._summ's mean-over-tokens collapse
    skipped.
    """
    fn = Compose([("A", subA), ("B", subB)])
    if phase == "gen":
        rA, rB = _gen(model, tok, prompts, layers, fn, [subA, subB], mnt, bs)
    else:
        rA, rB = _prompt(model, tok, prompts, layers, fn, [subA, subB], bs)
    return {l: rA[l]["alpha"] for l in layers}, {l: rB[l]["alpha"] for l in layers}


def per_layer_sign_agreement(gA, gB, layers):
    """Per-layer fraction of tokens where the two gates agree in sign."""
    out = []
    for l in layers:
        a, b = gA[l], gB[l]
        out.append(None if a.numel() == 0 else float(((a * b) >= 0).float().mean()))
    return out


def per_token_interference(gA, gB, ortho, layers):
    """Per-token interference ratio."""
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
    """The per-token companion to plot_interference/compose_interference_bar (both mean-of-means
    over the same per-layer gate averages).
    """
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
    """Per layer: does the *actually observed* combined activation shift equal the sum of what each
    attribute's steering does alone.
    """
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
    """The activation-space companion to plot_interference."""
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
    """Each layer as one point (a_A, a_B)."""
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
    """Fraction of layers where the two gates do not oppose each other (a_A * a_B >= 0)."""
    pairs = [(a, b) for a, b in zip(gA, gB) if a is not None and b is not None]
    if not pairs:
        return None
    return sum(1 for a, b in pairs if a * b >= 0) / len(pairs)


def plot_gate_behavior(model, tok, prompts, mnt, bs, jA, jB, jcA, jcB, cA, cB, kA, kB, L, stem):
    """Per-phase figure: per-layer sign agreement (top) and gate coactivation (bottom)."""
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
    """h: (N,k) activations, d: (k,) unit vector -> h with the d-component removed, row-wise
    (project out d, like the paper's theta-constrained probe).
    """
    return h - (h @ d).unsqueeze(-1) * d


def margin(scores, labels):
    """Standardized class separation (Cohen's d / d-prime) of a 1D probe score."""
    pos, neg = scores[labels == 1], scores[labels == 0]
    pooled_std = torch.sqrt((pos.var(unbiased=True) + neg.var(unbiased=True)) / 2)
    return float((pos.mean() - neg.mean()) / (pooled_std + 1e-8))


def subspace_geometry(model, tok, A, B, dA, layers, n_probe, bs, out, ortho=None):
    """Second probe orthogonal to the first (Marks & Tegmark), adapted to a composed pair."""
    pos, neg = B.probe(n=n_probe)
    prompts = pos + neg
    labels = torch.tensor([1] * len(pos) + [0] * len(neg))
    acts = collect(model, tok, prompts, layers, bs, as_chat=B.probe_as_chat)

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
        """Bootstrap std (stratified resampling of the held-out test set) of AUC and margin for one
        score vector.
        """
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
    """Merge two per-attribute trace dicts into one averaged series."""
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
    """Composed analogue of bounds.py's run_attr: baseline, instructed, CAA, CLAS."""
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
    """Composed analogue of logitlens.py's run_attr."""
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
    """Adds a *genuine* "joint" condition."""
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
            fig, a = plt.subplots(figsize=SMALL)
            for tr, col, name in ((jcA, C[0], "A"), (jcB, C[1], "B")):
                lo, hi = gate_band(tr, ph, L)
                a.fill_between(L, lo, hi, color=col, alpha=0.18, lw=0)
                a.plot(L, gate(tr, ph, L), color=col, lw=2.2, label=f"{name} (joint)")
            a.axhline(0, color="k", lw=0.6)
            a.set_xlabel("Layer"); a.set_ylabel("Gate coefficient")
            a.legend(loc="best", fontsize=6.5, frameon=False)
            save(fig, f"{stem}_gate_joint_spread_{ph}.pdf")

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


def coactivate3(gA, gB, gC):
    """Per layer, the product of all three attributes' mean gate coefficients."""
    return [None if a is None or b is None or c is None else a * b * c
            for a, b, c in zip(gA, gB, gC)]


def sign_agreement3(gA, gB, gC):
    """Fraction of layers where no two of the three gates oppose each other."""
    rows = [(a, b, c) for a, b, c in zip(gA, gB, gC) if a is not None and b is not None and c is not None]
    if not rows:
        return None
    return sum(1 for a, b, c in rows if a * b >= 0 and a * c >= 0 and b * c >= 0) / len(rows)


def raw_gate_triple(model, tok, prompts, layers, subA, subB, subC, mnt, bs, phase="gen"):
    """raw_gate's 3-attribute analogue."""
    fn = Compose([("A", subA), ("B", subB), ("C", subC)])
    if phase == "gen":
        rA, rB, rC = _gen(model, tok, prompts, layers, fn, [subA, subB, subC], mnt, bs)
    else:
        rA, rB, rC = _prompt(model, tok, prompts, layers, fn, [subA, subB, subC], bs)
    return ({l: rA[l]["alpha"] for l in layers}, {l: rB[l]["alpha"] for l in layers},
           {l: rC[l]["alpha"] for l in layers})


def per_layer_sign_agreement3(gA, gB, gC, layers):
    """per_layer_sign_agreement's 3-attribute analogue."""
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
    """The same per-layer combined/naive-sum magnitude ratio plot_interference's nested ratio()
    computes for one pair.
    """
    naive = [None if x is None or y is None else abs(x) + abs(y) for x, y in zip(gX, gY)]
    comb = combined_magnitude(gX, gY, cos)
    return [None if c is None or n is None or n < 1e-6 else c / n for c, n in zip(comb, naive)]


def _avg3(*ratios):
    """Per-layer mean of 2 or 3 same-length ratio lists, skipping None at that layer in any list."""
    out = []
    for vals in zip(*ratios):
        ok = [v for v in vals if v is not None]
        out.append(sum(ok) / len(ok) if ok else None)
    return out


def plot_interference_triple(jA, jB, jC, jcA, jcB, jcC, ortho_ab, ortho_ac, ortho_bc, L, stem,
                             lA=None, lB=None, lC=None):
    """Triple analogue of plot_interference."""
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
    """Triple analogue of plot_gate_behavior."""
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
    """_avg_pair_trace's 3-attribute analogue."""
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
    """The on-disk joint-sensing checkpoint for a (language, style, safety) triple: run-double.sh's
    own TAG convention keys this by the non-language attrs only (style+safety, in spec order),
    with the language folded into the filename instead.
    """
    lang_attr = next(x for x in (A, B, Z) if x.kind == "lang")
    non_lang = [x for x in (A, B, Z) if x.kind != "lang"]
    slug = attrs_slug(non_lang)
    return lang_attr, f"{run_dir}/compose/{slug}/sensing/joint_{lang_attr.value}.pt"


def bounds_triple(model, tok, A, B, Z, run_dir, limit, mnt, bs, out_proj, out_norm, out_delta,
                  do_pca=False, out_pca=None, out_emd=None):
    """bounds_pair's 3-attribute analogue."""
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
    """logitlens_pair's 3-attribute analogue."""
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
    """joint_pair_augment for triples: add the jointly trained Joint-CLAS condition."""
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
    """run_pair's 3-attribute analogue."""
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
