"""Turn the per-attribute mech JSONs into cross-setup scorecards.

Purely post-hoc: reads what bounds.py / compose.py / logitlens.py already wrote
to runs/<model>/mech/{bounds,compose,logitlens}/*.json (no model, no GPU) and
writes one CSV + one figure per experiment. Every table is "tidy": one row per
(attr [, pair], phase, method, metric), with `method` always a column -- never
folded into different column names -- so LAS vs. CLAS vs. CLAS-joint is a
straight filter/group-by instead of hunting across differently-shaped columns,
and the same plotting code draws all three. position.py is intentionally left
out: it's a one-prompt case study, and a scalar computed from n=1 is not a
comparable metric.

Method columns, by experiment (only the methods that experiment actually has):
  bounds     LAS, CLAS                          -- single attribute, no composition
  logitlens  LAS, CLAS                          -- single attribute, no composition
  compose    LAS, CLAS-solo, CLAS-composed, CLAS-joint, K-Steer
             LAS            = the swept constant alpha (single/sweeps/), same
                              number for every phase -- the fixed-coefficient baseline.
             CLAS-solo      = this attribute's own gate mean when steered alone
                              (single/alphas/, cached from run-single.sh -- no recompute).
             CLAS-composed  = its gate mean under simple composition (independently
                              -trained gates summed, compose.py's "joint").
             CLAS-joint     = its gate mean from gates trained together for this
                              exact pair (compose.py's "jointclas"), where present.
             K-Steer        = projection of K-Steer's one joint gradient-step delta
                              onto this attribute's own direction (compose.py's
                              "ksteer") -- not a literal gate, but the comparable
                              "how much of d_key did this method inject" quantity.
             Reading solo -> composed -> joint left to right answers "does composing
             suppress the gate, and does joint training undo that" in one row;
             K-Steer alongside them answers "does a from-scratch classifier do any
             better than composing or jointly training the linear gates".

  bounds_scores.csv      shape_match      cos(delta_method, delta_prompted) across layers
                         magnitude_ratio  ||delta_method|| / ||delta_prompted||
                         norm_ratio_last  ||h||_method / ||h||_baseline, last layer
  logitlens_scores.csv   final_kl_ratio   KL(method||prompted)[-1] / KL(baseline||prompted)[-1]
                         auc_ratio        same ratio, averaged over all layers
                         entropy_gap_last entropy(method) - entropy(prompted), last layer
  compose_scores.csv     gate_mean, gate_absmean (see methods above)
  compose_orthogonality.csv   mean_abs_ortho = mean|cos(d_A,d_B)| across layers, per pair
                              (pair-level, not method-comparable -- kept separate)

    python src/mech/scorecard.py --run_dir runs/llama-3.1-8b-instruct
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, "src")
from mech._style import C, save, setup  # noqa: E402

# one consistent color per method, reused across every plot in this file
METHOD_COLOR = {"LAS": C[1], "CLAS": C[0], "CLAS-solo": C[4],
                "CLAS-composed": C[0], "CLAS-joint": C[2], "K-Steer": C[5]}
METHOD_ORDER = ["LAS", "CLAS-solo", "CLAS-composed", "CLAS-joint", "CLAS", "K-Steer"]


def _cos(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    n = np.linalg.norm(a) * np.linalg.norm(b)
    return float(a @ b / n) if n > 1e-9 else float("nan")


def _paired(a, b):
    """Keep only positions where neither a[i] nor b[i] is None."""
    pa, pb = [], []
    for x, y in zip(a, b):
        if x is not None and y is not None:
            pa.append(x); pb.append(y)
    return np.array(pa, float), np.array(pb, float)


def _clean(xs):
    return np.array([x for x in xs if x is not None], dtype=float)


def write_csv(rows, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if not rows:
        print(f"(no rows for {path}, skipped)")
        return
    cols = sorted({k for r in rows for k in r})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path} ({len(rows)} rows)")


# --------------------------------------------------------------------- bounds
def bounds_scores(run_dir):
    rows = []
    for f in sorted(glob.glob(f"{run_dir}/mech/bounds/*_delta.json")):
        slug = os.path.basename(f)[len("bounds_"):-len("_delta.json")]
        delta = json.load(open(f))
        norm_path = f.replace("_delta.json", "_norm.json")
        norms = json.load(open(norm_path)) if os.path.exists(norm_path) else {}
        for ph in ("prompt", "gen"):
            dp_raw = delta.get("prompted", {}).get(ph)
            if not dp_raw:
                continue
            for method in ("LAS", "CLAS"):
                dm_raw = delta.get(method, {}).get(ph)
                if not dm_raw:
                    continue
                dm, dp = _paired(dm_raw, dp_raw)
                if len(dm) == 0:
                    continue
                row = {
                    "attr": slug, "phase": ph, "method": method,
                    "shape_match": round(_cos(dm, dp), 3),
                    "magnitude_ratio": round(float(np.linalg.norm(dm) / (np.linalg.norm(dp) + 1e-9)), 3),
                }
                nb = norms.get("baseline", {}).get(ph, [])
                nm = norms.get(method, {}).get(ph, [])
                if nb and nm and nb[-1] and nm[-1]:
                    row["norm_ratio_last"] = round(nm[-1]["norm"] / (nb[-1]["norm"] + 1e-9), 3)
                rows.append(row)
    return rows


# ------------------------------------------------------------------- compose
def _single_alpha_path(run_dir, slug):
    p1 = f"{run_dir}/single/alphas/{slug}/clas.pt"
    if os.path.exists(p1):
        return p1
    p2 = f"{run_dir}/single/alphas/{slug}/clas/{slug}.pt"
    return p2 if os.path.exists(p2) else None


def _single_gate_stats(run_dir, slug, ph):
    """This attribute's own gate, steered alone (not composed) -- cached from
    run-single.sh/run-double.sh, no recomputation. -> (mean, absmean) or (None, None)."""
    path = _single_alpha_path(run_dir, slug)
    if not path:
        return None, None
    from analyze import load_alphas
    al = load_alphas(path)
    vals = [al[l][ph] for l in al if len(al[l][ph])]
    if not vals:
        return None, None
    v = np.concatenate(vals)
    return (float(v.mean()), float(np.abs(v).mean())) if len(v) else (None, None)


def _las_alpha(run_dir, slug):
    p = f"{run_dir}/single/sweeps/las_sweep_{slug}.json"
    return json.load(open(p))["best"]["alpha"] if os.path.exists(p) else None


def compose_scores(run_dir):
    """-> (rows, ortho_rows). rows: one per (pair, attr, phase, method) with
    gate_mean/gate_absmean, method in {LAS, CLAS-solo, CLAS-composed,
    CLAS-joint, K-Steer}. ortho_rows: one per pair (not method-comparable)."""
    rows, ortho_rows = [], []
    for f in sorted(glob.glob(f"{run_dir}/mech/compose/*.json")):
        name = os.path.basename(f)[len("compose_"):-len(".json")]
        if "+" not in name:
            continue
        a_slug, b_slug = name.split("+", 1)
        d = json.load(open(f))
        ortho = np.array(d.get("ortho", []), float)
        if ortho.size:
            ortho_rows.append({"pair": name, "mean_abs_ortho": round(float(np.abs(ortho).mean()), 3)})
        for ph in ("prompt", "gen"):
            g = d.get("gate", {}).get(ph, {})
            for tag, slug in (("A", a_slug), ("B", b_slug)):
                joint = g.get(f"{tag}_joint")
                if joint is None:
                    continue
                jm = _clean(joint)
                jc = g.get(f"{tag}_jointclas")
                ks = g.get(f"{tag}_ksteer")
                las_a = _las_alpha(run_dir, slug)
                solo_mean, solo_abs = _single_gate_stats(run_dir, slug, ph)
                methods = {
                    "LAS": (las_a, abs(las_a) if las_a is not None else None),
                    "CLAS-solo": (solo_mean, solo_abs),
                    "CLAS-composed": ((float(jm.mean()), float(np.abs(jm).mean())) if len(jm) else (None, None)),
                }
                if jc is not None:
                    jca = _clean(jc)
                    if len(jca):
                        methods["CLAS-joint"] = (float(jca.mean()), float(np.abs(jca).mean()))
                if ks is not None:
                    ksa = _clean(ks)
                    if len(ksa):
                        methods["K-Steer"] = (float(ksa.mean()), float(np.abs(ksa).mean()))
                for method, (mv, av) in methods.items():
                    if mv is None:
                        continue
                    rows.append({"pair": name, "attr": slug, "phase": ph, "method": method,
                                "gate_mean": round(mv, 3), "gate_absmean": round(av, 3)})
    return rows, ortho_rows


# ----------------------------------------------------------------- logitlens
def logitlens_scores(run_dir):
    rows = []
    for f in sorted(glob.glob(f"{run_dir}/mech/logitlens/*.json")):
        slug = os.path.basename(f)[len("logitlens_"):-len(".json")]
        d = json.load(open(f))
        kl_p, ent = d.get("kl_prompted", {}), d.get("entropy", {})
        base = np.array(kl_p.get("baseline", []), float)
        if base.size == 0:
            continue
        for method in ("LAS", "CLAS"):
            v = np.array(kl_p.get(method, []), float)
            if v.size == 0:
                continue
            row = {
                "attr": slug, "method": method,
                "final_kl_ratio": round(float(v[-1] / (base[-1] + 1e-9)), 3),
                "auc_ratio": round(float(v.mean() / (base.mean() + 1e-9)), 3),
            }
            if method in ent and "prompted" in ent:
                row["entropy_gap_last"] = round(float(ent[method][-1] - ent["prompted"][-1]), 3)
            rows.append(row)
    return rows


# --------------------------------------------------------------- shared plot
def _method_dotplot(ax, groups, rows, group_key, value_key, xlabel, ref=None):
    """rows: [{group_key: g, method: m, value_key: v}, ...]. One colored dot
    column per method actually present, y-position shared across methods so
    LAS / CLAS-solo / CLAS-composed / CLAS-joint land on the same row per group
    -- the point of this file."""
    y = {g: i for i, g in enumerate(groups)}
    methods = sorted({r["method"] for r in rows},
                     key=lambda m: METHOD_ORDER.index(m) if m in METHOD_ORDER else 99)
    for m in methods:
        pts = [(y[r[group_key]], r[value_key]) for r in rows
               if r["method"] == m and r[group_key] in y and r.get(value_key) is not None]
        if not pts:
            continue
        ys, vs = zip(*pts)
        ax.scatter(vs, ys, color=METHOD_COLOR.get(m, C[5]), label=m, s=38,
                  zorder=3, edgecolor="white", linewidth=0.4)
    if ref is not None:
        ax.axvline(ref, color="k", lw=0.8, ls=":", zorder=1)
    ax.set_xlabel(xlabel)


def plot_bounds(rows, out):
    """One dot per attribute x method (CLAS/LAS), gen phase: how well the induced
    shift matches a genuinely-prompted shift, in shape and in size."""
    gen = [r for r in rows if r["phase"] == "gen"]
    if not gen:
        return
    by = {(r["attr"], r["method"]): r for r in gen}
    attrs = sorted({r["attr"] for r in gen},
                  key=lambda a: by.get((a, "CLAS"), {}).get("shape_match", 0))

    setup()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 0.32 * len(attrs) + 1.4), sharey=True)
    _method_dotplot(ax[0], attrs, gen, "attr", "shape_match", "Shape match to prompted shift (cosine)", ref=1.0)
    _method_dotplot(ax[1], attrs, gen, "attr", "magnitude_ratio", "Magnitude ratio to prompted shift", ref=1.0)
    ax[0].set_yticks(range(len(attrs))); ax[0].set_yticklabels(attrs); ax[0].invert_yaxis()
    ax[0].legend(loc="lower right", fontsize=9)
    save(fig, out)


def plot_compose(rows, out):
    """Per pair x attribute, gen phase: gate mean under LAS (constant) / CLAS
    solo / CLAS composed / CLAS-joint, all on the same row -- reading left to
    right shows whether composing suppresses the gate and whether joint
    training recovers it, relative to the fixed LAS coefficient."""
    gen = [r for r in rows if r["phase"] == "gen"]
    if not gen:
        return
    groups = sorted({(r["pair"], r["attr"]) for r in gen})
    labels = [f"{a} ({p})" for p, a in groups]
    by = {(r["pair"], r["attr"]): r for r in gen if r["method"] == "CLAS-composed"}
    order = np.argsort([abs(by.get(g, {}).get("gate_absmean", 0) or 0) for g in groups])[::-1]
    groups = [groups[i] for i in order]
    labels = [labels[i] for i in order]
    tagged = [dict(r, group=(r["pair"], r["attr"])) for r in gen]

    setup()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(9.4, 0.3 * len(groups) + 1.4), sharey=True)
    _method_dotplot(ax[0], groups, tagged, "group", "gate_mean", "Gate coefficient (signed mean)", ref=0.0)
    _method_dotplot(ax[1], groups, tagged, "group", "gate_absmean", "Gate coefficient (mean magnitude)")
    ax[0].set_yticks(range(len(groups))); ax[0].set_yticklabels(labels, fontsize=8); ax[0].invert_yaxis()
    ax[0].legend(loc="best", fontsize=8.5)
    save(fig, out)


def plot_compose_orthogonality(rows, out):
    pairs = sorted({r["pair"] for r in rows})
    vals = [next((r["mean_abs_ortho"] for r in rows if r["pair"] == p), np.nan) for p in pairs]

    setup()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 0.32 * len(pairs) + 1.2))
    y = np.arange(len(pairs))
    ax.barh(y, vals, color=C[3])
    ax.set_yticks(y); ax.set_yticklabels(pairs, fontsize=8); ax.invert_yaxis()
    ax.set_xlabel("Mean direction orthogonality (cosine)")
    save(fig, out)


def plot_logitlens(rows, out):
    """One dot per attribute x method (CLAS/LAS): how close the induced next-token
    distribution gets to the genuinely-prompted one, at the last layer and on
    average across layers. 0 = indistinguishable from prompted; 1 = no better
    than the unsteered baseline."""
    by = {(r["attr"], r["method"]): r for r in rows}
    attrs = sorted({r["attr"] for r in rows},
                  key=lambda a: by.get((a, "CLAS"), {}).get("final_kl_ratio", 1))

    setup()
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(8.6, 0.32 * len(attrs) + 1.4), sharey=True)
    _method_dotplot(ax[0], attrs, rows, "attr", "final_kl_ratio", "Final-layer KL ratio to baseline", ref=1.0)
    _method_dotplot(ax[1], attrs, rows, "attr", "auc_ratio", "Layer-averaged KL ratio to baseline", ref=1.0)
    ax[0].set_yticks(range(len(attrs))); ax[0].set_yticklabels(attrs); ax[0].invert_yaxis()
    ax[0].legend(loc="lower right", fontsize=9)
    save(fig, out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run_dir", default="runs/llama-3.1-8b-instruct")
    p.add_argument("--out_dir", default="", help="default: <run_dir>/mech/scores")
    a = p.parse_args()
    out = a.out_dir or f"{a.run_dir}/mech/scores"

    b = bounds_scores(a.run_dir)
    write_csv(b, f"{out}/bounds_scores.csv")
    if b:
        plot_bounds(b, f"{out}/bounds_scores.pdf")

    c, ortho = compose_scores(a.run_dir)
    write_csv(c, f"{out}/compose_scores.csv")
    write_csv(ortho, f"{out}/compose_orthogonality.csv")
    if c:
        plot_compose(c, f"{out}/compose_scores.pdf")
    if ortho:
        plot_compose_orthogonality(ortho, f"{out}/compose_orthogonality.pdf")

    ll = logitlens_scores(a.run_dir)
    write_csv(ll, f"{out}/logitlens_scores.csv")
    if ll:
        plot_logitlens(ll, f"{out}/logitlens_scores.pdf")


if __name__ == "__main__":
    main()
