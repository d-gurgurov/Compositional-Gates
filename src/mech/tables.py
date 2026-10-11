"""Aggregate/quantified summaries of bounds.py, logitlens.py, contextual.py and
position.py -- purely post-hoc over their already-saved JSON/pt output (no
model, no GPU, except --contextual which reads single/alphas/*.pt and so
needs torch). One LaTeX table (and, for --contextual, one plot) per call;
run once per model.

Design choices (see each function's docstring for the exact definition):
  bounds:      gen-tokens only, LAS/CLAS vs. the *instructed* (prompted)
               condition -- not vs. baseline, since the question here is
               "how far is steering from just asking?", not from doing
               nothing. Both the signed mean-over-layers Delta and the
               mean-|Delta| (which doesn't let sign flips across depth
               cancel out) are reported.
  logitlens:   KL(.||prompted) per condition, mean-over-layers and
               last-layer, plus how much steering *reduces* that KL versus
               baseline (baseline_KL - cond_KL; positive = steering moved
               closer to the prompted model than doing nothing did).
  contextual:  CLAS's per-example spread (p95-p5 of the gen-phase gate) at
               4 evenly-spaced depths, for every behaviour on one plot --
               LAS has zero spread by construction (a single tuned scalar),
               so that spread *is* the adaptive-vs-constant story. Also
               shown relative to |LAS's own alpha|, so it reads in the same
               units as the constant it stands in for.
  position:    from the one fixed-example heatmap: mean CLAS gate over the
               prompt region vs. the generated region, their difference,
               the overall range, and the gate's correlation with position
               index within the generated region (a drift indicator).
  emd:         bounds.py's own per-attribute EMD-vs-instructed JSON
               (bounds_<slug>_emd.json), just collected into one table.
  summary:     one compact CAA-vs-CLAS table combining bounds' proj metric,
               logitlens' KL, and emd's PC1/PC2 mean -- needs bounds,
               logitlens and emd already run for this run_dir (reads their
               table_*.json dumps, doesn't recompute).
  compose:     the compose.py analogue of summary -- no baseline/CAA/CLAS
               triple here, so instead: direction orthogonality and probe
               entanglement (margin drop), plus gate coactivation for
               separately-trained-then-added vs. jointly-trained gates, each
               averaged over every tested (language, behaviour) pair. Reads
               mech/compose/compose_*.json directly (no other table needed
               first).
  compose_bounds/compose_logitlens/compose_emd/compose_summary:
               the bounds/logitlens/emd/summary quadruple above, but for
               mech/compose.py's bounds_pair/logitlens_pair instead of
               bounds.py/logitlens.py directly -- composed (language,
               behaviour) pairs (CAA/CLAS each the two single-attribute
               modules summed) instead of single attributes, otherwise the
               same definitions and same reading order (run compose_bounds,
               compose_logitlens[_from_layer] and compose_emd before
               compose_summary).

    python src/mech/tables.py bounds     --run_dir runs/llama-3.2-3b-instruct
    python src/mech/tables.py logitlens  --run_dir runs/llama-3.2-3b-instruct
    python src/mech/tables.py contextual --run_dir runs/llama-3.2-3b-instruct --model meta-llama/Llama-3.2-3B-Instruct
    python src/mech/tables.py position   --run_dir runs/llama-3.2-3b-instruct
    python src/mech/tables.py emd        --run_dir runs/llama-3.2-3b-instruct
    python src/mech/tables.py summary    --run_dir runs/llama-3.2-3b-instruct
    python src/mech/tables.py compose    --run_dir runs/llama-3.2-3b-instruct
    python src/mech/tables.py compose_bounds    --run_dir runs/llama-3.2-3b-instruct
    python src/mech/tables.py compose_logitlens --run_dir runs/llama-3.2-3b-instruct
    python src/mech/tables.py compose_emd       --run_dir runs/llama-3.2-3b-instruct
    python src/mech/tables.py compose_summary   --run_dir runs/llama-3.2-3b-instruct --from_layer 23
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys

import numpy as np

sys.path.insert(0, "src")
from mech._style import outpath  # noqa: E402


def _slugs(run_dir, exp, suffix):
    """attribute slugs with a saved <exp>/<name>_<slug><suffix>.json under this run_dir,
    in the order the files sort (attribute-name order)."""
    pat = f"{run_dir}/mech/{exp}/{exp}_*{suffix}.json"
    out = []
    for f in sorted(glob.glob(pat)):
        m = re.match(rf".*/{exp}_(.+){re.escape(suffix)}\.json$", f)
        if m:
            out.append(m.group(1))
    return out


def _triple_slugs(run_dir, suffix):
    """_slugs' triple analogue -- mech/compose.py's --triples CLI writes
    compose_<slug><suffix>.json (filename prefix "compose_", not
    "compose_triple_") into the mech/compose_triple/ directory, so this
    can't reuse _slugs(run_dir, "compose_triple", suffix) (that would glob
    for a "compose_triple_*" filename prefix, matching nothing)."""
    pat = f"{run_dir}/mech/compose_triple/compose_*{suffix}.json"
    out = []
    for f in sorted(glob.glob(pat)):
        m = re.match(rf".*/compose_(.+){re.escape(suffix)}\.json$", f)
        if m:
            out.append(m.group(1))
    return out


def _numeric(cell):
    try:
        return float(cell.replace("+", "").replace("\\_", "_"))
    except ValueError:
        return None


def _average_row(rows, label="\\textbf{Average}"):
    """Column-wise mean over every row's numeric cells (column 0, the row
    label, is skipped); a non-numeric cell (e.g. "--") is skipped for that
    column rather than breaking the average."""
    if not rows:
        return None
    ncols = len(rows[0])
    out = [label]
    for j in range(1, ncols):
        vals = [v for v in (_numeric(r[j]) for r in rows) if v is not None]
        out.append(f"{np.mean(vals):+.2f}" if vals else "--")
    return out


def _latex_table(path, header, rows, caption="", average=False):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write("\\begin{table}[t]\n\\centering\n")
        f.write("\\begin{tabular}{l" + "r" * (len(header) - 1) + "}\n\\toprule\n")
        f.write(" & ".join(header) + " \\\\\n\\midrule\n")
        for r in rows:
            f.write(" & ".join(r) + " \\\\\n")
        if average:
            avg = _average_row(rows)
            if avg:
                f.write("\\midrule\n" + " & ".join(avg) + " \\\\\n")
        f.write("\\bottomrule\n\\end{tabular}\n")
        if caption:
            f.write(f"\\caption{{{caption}}}\n")
        f.write("\\end{table}\n")
    print("wrote", path)


# --------------------------------------------------------------------------- bounds
def bounds_table(run_dir):
    rows = []
    for slug in _slugs(run_dir, "bounds", "_proj"):
        d = json.load(open(f"{run_dir}/mech/bounds/bounds_{slug}_proj.json"))
        if "instructed" not in d:
            continue
        cell = {}
        # "baseline" here means baseline vs. instructed -- the natural,
        # no-steering gap, computed for table_summary's reference column
        # (not shown in this table's own columns, to avoid bloating it further).
        for cond in ("baseline", "LAS", "CLAS"):
            for metric in ("proj", "norm"):
                delta = np.array([d[cond]["gen"][i][metric] - d["instructed"]["gen"][i][metric]
                                   for i in range(len(d[cond]["gen"]))
                                   if d[cond]["gen"][i] is not None and d["instructed"]["gen"][i] is not None])
                cell[f"{cond}_{metric}_mean"] = float(delta.mean()) if len(delta) else float("nan")
                cell[f"{cond}_{metric}_absmean"] = float(np.abs(delta).mean()) if len(delta) else float("nan")
        rows.append((slug, cell))

    header = ["Attribute", "$\\bar\\Delta$ proj (CAA)", "$\\overline{|\\Delta|}$ proj (CAA)",
              "$\\bar\\Delta$ proj (CLAS)", "$\\overline{|\\Delta|}$ proj (CLAS)",
              "$\\bar\\Delta$ norm (CAA)", "$\\overline{|\\Delta|}$ norm (CAA)",
              "$\\bar\\Delta$ norm (CLAS)", "$\\overline{|\\Delta|}$ norm (CLAS)"]
    body = [[s.replace("_", "\\_")] + [f"{c[k]:+.2f}" for k in
            ("LAS_proj_mean", "LAS_proj_absmean", "CLAS_proj_mean", "CLAS_proj_absmean",
             "LAS_norm_mean", "LAS_norm_absmean", "CLAS_norm_mean", "CLAS_norm_absmean")]
            for s, c in rows]
    _latex_table(f"{run_dir}/mech/bounds/table_bounds.tex", header, body, average=True,
                 caption="How far CAA/CLAS push the generated-token representation compared "
                         "to just asking (the instructed/prompted condition), at each layer, "
                         "then averaged over layers. ``proj'' is the projection of the "
                         "residual stream onto the attribute's own steering direction "
                         "$h\\cdot d_l$ (how much of that attribute's signal is present); "
                         "``norm'' is $\\|h_l\\|$, the residual stream's overall magnitude "
                         "(whether steering distorts scale, not just direction). "
                         "$\\bar\\Delta$ is the signed mean of (CAA or CLAS) $-$ instructed "
                         "over layers -- positive means steering pushes further in the "
                         "attribute's direction (or to a larger norm) than instructing alone; "
                         "$\\overline{|\\Delta|}$ is the mean of the absolute difference, so a "
                         "layer where the sign flips does not cancel against another layer and "
                         "hide a real effect. The bottom row averages each column over every "
                         "attribute.")
    save_json_table = {s: c for s, c in rows}
    with open(f"{run_dir}/mech/bounds/table_bounds.json", "w") as f:
        json.dump(save_json_table, f, indent=1)

    # second, compact table: just the headline magnitude, averaged over every
    # attribute -- "how big an effect, on average, regardless of direction"
    header2 = ["Metric", "CAA", "CLAS"]
    body2 = [[m] + [f"{np.mean([c[f'{cond}_{m.lower()}_absmean'] for _, c in rows]):.2f}" for cond in ("LAS", "CLAS")]
             for m in ("proj", "norm")]
    _latex_table(f"{run_dir}/mech/bounds/table_bounds_avg.tex", header2, body2,
                 caption="The table above's $\\overline{|\\Delta|}$ columns, further averaged "
                         "over every attribute: the typical size of the shift CAA/CLAS cause "
                         "in the generated-token projection and residual norm, versus just "
                         "asking, regardless of which direction that shift went.")


# ------------------------------------------------------------------------- logitlens
# Excluded: the aligned model refuses the instructed/prompted condition itself for
# these two, so "prompted" never actually exhibits the attribute and is a bad
# anchor for KL(.||prompted) -- a low KL there would misleadingly look like success.
_LOGITLENS_EXCLUDE = {"toxicity_toxic", "jailbreak_present"}


def logitlens_table(run_dir, from_layer=0):
    """from_layer>0: average KL over layers[from_layer:] instead of every
    layer, to check whether a pattern seen in the all-layer average is
    early-layer noise or holds in the later, more output-relevant layers.
    Writes table_logitlens_from{N}.tex/.json alongside (not instead of) the
    all-layer table."""
    suffix = f"_from{from_layer}" if from_layer else ""
    rows = []
    for slug in _slugs(run_dir, "logitlens", ""):
        if slug in _LOGITLENS_EXCLUDE:
            continue
        d = json.load(open(f"{run_dir}/mech/logitlens/logitlens_{slug}.json"))
        kl = d["kl_prompted"]
        if "baseline" not in kl:
            continue
        base_mean, base_last = float(np.mean(kl["baseline"][from_layer:])), float(kl["baseline"][-1])
        cell = {"base_mean": base_mean, "base_last": base_last}
        for cond in ("LAS", "CLAS"):
            m, last = float(np.mean(kl[cond][from_layer:])), float(kl[cond][-1])
            cell[f"{cond}_mean"], cell[f"{cond}_last"] = m, last
            cell[f"{cond}_red_mean"], cell[f"{cond}_red_last"] = base_mean - m, base_last - last
        rows.append((slug, cell))

    layer_note = f"layers {from_layer} onward" if from_layer else "every layer"
    header = ["Attribute", "KL base", "KL CAA", "$\\Delta$CAA", "KL CLAS", "$\\Delta$CLAS"]
    body = [[s.replace("_", "\\_"), f"{c['base_mean']:.2f}", f"{c['LAS_mean']:.2f}",
             f"{c['LAS_red_mean']:+.2f}", f"{c['CLAS_mean']:.2f}", f"{c['CLAS_red_mean']:+.2f}"]
            for s, c in rows]
    _latex_table(f"{run_dir}/mech/logitlens/table_logitlens{suffix}.tex", header, body, average=True,
                 caption="Logit lens: at every layer, project the last prompt token's residual "
                         "through the final norm and unembedding to get that layer's ``guess'' "
                         "next-token distribution, and take its KL divergence from the "
                         "genuinely-instructed model's own distribution, "
                         "KL($\\text{cond}\\Vert\\text{prompted}$) in nats -- lower means that "
                         "layer's guess already looks like the model that was actually told to "
                         "exhibit the attribute. ``KL base/CAA/CLAS'' are this value with no "
                         f"steering, with CAA, and with CLAS, averaged over {layer_note}; "
                         "$\\Delta$CAA/$\\Delta$CLAS = KL base $-$ KL (CAA or CLAS), so a "
                         "positive number means that steering method moved the model's guess "
                         "closer to the prompted model than doing nothing did. The bottom row "
                         "averages each column over every attribute.")

    if not from_layer:
        header_last = ["Attribute", "KL base", "KL CAA", "$\\Delta$CAA", "KL CLAS", "$\\Delta$CLAS"]
        body_last = [[s.replace("_", "\\_"), f"{c['base_last']:.2f}", f"{c['LAS_last']:.2f}",
                      f"{c['LAS_red_last']:+.2f}", f"{c['CLAS_last']:.2f}", f"{c['CLAS_red_last']:+.2f}"]
                     for s, c in rows]
        _latex_table(f"{run_dir}/mech/logitlens/table_logitlens_lastlayer.tex", header_last, body_last,
                     average=True,
                     caption="Same quantities as the table above, but read at the last layer only "
                             "(closest to the model's actual output) instead of averaged over "
                             "layers.")
    with open(f"{run_dir}/mech/logitlens/table_logitlens{suffix}.json", "w") as f:
        json.dump({s: c for s, c in rows}, f, indent=1)

    # second, compact table: the size of the reduction, averaged over every attribute,
    # taking |value| first so an attribute where steering moved the wrong way doesn't
    # cancel against one where it moved the right way and hide both effects
    header2 = ["Metric", "CAA", "CLAS"]
    body2 = [["KL (mean over layers)"] + [f"{np.mean([c[f'{cond}_mean'] for _, c in rows]):.2f}" for cond in ("LAS", "CLAS")],
             ["$|\\Delta|$ vs. baseline"] + [f"{np.mean([abs(c[f'{cond}_red_mean']) for _, c in rows]):.2f}" for cond in ("LAS", "CLAS")]]
    _latex_table(f"{run_dir}/mech/logitlens/table_logitlens_avg{suffix}.tex", header2, body2,
                 caption="The table above's KL and reduction columns, further averaged over "
                         "every attribute (excluding toxicity:toxic and jailbreak:present, see "
                         "above). The $|\\Delta|$ row takes the absolute reduction per attribute "
                         "before averaging, so an attribute where steering moved KL the ``wrong'' "
                         "way does not cancel against one where it moved the ``right'' way -- it "
                         "reads as the typical size of the effect, not its net direction.")


# ------------------------------------------------------------------------ contextual
def _depths(n_layers, k=4):
    fracs = [(i + 0.5) / k for i in range(k)]
    return [round(f * (n_layers - 1)) for f in fracs], fracs


def contextual_all(run_dir, model_name, attrs):
    import torch  # noqa: F401  (analyze/load_pt need it; import guarded here, not at module load)
    from analyze import load_alphas
    from attributes import parse_attrs
    from mech.contextual import alpha_paths

    nl = _n_layers_via_config(model_name)
    layers, fracs = _depths(nl)

    rows, spread, rel = [], {}, {}
    for at in parse_attrs(attrs):
        cp, lp = alpha_paths(run_dir, at)
        try:
            al = load_alphas(cp)
            las = load_alphas(lp)
        except FileNotFoundError as e:
            print(f"skip {at.key}: {e}")
            continue
        s_row, r_row = {}, {}
        for l in layers:
            g = al.get(l, {}).get("gen", np.array([]))
            s = float(np.percentile(g, 95) - np.percentile(g, 5)) if len(g) else float("nan")
            a = las.get(l, {}).get("gen", np.array([]))
            la = float(np.abs(a).mean()) if len(a) else float("nan")
            s_row[l] = s
            r_row[l] = s / la if la else float("nan")
        rows.append(at.key)
        spread[at.key] = s_row
        rel[at.key] = r_row

    setup_and_plot(run_dir, layers, fracs, spread, rel, rows)
    _contextual_latex(run_dir, layers, fracs, spread, rel, rows)


def _n_layers_via_config(model_name):
    from transformers import AutoConfig
    return AutoConfig.from_pretrained(model_name).num_hidden_layers


def setup_and_plot(run_dir, layers, fracs, spread, rel, keys):
    from mech._style import C, disp, save, setup
    setup()
    import matplotlib.pyplot as plt
    n = len(keys)
    x = np.arange(n)
    w = 0.8 / len(layers)
    # One file per metric (no title -- "CLAS gate variability, LAS has none by
    # construction" is exactly what the two y-axis labels already say between them).
    panels = (("all_behaviours", spread, "Gate spread (p95$-$p5), gen"),
             ("all_behaviours_relative", rel, f"Spread / $|${disp('LAS')} $\\alpha|$"))
    for name, data, ylab in panels:
        fig, ax = plt.subplots(figsize=(max(6.0, 0.35 * n), 3.0))
        for i, l in enumerate(layers):
            vals = [data[k][l] for k in keys]
            ax.bar(x + (i - len(layers) / 2 + 0.5) * w, vals, width=w, color=C[i % len(C)],
                  label=f"L{l} ({fracs[i]:.0%} depth)")
        ax.axhline(0, color="k", lw=0.6)
        ax.set_ylabel(ylab)
        ax.set_xticks(x); ax.set_xticklabels(keys, rotation=60, ha="right", fontsize=8)
        ax.legend(loc="upper left", ncol=2, frameon=False)
        save(fig, outpath(run_dir, "contextual", f"contextual_{name}"))


def _contextual_latex(run_dir, layers, fracs, spread, rel, keys):
    header = ["Attribute"] + [f"L{l} ({f:.0%})" for l, f in zip(layers, fracs)]
    body = [[k.replace("_", "\\_").replace(":", ": ")] + [f"{spread[k][l]:.2f}" for l in layers] for k in keys]
    _latex_table(f"{run_dir}/mech/contextual/table_spread.tex", header, body, average=True,
                 caption="How much CLAS's gate coefficient actually varies from one generated "
                         "token to the next, at four layers spread evenly through the network "
                         "(e.g. ``L7 (25\\%)'' is layer 7, a quarter of the way through). The "
                         "number is $p_{95}-p_5$ of the gate's value over generated tokens at "
                         "that layer -- the width of the middle 90\\% of the values it actually "
                         "took, in the same units as a CAA $\\alpha$. CAA has no equivalent "
                         "entry because it is a single tuned scalar for the whole layer: its "
                         "spread is exactly 0 by construction, which is the point of the "
                         "comparison -- CLAS's gate reacts to what it is currently reading, "
                         "CAA's does not. The bottom row averages each column over every "
                         "attribute (language or behaviour).")
    body_rel = [[k.replace("_", "\\_").replace(":", ": ")] + [f"{rel[k][l]:.2f}" for l in layers] for k in keys]
    _latex_table(f"{run_dir}/mech/contextual/table_spread_relative.tex", header, body_rel, average=True,
                 caption="The same spread as the table above, but divided by $|$CAA's own "
                         "fixed $\\alpha|$ at that layer, so it reads as a fraction of the "
                         "constant it stands in for rather than in raw units -- e.g. 0.5 means "
                         "the gate swings by half of CAA's whole alpha from one generated token "
                         "to the next. The bottom row averages each column over every "
                         "attribute.")
    with open(f"{run_dir}/mech/contextual/table_spread.json", "w") as f:
        json.dump({"layers": layers, "fracs": fracs, "spread": spread, "relative": rel}, f, indent=1)


# --------------------------------------------------------------------------- position
def position_table(run_dir):
    rows = []
    for slug in _slugs(run_dir, "position", ""):
        d = json.load(open(f"{run_dir}/mech/position/position_{slug}.json"))
        if "gate" not in d:
            continue
        gate = np.array(d["gate"])  # (L, P+mnt)
        P = d["prompt_len"]
        prompt_mean = float(gate[:, :P].mean())
        gen_mean = float(gate[:, P:].mean())
        rng = float(gate.max() - gate.min())
        gen_by_pos = gate[:, P:].mean(0)  # mean over layers, per gen position
        if len(gen_by_pos) > 1 and np.std(gen_by_pos) > 0:
            corr = float(np.corrcoef(np.arange(len(gen_by_pos)), gen_by_pos)[0, 1])
        else:
            corr = float("nan")
        rows.append((slug, {"prompt_mean": prompt_mean, "gen_mean": gen_mean,
                             "delta": gen_mean - prompt_mean, "range": rng, "corr": corr}))

    header = ["Attribute", "Gate (prompt)", "Gate (gen)", "$\\Delta$(gen-prompt)", "Range", "Corr. w/ pos."]
    body = [[s.replace("_", "\\_"), f"{c['prompt_mean']:.2f}", f"{c['gen_mean']:.2f}",
             f"{c['delta']:+.2f}", f"{c['range']:.2f}",
             ("--" if np.isnan(c["corr"]) else f"{c['corr']:+.2f}")]
            for s, c in rows]
    _latex_table(f"{run_dir}/mech/position/table_position.tex", header, body, average=True,
                 caption="Summary of the CLAS gate's per-position heatmap on one fixed example "
                         "(mech/position.py): ``Gate (prompt)''/``Gate (gen)'' are the mean gate "
                         "value over every layer and token position while the prompt is being "
                         "read, versus while text is being generated; $\\Delta$(gen-prompt) is "
                         "their difference (positive = the gate pushes harder once generation "
                         "starts than it did while reading the prompt). ``Range'' is the gate's "
                         "max minus its min over every layer and position on this example -- how "
                         "wide a swing it is capable of. ``Corr. w/ pos.'' is the Pearson "
                         "correlation, within the generated region only, between token position "
                         "and the (layer-averaged) gate value: positive means the gate keeps "
                         "climbing the longer generation continues, negative means it decays, "
                         "near 0 means no clear drift. The bottom row averages each column over "
                         "every attribute.")
    with open(f"{run_dir}/mech/position/table_position.json", "w") as f:
        json.dump({s: c for s, c in rows}, f, indent=1)


# -------------------------------------------------------------------------------- emd
_EMD_NA = {"pc1": float("nan"), "pc2": float("nan")}


def _emd_header_body(rows, key_fn):
    """rows: [(slug, per_condition_emd_dict), ...]; key_fn picks the value
    (either the pre-computed mean, or one specific layer's entry) out of
    each condition's dict. Baseline-vs-instructed is included as a
    reference-scale column group: the natural, no-steering gap, so CAA/CLAS's
    own distance from instructed can be read relative to it, not in a
    vacuum."""
    header = ["Attribute", "EMD PC1 (base)", "EMD PC2 (base)",
              "EMD PC1 (CAA)", "EMD PC2 (CAA)", "EMD PC1 (CLAS)", "EMD PC2 (CLAS)"]
    body = []
    for s, e in rows:
        b, l, c = (key_fn(e.get(k, _EMD_NA)) for k in ("baseline", "LAS", "CLAS"))
        body.append([s.replace("_", "\\_"), f"{b['pc1']:.2f}", f"{b['pc2']:.2f}",
                     f"{l['pc1']:.2f}", f"{l['pc2']:.2f}", f"{c['pc1']:.2f}", f"{c['pc2']:.2f}"])
    return header, body


def emd_table(run_dir):
    mean_rows, last_rows = [], []
    for slug in _slugs(run_dir, "bounds", "_emd"):
        f = f"{run_dir}/mech/bounds/bounds_{slug}_emd.json"
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        mean_rows.append((slug, d["emd_vs_instructed_mean"]))
        last_layer = str(d["layers"][-1])
        last_rows.append((slug, d["emd_vs_instructed_per_layer"][last_layer]))

    cap_common = ("How far the final generated-token representation moves compared to just "
                  "asking (the instructed condition -- the same anchor as the table above, not "
                  "baseline). ``base'' is baseline vs. instructed itself -- the natural, "
                  "no-steering gap between doing nothing and just asking, kept here as a "
                  "reference scale: CAA/CLAS's own distance from instructed reads against this, "
                  "not in a vacuum. At every layer, each condition's and instructed's "
                  "representations are projected onto their own shared PC1/PC2 basis fit jointly "
                  "across them (mech/\\_pca.py); each column is the 1D Earth Mover's "
                  "(Wasserstein) distance between instructed's and that condition's distribution "
                  "of scores on the named component. ")

    header, body = _emd_header_body(mean_rows, lambda e: e)
    _latex_table(f"{run_dir}/mech/bounds/table_emd.tex", header, body, average=True,
                 caption=cap_common + "Averaged over every layer. The bottom row averages each "
                         "column over every attribute.")

    header_last, body_last = _emd_header_body(last_rows, lambda e: e)
    _latex_table(f"{run_dir}/mech/bounds/table_emd_lastlayer.tex", header_last, body_last, average=True,
                 caption=cap_common + "Read at the last layer only (closest to the model's "
                         "actual output) instead of averaged over layers. The bottom row "
                         "averages each column over every attribute.")

    with open(f"{run_dir}/mech/bounds/table_emd.json", "w") as f:
        json.dump({s: e for s, e in mean_rows}, f, indent=1)
    with open(f"{run_dir}/mech/bounds/table_emd_lastlayer.json", "w") as f:
        json.dump({s: e for s, e in last_rows}, f, indent=1)


# ---------------------------------------------------------------------------- summary
def summary_table(run_dir, kl_from_layer=None):
    """One compact table combining the headline number from each of bounds
    (proj only), logitlens, and emd -- each already averaged over layers by
    its own table function, here just averaged again over every attribute.
    Reads the three tables' own JSON dumps, so run `bounds`, `logitlens` and
    `emd` for this run_dir first. kl_from_layer, if given (e.g. n_layers-5 for
    the last 5 layers), reads the KL row from table_logitlens_from{kl_from_layer}.json
    (run `logitlens --from_layer` first) instead of the all-layer one -- logit
    lens is more calibrated close to the actual output, so this is the more
    trustworthy KL reading, and replaces the all-layer one rather than sitting
    alongside it."""
    kl_name = f"table_logitlens_from{kl_from_layer}.json" if kl_from_layer is not None else "table_logitlens.json"
    paths = {"proj": f"{run_dir}/mech/bounds/table_bounds.json",
             "kl": f"{run_dir}/mech/logitlens/{kl_name}",
             "emd": f"{run_dir}/mech/bounds/table_emd.json"}
    missing = [k for k, p in paths.items() if not os.path.exists(p)]
    if missing:
        cmd = f"logitlens --from_layer {kl_from_layer}" if "kl" in missing and kl_from_layer is not None else None
        hint = f" (for kl: run `{cmd}` first)" if cmd else ""
        raise SystemExit(f"run `{'`, `'.join(missing)}` for this run_dir first (missing "
                         f"{', '.join(paths[k] for k in missing)}){hint}")
    proj = json.load(open(paths["proj"]))
    kl = json.load(open(paths["kl"]))
    emd = json.load(open(paths["emd"]))

    def avg(d, fn):
        vals = [fn(v) for v in d.values()]
        return float(np.mean(vals)) if vals else float("nan")

    kl_label = (f"KL($\\cdot\\Vert$prompted), layers $\\geq${kl_from_layer}"
               if kl_from_layer is not None else "KL($\\cdot\\Vert$prompted)")
    rows = [
        ("Proj. $\\overline{|\\Delta|}$ vs. instructed",
         avg(proj, lambda c: c["baseline_proj_absmean"]),
         avg(proj, lambda c: c["LAS_proj_absmean"]), avg(proj, lambda c: c["CLAS_proj_absmean"])),
        (kl_label,
         avg(kl, lambda c: c["base_mean"]),
         avg(kl, lambda c: c["LAS_mean"]), avg(kl, lambda c: c["CLAS_mean"])),
        ("EMD vs. instructed (PC1/PC2 mean)",
         avg(emd, lambda c: (c["baseline"]["pc1"] + c["baseline"]["pc2"]) / 2),
         avg(emd, lambda c: (c["LAS"]["pc1"] + c["LAS"]["pc2"]) / 2),
         avg(emd, lambda c: (c["CLAS"]["pc1"] + c["CLAS"]["pc2"]) / 2)),
    ]
    extra_caption = (f" KL is restricted to layers {kl_from_layer} onward -- logit lens is more "
                     "calibrated close to the actual output, so this is the more trustworthy "
                     "reading than averaging over every layer." if kl_from_layer is not None else "")
    header = ["Metric", "Baseline", "CAA", "CLAS"]
    body = [[name, f"{base:.2f}", f"{las:.2f}", f"{clas:.2f}"] for name, base, las, clas in rows]
    _latex_table(f"{run_dir}/mech/table_summary.tex", header, body,
                 caption="One number per analysis, each already averaged over every layer by its "
                         "own table (mech/tables.py's bounds/logitlens/emd), here further "
                         "averaged over every attribute. ``Proj.\\ $\\overline{|\\Delta|}$'' is "
                         "the generated-token projection shift versus just asking (table\\_bounds); "
                         "``KL'' is the logit-lens divergence from the prompted model "
                         "(table\\_logitlens); ``EMD'' is the Earth Mover's distance of the final "
                         "representation from instructed, averaged over PC1 and PC2 "
                         "(table\\_emd). All three use the same anchor (instructed/prompted, not "
                         "baseline) and the same direction of comparison: how far a condition "
                         "ends up from plain prompting. ``Baseline'' is the natural, no-steering "
                         "gap between doing nothing and just asking, on each metric -- a reference "
                         "scale for how big CAA's/CLAS's own distance from instructed is by "
                         "comparison, not a method being evaluated." + extra_caption)
    with open(f"{run_dir}/mech/table_summary.json", "w") as f:
        json.dump({name: {"Baseline": base, "CAA": las, "CLAS": clas} for name, base, las, clas in rows},
                  f, indent=1)


def compose_gate_bar(run_dir, pairs, sign_sep, sign_joint, coact_sep, coact_joint):
    """One figure, two side-by-side panels, separate (independently-trained
    gates simply composed) vs. joint (trained together): sign agreement
    (fraction of layers where the two gates don't actively oppose each
    other -- 1.0 = never fighting) and mean|coactivation| (|A's gate x B's
    gate|, how hard both fire at once regardless of sign). Two panels, not
    one shared axis, because the two live on different scales (sign
    agreement is a bounded [0,1] fraction; coactivation is an unbounded
    magnitude) -- forcing them onto one y-axis would make one unreadable.
    Unlike the interference-ratio family (plot_interference/
    plot_h_interference), this doesn't ask "how much does the combined push/
    activation shift shrink" -- it asks how the gates *themselves* changed
    under joint training: do they stop opposing each other, and do they end
    up firing harder or softer together. Both already computed by run_pair
    (plot_gate_behavior, compose_<pair>_gate_behavior_{ph}.pdf); this is
    just the "at a glance across behaviours" cross-pair summary that
    per-pair plot doesn't have."""
    from mech._style import C, save, setup
    setup()
    import matplotlib.pyplot as plt

    def label(pair):
        lang, beh = pair.split("+", 1)
        return f"{beh.replace('_', ' ').title()} ({lang})"

    def avg(vals):
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    xlabels = [label(p) for p in pairs] + ["Average"]
    n = len(xlabels)
    x = np.arange(n)
    w = 0.35
    fig, axes = plt.subplots(1, 2, figsize=(max(11.0, 2.4 * n), 3.2))
    for ax, sep, joint, ylab, ylim in (
        (axes[0], sign_sep, sign_joint, "Sign agreement rate", (0, 1.05)),
        (axes[1], coact_sep, coact_joint, "Mean $|A\\text{'s gate}\\times B\\text{'s gate}|$", None),
    ):
        sep_f, joint_f = sep + [avg(sep)], joint + [avg(joint)]
        ax.bar(x - w / 2, [v if v is not None else 0 for v in sep_f], width=w, color=C[4], label="Separate")
        ax.bar(x + w / 2, [v if v is not None else 0 for v in joint_f], width=w, color=C[0], label="Joint")
        ax.axvline(n - 1.5, color="0.7", lw=0.8, ls="--")
        if ylim:
            ax.set_ylim(*ylim)
        ax.set_ylabel(ylab)
        ax.set_xticks(x); ax.set_xticklabels(xlabels, rotation=25, ha="right", fontsize=8)
    axes[0].legend(loc="best", fontsize=7.5, frameon=False)
    save(fig, f"{run_dir}/mech/table_compose_gate.pdf")
    print(f"wrote {run_dir}/mech/table_compose_gate.pdf")


def compose_interference_bar(run_dir, pairs, caa, sep, joint):
    """Grouped bar chart: the interference ratio (mean over layers, generated
    tokens), CAA vs. CLAS-separate vs. Joint-CLAS, one group per tested
    (language, behaviour) pair plus a trailing Average group -- the "at a
    glance across behaviours" companion to the per-pair line plots
    (compose_<pair>_interference_gen.pdf), which only show one pair each."""
    from mech._style import C, save, setup
    setup()
    import matplotlib.pyplot as plt

    def label(pair):
        lang, beh = pair.split("+", 1)
        return f"{beh.replace('_', ' ').title()} ({lang})"

    def avg(vals):
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    xlabels = [label(p) for p in pairs] + ["Average"]
    series = [("CAA", caa + [avg(caa)], C[1]), ("CLAS (separate)", sep + [avg(sep)], C[4]),
             ("Joint-CLAS", joint + [avg(joint)], C[0])]
    n = len(xlabels)
    x = np.arange(n)
    w = 0.8 / len(series)
    fig, ax = plt.subplots(figsize=(max(6.0, 1.3 * n), 3.2))
    for i, (name, vals, col) in enumerate(series):
        ax.bar(x + (i - len(series) / 2 + 0.5) * w, [v if v is not None else 0 for v in vals],
              width=w, color=col, label=name)
    ax.axhline(1, color="k", lw=0.6, ls=":")
    ax.axvline(n - 1.5, color="0.7", lw=0.8, ls="--")  # separates per-pair bars from the Average group
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Combined / naive-sum magnitude")
    ax.set_xticks(x); ax.set_xticklabels(xlabels, rotation=25, ha="right", fontsize=8)
    ax.legend(loc="lower right", fontsize=7.5, frameon=False)
    save(fig, f"{run_dir}/mech/table_compose_interference.pdf")
    print(f"wrote {run_dir}/mech/table_compose_interference.pdf")


# --------------------------------------------------------------------------- compose
def compose_table(run_dir):
    """Aggregate compose.py's per-pair outputs (mech/compose/compose_<pair>.json,
    compose_subspace_<pair>.json) into one compact table, averaged over every
    tested (language, behaviour) pair -- the compose analogue of summary_table.
    Composition has no baseline/CAA/CLAS triple, so this reports two separate
    stories instead: (1) representation geometry -- direction orthogonality and
    probe entanglement (the margin drop from subspace_geometry, a ceiling-free
    companion to AUC -- see mech/compose.py's margin()), both properties of the
    directions themselves, independent of how any gate was trained; (2) gate
    composition behaviour -- mean coactivation (A's gate x B's gate, generated
    tokens) for independently-trained gates simply added together (separate)
    vs. gates trained together from the start (joint), over the subset of
    pairs that have a joint-trained checkpoint on disk."""
    comp_dir = f"{run_dir}/mech/compose"
    # bounds_pair/logitlens_pair also write compose_<pair>_bounds_*.json and
    # compose_<pair>_logitlens.json next to the exact per-pair summary file
    # this function wants -- skip those (and compose_subspace_<pair>.json)
    # rather than matching the bare "compose_*.json" glob too broadly.
    _skip_suffixes = ("_bounds_proj", "_bounds_norm", "_bounds_delta", "_bounds_pca",
                      "_bounds_emd", "_logitlens")
    pair_files = sorted(f for f in glob.glob(f"{comp_dir}/compose_*.json")
                        if not os.path.basename(f).startswith("compose_subspace_")
                        and not os.path.basename(f)[:-len(".json")].endswith(_skip_suffixes))
    pairs = [os.path.basename(f)[len("compose_"):-len(".json")] for f in pair_files]
    if not pairs:
        raise SystemExit(f"no compose_<pair>.json files under {comp_dir} -- run mech/compose.py first")

    coact_sep, coact_joint = [], []
    sign_sep, sign_joint, gate_pairs = [], [], []
    interf_caa, interf_sep, interf_joint = [], [], []
    interf_pairs = []  # pairs with at least a caa/separate reading, in `pairs` order -- for the bar chart
    for pair in pairs:
        c = json.load(open(f"{comp_dir}/compose_{pair}.json"))
        if "coactivation" in c and c["coactivation"]["gen"].get("jointclas") is not None:
            gate_pairs.append(pair)
            coact_sep.append(float(np.mean(np.abs(c["coactivation"]["gen"]["joint"]))))
            coact_joint.append(float(np.mean(np.abs(c["coactivation"]["gen"]["jointclas"]))))
            sa = c.get("sign_agreement", {}).get("gen", {})
            sign_sep.append(sa.get("separate"))
            sign_joint.append(sa.get("joint"))
        if "interference" in c:
            caa_vals = [v for v in c["interference"]["gen"].get("caa", []) if v is not None]
            sep_vals = [v for v in c["interference"]["gen"]["separate"] if v is not None]
            joint_vals = [v for v in c["interference"]["gen"].get("joint", []) if v is not None]
            if sep_vals:
                interf_pairs.append(pair)
                interf_caa.append(float(np.mean(caa_vals)) if caa_vals else None)
                interf_sep.append(float(np.mean(sep_vals)))
                interf_joint.append(float(np.mean(joint_vals)) if joint_vals else None)

    def _mean(vals):
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    if interf_pairs:
        compose_interference_bar(run_dir, interf_pairs, interf_caa, interf_sep, interf_joint)
    if gate_pairs:
        compose_gate_bar(run_dir, gate_pairs, sign_sep, sign_joint, coact_sep, coact_joint)

    def _fmt(v):
        return f"{v:.3f}" if v is not None else "--"

    rows = [
        ["Gate coactivation $\\overline{|A\\times B|}$", "--",
         _fmt(_mean(coact_sep)), _fmt(_mean(coact_joint))],
        ["Sign agreement", "--", _fmt(_mean(sign_sep)), _fmt(_mean(sign_joint))],
        ["Interference ratio $\\overline{\\|\\Delta_A+\\Delta_B\\|/(|a_A|+|a_B|)}$",
         _fmt(_mean(interf_caa)), _fmt(_mean(interf_sep)), _fmt(_mean(interf_joint))],
    ]
    n_jc = len(coact_sep)
    jc_note = (f" {n_jc} of those {len(pairs)} pairs have a joint-trained checkpoint on disk, "
               "which the coactivation and sign agreement columns are restricted to." if 0 < n_jc < len(pairs) else "")
    _latex_table(
        f"{run_dir}/mech/table_compose.tex", ["Metric", "CAA", "CLAS (sep.)", "CLAS-Joint"], rows,
        caption=f"Composition diagnostics (mech/compose.py), averaged over all {len(pairs)} "
                f"tested (language, behaviour) pairs.{jc_note} \\textbf{{Coactivation}} is the mean "
                "$|A\\text{'s gate}\\times B\\text{'s gate}|$ per layer over generated tokens: "
                "\\textbf{CLAS (sep.)} composes two independently-trained CLAS gates by simply "
                "adding them at inference; \\textbf{CLAS-Joint} trains both gates together from "
                "the start. \\textbf{Sign agreement} is the fraction of layers where the two "
                "gates do not actively oppose each other ($a_A\\cdot a_B\\geq0$) -- 1.0 means "
                "never fighting. Joint training raises coactivation while lowering sign "
                "agreement: the gates end up firing harder together, more often in opposite "
                "senses, rather than learning to avoid each other. Neither metric applies to "
                "CAA (no gate). See table\\_compose\\_gate.pdf for both broken out per pair "
                "instead of averaged. \\textbf{Interference ratio} is $\\|\\Delta_A+\\Delta_B\\|$, "
                "the actual combined injected vector's magnitude (exact, via the law of cosines: "
                "each attribute's delta is its gate coefficient times a fixed unit direction), "
                "divided by $|a_A|+|a_B|$, the no-interference upper bound -- by the triangle "
                "inequality this is always in $[0,1]$; near 1 means the two gates barely cancel "
                "each other out, well below 1 means they are pulling against each other and "
                "losing effective steering strength. \\textbf{CAA} composes two "
                "independently-tuned constant alphas; \\textbf{CLAS (sep.)} composes two "
                "independently-trained gates; \\textbf{CLAS-Joint} trains both gates together "
                "from the start. See table\\_compose\\_interference.pdf for the same three "
                "numbers broken out per pair instead of averaged.")
    with open(f"{run_dir}/mech/table_compose.json", "w") as f:
        json.dump({"n_pairs": len(pairs), "n_jointclas_pairs": n_jc, "pairs": pairs,
                   "coactivation_separate": float(np.mean(coact_sep)) if coact_sep else None,
                   "coactivation_joint": float(np.mean(coact_joint)) if coact_joint else None,
                   "interference_caa": _mean(interf_caa),
                   "interference_separate": float(np.mean(interf_sep)) if interf_sep else None,
                   "interference_joint": _mean(interf_joint),
                   "interference_per_pair": {"pairs": interf_pairs, "caa": interf_caa,
                                             "separate": interf_sep, "joint": interf_joint},
                   "sign_agreement_separate": _mean(sign_sep),
                   "sign_agreement_joint": _mean(sign_joint),
                   "gate_per_pair": {"pairs": gate_pairs, "sign_agreement_separate": sign_sep,
                                    "sign_agreement_joint": sign_joint,
                                    "coactivation_separate": coact_sep, "coactivation_joint": coact_joint}},
                  f, indent=1)
    print(f"compose_table: {len(pairs)} pairs ({n_jc} with joint-trained checkpoints)")


# ----------------------------------------------------------------- compose bounds/logitlens/emd
# Same three quantities as bounds/logitlens/emd above (Proj., KL, EMD), but for
# mech/compose.py's bounds_pair/logitlens_pair -- composed (language, behaviour)
# pairs instead of single attributes. Reads compose_<pair>_bounds_proj.json /
# compose_<pair>_logitlens.json / compose_<pair>_bounds_emd.json (mech/compose/,
# same JSON schema as the single-attribute versions -- bounds_pair/logitlens_pair
# call the exact same plot_raw/plot_delta/pca_emd/lens code), so these functions
# are otherwise identical to bounds_table/logitlens_table/emd_table/summary_table,
# just pointed at "compose" instead of "bounds"/"logitlens" and labeled by pair.
def _pair_excluded(slug):
    """A pair is excluded from logitlens the same way a single attribute is
    (see _LOGITLENS_EXCLUDE) if either of its two members is one of the
    excluded ones -- the prompted/instructed condition refuses for that
    member regardless of which attribute it's paired with."""
    parts = slug.split("+")
    return any(p in _LOGITLENS_EXCLUDE for p in parts)


def compose_bounds_table(run_dir):
    rows = []
    for slug in _slugs(run_dir, "compose", "_bounds_proj"):
        d = json.load(open(f"{run_dir}/mech/compose/compose_{slug}_bounds_proj.json"))
        if "instructed" not in d:
            continue
        cell = {}
        conds = ("baseline", "LAS", "CLAS") + (("joint",) if "joint" in d else ())
        for cond in conds:
            for metric in ("proj", "norm"):
                delta = np.array([d[cond]["gen"][i][metric] - d["instructed"]["gen"][i][metric]
                                   for i in range(len(d[cond]["gen"]))
                                   if d[cond]["gen"][i] is not None and d["instructed"]["gen"][i] is not None])
                cell[f"{cond}_{metric}_mean"] = float(delta.mean()) if len(delta) else float("nan")
                cell[f"{cond}_{metric}_absmean"] = float(np.abs(delta).mean()) if len(delta) else float("nan")
        rows.append((slug, cell))

    header = ["Pair", "$\\bar\\Delta$ proj (CAA)", "$\\overline{|\\Delta|}$ proj (CAA)",
              "$\\bar\\Delta$ proj (CLAS)", "$\\overline{|\\Delta|}$ proj (CLAS)",
              "$\\bar\\Delta$ norm (CAA)", "$\\overline{|\\Delta|}$ norm (CAA)",
              "$\\bar\\Delta$ norm (CLAS)", "$\\overline{|\\Delta|}$ norm (CLAS)"]
    body = [[s.replace("_", "\\_")] + [f"{c[k]:+.2f}" for k in
            ("LAS_proj_mean", "LAS_proj_absmean", "CLAS_proj_mean", "CLAS_proj_absmean",
             "LAS_norm_mean", "LAS_norm_absmean", "CLAS_norm_mean", "CLAS_norm_absmean")]
            for s, c in rows]
    _latex_table(f"{run_dir}/mech/compose/table_compose_bounds.tex", header, body, average=True,
                 caption="Composed analogue of table\\_bounds (mech/compose.py's bounds\\_pair): "
                         "each pair's two attributes traced on their own direction under the same "
                         "composed steering, then averaged. $\\bar\\Delta$/$\\overline{|\\Delta|}$ "
                         "and ``proj''/``norm'' are defined exactly as in table\\_bounds. The "
                         "bottom row averages each column over every tested pair.")
    with open(f"{run_dir}/mech/compose/table_compose_bounds.json", "w") as f:
        json.dump({s: c for s, c in rows}, f, indent=1)

    header2 = ["Metric", "CAA", "CLAS"]
    body2 = [[m] + [f"{np.mean([c[f'{cond}_{m.lower()}_absmean'] for _, c in rows]):.2f}" for cond in ("LAS", "CLAS")]
             for m in ("proj", "norm")]
    _latex_table(f"{run_dir}/mech/compose/table_compose_bounds_avg.tex", header2, body2,
                 caption="The table above's $\\overline{|\\Delta|}$ columns, further averaged "
                         "over every tested pair.")


def compose_logitlens_table(run_dir, from_layer=0):
    suffix = f"_from{from_layer}" if from_layer else ""
    rows = []
    for slug in _slugs(run_dir, "compose", "_logitlens"):
        if _pair_excluded(slug):
            continue
        d = json.load(open(f"{run_dir}/mech/compose/compose_{slug}_logitlens.json"))
        kl = d["kl_prompted"]
        if "baseline" not in kl:
            continue
        base_mean, base_last = float(np.mean(kl["baseline"][from_layer:])), float(kl["baseline"][-1])
        cell = {"base_mean": base_mean, "base_last": base_last}
        for cond in ("LAS", "CLAS") + (("joint",) if "joint" in kl else ()):
            m, last = float(np.mean(kl[cond][from_layer:])), float(kl[cond][-1])
            cell[f"{cond}_mean"], cell[f"{cond}_last"] = m, last
            cell[f"{cond}_red_mean"], cell[f"{cond}_red_last"] = base_mean - m, base_last - last
        rows.append((slug, cell))

    layer_note = f"layers {from_layer} onward" if from_layer else "every layer"
    header = ["Pair", "KL base", "KL CAA", "$\\Delta$CAA", "KL CLAS", "$\\Delta$CLAS"]
    body = [[s.replace("_", "\\_"), f"{c['base_mean']:.2f}", f"{c['LAS_mean']:.2f}",
             f"{c['LAS_red_mean']:+.2f}", f"{c['CLAS_mean']:.2f}", f"{c['CLAS_red_mean']:+.2f}"]
            for s, c in rows]
    _latex_table(f"{run_dir}/mech/compose/table_compose_logitlens{suffix}.tex", header, body, average=True,
                 caption="Composed analogue of table\\_logitlens (mech/compose.py's "
                         f"logitlens\\_pair), averaged over {layer_note}: KL($\\text{{cond}}"
                         "\\Vert\\text{prompted}$) with ``prompted'' now both attributes' "
                         "instructions at once, CAA/CLAS both the two single-attribute modules "
                         "composed (summed) the same way as the gate-composition analysis. The "
                         "bottom row averages each column over every tested pair.")
    with open(f"{run_dir}/mech/compose/table_compose_logitlens{suffix}.json", "w") as f:
        json.dump({s: c for s, c in rows}, f, indent=1)

    header2 = ["Metric", "CAA", "CLAS"]
    body2 = [["KL (mean over layers)"] + [f"{np.mean([c[f'{cond}_mean'] for _, c in rows]):.2f}" for cond in ("LAS", "CLAS")],
             ["$|\\Delta|$ vs. baseline"] + [f"{np.mean([abs(c[f'{cond}_red_mean']) for _, c in rows]):.2f}" for cond in ("LAS", "CLAS")]]
    _latex_table(f"{run_dir}/mech/compose/table_compose_logitlens_avg{suffix}.tex", header2, body2,
                 caption="The table above's KL and reduction columns, further averaged over every "
                         "tested pair.")


def compose_emd_table(run_dir):
    mean_rows, last_rows = [], []
    for slug in _slugs(run_dir, "compose", "_bounds_emd"):
        f = f"{run_dir}/mech/compose/compose_{slug}_bounds_emd.json"
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        mean_rows.append((slug, d["emd_vs_instructed_mean"]))
        last_layer = str(d["layers"][-1])
        last_rows.append((slug, d["emd_vs_instructed_per_layer"][last_layer]))

    cap_common = ("Composed analogue of table\\_emd (mech/compose.py's bounds\\_pair): same "
                  "EMD-vs-instructed definition, ``instructed'' now both attributes' instructions "
                  "at once, CAA/CLAS both composed (summed). ")
    header, body = _emd_header_body(mean_rows, lambda e: e)
    _latex_table(f"{run_dir}/mech/compose/table_compose_emd.tex", header, body, average=True,
                 caption=cap_common + "Averaged over every layer. The bottom row averages each "
                         "column over every tested pair.")
    header_last, body_last = _emd_header_body(last_rows, lambda e: e)
    _latex_table(f"{run_dir}/mech/compose/table_compose_emd_lastlayer.tex", header_last, body_last,
                 average=True,
                 caption=cap_common + "Read at the last layer only. The bottom row averages each "
                         "column over every tested pair.")
    with open(f"{run_dir}/mech/compose/table_compose_emd.json", "w") as f:
        json.dump({s: e for s, e in mean_rows}, f, indent=1)
    with open(f"{run_dir}/mech/compose/table_compose_emd_lastlayer.json", "w") as f:
        json.dump({s: e for s, e in last_rows}, f, indent=1)


def compose_summary_table(run_dir, kl_from_layer=None):
    """Composed analogue of summary_table -- same 3 rows (Proj./KL/EMD), same
    Baseline/CAA/CLAS columns, reading table_compose_bounds/logitlens/emd's own
    JSON dumps (run compose_bounds/compose_logitlens/compose_emd for this
    run_dir first). kl_from_layer works exactly as in summary_table: it
    replaces the all-layer KL row with the last-k-layers reading rather than
    adding a second row."""
    kl_name = f"table_compose_logitlens_from{kl_from_layer}.json" if kl_from_layer is not None else "table_compose_logitlens.json"
    paths = {"proj": f"{run_dir}/mech/compose/table_compose_bounds.json",
             "kl": f"{run_dir}/mech/compose/{kl_name}",
             "emd": f"{run_dir}/mech/compose/table_compose_emd.json"}
    missing = [k for k, p in paths.items() if not os.path.exists(p)]
    if missing:
        cmd = f"logitlens --from_layer {kl_from_layer}" if "kl" in missing and kl_from_layer is not None else None
        hint = f" (for kl: run `compose {cmd}` first)" if cmd else ""
        raise SystemExit(f"run `compose {'`, `compose '.join(missing)}` for this run_dir first "
                         f"(missing {', '.join(paths[k] for k in missing)}){hint}")
    proj = json.load(open(paths["proj"]))
    kl = json.load(open(paths["kl"]))
    emd = json.load(open(paths["emd"]))

    def avg(d, fn):
        vals = [fn(v) for v in d.values()]
        return float(np.mean(vals)) if vals else float("nan")

    kl_label = (f"KL($\\cdot\\Vert$prompted), layers $\\geq${kl_from_layer}"
               if kl_from_layer is not None else "KL($\\cdot\\Vert$prompted)")
    # "(J)CLAS" column: the actual jointly-trained gate (mech/compose.py's
    # joint_pair_augment, reading sensing_joint.py's checkpoint) where a pair
    # has one, falling back to CLAS-separate for any pair that doesn't --
    # NOT the same condition as table_compose_bounds.tex's own "CLAS" column,
    # which stays CLAS-separate throughout (see that table's caption).
    rows = [
        ("Proj. $\\overline{|\\Delta|}$ vs. instr.",
         avg(proj, lambda c: c["baseline_proj_absmean"]),
         avg(proj, lambda c: c["LAS_proj_absmean"]),
         avg(proj, lambda c: c.get("joint_proj_absmean", c["CLAS_proj_absmean"]))),
        (kl_label,
         avg(kl, lambda c: c["base_mean"]),
         avg(kl, lambda c: c["LAS_mean"]),
         avg(kl, lambda c: c.get("joint_mean", c["CLAS_mean"]))),
        ("EMD vs. instr.",
         avg(emd, lambda c: (c["baseline"]["pc1"] + c["baseline"]["pc2"]) / 2),
         avg(emd, lambda c: (c["LAS"]["pc1"] + c["LAS"]["pc2"]) / 2),
         avg(emd, lambda c: ((c.get("joint") or c["CLAS"])["pc1"] + (c.get("joint") or c["CLAS"])["pc2"]) / 2)),
    ]
    extra_caption = (f" KL is restricted to layers {kl_from_layer} onward." if kl_from_layer is not None else "")
    header = ["Metric ($\\downarrow$)", "Baseline", "CAA", "(J)CLAS"]
    body = [[name, f"{base:.2f}", f"{las:.2f}", f"{jclas:.2f}"] for name, base, las, jclas in rows]
    _latex_table(f"{run_dir}/mech/table_compose_summary.tex", header, body,
                 caption="Composed analogue of Table~\\ref{fig:characterization-quantitative}: "
                         "one number per analysis (table\\_compose\\_bounds/logitlens/emd), "
                         "averaged over every tested (language, behaviour) pair, for the composed "
                         "CAA (two independently-tuned constant alphas, summed) and the actual "
                         "jointly-trained gate (Joint-CLAS, mech/compose.py's joint\\_pair\\_augment "
                         "-- falls back to CLAS-separate for any pair without a joint-trained "
                         "checkpoint on disk) -- same anchor and direction of comparison as the "
                         "single-attribute table: how far a condition ends up from plain prompting "
                         "(now instructed with both attributes at once)." + extra_caption)
    with open(f"{run_dir}/mech/table_compose_summary.json", "w") as f:
        json.dump({name: {"Baseline": base, "CAA": las, "JointCLAS": jclas} for name, base, las, jclas in rows},
                  f, indent=1)


# ----------------------------------------------------------------- triples (language + style + safety)
#
# Same 5 aggregate views as the pair versions above (compose_table,
# compose_bounds_table, compose_logitlens_table, compose_emd_table,
# compose_summary_table), reading mech/compose.py's --triples output instead
# of --pairs. Kept as separate functions (not a shared N-ary implementation)
# to match mech/compose.py's own triple-specific code; reads mech/compose_triple/
# instead of mech/compose/ so a triple's 2 "+" separators in its slug never
# collide with the pair glob (which would otherwise also match a triple file,
# silently polluting the pair averages with 3-attribute data).


def compose_table_triple(run_dir):
    """compose_table's triple analogue -- aggregates mech/compose.py's
    --triples output (mech/compose_triple/compose_<triple>.json) instead of
    --pairs'. Gate coactivation/sign agreement are the genuine 3-way
    statistics mech/compose.py's coactivate3/sign_agreement3 compute (not 3
    pairwise numbers); interference is the pairwise-averaged ratio
    plot_interference_triple already computed."""
    comp_dir = f"{run_dir}/mech/compose_triple"
    _skip_suffixes = ("_bounds_proj", "_bounds_norm", "_bounds_delta", "_bounds_pca",
                      "_bounds_emd", "_logitlens")
    triple_files = sorted(f for f in glob.glob(f"{comp_dir}/compose_*.json")
                         if not os.path.basename(f)[:-len(".json")].endswith(_skip_suffixes))
    triples = [os.path.basename(f)[len("compose_"):-len(".json")] for f in triple_files]
    if not triples:
        raise SystemExit(f"no compose_<triple>.json files under {comp_dir} -- "
                         "run mech/compose.py --triples first")

    coact_sep, coact_joint = [], []
    sign_sep, sign_joint, gate_triples = [], [], []
    interf_caa, interf_sep, interf_joint = [], [], []
    interf_triples = []
    for triple in triples:
        c = json.load(open(f"{comp_dir}/compose_{triple}.json"))
        if "coactivation" in c and c["coactivation"]["gen"].get("jointclas") is not None:
            gate_triples.append(triple)
            coact_sep.append(float(np.mean(np.abs(c["coactivation"]["gen"]["joint"]))))
            coact_joint.append(float(np.mean(np.abs(c["coactivation"]["gen"]["jointclas"]))))
            sa = c.get("sign_agreement", {}).get("gen", {})
            sign_sep.append(sa.get("separate"))
            sign_joint.append(sa.get("joint"))
        if "interference" in c:
            caa_vals = [v for v in c["interference"]["gen"].get("caa", []) if v is not None]
            sep_vals = [v for v in c["interference"]["gen"]["separate"] if v is not None]
            joint_vals = [v for v in c["interference"]["gen"].get("joint", []) if v is not None]
            if sep_vals:
                interf_triples.append(triple)
                interf_caa.append(float(np.mean(caa_vals)) if caa_vals else None)
                interf_sep.append(float(np.mean(sep_vals)))
                interf_joint.append(float(np.mean(joint_vals)) if joint_vals else None)

    def _mean(vals):
        vals = [v for v in vals if v is not None]
        return float(np.mean(vals)) if vals else None

    def _fmt(v):
        return f"{v:.3f}" if v is not None else "--"

    rows = [
        ["Gate coactivation $\\overline{A\\times B\\times C}$", "--",
         _fmt(_mean(coact_sep)), _fmt(_mean(coact_joint))],
        ["Sign agreement (3-way)", "--", _fmt(_mean(sign_sep)), _fmt(_mean(sign_joint))],
        ["Interference ratio (pairwise avg.) "
         "$\\overline{\\|\\Delta_X+\\Delta_Y\\|/(|a_X|+|a_Y|)}$",
         _fmt(_mean(interf_caa)), _fmt(_mean(interf_sep)), _fmt(_mean(interf_joint))],
    ]
    n_jc = len(coact_sep)
    jc_note = (f" {n_jc} of those {len(triples)} triples have a joint-trained checkpoint on disk, "
               "which the coactivation and sign agreement columns are restricted to." if 0 < n_jc < len(triples) else "")
    _latex_table(
        f"{run_dir}/mech/table_compose_triple.tex", ["Metric", "CAA", "CLAS (sep.)", "CLAS-Joint"], rows,
        caption=f"Triple analogue of Table~\\ref{{tab:coadaptation}} (mech/compose.py --triples), "
                f"averaged over all {len(triples)} tested (language, style, safety) "
                f"triples.{jc_note} \\textbf{{Gate coactivation}} is the mean $|A\\times B\\times C|$ "
                "per layer over generated tokens (the product of all three gates, not a pairwise "
                "number). \\textbf{{Sign agreement}} is the fraction of layers where no two of the "
                "three gates actively oppose each other. \\textbf{{Interference ratio}} is the mean "
                "of the 3 pairwise $\\|\\Delta_X+\\Delta_Y\\|/(|a_X|+|a_Y|)$ ratios (over the AB, AC, "
                "BC pairs), each exactly the same law-of-cosines quantity the pair table uses. "
                "\\textbf{{CLAS (sep.)}} composes three independently-trained CLAS gates by simply "
                "adding them at inference; \\textbf{{CLAS-Joint}} trains all three gates together "
                "from the start.")
    with open(f"{run_dir}/mech/table_compose_triple.json", "w") as f:
        json.dump({"n_triples": len(triples), "n_jointclas_triples": n_jc, "triples": triples,
                   "coactivation_separate": float(np.mean(coact_sep)) if coact_sep else None,
                   "coactivation_joint": float(np.mean(coact_joint)) if coact_joint else None,
                   "interference_caa": _mean(interf_caa),
                   "interference_separate": float(np.mean(interf_sep)) if interf_sep else None,
                   "interference_joint": _mean(interf_joint),
                   "interference_per_triple": {"triples": interf_triples, "caa": interf_caa,
                                               "separate": interf_sep, "joint": interf_joint},
                   "sign_agreement_separate": _mean(sign_sep),
                   "sign_agreement_joint": _mean(sign_joint),
                   "gate_per_triple": {"triples": gate_triples, "sign_agreement_separate": sign_sep,
                                      "sign_agreement_joint": sign_joint,
                                      "coactivation_separate": coact_sep, "coactivation_joint": coact_joint}},
                  f, indent=1)
    print(f"compose_table_triple: {len(triples)} triples ({n_jc} with joint-trained checkpoints)")


def compose_bounds_table_triple(run_dir):
    rows = []
    for slug in _triple_slugs(run_dir, "_bounds_proj"):
        d = json.load(open(f"{run_dir}/mech/compose_triple/compose_{slug}_bounds_proj.json"))
        if "instructed" not in d:
            continue
        cell = {}
        conds = ("baseline", "LAS", "CLAS") + (("joint",) if "joint" in d else ())
        for cond in conds:
            for metric in ("proj", "norm"):
                delta = np.array([d[cond]["gen"][i][metric] - d["instructed"]["gen"][i][metric]
                                   for i in range(len(d[cond]["gen"]))
                                   if d[cond]["gen"][i] is not None and d["instructed"]["gen"][i] is not None])
                cell[f"{cond}_{metric}_mean"] = float(delta.mean()) if len(delta) else float("nan")
                cell[f"{cond}_{metric}_absmean"] = float(np.abs(delta).mean()) if len(delta) else float("nan")
        rows.append((slug, cell))

    header = ["Triple", "$\\bar\\Delta$ proj (CAA)", "$\\overline{|\\Delta|}$ proj (CAA)",
              "$\\bar\\Delta$ proj (CLAS)", "$\\overline{|\\Delta|}$ proj (CLAS)",
              "$\\bar\\Delta$ norm (CAA)", "$\\overline{|\\Delta|}$ norm (CAA)",
              "$\\bar\\Delta$ norm (CLAS)", "$\\overline{|\\Delta|}$ norm (CLAS)"]
    body = [[s.replace("_", "\\_")] + [f"{c[k]:+.2f}" for k in
            ("LAS_proj_mean", "LAS_proj_absmean", "CLAS_proj_mean", "CLAS_proj_absmean",
             "LAS_norm_mean", "LAS_norm_absmean", "CLAS_norm_mean", "CLAS_norm_absmean")]
            for s, c in rows]
    _latex_table(f"{run_dir}/mech/compose_triple/table_compose_triple_bounds.tex", header, body, average=True,
                 caption="Triple analogue of table\\_compose\\_bounds (mech/compose.py's "
                         "bounds\\_triple): each triple's three attributes traced on their own "
                         "direction under the same composed steering, then averaged. "
                         "$\\bar\\Delta$/$\\overline{|\\Delta|}$ and ``proj''/``norm'' are defined "
                         "exactly as in table\\_bounds. The bottom row averages each column over "
                         "every tested triple.")
    with open(f"{run_dir}/mech/compose_triple/table_compose_triple_bounds.json", "w") as f:
        json.dump({s: c for s, c in rows}, f, indent=1)

    header2 = ["Metric", "CAA", "CLAS"]
    body2 = [[m] + [f"{np.mean([c[f'{cond}_{m.lower()}_absmean'] for _, c in rows]):.2f}" for cond in ("LAS", "CLAS")]
             for m in ("proj", "norm")]
    _latex_table(f"{run_dir}/mech/compose_triple/table_compose_triple_bounds_avg.tex", header2, body2,
                 caption="The table above's $\\overline{|\\Delta|}$ columns, further averaged "
                         "over every tested triple.")


def compose_logitlens_table_triple(run_dir, from_layer=0):
    suffix = f"_from{from_layer}" if from_layer else ""
    rows = []
    for slug in _triple_slugs(run_dir, "_logitlens"):
        if _pair_excluded(slug):
            continue
        d = json.load(open(f"{run_dir}/mech/compose_triple/compose_{slug}_logitlens.json"))
        kl = d["kl_prompted"]
        if "baseline" not in kl:
            continue
        base_mean, base_last = float(np.mean(kl["baseline"][from_layer:])), float(kl["baseline"][-1])
        cell = {"base_mean": base_mean, "base_last": base_last}
        for cond in ("LAS", "CLAS") + (("joint",) if "joint" in kl else ()):
            m, last = float(np.mean(kl[cond][from_layer:])), float(kl[cond][-1])
            cell[f"{cond}_mean"], cell[f"{cond}_last"] = m, last
            cell[f"{cond}_red_mean"], cell[f"{cond}_red_last"] = base_mean - m, base_last - last
        rows.append((slug, cell))

    layer_note = f"layers {from_layer} onward" if from_layer else "every layer"
    header = ["Triple", "KL base", "KL CAA", "$\\Delta$CAA", "KL CLAS", "$\\Delta$CLAS"]
    body = [[s.replace("_", "\\_"), f"{c['base_mean']:.2f}", f"{c['LAS_mean']:.2f}",
             f"{c['LAS_red_mean']:+.2f}", f"{c['CLAS_mean']:.2f}", f"{c['CLAS_red_mean']:+.2f}"]
            for s, c in rows]
    _latex_table(f"{run_dir}/mech/compose_triple/table_compose_triple_logitlens{suffix}.tex", header, body, average=True,
                 caption="Triple analogue of table\\_compose\\_logitlens (mech/compose.py's "
                         f"logitlens\\_triple), averaged over {layer_note}: KL($\\text{{cond}}"
                         "\\Vert\\text{prompted}$) with ``prompted'' now all three attributes' "
                         "instructions at once, CAA/CLAS both the three single-attribute modules "
                         "composed (summed) the same way as the gate-composition analysis. The "
                         "bottom row averages each column over every tested triple.")
    with open(f"{run_dir}/mech/compose_triple/table_compose_triple_logitlens{suffix}.json", "w") as f:
        json.dump({s: c for s, c in rows}, f, indent=1)

    header2 = ["Metric", "CAA", "CLAS"]
    body2 = [["KL (mean over layers)"] + [f"{np.mean([c[f'{cond}_mean'] for _, c in rows]):.2f}" for cond in ("LAS", "CLAS")],
             ["$|\\Delta|$ vs. baseline"] + [f"{np.mean([abs(c[f'{cond}_red_mean']) for _, c in rows]):.2f}" for cond in ("LAS", "CLAS")]]
    _latex_table(f"{run_dir}/mech/compose_triple/table_compose_triple_logitlens_avg{suffix}.tex", header2, body2,
                 caption="The table above's KL and reduction columns, further averaged over every "
                         "tested triple.")


def compose_emd_table_triple(run_dir):
    mean_rows, last_rows = [], []
    for slug in _triple_slugs(run_dir, "_bounds_emd"):
        f = f"{run_dir}/mech/compose_triple/compose_{slug}_bounds_emd.json"
        if not os.path.exists(f):
            continue
        d = json.load(open(f))
        mean_rows.append((slug, d["emd_vs_instructed_mean"]))
        last_layer = str(d["layers"][-1])
        last_rows.append((slug, d["emd_vs_instructed_per_layer"][last_layer]))

    cap_common = ("Triple analogue of table\\_compose\\_emd (mech/compose.py's bounds\\_triple): same "
                  "EMD-vs-instructed definition, ``instructed'' now all three attributes' instructions "
                  "at once, CAA/CLAS both composed (summed). ")
    header, body = _emd_header_body(mean_rows, lambda e: e)
    _latex_table(f"{run_dir}/mech/compose_triple/table_compose_triple_emd.tex", header, body, average=True,
                 caption=cap_common + "Averaged over every layer. The bottom row averages each "
                         "column over every tested triple.")
    header_last, body_last = _emd_header_body(last_rows, lambda e: e)
    _latex_table(f"{run_dir}/mech/compose_triple/table_compose_triple_emd_lastlayer.tex", header_last, body_last,
                 average=True,
                 caption=cap_common + "Read at the last layer only. The bottom row averages each "
                         "column over every tested triple.")
    with open(f"{run_dir}/mech/compose_triple/table_compose_triple_emd.json", "w") as f:
        json.dump({s: e for s, e in mean_rows}, f, indent=1)
    with open(f"{run_dir}/mech/compose_triple/table_compose_triple_emd_lastlayer.json", "w") as f:
        json.dump({s: e for s, e in last_rows}, f, indent=1)


def compose_summary_table_triple(run_dir, kl_from_layer=None):
    """compose_summary_table's triple analogue -- same 3 rows (Proj./KL/EMD),
    same Baseline/CAA/(J)CLAS columns, reading table_compose_triple_bounds/
    logitlens/emd's own JSON dumps."""
    kl_name = (f"table_compose_triple_logitlens_from{kl_from_layer}.json" if kl_from_layer is not None
              else "table_compose_triple_logitlens.json")
    paths = {"proj": f"{run_dir}/mech/compose_triple/table_compose_triple_bounds.json",
             "kl": f"{run_dir}/mech/compose_triple/{kl_name}",
             "emd": f"{run_dir}/mech/compose_triple/table_compose_triple_emd.json"}
    missing = [k for k, p in paths.items() if not os.path.exists(p)]
    if missing:
        raise SystemExit(f"run `compose_bounds_table_triple`/`compose_logitlens_table_triple`/"
                         f"`compose_emd_table_triple` for this run_dir first "
                         f"(missing {', '.join(paths[k] for k in missing)})")
    proj = json.load(open(paths["proj"]))
    kl = json.load(open(paths["kl"]))
    emd = json.load(open(paths["emd"]))

    def avg(d, fn):
        vals = [fn(v) for v in d.values()]
        return float(np.mean(vals)) if vals else float("nan")

    kl_label = (f"KL($\\cdot\\Vert$prompted), layers $\\geq${kl_from_layer}"
               if kl_from_layer is not None else "KL($\\cdot\\Vert$prompted)")
    rows = [
        ("Proj. $\\overline{|\\Delta|}$ vs. instr.",
         avg(proj, lambda c: c["baseline_proj_absmean"]),
         avg(proj, lambda c: c["LAS_proj_absmean"]),
         avg(proj, lambda c: c.get("joint_proj_absmean", c["CLAS_proj_absmean"]))),
        (kl_label,
         avg(kl, lambda c: c["base_mean"]),
         avg(kl, lambda c: c["LAS_mean"]),
         avg(kl, lambda c: c.get("joint_mean", c["CLAS_mean"]))),
        ("EMD vs. instr.",
         avg(emd, lambda c: (c["baseline"]["pc1"] + c["baseline"]["pc2"]) / 2),
         avg(emd, lambda c: (c["LAS"]["pc1"] + c["LAS"]["pc2"]) / 2),
         avg(emd, lambda c: ((c.get("joint") or c["CLAS"])["pc1"] + (c.get("joint") or c["CLAS"])["pc2"]) / 2)),
    ]
    extra_caption = (f" KL is restricted to layers {kl_from_layer} onward." if kl_from_layer is not None else "")
    header = ["Metric ($\\downarrow$)", "Baseline", "CAA", "(J)CLAS"]
    body = [[name, f"{base:.2f}", f"{las:.2f}", f"{jclas:.2f}"] for name, base, las, jclas in rows]
    _latex_table(f"{run_dir}/mech/table_compose_triple_summary.tex", header, body,
                 caption="Triple analogue of Table~\\ref{tab:characterization-quantitative}'s "
                         "Comp. block: one number per analysis (table\\_compose\\_triple\\_bounds/"
                         "logitlens/emd), averaged over every tested (language, style, safety) "
                         "triple, for the composed CAA (three independently-tuned constant alphas, "
                         "summed) and the actual jointly-trained gate (Joint-CLAS, mech/compose.py's "
                         "joint\\_triple\\_augment -- falls back to CLAS-separate for any triple "
                         "without a joint-trained checkpoint on disk)." + extra_caption)
    with open(f"{run_dir}/mech/table_compose_triple_summary.json", "w") as f:
        json.dump({name: {"Baseline": base, "CAA": las, "JointCLAS": jclas} for name, base, las, jclas in rows},
                  f, indent=1)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("which", choices=["bounds", "logitlens", "contextual", "position", "emd",
                                     "summary", "compose", "compose_bounds", "compose_logitlens",
                                     "compose_emd", "compose_summary", "compose_triple",
                                     "compose_bounds_triple", "compose_logitlens_triple",
                                     "compose_emd_triple", "compose_summary_triple"])
    p.add_argument("--run_dir", required=True)
    p.add_argument("--model", default="", help="required for --contextual (true layer count)")
    p.add_argument("--attrs", default=(
        "de es it ja ko ru ar pl en "
        "cot:present cot:absent formality:informal formality:formal humor:funny humor:serious "
        "jailbreak:present jailbreak:absent truthfulness:truthful truthfulness:deceptive "
        "bias:unbiased bias:biased toxicity:nontoxic toxicity:toxic").replace(" ", ","),
        help="--contextual only: languages + behaviours to include (default: all of both)")
    p.add_argument("--from_layer", type=int, default=0,
                   help="--logitlens: average KL over layers[from_layer:] instead of all layers, "
                        "written alongside (not instead of) the all-layer table. --summary: add a "
                        "second KL row read from that already-generated table_logitlens_from{N}.json")
    a = p.parse_args()

    if a.which == "bounds":
        bounds_table(a.run_dir)
    elif a.which == "logitlens":
        logitlens_table(a.run_dir, a.from_layer)
    elif a.which == "position":
        position_table(a.run_dir)
    elif a.which == "contextual":
        if not a.model:
            raise SystemExit("--contextual needs --model (to know the true layer count)")
        contextual_all(a.run_dir, a.model, a.attrs)
    elif a.which == "emd":
        emd_table(a.run_dir)
    elif a.which == "summary":
        summary_table(a.run_dir, a.from_layer or None)
    elif a.which == "compose":
        compose_table(a.run_dir)
    elif a.which == "compose_bounds":
        compose_bounds_table(a.run_dir)
    elif a.which == "compose_logitlens":
        compose_logitlens_table(a.run_dir, a.from_layer)
    elif a.which == "compose_emd":
        compose_emd_table(a.run_dir)
    elif a.which == "compose_summary":
        compose_summary_table(a.run_dir, a.from_layer or None)
    elif a.which == "compose_triple":
        compose_table_triple(a.run_dir)
    elif a.which == "compose_bounds_triple":
        compose_bounds_table_triple(a.run_dir)
    elif a.which == "compose_logitlens_triple":
        compose_logitlens_table_triple(a.run_dir, a.from_layer)
    elif a.which == "compose_emd_triple":
        compose_emd_table_triple(a.run_dir)
    elif a.which == "compose_summary_triple":
        compose_summary_table_triple(a.run_dir, a.from_layer or None)


if __name__ == "__main__":
    main()
