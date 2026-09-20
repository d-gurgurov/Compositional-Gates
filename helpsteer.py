"""Does steering hurt general usefulness? HelpSteer2 response quality under no
steering vs. prompting vs. LAS vs. CLAS, per attribute -- reusing the
directions/sensing vectors/swept alphas run.sh already trained, no retraining.

Generation task (not the MC-probe framing of knowledge.py): for each swept
attribute, generate a completion under {no steering, prompting, LAS, CLAS} on
the same HelpSteer2 prompts, then judge each completion on the five HelpSteer
rubric dimensions (Helpfulness, Correctness, Coherence, Complexity, Verbosity;
0-4 each) with a local Qwen judge (judge.make_helpsteer_judge). This is the
generation-quality analogue of knowledge.py's MMLU retention check, and it
also answers the "composite steering vs. prompting" question directly: does
LAS/CLAS achieve the target attribute at a smaller usefulness cost than just
asking for it in the prompt?

    python helpsteer.py --attrs de,ja,cot:present,jailbreak:present --n 100
    python helpsteer.py                      # default: whole HelpSteer2 val set, run.sh attrs
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, ".")
from attributes import instruction, lang_id, parse_attrs  # noqa: E402
from compose_eval import build_compose  # noqa: E402
from evaluate import generate  # noqa: E402
from judge import HELPSTEER_DIMS, make_helpsteer_judge  # noqa: E402
from knowledge import DEFAULT_ATTRS  # noqa: E402
from evaluate import build_fn  # noqa: E402
from utils import MODEL, load_pt, load_model, n_layers, save_json, set_seed  # noqa: E402
from mech._style import C, save, setup  # noqa: E402

DIMS = HELPSTEER_DIMS + ["Average"]
METHODS = [("none", "No steering"), ("prompt", "Prompted"), ("LAS", "LAS"), ("CLAS", "CLAS")]

# composite (--lang) mode: language + behaviour together, one more condition
# than the single-attribute METHODS above (isolates what the language push
# alone already costs, before a behaviour is added on top).
COMPOSE_CONDITIONS = [("none", "No steering"), ("lang", "Lang only (CLAS)"),
                      ("prompt", "Prompted (lang+behavior)"),
                      ("LAS", "LAS (lang+behavior)"), ("CLAS", "CLAS (lang+behavior)")]
COMPOSE_COLS = DIMS + ["LFS"]


def load_helpsteer(n, seed=0):
    """Unique HelpSteer2 validation prompts (519 of them; the raw split has ~2
    human-rated responses per prompt, which we don't need -- we generate our own)."""
    from datasets import load_dataset
    ds = load_dataset("nvidia/HelpSteer2", split="validation")
    seen, items = set(), []
    for r in ds:
        if r["prompt"] not in seen:
            seen.add(r["prompt"])
            items.append({"prompt": r["prompt"]})
    if n > 0 and n < len(items):
        import random
        random.Random(seed).shuffle(items)
        items = items[:n]
    return items


def score(judge_scores):
    """judge_scores: list of {dim: 0-4 or None}, one per item. -> (mean, n), each
    keyed by HELPSTEER_DIMS plus "Average" (the per-item mean over whichever
    dimensions were valid, itself averaged over items)."""
    sums, counts, item_avgs = defaultdict(float), defaultdict(int), []
    for s in judge_scores:
        vals = [v for v in s.values() if v is not None]
        if vals:
            item_avgs.append(sum(vals) / len(vals))
        for d, v in s.items():
            if v is not None:
                sums[d] += v
                counts[d] += 1
    mean = {d: sums[d] / counts[d] for d in HELPSTEER_DIMS if counts[d]}
    n = {d: counts[d] for d in HELPSTEER_DIMS if counts[d]}
    if item_avgs:
        mean["Average"] = sum(item_avgs) / len(item_avgs)
        n["Average"] = len(item_avgs)
    return mean, n


def latex_table(summary, out):
    """Rows = No steering / Prompted / LAS / CLAS, columns = HelpSteer dims +
    Average, cells = actual mean judge score (0-4)."""
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\begin{{tabular}}{{l{'c' * len(DIMS)}}}",
        "\\toprule",
        "Method & " + " & ".join(DIMS) + " \\\\",
        "\\midrule",
    ]
    for key, label in METHODS:
        cells = [f"{summary[key][d]:.2f}" if d in summary.get(key, {}) else "--" for d in DIMS]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{HelpSteer2 response quality (0--4 judge score) on the validation "
        "prompts (n=" + str(summary["n"]) + "), no steering vs.\\ prompting vs.\\ LAS "
        "vs.\\ CLAS. Prompted/LAS/CLAS scores are averaged over the " +
        str(summary["n_attrs"]) + " swept attributes, each steered at its best sweep "
        "$\\alpha$.}",
        "\\label{tab:helpsteer}",
        "\\end{table}",
    ]
    text = "\n".join(lines) + "\n"
    with open(out, "w") as f:
        f.write(text)
    print(f"wrote {out}")
    return text


def plot(summary, out):
    setup()
    import matplotlib.pyplot as plt
    import numpy as np
    x = np.arange(len(DIMS))
    width = 0.19
    fig, ax = plt.subplots(figsize=(8.4, 3.8))
    cols = [C[4], C[3], C[1], C[0]]
    for i, (key, label) in enumerate(METHODS):
        vals = [summary[key].get(d, 0) for d in DIMS]
        ax.bar(x + (i - 1.5) * width, vals, width, label=label, color=cols[i],
              edgecolor="white", linewidth=0.4)
    ax.set_xticks(x); ax.set_xticklabels(DIMS)
    ax.set_ylabel("HelpSteer judge score (0-4)")
    ax.set_ylim(0, 4.4)
    ax.legend(loc="upper right", fontsize=9, ncol=2)
    save(fig, out)


def compose_score(judge_scores, comps, lang_value):
    """Like score(), plus LFS (fraction identified as `lang_value` by FastText
    LID) -- the "and language score" half of a composed lang+behavior run."""
    mean, n = score(judge_scores)
    flags = lang_id(comps, lang_value)
    mean["LFS"] = sum(flags) / len(flags) if flags else 0.0
    n["LFS"] = len(flags)
    return mean, n


def compose_latex_table(summary, out, lang):
    """Rows = COMPOSE_CONDITIONS, columns = HelpSteer dims + Average + LFS."""
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\begin{{tabular}}{{l{'c' * len(COMPOSE_COLS)}}}",
        "\\toprule",
        "Condition & " + " & ".join(COMPOSE_COLS) + " \\\\",
        "\\midrule",
    ]
    for key, label in COMPOSE_CONDITIONS:
        cells = []
        for col in COMPOSE_COLS:
            v = summary.get(key, {}).get(col)
            cells.append("--" if v is None else (f"{100 * v:.1f}" if col == "LFS" else f"{v:.2f}"))
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{HelpSteer2 response quality (0--4 judge score) and language "
        "fidelity (LFS, \\%) when composing " + lang + " with each swept behaviour "
        "(n=" + str(summary["n"]) + "), averaged over " + str(summary["n_attrs"]) +
        " behaviours.}",
        "\\label{tab:helpsteer-compose}",
        "\\end{table}",
    ]
    text = "\n".join(lines) + "\n"
    with open(out, "w") as f:
        f.write(text)
    print(f"wrote {out}")
    return text


def compose_plot(summary, out):
    """Two panels side by side -- HelpSteer Average and LFS -- since they're on
    different scales (0-4 vs. a rate); one bar per COMPOSE_CONDITIONS."""
    setup()
    import matplotlib.pyplot as plt
    keys = [k for k, _ in COMPOSE_CONDITIONS]
    labels = [l for _, l in COMPOSE_CONDITIONS]
    cols = [C[4], C[2], C[3], C[1], C[0]]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 3.8))
    ax1.bar(range(len(keys)), [summary.get(k, {}).get("Average", 0) for k in keys], color=cols)
    ax1.set_xticks(range(len(keys))); ax1.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax1.set_ylabel("HelpSteer Average (0-4)"); ax1.set_ylim(0, 4.4)
    ax2.bar(range(len(keys)), [100 * summary.get(k, {}).get("LFS", 0) for k in keys], color=cols)
    ax2.set_xticks(range(len(keys))); ax2.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax2.set_ylabel("Language fidelity, LFS (%)"); ax2.set_ylim(0, 105)
    save(fig, out)


def run_compose(a):
    """--lang mode: compose each swept behaviour with one fixed language, and
    report the HelpSteer judge score alongside LFS -- does adding a behaviour
    push on top of language-steering cost either general usefulness or the
    language itself?"""
    out = a.out_dir or f"{a.run_dir}/helpsteer_compose_{a.lang}"
    dir_dir, sens_dir = f"{a.run_dir}/directions", f"{a.run_dir}/sensing"

    set_seed(0)
    model, tok = load_model(a.model)
    layers = list(range(n_layers(model)))
    items = load_helpsteer(a.n, a.seed)
    prompts = [it["prompt"] for it in items]
    print(f"HelpSteer2: {len(items)} unique prompts, composed with lang={a.lang}")
    judge = make_helpsteer_judge(model_id=a.judge)
    lang_attr = parse_attrs(a.lang)[0]
    behaviors = [k.strip() for k in a.attrs.split(",")
                if k.strip() and parse_attrs(k.strip())[0].kind != "lang"]

    base_comps = generate(model, tok, prompts, layers, fn=None,
                          max_new_tokens=a.max_new_tokens, batch_size=a.batch_size)
    base_sc, base_n = compose_score(judge(items, base_comps), base_comps, a.lang)
    lang_fn = build_compose([lang_attr], "clas", layers, model.device, dir_dir=dir_dir, sens_dir=sens_dir)
    lang_comps = generate(model, tok, prompts, layers, fn=lang_fn,
                          max_new_tokens=a.max_new_tokens, batch_size=a.batch_size)
    lang_sc, lang_n = compose_score(judge(items, lang_comps), lang_comps, a.lang)
    print("none:            " + "  ".join(f"{c}={base_sc[c]:.2f}" for c in COMPOSE_COLS if c in base_sc))
    print("lang only (CLAS):" + "  ".join(f"{c}={lang_sc[c]:.2f}" for c in COMPOSE_COLS if c in lang_sc))
    rows = ([{"behavior": "none", "condition": "none", "metric": c, "score": round(base_sc[c], 4), "n": base_n[c]}
            for c in COMPOSE_COLS if c in base_sc] +
           [{"behavior": "none", "condition": "lang", "metric": c, "score": round(lang_sc[c], 4), "n": lang_n[c]}
            for c in COMPOSE_COLS if c in lang_sc])

    per_cond = {"prompt": defaultdict(list), "LAS": defaultdict(list), "CLAS": defaultdict(list)}
    n_behaviors = 0
    for key in behaviors:
        beh = parse_attrs(key)[0]
        try:
            alpha_lang = json.load(open(f"{a.run_dir}/single/sweeps/las_sweep_{lang_attr.slug}.json"))["best"]["alpha"]
            alpha_beh = json.load(open(f"{a.run_dir}/single/sweeps/las_sweep_{beh.slug}.json"))["best"]["alpha"]
        except FileNotFoundError as e:
            print(f"skip {key}: {e}"); continue

        instr = instruction([lang_attr, beh])
        method_comps = {"prompt": generate(model, tok, [f"{p}\n\n{instr}" for p in prompts], layers,
                                           fn=None, max_new_tokens=a.max_new_tokens, batch_size=a.batch_size)}
        try:
            las_fn = build_compose([lang_attr, beh], "las", layers, model.device,
                                   alphas=[alpha_lang, alpha_beh], dir_dir=dir_dir)
            clas_fn = build_compose([lang_attr, beh], "clas", layers, model.device,
                                    dir_dir=dir_dir, sens_dir=sens_dir)
        except (FileNotFoundError, SystemExit) as e:
            print(f"skip {key}: {e}"); continue
        method_comps["LAS"] = generate(model, tok, prompts, layers, fn=las_fn,
                                       max_new_tokens=a.max_new_tokens, batch_size=a.batch_size)
        method_comps["CLAS"] = generate(model, tok, prompts, layers, fn=clas_fn,
                                        max_new_tokens=a.max_new_tokens, batch_size=a.batch_size)

        for m, comps in method_comps.items():
            sc, n = compose_score(judge(items, comps), comps, a.lang)
            print(f"  {key:24} {m:6}: " + "  ".join(f"{c}={sc[c]:.2f}" for c in COMPOSE_COLS if c in sc))
            for c in COMPOSE_COLS:
                if c not in sc:
                    continue
                rows.append({"behavior": key, "condition": m, "metric": c, "score": round(sc[c], 4), "n": n[c]})
                per_cond[m][c].append(sc[c])
        n_behaviors += 1

    os.makedirs(out, exist_ok=True)
    path = f"{out}/helpsteer_compose_scores.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["behavior", "condition", "metric", "score", "n"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote {path}")

    if n_behaviors:
        summary = {"none": base_sc, "lang": lang_sc,
                  **{m: {c: sum(vs) / len(vs) for c, vs in d.items()} for m, d in per_cond.items()},
                  "n": len(items), "n_attrs": n_behaviors}
        save_json(summary, f"{out}/helpsteer_compose_summary.json")
        compose_latex_table(summary, f"{out}/helpsteer_compose_table.tex", a.lang)
        compose_plot(summary, f"{out}/helpsteer_compose.pdf")


def run_single(a):
    out = a.out_dir or f"{a.run_dir}/helpsteer"

    set_seed(0)
    model, tok = load_model(a.model)
    layers = list(range(n_layers(model)))
    items = load_helpsteer(a.n, a.seed)
    prompts = [it["prompt"] for it in items]
    print(f"HelpSteer2: {len(items)} unique prompts" +
         (f" sampled (seed={a.seed})" if a.n > 0 else " (whole validation set)"))
    judge = make_helpsteer_judge(model_id=a.judge)

    base_comps = generate(model, tok, prompts, layers, fn=None, max_new_tokens=a.max_new_tokens,
                          batch_size=a.batch_size)
    base_acc, base_n = score(judge(items, base_comps))
    print("baseline (no steering): " + "  ".join(f"{d}={base_acc[d]:.2f}" for d in DIMS if d in base_acc))
    rows = [{"attr": "none", "method": "none", "dim": d, "score": round(base_acc[d], 4),
            "delta": 0.0, "n": base_n[d]} for d in DIMS if d in base_acc]

    per_method_scores = {"prompt": defaultdict(list), "LAS": defaultdict(list), "CLAS": defaultdict(list)}
    n_attrs = {"prompt": 0, "LAS": 0, "CLAS": 0}
    for key in [k.strip() for k in a.attrs.split(",") if k.strip()]:
        attr = parse_attrs(key)[0]
        try:
            D = load_pt(f"{a.run_dir}/directions/directions_{attr.slug}.pt",
                       f"python directions.py --attrs {attr.key}")["directions"]
            alpha = json.load(open(f"{a.run_dir}/single/sweeps/las_sweep_{attr.slug}.json"))["best"]["alpha"]
        except (FileNotFoundError, SystemExit) as e:
            print(f"skip {key}: {e}"); continue

        instr = instruction([attr])
        prompted_comps = generate(model, tok, [f"{p}\n\n{instr}" for p in prompts], layers,
                                  fn=None, max_new_tokens=a.max_new_tokens, batch_size=a.batch_size)
        method_comps = {"prompt": prompted_comps}
        for method in ("las", "clas"):
            hint = (f"python sensing.py --attr {attr.key}" if attr.steerable_target else
                    f"python distill.py --attr {attr.key} && python sensing.py --attr {attr.key} "
                    f"--data <distilled.jsonl>")
            try:
                fn, _ = build_fn(method, D, layers, alpha=alpha,
                                 sensing=f"{a.run_dir}/sensing/sensing_{attr.slug}.pt",
                                 device=model.device, hint=hint)
                method_comps[method.upper()] = generate(model, tok, prompts, layers, fn=fn,
                                                        max_new_tokens=a.max_new_tokens,
                                                        batch_size=a.batch_size)
            except SystemExit as e:
                print(f"skip {key} {method}: {e}"); continue

        for m, comps in method_comps.items():
            acc, n = score(judge(items, comps))
            print(f"  {key:24} {m:6}: " + "  ".join(f"{d}={acc[d]:.2f}" for d in DIMS if d in acc))
            for d in DIMS:
                if d not in acc:
                    continue
                rows.append({"attr": key, "method": m, "dim": d, "score": round(acc[d], 4),
                            "delta": round(acc[d] - base_acc[d], 4), "n": n[d]})
                per_method_scores[m][d].append(acc[d])
            n_attrs[m] += 1

    os.makedirs(out, exist_ok=True)
    path = f"{out}/helpsteer_scores.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["attr", "method", "dim", "score", "delta", "n"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote {path}")

    if all(n_attrs[m] for m in ("prompt", "LAS", "CLAS")):
        summary = {
            "none": {d: base_acc[d] for d in DIMS if d in base_acc},
            "prompt": {d: sum(vs) / len(vs) for d, vs in per_method_scores["prompt"].items()},
            "LAS": {d: sum(vs) / len(vs) for d, vs in per_method_scores["LAS"].items()},
            "CLAS": {d: sum(vs) / len(vs) for d, vs in per_method_scores["CLAS"].items()},
            "n": len(items),
            "n_attrs": n_attrs["LAS"],
        }
        print("summary (mean score across attrs):", json.dumps(summary, indent=2))
        save_json(summary, f"{out}/helpsteer_summary.json")
        latex_table(summary, f"{out}/helpsteer_table.tex")
        plot(summary, f"{out}/helpsteer_scores.pdf")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attrs", default=DEFAULT_ATTRS,
                   help="single-attribute mode: the swept attributes (langs and behaviors "
                        "alike). --lang mode: behaviors only to compose with --lang (any "
                        "lang: entries here are dropped)")
    p.add_argument("--lang", default="", help="e.g. 'de': compose each --attrs behavior "
                   "with this language instead of the single-attribute sweep, and report "
                   "LFS alongside the HelpSteer judge score")
    p.add_argument("--model", default=MODEL)
    p.add_argument("--judge", default="Qwen/Qwen3-8B")
    p.add_argument("--run_dir", default="runs/llama-3.1-8b-instruct")
    p.add_argument("--n", type=int, default=0,
                   help="HelpSteer2 prompts sampled (fixed seed); 0 = all unique prompts (519)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=48)
    p.add_argument("--max_new_tokens", type=int, default=256)
    p.add_argument("--out_dir", default="",
                   help="default: <run_dir>/helpsteer, or <run_dir>/helpsteer_compose_<lang>")
    a = p.parse_args()
    run_compose(a) if a.lang else run_single(a)


if __name__ == "__main__":
    main()
