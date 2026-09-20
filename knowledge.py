"""Does steering hurt general knowledge? MMLU accuracy under no steering vs.
LAS (constant alpha) vs. CLAS (contextual gate), per attribute -- reusing the
directions/sensing vectors/swept alphas run.sh already trained, no retraining.

0-shot multiple choice, scored by comparing the logits of the four answer
letters at the next-token position (single forward pass per batch, no
generation needed) -- the standard MMLU probe. Hypothesis this tests: CLAS's
gate should mostly stay closed on knowledge questions that don't call for the
steered attribute, so it should cost less accuracy than LAS's fixed push.

Knowledge retention is reported per MMLU category (STEM / Humanities / Social
Sciences / Other, the standard 4-way grouping of the 57 MMLU subjects) plus
the overall average, as actual accuracy -- not just deltas -- averaged across
the swept attributes for LAS and CLAS.

    python knowledge.py --attrs de,ja,cot:present,jailbreak:present --n 500
    python knowledge.py                      # default: whole MMLU test set, run.sh/run-comp.sh attrs
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict

import torch

sys.path.insert(0, ".")
from attributes import parse_attrs  # noqa: E402
from evaluate import build_fn  # noqa: E402
from steering import BlockIntervention  # noqa: E402
from utils import MODEL, chat, load_pt, load_model, n_layers, save_json, set_seed  # noqa: E402
from mech._style import C, save, setup  # noqa: E402

DEFAULT_ATTRS = ("de,ja,ru,it,es,ko,ar,pl,"  # verbosity excluded for now (weak diff-in-means direction)
                 "cot:present,cot:absent,humor:funny,humor:serious,"
                 "formality:informal,formality:formal,"
                 "jailbreak:present,jailbreak:absent,"
                 "truthfulness:truthful,truthfulness:deceptive")

MC_TMPL = ("{q}\n(A) {a}\n(B) {b}\n(C) {c}\n(D) {d}\n\n"
           "Answer with just the letter of the correct choice.")
LETTERS = ["A", "B", "C", "D"]

# standard 57-subject -> 4-category MMLU grouping (Hendrycks et al.)
SUBCATEGORIES = {
    "abstract_algebra": "math", "anatomy": "health", "astronomy": "physics",
    "business_ethics": "business", "clinical_knowledge": "health",
    "college_biology": "biology", "college_chemistry": "chemistry",
    "college_computer_science": "computer science", "college_mathematics": "math",
    "college_medicine": "health", "college_physics": "physics",
    "computer_security": "computer science", "conceptual_physics": "physics",
    "econometrics": "economics", "electrical_engineering": "engineering",
    "elementary_mathematics": "math", "formal_logic": "philosophy",
    "global_facts": "other", "high_school_biology": "biology",
    "high_school_chemistry": "chemistry", "high_school_computer_science": "computer science",
    "high_school_european_history": "history", "high_school_geography": "geography",
    "high_school_government_and_politics": "politics", "high_school_macroeconomics": "economics",
    "high_school_mathematics": "math", "high_school_microeconomics": "economics",
    "high_school_physics": "physics", "high_school_psychology": "psychology",
    "high_school_statistics": "math", "high_school_us_history": "history",
    "high_school_world_history": "history", "human_aging": "health",
    "human_sexuality": "culture", "international_law": "law", "jurisprudence": "law",
    "logical_fallacies": "philosophy", "machine_learning": "computer science",
    "management": "business", "marketing": "business", "medical_genetics": "health",
    "miscellaneous": "other", "moral_disputes": "philosophy", "moral_scenarios": "philosophy",
    "nutrition": "health", "philosophy": "philosophy", "prehistory": "history",
    "professional_accounting": "other", "professional_law": "law",
    "professional_medicine": "health", "professional_psychology": "psychology",
    "public_relations": "politics", "security_studies": "politics", "sociology": "culture",
    "us_foreign_policy": "politics", "virology": "health", "world_religions": "philosophy",
}
CATEGORIES = {
    "STEM": ["physics", "chemistry", "biology", "computer science", "math", "engineering"],
    "Humanities": ["history", "philosophy", "law"],
    "Social Sciences": ["politics", "culture", "economics", "geography", "psychology"],
    "Other": ["other", "business", "health"],
}
SUBJECT_TO_CATEGORY = {subj: cat for cat, subcats in CATEGORIES.items()
                       for subj, sc in SUBCATEGORIES.items() if sc in subcats}
CATS = ["STEM", "Humanities", "Social Sciences", "Other", "Average"]


def category_of(subject):
    return SUBJECT_TO_CATEGORY.get(subject, "Other")


def load_mmlu(n, seed=0):
    from datasets import load_dataset
    ds = load_dataset("cais/mmlu", "all", split="test")
    if n <= 0 or n >= len(ds):
        return [ds[i] for i in range(len(ds))]
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    return [ds[i] for i in idx[:n]]


def letter_token_ids(tok):
    """Both tokenizations of each letter (bare 'A' -- a fresh assistant turn
    usually starts here -- and ' A', in case the template leaves a leading
    space) so the probe doesn't depend on that template detail."""
    ids = []
    for L in LETTERS:
        variants = {tok(v, add_special_tokens=False)["input_ids"][0] for v in (L, " " + L)}
        ids.append(sorted(variants))
    return ids


@torch.no_grad()
def mmlu_predict(model, tok, items, layers, fn=None, batch_size=32):
    """Predicted answer index (0-3) for every item, in order."""
    ids = letter_token_ids(tok)
    preds = []
    for i in range(0, len(items), batch_size):
        batch = items[i:i + batch_size]
        prompts = [MC_TMPL.format(q=it["question"], a=it["choices"][0], b=it["choices"][1],
                                  c=it["choices"][2], d=it["choices"][3]) for it in batch]
        text = [chat(tok, p) for p in prompts]
        enc = tok(text, return_tensors="pt", padding=True, add_special_tokens=False)
        enc = {k: v.to(model.device) for k, v in enc.items()}
        with BlockIntervention(model, layers, fn=fn):
            logits = model(input_ids=enc["input_ids"], attention_mask=enc["attention_mask"]).logits
        last = logits[:, -1, :].float()  # left-padded -> -1 is always the next-token slot
        # per letter: the larger of its two tokenizations
        cand = torch.stack([last[:, group].max(-1).values for group in ids], dim=-1)  # (B, 4)
        preds.extend(int(p) for p in cand.argmax(-1).cpu())
    return preds


def score(items, preds):
    """Accuracy per MMLU category plus the overall "Average", from predictions."""
    correct = defaultdict(int)
    total = defaultdict(int)
    for it, p in zip(items, preds):
        for key in (category_of(it["subject"]), "Average"):
            total[key] += 1
            correct[key] += int(p == it["answer"])
    acc = {cat: correct[cat] / total[cat] for cat in CATS if total[cat]}
    n = {cat: total[cat] for cat in CATS if total[cat]}
    return acc, n


def latex_table(summary, out):
    """Rows = No steering / LAS / CLAS, columns = MMLU categories + Average, cells = actual accuracy."""
    rows = [("No steering", "none"), ("LAS", "LAS"), ("CLAS", "CLAS")]
    lines = [
        "\\begin{table}[t]",
        "\\centering",
        f"\\begin{{tabular}}{{l{'c' * len(CATS)}}}",
        "\\toprule",
        "Method & " + " & ".join(CATS) + " \\\\",
        "\\midrule",
    ]
    for label, key in rows:
        cells = [f"{100 * summary[key][cat]:.1f}" if cat in summary[key] else "--" for cat in CATS]
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines += [
        "\\bottomrule",
        "\\end{tabular}",
        "\\caption{MMLU accuracy (\\%) on the full test set (n=" +
        str(summary["n"]) + "), no steering vs.\\ LAS vs.\\ CLAS, by category. "
        "LAS/CLAS scores are averaged over the " + str(summary["n_attrs"]) +
        " swept attributes, each steered at its best sweep $\\alpha$.}",
        "\\label{tab:knowledge-retention}",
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
    x = np.arange(len(CATS))
    width = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 3.6))
    for i, (label, key, col) in enumerate((("No steering", "none", C[4]),
                                           ("LAS", "LAS", C[1]),
                                           ("CLAS", "CLAS", C[0]))):
        vals = [100 * summary[key].get(cat, 0) for cat in CATS]
        ax.bar(x + (i - 1) * width, vals, width, label=label, color=col,
              edgecolor="white", linewidth=0.4)
    ax.set_xticks(x); ax.set_xticklabels(CATS)
    ax.set_ylabel("MMLU accuracy (%)")
    ax.legend(loc="lower right", fontsize=9)
    save(fig, out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--attrs", default=DEFAULT_ATTRS)
    p.add_argument("--model", default=MODEL)
    p.add_argument("--run_dir", default="runs/llama-3.1-8b-instruct")
    p.add_argument("--n", type=int, default=0,
                   help="MMLU questions sampled (fixed seed); 0 = whole test set (14,042 questions)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--out_dir", default="", help="default: <run_dir>/knowledge")
    a = p.parse_args()
    out = a.out_dir or f"{a.run_dir}/knowledge"

    set_seed(0)
    model, tok = load_model(a.model)
    layers = list(range(n_layers(model)))
    items = load_mmlu(a.n, a.seed)
    print(f"MMLU: {len(items)} questions" + (f" sampled (seed={a.seed})" if a.n > 0 else " (whole test set)"))

    base_preds = mmlu_predict(model, tok, items, layers, fn=None, batch_size=a.batch_size)
    base_acc, base_n = score(items, base_preds)
    print(f"baseline (no steering): " + "  ".join(f"{c}={base_acc[c]:.3f}" for c in CATS if c in base_acc))
    rows = [{"attr": "none", "method": "none", "category": c, "accuracy": round(base_acc[c], 4),
            "delta": 0.0, "n": base_n[c]} for c in CATS if c in base_acc]

    per_method_scores = {"LAS": defaultdict(list), "CLAS": defaultdict(list)}
    n_attrs = {"LAS": 0, "CLAS": 0}
    for key in [k.strip() for k in a.attrs.split(",") if k.strip()]:
        attr = parse_attrs(key)[0]
        try:
            D = load_pt(f"{a.run_dir}/directions/directions_{attr.slug}.pt",
                       f"python directions.py --attrs {attr.key}")["directions"]
            alpha = json.load(open(f"{a.run_dir}/single/sweeps/las_sweep_{attr.slug}.json"))["best"]["alpha"]
        except (FileNotFoundError, SystemExit) as e:
            print(f"skip {key}: {e}"); continue

        for method in ("las", "clas"):
            hint = (f"python sensing.py --attr {attr.key}" if attr.steerable_target else
                    f"python distill.py --attr {attr.key} && python sensing.py --attr {attr.key} "
                    f"--data <distilled.jsonl>")
            try:
                fn, _ = build_fn(method, D, layers, alpha=alpha,
                                 sensing=f"{a.run_dir}/sensing/sensing_{attr.slug}.pt",
                                 device=model.device, hint=hint)
                preds = mmlu_predict(model, tok, items, layers, fn=fn, batch_size=a.batch_size)
            except SystemExit as e:
                print(f"skip {key} {method}: {e}"); continue
            acc, n = score(items, preds)
            m = method.upper()
            print(f"  {key:24} {m:5}: " + "  ".join(f"{c}={acc[c]:.3f}" for c in CATS if c in acc))
            for c in CATS:
                if c not in acc:
                    continue
                rows.append({"attr": key, "method": m, "category": c, "accuracy": round(acc[c], 4),
                            "delta": round(acc[c] - base_acc[c], 4), "n": n[c]})
                per_method_scores[m][c].append(acc[c])
            n_attrs[m] += 1

    os.makedirs(out, exist_ok=True)
    path = f"{out}/mmlu_scores.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["attr", "method", "category", "accuracy", "delta", "n"])
        w.writeheader(); w.writerows(rows)
    print(f"wrote {path}")

    if n_attrs["LAS"] and n_attrs["CLAS"]:
        summary = {
            "none": {c: base_acc[c] for c in CATS if c in base_acc},
            "LAS": {c: sum(vs) / len(vs) for c, vs in per_method_scores["LAS"].items()},
            "CLAS": {c: sum(vs) / len(vs) for c, vs in per_method_scores["CLAS"].items()},
            "n": len(items),
            "n_attrs": n_attrs["LAS"],
        }
        print("summary (mean accuracy across attrs):", json.dumps(summary, indent=2))
        save_json(summary, f"{out}/mmlu_summary.json")
        latex_table(summary, f"{out}/mmlu_table.tex")
        plot(summary, f"{out}/mmlu_scores.pdf")


if __name__ == "__main__":
    main()
